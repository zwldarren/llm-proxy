"""Tests for the realized cost-quality Pareto simulator."""

import json
from pathlib import Path

import pytest

from llm_proxy.routing.eval.pareto import (
    ModelSimOutcome,
    PolicyPoint,
    PoolEvalCase,
    PoolModelSpec,
    build_pool,
    cost_at_quality_target,
    demo_cases,
    demo_pool_specs,
    load_pool_cases,
    load_pool_specs,
    pareto_frontier,
    quality_at_cost_budget,
    simulate,
    simulate_turn,
)
from llm_proxy.routing.types import RoutingDecision, ServedQuality, Tier


def _specs() -> list[PoolModelSpec]:
    return [
        PoolModelSpec(
            name="weak",
            input_price=1.0,
            output_price=10.0,
            quality_tier=ServedQuality.ECONOMY,
        ),
        PoolModelSpec(
            name="strong",
            input_price=10.0,
            output_price=50.0,
            quality_tier=ServedQuality.PREMIUM,
        ),
    ]


def _specs_by_name(specs):
    return {spec.name: spec for spec in specs}


class TestCostMath:
    def test_fresh_input_and_output_pricing(self):
        weak = _specs()[0]
        cost = weak.turn_cost(input_tokens=1000, output_tokens=500)
        assert cost == pytest.approx((1000 * 1.0 + 500 * 10.0) / 1_000_000.0)

    def test_cached_input_discount_on_cache_hit(self):
        weak = _specs()[0]
        assert weak.resolved_cached_input_price() == pytest.approx(0.1)
        hit = weak.turn_cost(
            input_tokens=1000,
            output_tokens=500,
            cacheable_input_tokens=600,
            cache_hit=True,
        )
        miss = weak.turn_cost(
            input_tokens=1000,
            output_tokens=500,
            cacheable_input_tokens=600,
            cache_hit=False,
        )
        # Hit: 400 fresh input + 600 cached read (0.1) + output.
        assert hit == pytest.approx((400 * 1.0 + 600 * 0.1 + 500 * 10.0) / 1_000_000.0)
        # Miss: cacheable tokens bill as a cache write at input price by default.
        assert miss == pytest.approx((400 * 1.0 + 600 * 1.0 + 500 * 10.0) / 1_000_000.0)
        assert hit < miss

    def test_cache_write_premium_is_billed_on_miss(self):
        spec = PoolModelSpec(
            name="premium-write",
            input_price=2.0,
            output_price=8.0,
            cached_input_price=0.2,
            cache_write_price=3.0,
            quality_tier=ServedQuality.BALANCED,
        )
        miss = spec.turn_cost(
            input_tokens=1000,
            output_tokens=100,
            cacheable_input_tokens=800,
            cache_hit=False,
        )
        expected = (200 * 2.0 + 800 * 3.0 + 100 * 8.0) / 1_000_000.0
        assert miss == pytest.approx(expected)
        # A cache write price above input price is a genuine premium.
        assert spec.resolved_cache_write_price() == 3.0

    def test_cacheable_tokens_clamped_to_input_tokens(self):
        weak = _specs()[0]
        cost = weak.turn_cost(
            input_tokens=100,
            output_tokens=0,
            cacheable_input_tokens=500,
            cache_hit=True,
        )
        assert cost == pytest.approx(100 * 0.1 / 1_000_000.0)


class TestCascadeSimulation:
    def _case(self, *, defective_weak: bool) -> PoolEvalCase:
        return PoolEvalCase(
            id="c1",
            messages=[{"role": "user", "content": "hi"}],
            outcomes={
                "weak": ModelSimOutcome(0.2, defective=defective_weak),
                "strong": ModelSimOutcome(0.9),
            },
            input_tokens=1000,
            output_tokens=200,
            cacheable_input_tokens=400,
        )

    def test_defective_weak_response_double_bills_cascade_target(self):
        specs = _specs()
        by_name = _specs_by_name(specs)
        pool = build_pool(specs)
        case = self._case(defective_weak=True)
        turn = simulate_turn(
            case,
            "weak",
            specs_by_name=by_name,
            pool=pool,
            cascade_enabled=True,
            decision=RoutingDecision(model="weak", tier=Tier.SIMPLE),
            requested_model="auto",
        )
        assert turn.billed_calls == 2
        assert turn.billed_models == ("weak", "strong")
        assert turn.escalated is True
        assert turn.final_model == "strong"
        assert turn.quality == pytest.approx(0.9)

        weak_cost = by_name["weak"].turn_cost(
            input_tokens=1000,
            output_tokens=200,
            cacheable_input_tokens=400,
            cache_hit=False,
        )
        # The cascade target pays a fresh cache miss on the new model even
        # though the session had a previous model.
        strong_cost = by_name["strong"].turn_cost(
            input_tokens=1000,
            output_tokens=200,
            cacheable_input_tokens=400,
            cache_hit=False,
        )
        assert turn.cost == pytest.approx(weak_cost + strong_cost)

    def test_clean_response_pays_no_cascade_charge(self):
        specs = _specs()
        by_name = _specs_by_name(specs)
        pool = build_pool(specs)
        case = self._case(defective_weak=False)
        turn = simulate_turn(
            case,
            "weak",
            specs_by_name=by_name,
            pool=pool,
            cascade_enabled=True,
            decision=RoutingDecision(model="weak", tier=Tier.SIMPLE),
            requested_model="auto",
        )
        assert turn.billed_calls == 1
        assert turn.billed_models == ("weak",)
        assert turn.escalated is False
        assert turn.quality == pytest.approx(0.2)
        expected = by_name["weak"].turn_cost(
            input_tokens=1000,
            output_tokens=200,
            cacheable_input_tokens=400,
            cache_hit=False,
        )
        assert turn.cost == pytest.approx(expected)

    def test_cascade_disabled_bills_only_the_initial_attempt(self):
        specs = _specs()
        case = self._case(defective_weak=True)
        turn = simulate_turn(
            case,
            "weak",
            specs_by_name=_specs_by_name(specs),
            pool=build_pool(specs),
            cascade_enabled=False,
        )
        assert turn.billed_calls == 1
        assert turn.escalated is False
        assert turn.quality == pytest.approx(0.2)

    def test_session_cache_hit_discount_applies_on_same_model_turn(self):
        specs = _specs()
        by_name = _specs_by_name(specs)
        case = self._case(defective_weak=False)
        turn = simulate_turn(
            case,
            "weak",
            specs_by_name=by_name,
            pool=build_pool(specs),
            previous_model="weak",
            cascade_enabled=False,
        )
        assert turn.initial_cache_hit is True
        assert turn.cost == pytest.approx(
            by_name["weak"].turn_cost(
                input_tokens=1000,
                output_tokens=200,
                cacheable_input_tokens=400,
                cache_hit=True,
            )
        )


class TestParetoHelpers:
    def test_frontier_removes_dominated_and_keeps_tradeoffs(self):
        points = [
            PolicyPoint("cheap-low", "fixed", 0.5, 0.001, 0.01, 1.0, 0.5, 0.5, 0.0, 0.0, 10),
            PolicyPoint("dominated", "fixed", 0.4, 0.002, 0.02, 1.0, 0.6, 0.4, 0.0, 0.0, 10),
            PolicyPoint("mid", "fixed", 0.8, 0.005, 0.05, 1.0, 0.2, 0.8, 0.0, 0.0, 10),
            PolicyPoint("expensive-best", "fixed", 0.95, 0.02, 0.2, 1.0, 0.0, 1.0, 0.0, 0.0, 10),
            PolicyPoint("duplicate-mid", "fixed", 0.8, 0.005, 0.05, 1.0, 0.2, 0.8, 0.0, 0.0, 10),
        ]
        frontier = pareto_frontier(points)
        assert [point.name for point in frontier] == [
            "cheap-low",
            "mid",
            "expensive-best",
        ]

    def test_budget_and_quality_target_summaries(self):
        points = [
            PolicyPoint("a", "fixed", 0.5, 0.001, 0.01, 1.0, 0.5, 0.5, 0.0, 0.0, 10),
            PolicyPoint("b", "fixed", 0.8, 0.005, 0.05, 1.0, 0.2, 0.8, 0.0, 0.0, 10),
            PolicyPoint("c", "fixed", 0.95, 0.02, 0.2, 1.0, 0.0, 1.0, 0.0, 0.0, 10),
        ]
        assert quality_at_cost_budget(points, 0.005) == pytest.approx(0.8)
        assert quality_at_cost_budget(points, 0.0005) is None
        assert cost_at_quality_target(points, 0.9) == pytest.approx(0.02)
        assert cost_at_quality_target(points, 0.99) is None

    def test_helpers_accept_mapping_points(self):
        points = [
            {"name": "a", "mean_cost": 0.001, "mean_quality": 0.5},
            {"name": "b", "mean_cost": 0.002, "mean_quality": 0.4},
        ]
        frontier = pareto_frontier(points)
        assert [point["name"] for point in frontier] == ["a"]


class TestSimulation:
    def _cases(self) -> list[PoolEvalCase]:
        return [
            PoolEvalCase(
                id="easy",
                messages=[{"role": "user", "content": "What is 2 + 2?"}],
                target_quality=0.8,
                input_tokens=1000,
                output_tokens=100,
                cacheable_input_tokens=500,
                session_id="s",
                outcomes={
                    "weak": ModelSimOutcome(0.9),
                    "strong": ModelSimOutcome(0.9),
                },
            ),
            PoolEvalCase(
                id="hard",
                messages=[{"role": "user", "content": "Prove a hard theorem."}],
                target_quality=0.8,
                input_tokens=1000,
                output_tokens=100,
                cacheable_input_tokens=500,
                session_id="s",
                outcomes={
                    "weak": ModelSimOutcome(0.2),
                    "strong": ModelSimOutcome(0.95),
                },
            ),
        ]

    def test_oracle_weakly_dominates_fixed_models_and_avoids_overpaying(self):
        specs = _specs()
        report = simulate(self._cases(), specs, cascade=False, seed="t")
        oracle = report.by_name("oracle")
        fixed_weak = report.by_name("fixed:weak")
        fixed_strong = report.by_name("fixed:strong")
        assert oracle.mean_quality >= fixed_weak.mean_quality - 1e-9
        assert oracle.mean_quality >= fixed_strong.mean_quality - 1e-9
        # On the easy tie the oracle takes the cheaper model, so at equal
        # quality its total cost is strictly below always-strong.
        assert oracle.mean_quality == pytest.approx(fixed_strong.mean_quality)
        assert oracle.mean_cost < fixed_strong.mean_cost
        # Every reported policy has a frontier flag consistent with the helper.
        frontier_names = {point.name for point in pareto_frontier(report.policies)}
        assert set(report.frontier) == frontier_names

    def test_session_cache_continuity_for_fixed_model(self):
        specs = _specs()
        report = simulate(
            self._cases(),
            specs,
            policies=[],
            cascade=False,
        )
        assert report.policies == []
        # Re-run with an explicit single fixed policy to inspect cache hits.
        from llm_proxy.routing.eval.pareto import PolicySpec

        report = simulate(
            self._cases(),
            specs,
            policies=[PolicySpec(name="fixed:weak", kind="fixed", model="weak")],
            cascade=False,
        )
        point = report.by_name("fixed:weak")
        assert point.cache_hit_rate == pytest.approx(0.5)
        assert point.mean_billed_calls == pytest.approx(1.0)

    def test_simulation_is_deterministic_given_seed(self):
        specs = demo_pool_specs()
        cases = demo_cases()
        first = simulate(cases, specs, seed="fixed-seed").to_dict()
        second = simulate(cases, specs, seed="fixed-seed").to_dict()
        assert first == second
        # The default policy matrix includes the router and the oracle.
        names = [point["name"] for point in first["policies"]]
        assert "routing:auto" in names
        assert "routing:auto+cascade" in names
        assert "oracle" in names

    def test_cascade_variant_improves_quality_on_defective_weak_turn(self):
        specs = demo_pool_specs()
        cases = demo_cases()
        report = simulate(cases, specs, seed="fixed-seed")
        plain = report.by_name("routing:auto")
        cascaded = report.by_name("routing:auto+cascade")
        assert cascaded.mean_quality >= plain.mean_quality
        assert cascaded.escalation_rate > 0.0
        assert cascaded.mean_billed_calls > plain.mean_billed_calls


class TestLoaders:
    def test_pool_cases_aliases(self, tmp_path: Path):
        path = tmp_path / "cases.jsonl"
        path.write_text(
            json.dumps(
                {
                    "id": "alias-1",
                    "prompt": "hello",
                    "target_quality": 0.8,
                    "model_outcomes": {
                        "weak": {"score": 0.4, "fails_check": True, "input": 500},
                        "strong": {"quality": 0.9, "cached_tokens": 100},
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )
        cases = load_pool_cases(path)
        assert len(cases) == 1
        case = cases[0]
        assert case.messages == [{"role": "user", "content": "hello"}]
        assert case.outcomes["weak"].defective is True
        assert case.outcomes["weak"].quality == pytest.approx(0.4)
        assert case.outcomes["weak"].input_tokens == 500
        assert case.outcomes["strong"].cacheable_input_tokens == 100

    def test_pool_specs_loader_defaults(self, tmp_path: Path):
        path = tmp_path / "pool.json"
        path.write_text(
            json.dumps(
                {
                    "models": [
                        {
                            "name": "m1",
                            "input_price": 2.0,
                            "output_price": 8.0,
                            "served_quality": "economy",
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        specs = load_pool_specs(path)
        assert specs[0].name == "m1"
        assert specs[0].quality_tier is ServedQuality.ECONOMY
        assert specs[0].resolved_cached_input_price() == pytest.approx(0.2)
        assert specs[0].resolved_cache_write_price() == pytest.approx(2.0)


class TestCli:
    def test_pareto_demo_writes_valid_report(self, tmp_path: Path, capsys):
        import llm_proxy.routing.eval.__main__ as cli

        out = tmp_path / "report.json"
        assert cli.main(["pareto", "--demo", "--output", str(out)]) == 0
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["n_cases"] == 4
        assert "frontier" in data
        names = {point["name"] for point in data["policies"]}
        assert {"routing:auto", "routing:auto+cascade", "oracle"} <= names
        for point in data["policies"]:
            assert 0.0 <= point["mean_quality"] <= 1.0
            assert point["mean_cost"] >= 0.0
            assert 0.0 <= point["pass_rate"] <= 1.0
        printed = capsys.readouterr().out
        assert "policy" in printed
        assert "frontier:" in printed

    def test_pareto_cli_reads_files_or_errors_cleanly(self, tmp_path: Path, capsys):
        import llm_proxy.routing.eval.__main__ as cli

        missing = tmp_path / "missing.json"
        assert cli.main(["pareto", "--pool", str(missing), "--cases", str(missing)]) == 2
        assert "missing.json" in capsys.readouterr().err
        assert cli.main(["pareto", "--pool", str(missing)]) == 2
