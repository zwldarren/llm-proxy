"""Tests for capability-aware scoring, live latency overrides and escalation
probability interpolation in ``select_from_pool``."""

import pytest

from llm_proxy.core.provider_stats import LatencyKind, ProviderStatsStore
from llm_proxy.routing.model_experience import CandidateExperience, ModelExperienceStore
from llm_proxy.routing.selector import select_from_pool
from llm_proxy.routing.types import (
    BanditConfig,
    ModelPricing,
    RoutingMode,
    ServedQuality,
    Tier,
)


def _select(models: list[str], **overrides: object):
    kwargs: dict[str, object] = {
        "complexity": 0.5,
        "mode": RoutingMode.AUTO,
        "confidence": 0.8,
        "reasoning_text": "test",
        "available_models": list(models),
        "estimated_input_tokens": 1000,
        "max_output_tokens": 100,
        "prompt": "test prompt",
        "pricing": {m: ModelPricing(1.0, 2.0) for m in models},
        "served_qualities": {m: ServedQuality.BALANCED for m in models},
        "bandit_config": BanditConfig(enabled=False),
    }
    kwargs.update(overrides)
    return select_from_pool(**kwargs)


class TestTaskCapabilityPriors:
    def test_coding_prior_lets_cheap_coder_win_over_expensive_model(self):
        pricing = {
            "cheap/coder": ModelPricing(0.1, 0.2),
            "expensive/weak": ModelPricing(5.0, 15.0),
        }
        common = {
            "mode": RoutingMode.BEST,
            "pricing": pricing,
            "quality_priors": {"cheap/coder": 0.50, "expensive/weak": 0.78},
        }
        without_task = _select(["cheap/coder", "expensive/weak"], **common)
        assert without_task.model == "expensive/weak"

        with_task = _select(
            ["cheap/coder", "expensive/weak"],
            **common,
            task_type="coding",
            task_capabilities={
                "cheap/coder": {"coding": 0.95},
                "expensive/weak": {"coding": 0.50},
            },
        )
        assert with_task.model == "cheap/coder"
        assert with_task.task_type == "coding"
        assert any("task-type=coding" in p for p in with_task.reasoning["parts"])

    def test_math_prior_selects_math_strong_model_on_math_task(self):
        caps = {
            "m/calc": {"math_reasoning": 0.95, "coding": 0.30},
            "m/chat": {"math_reasoning": 0.30, "coding": 0.95},
        }
        math = _select(
            ["m/calc", "m/chat"],
            mode=RoutingMode.BEST,
            task_type="math_reasoning",
            task_capabilities=caps,
        )
        assert math.model == "m/calc"

        coding = _select(
            ["m/calc", "m/chat"],
            mode=RoutingMode.BEST,
            task_type="coding",
            task_capabilities=caps,
        )
        assert coding.model == "m/chat"

    def test_missing_task_capability_falls_back_to_base_prior(self):
        dec = _select(
            ["m/a", "m/b"],
            mode=RoutingMode.BEST,
            task_type="coding",
            task_capabilities={"m/b": {"coding": 0.9}},
        )
        assert dec.model == "m/b"


class TestScopedExperienceSnapshot:
    def test_get_experience_is_used_with_tier_and_task_type(self):
        calls: list[tuple[str, str | None, str | None]] = []
        rewards = {"m/a": 0.95, "m/b": 0.35}

        class ScopedStore:
            def get_experience(self, name, *, tier=None, task_type=None):
                calls.append((name, tier, task_type))
                return CandidateExperience(
                    reward_mean=rewards[name],
                    samples=50,
                    reliability=0.9,
                    latency=0.2,
                )

            def get(self, name):
                raise AssertionError("get() must not be used when get_experience() succeeds")

        dec = _select(
            ["m/a", "m/b"],
            mode=RoutingMode.BEST,
            model_experience=ScopedStore(),
            task_type="coding",
        )
        assert dec.model == "m/a"
        assert calls == [
            ("m/a", "medium", "coding"),
            ("m/b", "medium", "coding"),
        ]

    def test_get_experience_type_error_falls_back_to_unscoped_call(self):
        calls: list[str] = []

        class PositionalOnlyStore:
            def get_experience(self, name):
                calls.append(name)
                return CandidateExperience(reward_mean=0.9, samples=50)

        dec = _select(
            ["m/a", "m/b"],
            mode=RoutingMode.BEST,
            model_experience=PositionalOnlyStore(),
        )
        assert dec.model in {"m/a", "m/b"}
        assert calls == ["m/a", "m/b"]


class TestLiveLatency:
    def _stats(self) -> ProviderStatsStore:
        stats = ProviderStatsStore(clock=lambda: 0.0)
        stats.observe("key/a", 100.0, kind=LatencyKind.TTFT)
        stats.observe("key/b", 1500.0, kind=LatencyKind.TTFT)
        stats.observe("key/a", 7000.0, kind=LatencyKind.TOTAL)
        stats.observe("key/b", 100.0, kind=LatencyKind.TOTAL)
        return stats

    def test_streaming_uses_ttft_and_non_streaming_uses_total(self):
        stats = self._stats()
        mapping = {"m/a": ("key/a",), "m/b": ("key/b",)}

        streaming = _select(
            ["m/a", "m/b"],
            mode=RoutingMode.FAST,
            model_experience=ModelExperienceStore(),
            provider_stats=stats,
            provider_mapping_keys=mapping,
            stream=True,
        )
        assert streaming.model == "m/a"
        cards = {c["model"]: c for c in streaming.candidate_scorecards}
        assert cards["m/a"]["latency"] == pytest.approx(100.0 / 2000.0)

        non_streaming = _select(
            ["m/a", "m/b"],
            mode=RoutingMode.FAST,
            model_experience=ModelExperienceStore(),
            provider_stats=stats,
            provider_mapping_keys=mapping,
            stream=False,
        )
        assert non_streaming.model == "m/b"
        cards = {c["model"]: c for c in non_streaming.candidate_scorecards}
        assert cards["m/b"]["latency"] == pytest.approx(100.0 / 8000.0)


class TestEscalationProbabilityInterpolation:
    def test_escalation_prob_shifts_tradeoff_without_changing_tier(self):
        models = ["cheap", "expensive"]
        pricing = {
            "cheap": ModelPricing(0.1, 0.2),
            "expensive": ModelPricing(5.0, 15.0),
        }
        priors = {"cheap": 0.55, "expensive": 0.85}
        common = {
            "mode": RoutingMode.AUTO,
            "complexity": 0.50,
            "pricing": pricing,
            "quality_priors": priors,
            "model_experience": ModelExperienceStore(),
        }

        low = _select(models, **common, escalation_prob=0.05)
        high = _select(models, **common, escalation_prob=0.95)

        assert low.model == "cheap"
        assert high.model == "expensive"
        assert low.tier is Tier.MEDIUM
        assert high.tier is Tier.MEDIUM
        assert low.complexity == pytest.approx(0.50)
        assert high.complexity == pytest.approx(0.50)
        assert low.escalation_prob == pytest.approx(0.05)
        assert high.escalation_prob == pytest.approx(0.95)
        assert any("escalation-prob=0.95" in p for p in high.reasoning["parts"])


class TestTaskWeightConfig:
    def test_task_weight_controls_capability_blend(self):
        pricing = {"cheap/coder": ModelPricing(0.1, 0.2), "expensive/weak": ModelPricing(5.0, 15.0)}
        common = {
            "mode": RoutingMode.BEST,
            "pricing": pricing,
            "quality_priors": {"cheap/coder": 0.50, "expensive/weak": 0.78},
            "task_type": "coding",
            "task_capabilities": {
                "cheap/coder": {"coding": 0.95},
                "expensive/weak": {"coding": 0.50},
            },
        }
        blind = _select(["cheap/coder", "expensive/weak"], **common, task_weight=0.0)
        assert blind.model == "expensive/weak"
        full = _select(["cheap/coder", "expensive/weak"], **common, task_weight=1.0)
        assert full.model == "cheap/coder"
