"""Cross-lane scoring tests: price-derived served quality, soft AUTO lanes,
task-aware predicted quality, log-relative cost normalization and hard-floor
preservation in BEST/FAST.
"""

import random

import pytest

from llm_proxy.config.types.auth import ProxyAuthConfig
from llm_proxy.config.types.main import ProxyConfig, ServerParams
from llm_proxy.config.types.model import ModelConfig, ModelProviderConfig
from llm_proxy.routing import api as routing_api
from llm_proxy.routing.pool import StaticPoolCache, build_candidate_pool
from llm_proxy.routing.quality import (
    apply_quality_guards,
    scoring_served_quality_target,
    soft_lane_floor,
)
from llm_proxy.routing.selection.scoring import _marginal_gain_lifts
from llm_proxy.routing.selector import select_from_pool
from llm_proxy.routing.types import (
    BanditConfig,
    CandidatePool,
    ModelPricing,
    RoutingConstraints,
    RoutingMode,
    ServedQuality,
    Tier,
)


def _config(models: dict[str, ModelConfig]) -> ProxyConfig:
    return ProxyConfig(
        server_params=ServerParams(auth=ProxyAuthConfig(jwt_secret="test-secret")),
        models=models,
    )


def _model(
    input_cost: float,
    output_cost: float,
    *,
    quality_tier: str | None = None,
    auto_eligible: bool = True,
) -> ModelConfig:
    return ModelConfig(
        providers=[
            ModelProviderConfig(
                provider="p1",
                priority=0,
                provider_model_name="up",
                input_cost_per_1m=input_cost,
                output_cost_per_1m=output_cost,
            )
        ],
        auto_eligible=auto_eligible,
        quality_tier=quality_tier,
    )


@pytest.mark.parametrize(
    ("count", "expected"),
    [
        (1, [ServedQuality.ECONOMY]),
        (2, [ServedQuality.ECONOMY, ServedQuality.PREMIUM]),
        (3, [ServedQuality.ECONOMY, ServedQuality.BALANCED, ServedQuality.PREMIUM]),
        (
            4,
            [
                ServedQuality.ECONOMY,
                ServedQuality.ECONOMY,
                ServedQuality.BALANCED,
                ServedQuality.PREMIUM,
            ],
        ),
    ],
)
def test_untagged_models_split_price_bands(count, expected):
    models = {f"m{index}": _model(0.10 * (index + 1), 0.20 * (index + 1)) for index in range(count)}

    pool = build_candidate_pool(_config(models))

    assert [pool.served_qualities[f"m{index}"] for index in range(count)] == expected


def test_explicit_quality_tier_is_kept_and_untagged_models_split_among_themselves():
    models = {
        "tagged-cheap": _model(0.01, 0.02, quality_tier="PREMIUM"),
        "untagged-a": _model(0.10, 0.20),
        "untagged-b": _model(5.00, 20.00),
    }

    pool = build_candidate_pool(_config(models))

    assert pool.served_qualities["tagged-cheap"] == ServedQuality.PREMIUM
    assert pool.served_qualities["untagged-a"] == ServedQuality.ECONOMY
    assert pool.served_qualities["untagged-b"] == ServedQuality.PREMIUM


def test_non_eligible_models_do_not_shift_inferred_lanes():
    models = {
        "eligible-cheap": _model(0.10, 0.20),
        "eligible-mid": _model(1.00, 4.00),
        "eligible-pricey": _model(5.00, 20.00),
        "excluded-cheapest": _model(0.01, 0.02, auto_eligible=False),
    }

    pool = build_candidate_pool(_config(models))

    lanes = [
        pool.served_qualities[name]
        for name in ("eligible-cheap", "eligible-mid", "eligible-pricey")
    ]
    assert lanes == [
        ServedQuality.ECONOMY,
        ServedQuality.BALANCED,
        ServedQuality.PREMIUM,
    ]
    assert "excluded-cheapest" not in pool.served_qualities


def test_static_pool_cache_reuses_inferred_lanes_and_rebuilds_on_models_replacement():
    cache = StaticPoolCache()
    cfg = _config(
        {
            "a": _model(0.10, 0.20),
            "b": _model(1.00, 4.00),
            "c": _model(5.00, 20.00),
        }
    )

    first = build_candidate_pool(cfg, static_cache=cache)
    second = build_candidate_pool(cfg, static_cache=cache)
    assert first.served_qualities == second.served_qualities
    assert [first.served_qualities[name] for name in ("a", "b", "c")] == [
        ServedQuality.ECONOMY,
        ServedQuality.BALANCED,
        ServedQuality.PREMIUM,
    ]
    assert len(cache) == 1

    # Replacing config.models invalidates the cache; a lone untagged model
    # defaults to ECONOMY.
    cfg.models = {"only": _model(5.00, 20.00)}
    third = build_candidate_pool(cfg, static_cache=cache)
    assert third.served_qualities == {"only": ServedQuality.ECONOMY}
    assert len(cache) == 2


_MODELS = ["econ", "bal", "prem"]
_SERVED = {
    "econ": ServedQuality.ECONOMY,
    "bal": ServedQuality.BALANCED,
    "prem": ServedQuality.PREMIUM,
}


def test_soft_auto_guard_allows_all_lanes_and_keeps_soft_floor():
    result = apply_quality_guards(
        _MODELS,
        mode=RoutingMode.AUTO,
        tier=Tier.MEDIUM,
        served_qualities=_SERVED,
        soft_lanes=True,
    )

    assert result.allowed_models == _MODELS
    assert result.target == ServedQuality.BALANCED
    assert result.floor == ServedQuality.ECONOMY
    assert "soft-lanes=auto" in result.notes

    # The default remains a hard lane guard.
    hard = apply_quality_guards(
        _MODELS,
        mode=RoutingMode.AUTO,
        tier=Tier.MEDIUM,
        served_qualities=_SERVED,
    )
    assert hard.allowed_models == ["bal"]
    assert hard.floor == ServedQuality.BALANCED


def test_soft_auto_guard_complex_floor_is_balanced_and_alignment_uses_target():
    result = apply_quality_guards(
        _MODELS,
        mode=RoutingMode.AUTO,
        tier=Tier.COMPLEX,
        served_qualities=_SERVED,
        soft_lanes=True,
    )

    assert result.allowed_models == _MODELS
    assert result.target == ServedQuality.PREMIUM
    assert result.floor == ServedQuality.BALANCED
    assert soft_lane_floor(ServedQuality.ECONOMY) == ServedQuality.ECONOMY
    assert soft_lane_floor(ServedQuality.BALANCED) == ServedQuality.ECONOMY
    assert soft_lane_floor(ServedQuality.PREMIUM) == ServedQuality.BALANCED
    assert (
        scoring_served_quality_target(
            RoutingMode.AUTO,
            Tier.COMPLEX,
            ServedQuality.PREMIUM,
            ServedQuality.BALANCED,
            soft_lanes=True,
        )
        == ServedQuality.PREMIUM
    )
    assert (
        scoring_served_quality_target(
            RoutingMode.BEST,
            Tier.MEDIUM,
            ServedQuality.PREMIUM,
            ServedQuality.PREMIUM,
        )
        == ServedQuality.PREMIUM
    )


def test_soft_auto_guard_respects_step_risk_and_continuity_hard_floors():
    risk = apply_quality_guards(
        _MODELS,
        mode=RoutingMode.AUTO,
        tier=Tier.MEDIUM,
        served_qualities=_SERVED,
        step_risk="high",
        soft_lanes=True,
    )
    assert risk.allowed_models == ["bal", "prem"]
    assert risk.floor == ServedQuality.BALANCED

    continuity = apply_quality_guards(
        _MODELS,
        mode=RoutingMode.AUTO,
        tier=Tier.MEDIUM,
        served_qualities=_SERVED,
        continuity_floor=ServedQuality.PREMIUM,
        soft_lanes=True,
    )
    assert continuity.allowed_models == ["prem"]
    assert continuity.floor == ServedQuality.PREMIUM
    assert continuity.continuity_floor == ServedQuality.PREMIUM


def test_soft_auto_guard_falls_back_to_all_when_hard_floor_unavailable():
    served = {"econ": ServedQuality.ECONOMY, "bal": ServedQuality.BALANCED}

    result = apply_quality_guards(
        ["econ", "bal"],
        mode=RoutingMode.AUTO,
        tier=Tier.MEDIUM,
        served_qualities=served,
        continuity_floor=ServedQuality.PREMIUM,
        soft_lanes=True,
    )

    assert result.allowed_models == ["econ", "bal"]
    assert result.floor == ServedQuality.ECONOMY
    assert "served-quality-hard-floor-unavailable" in result.notes


def test_best_and_fast_keep_hard_lane_filters_when_soft_lanes_requested():
    for mode, expected in ((RoutingMode.BEST, ["prem"]), (RoutingMode.FAST, ["econ"])):
        result = apply_quality_guards(
            _MODELS,
            mode=mode,
            tier=Tier.MEDIUM,
            served_qualities=_SERVED,
            soft_lanes=True,
        )
        assert result.allowed_models == expected


_POOL_PRICING = {
    "cheap": ModelPricing(0.02, 0.10),
    "mid": ModelPricing(0.125, 0.40),
    "premium": ModelPricing(1.50, 7.50),
}
_POOL_SERVED = {
    "cheap": ServedQuality.ECONOMY,
    "mid": ServedQuality.BALANCED,
    "premium": ServedQuality.PREMIUM,
}


def _select(
    models: list[str],
    served: dict[str, ServedQuality],
    *,
    pricing: dict[str, ModelPricing] | None = None,
    complexity: float = 0.5,
    mode: RoutingMode = RoutingMode.AUTO,
    **overrides: object,
):
    kwargs: dict[str, object] = {
        "complexity": complexity,
        "mode": mode,
        "confidence": 0.8,
        "reasoning_text": "test",
        "available_models": list(models),
        "estimated_input_tokens": 1000,
        "max_output_tokens": 500,
        "prompt": "Explain the tradeoffs in distributed consensus",
        "pricing": pricing or {model: ModelPricing(1.0, 2.0) for model in models},
        "served_qualities": dict(served),
        "bandit_config": BanditConfig(enabled=False),
        "rng": random.Random(0),
    }
    kwargs.update(overrides)
    return select_from_pool(**kwargs)


def test_soft_lanes_let_cheaper_balanced_model_beat_overpriced_economy_in_auto():
    pricing = {
        "overpriced-econ": ModelPricing(1.50, 7.50),
        "cheap-balanced": ModelPricing(0.02, 0.10),
    }
    served = {
        "overpriced-econ": ServedQuality.ECONOMY,
        "cheap-balanced": ServedQuality.BALANCED,
    }
    priors = {"overpriced-econ": 0.40, "cheap-balanced": 0.55}

    soft = _select(
        list(pricing),
        served,
        complexity=0.2,
        pricing=pricing,
        quality_priors=priors,
        soft_lanes=True,
    )
    assert soft.model == "cheap-balanced"

    legacy = _select(
        list(pricing),
        served,
        complexity=0.2,
        pricing=pricing,
        quality_priors=priors,
        soft_lanes=False,
    )
    assert legacy.model == "overpriced-econ"


def test_task_capability_prior_decides_cross_lane_auto_choice():
    pricing = {"cheap": ModelPricing(0.02, 0.10), "mid": ModelPricing(1.50, 7.50)}
    served = {"cheap": ServedQuality.ECONOMY, "mid": ServedQuality.BALANCED}
    common = {
        "pricing": pricing,
        "quality_priors": {"cheap": 0.40, "mid": 0.60},
        "task_capabilities": {
            "cheap": {"coding": 0.30},
            "mid": {"coding": 0.95},
        },
        "soft_lanes": True,
        "marginal_gain_prior": False,
    }

    coding = _select(list(pricing), served, mode=RoutingMode.AUTO, task_type="coding", **common)
    assert coding.model == "mid"

    general = _select(list(pricing), served, mode=RoutingMode.AUTO, task_type="general", **common)
    assert general.model == "cheap"


def test_task_capability_without_base_prior_is_not_diluted_toward_neutral():
    pricing = {"task-strong": ModelPricing(1.0, 2.0), "task-weak": ModelPricing(1.0, 2.0)}
    served = {
        "task-strong": ServedQuality.BALANCED,
        "task-weak": ServedQuality.BALANCED,
    }

    dec = _select(
        list(pricing),
        served,
        mode=RoutingMode.BEST,
        pricing=pricing,
        task_type="coding",
        task_capabilities={
            "task-strong": {"coding": 0.9},
            "task-weak": {"coding": 0.1},
        },
    )

    cards = {card["model"]: card for card in dec.candidate_scorecards}
    assert cards["task-strong"]["predicted_quality"] == pytest.approx(0.9)
    assert cards["task-weak"]["predicted_quality"] == pytest.approx(0.1)


def test_soft_lane_cost_scale_keeps_mid_band_visible():
    served = {model: ServedQuality.BALANCED for model in _POOL_PRICING}
    common = {
        "pricing": _POOL_PRICING,
        "quality_priors": {model: 0.5 for model in _POOL_PRICING},
    }

    soft = _select(list(_POOL_PRICING), served, mode=RoutingMode.AUTO, soft_lanes=True, **common)
    legacy = _select(list(_POOL_PRICING), served, mode=RoutingMode.AUTO, soft_lanes=False, **common)

    soft_costs = {card["model"]: card["cost"] for card in soft.candidate_scorecards}
    legacy_costs = {card["model"]: card["cost"] for card in legacy.candidate_scorecards}
    assert soft_costs["cheap"] == pytest.approx(0.0)
    assert soft_costs["premium"] == pytest.approx(1.0)
    assert 0.2 < soft_costs["mid"] < 0.6
    assert soft_costs["mid"] > legacy_costs["mid"] + 0.05


def test_soft_lane_alignment_scale_is_tunable_and_gentle():
    pricing = {"econ": ModelPricing(1.0, 2.0), "bal": ModelPricing(1.0, 2.0)}
    served = {"econ": ServedQuality.ECONOMY, "bal": ServedQuality.BALANCED}
    common = {
        "pricing": pricing,
        "quality_priors": {"econ": 0.5, "bal": 0.5},
        "soft_lanes": True,
        "marginal_gain_prior": False,
    }

    default = _select(list(pricing), served, mode=RoutingMode.AUTO, **common)
    assert default.model == "bal"

    no_alignment = _select(
        list(pricing),
        served,
        mode=RoutingMode.AUTO,
        soft_lane_alignment_scale=0.0,
        **common,
    )
    assert no_alignment.model == "econ"


def test_soft_lanes_respect_max_cost_and_allowlist():
    allowlisted = _select(
        list(_POOL_PRICING),
        dict(_POOL_SERVED),
        pricing=_POOL_PRICING,
        constraints=RoutingConstraints(allowed_models=("premium",)),
    )
    assert allowlisted.model == "premium"

    budgeted = _select(
        list(_POOL_PRICING),
        dict(_POOL_SERVED),
        pricing=_POOL_PRICING,
        constraints=RoutingConstraints(max_cost=0.0002),
    )
    assert budgeted.model == "cheap"
    assert budgeted.cost_estimate <= 0.0002


def test_best_and_fast_selector_keep_hard_lanes_with_soft_lanes_flag():
    pricing = {
        "econ": ModelPricing(0.02, 0.10),
        "bal": ModelPricing(0.125, 0.40),
        "prem": ModelPricing(1.50, 7.50),
    }
    served = {
        "econ": ServedQuality.ECONOMY,
        "bal": ServedQuality.BALANCED,
        "prem": ServedQuality.PREMIUM,
    }
    common = {
        "pricing": pricing,
        "quality_priors": {"econ": 0.90, "bal": 0.50, "prem": 0.20},
        "soft_lanes": True,
    }

    best = _select(list(pricing), served, mode=RoutingMode.BEST, **common)
    assert best.model == "prem"

    fast = _select(list(pricing), served, mode=RoutingMode.FAST, **common)
    assert fast.model == "econ"


def test_route_forwards_soft_lane_tuning_kwargs(monkeypatch):
    captured: dict[str, object] = {}

    def fake_select_from_pool(**kwargs: object):
        captured.update(kwargs)
        raise RuntimeError("stop-after-capture")

    monkeypatch.setattr(routing_api, "select_from_pool", fake_select_from_pool)
    pool = CandidatePool(
        available_models=["a"],
        pricing={"a": ModelPricing(1.0, 2.0)},
        served_qualities={"a": ServedQuality.ECONOMY},
        routing_assignments={},
    )

    with pytest.raises(RuntimeError, match="stop-after-capture"):
        routing_api.route(
            messages=[{"role": "user", "content": "hi"}],
            features=None,
            pool=pool,
            mode=RoutingMode.AUTO,
            soft_lanes=False,
            soft_lane_alignment_scale=0.5,
            soft_lane_cost_gamma=2.0,
            marginal_gain_prior=False,
            marginal_gain_scale=2.25,
        )

    assert captured["soft_lanes"] is False
    assert captured["soft_lane_alignment_scale"] == 0.5
    assert captured["soft_lane_cost_gamma"] == 2.0
    assert captured["marginal_gain_prior"] is False
    assert captured["marginal_gain_scale"] == 2.25


_SHORT_FACTUAL = "Who composed the music for the 1924 ballet Parade?"
_LONG_SPEC = (
    "Implement a function solve(items) that computes the optimum.\n"
    "```python\n"
    "# rules\n"
    + "\n".join(f"- rule {index}: handle case {index} exactly" for index in range(40))
    + "\n```"
)


def _lift_kwargs(prompt: str, **overrides: object) -> dict[str, object]:
    kwargs: dict[str, object] = {
        "prompt": prompt,
        "task_type": "general",
        "complexity": 0.2,
        "confidence": 0.8,
        "escalation_prob": 0.1,
    }
    kwargs.update(overrides)
    return kwargs


def test_marginal_gain_lifts_short_factual_favor_higher_lanes():
    quality = {
        "econ": ServedQuality.ECONOMY,
        "balanced": ServedQuality.BALANCED,
        "premium": ServedQuality.PREMIUM,
    }

    lifts = _marginal_gain_lifts(list(quality), quality, **_lift_kwargs(_SHORT_FACTUAL))

    assert set(lifts) == set(quality)
    assert all(-0.25 <= value <= 0.5 for value in lifts.values())
    assert lifts["econ"] == pytest.approx(0.0)
    assert lifts["premium"] > lifts["balanced"] > lifts["econ"]


def test_marginal_gain_lifts_long_spec_penalizes_premium():
    quality = {
        "econ": ServedQuality.ECONOMY,
        "balanced": ServedQuality.BALANCED,
        "premium": ServedQuality.PREMIUM,
    }

    short = _marginal_gain_lifts(list(quality), quality, **_lift_kwargs(_SHORT_FACTUAL))
    long = _marginal_gain_lifts(list(quality), quality, **_lift_kwargs(_LONG_SPEC))

    assert long["premium"] < 0.0
    assert long["premium"] < short["premium"]
    assert long["econ"] == pytest.approx(0.0)
    assert long["balanced"] == pytest.approx(0.0)


def test_marginal_gain_lifts_ignore_positive_escalation_probability():
    quality = {"balanced": ServedQuality.BALANCED, "premium": ServedQuality.PREMIUM}

    low = _marginal_gain_lifts(
        list(quality), quality, **_lift_kwargs(_SHORT_FACTUAL, escalation_prob=0.0)
    )
    high = _marginal_gain_lifts(
        list(quality), quality, **_lift_kwargs(_SHORT_FACTUAL, escalation_prob=1.0)
    )

    assert low == high


def test_marginal_gain_lifts_pair_pool_base_lane_gets_no_advantage():
    quality = {
        "deepseek-v4.1-flash": ServedQuality.BALANCED,
        "gemini-helium": ServedQuality.PREMIUM,
    }

    lifts = _marginal_gain_lifts(list(quality), quality, **_lift_kwargs(_SHORT_FACTUAL))

    assert lifts["deepseek-v4.1-flash"] == pytest.approx(0.0)
    assert lifts["gemini-helium"] > 0.0


def test_marginal_gain_lifts_empty_pool_and_single_lane_are_safe():
    assert _marginal_gain_lifts([], {}, **_lift_kwargs(_SHORT_FACTUAL)) == {}

    only = {"premium": ServedQuality.PREMIUM, "premium-2": ServedQuality.PREMIUM}
    lifts = _marginal_gain_lifts(list(only), only, **_lift_kwargs(_SHORT_FACTUAL))
    assert lifts == {"premium": 0.0, "premium-2": 0.0}


def _auto_editorials(mode: RoutingMode = RoutingMode.AUTO, **overrides: object) -> dict[str, float]:
    pricing = {
        "econ": ModelPricing(0.02, 0.10),
        "balanced": ModelPricing(0.20, 0.60),
        "premium": ModelPricing(1.50, 7.50),
    }
    served = {
        "econ": ServedQuality.ECONOMY,
        "balanced": ServedQuality.BALANCED,
        "premium": ServedQuality.PREMIUM,
    }
    kwargs: dict[str, object] = {
        "pricing": pricing,
        "quality_priors": {model: 0.5 for model in pricing},
        "prompt": _SHORT_FACTUAL,
        "task_type": "general",
        "soft_lanes": True,
    }
    kwargs.update(overrides)
    decision = _select(list(pricing), served, mode=mode, **kwargs)
    return {card["model"]: card["editorial"] for card in decision.candidate_scorecards}


def test_marginal_gain_prior_applies_only_in_soft_lane_auto():
    soft = _auto_editorials()
    assert soft["premium"] > soft["balanced"] > soft["econ"]
    assert soft["premium"] == pytest.approx(1.0)

    hard = _auto_editorials(soft_lanes=False)
    assert hard == {"balanced": pytest.approx(0.5)}

    best = _auto_editorials(mode=RoutingMode.BEST)
    assert best["premium"] == pytest.approx(0.5)


def test_marginal_gain_prior_can_be_disabled_and_scaled():
    disabled = _auto_editorials(marginal_gain_prior=False)
    assert disabled == {
        "econ": pytest.approx(0.5),
        "balanced": pytest.approx(0.5),
        "premium": pytest.approx(0.5),
    }

    scaled = _auto_editorials(marginal_gain_scale=0.5)
    assert 0.5 < scaled["premium"] < 1.0
    assert scaled["balanced"] > 0.5


def test_marginal_gain_prior_skips_explicit_task_capability_models():
    pricing = {
        "econ": ModelPricing(0.02, 0.10),
        "balanced": ModelPricing(0.20, 0.60),
        "premium": ModelPricing(1.50, 7.50),
    }
    served = {
        "econ": ServedQuality.ECONOMY,
        "balanced": ServedQuality.BALANCED,
        "premium": ServedQuality.PREMIUM,
    }
    capabilities = {"premium": {"coding": 0.92}}
    common: dict[str, object] = {
        "pricing": pricing,
        "quality_priors": {model: 0.5 for model in pricing},
        "task_capabilities": capabilities,
        "task_type": "coding",
        "prompt": _SHORT_FACTUAL,
        "soft_lanes": True,
    }

    with_prior = _select(list(pricing), served, mode=RoutingMode.AUTO, **common)
    without_prior = _select(
        list(pricing),
        served,
        mode=RoutingMode.AUTO,
        marginal_gain_prior=False,
        **common,
    )
    cards_with = {card["model"]: card for card in with_prior.candidate_scorecards}
    cards_without = {card["model"]: card for card in without_prior.candidate_scorecards}

    assert cards_with["premium"]["editorial"] == pytest.approx(
        cards_without["premium"]["editorial"]
    )
    assert cards_with["balanced"]["editorial"] > cards_without["balanced"]["editorial"]


def test_marginal_gain_prior_still_applies_to_synced_non_explicit_task_capabilities():
    pricing = {
        "econ": ModelPricing(0.02, 0.10),
        "balanced": ModelPricing(0.20, 0.60),
        "premium": ModelPricing(1.50, 7.50),
    }
    served = {
        "econ": ServedQuality.ECONOMY,
        "balanced": ServedQuality.BALANCED,
        "premium": ServedQuality.PREMIUM,
    }
    common: dict[str, object] = {
        "pricing": pricing,
        "quality_priors": {model: 0.5 for model in pricing},
        "task_capabilities": {"premium": {"coding": 0.52}},
        # Auto-synced capabilities are not marked explicit, so marginal-gain
        # lifts stay symmetric across models with and without synced scores.
        "explicit_task_capabilities": {},
        "task_type": "coding",
        "prompt": _SHORT_FACTUAL,
        "soft_lanes": True,
    }

    with_prior = _select(list(pricing), served, mode=RoutingMode.AUTO, **common)
    without_prior = _select(
        list(pricing),
        served,
        mode=RoutingMode.AUTO,
        marginal_gain_prior=False,
        **common,
    )
    cards_with = {card["model"]: card for card in with_prior.candidate_scorecards}
    cards_without = {card["model"]: card for card in without_prior.candidate_scorecards}

    assert cards_with["premium"]["editorial"] > cards_without["premium"]["editorial"]
    assert cards_with["balanced"]["editorial"] > cards_without["balanced"]["editorial"]


def test_soft_lane_cost_normalization_preserves_spread_with_free_local_model():
    pricing = {
        "local-free": ModelPricing(0.0, 0.0),
        "cheap-paid": ModelPricing(0.10, 0.20),
        "mid-paid": ModelPricing(0.50, 1.00),
        "expensive-paid": ModelPricing(7.50, 15.00),
    }
    served = {model: ServedQuality.BALANCED for model in pricing}
    dec = _select(
        list(pricing),
        served,
        mode=RoutingMode.AUTO,
        pricing=pricing,
        quality_priors={model: 0.5 for model in pricing},
        soft_lanes=True,
        marginal_gain_prior=False,
    )
    costs = {card["model"]: card["cost"] for card in dec.candidate_scorecards}
    assert costs["local-free"] == pytest.approx(0.0)
    assert costs["expensive-paid"] == pytest.approx(1.0)
    # Cheap paid should remain clearly separated from expensive paid (not crushed near 1.0).
    assert 0.05 < costs["cheap-paid"] < 0.35
    assert costs["cheap-paid"] < costs["mid-paid"] < costs["expensive-paid"]


def test_marginal_gain_lifts_damp_followup_and_weight_cjk_length():
    quality = {
        "econ": ServedQuality.ECONOMY,
        "balanced": ServedQuality.BALANCED,
        "premium": ServedQuality.PREMIUM,
    }
    followup = _marginal_gain_lifts(
        list(quality),
        quality,
        **_lift_kwargs("继续", is_followup=True),
    )
    assert followup["premium"] == pytest.approx(0.0)

    cjk_short = _marginal_gain_lifts(
        list(quality),
        quality,
        **_lift_kwargs("1924年芭蕾舞剧《游行》的作曲家是谁？"),
    )
    cjk_long_spec = _marginal_gain_lifts(
        list(quality),
        quality,
        **_lift_kwargs(
            "请实现一个分布式一致性调度模块，要求支持多节点心跳检测、主节点选举超时控制、"
            "日志复制冲突回滚、网络分区恢复后的状态机快照同步，同时提供完整的边界单元测试、"
            "压测脚本与错误码映射文档，确保高并发场景下延迟稳定且不丢失任何已提交请求。" * 2
        ),
    )
    assert cjk_short["premium"] > 0.0
    assert cjk_long_spec["premium"] <= 0.0


def test_marginal_gain_note_is_recorded_on_selected_model():
    pricing = {
        "econ": ModelPricing(0.02, 0.10),
        "premium": ModelPricing(0.02, 0.10),
    }
    served = {"econ": ServedQuality.ECONOMY, "premium": ServedQuality.PREMIUM}
    dec = _select(
        list(pricing),
        served,
        pricing=pricing,
        quality_priors={"econ": 0.5, "premium": 0.5},
        prompt=_SHORT_FACTUAL,
        task_type="general",
        soft_lanes=True,
    )
    assert dec.model == "premium"
    assert any(note.startswith("marginal-gain=premium(") for note in dec.guardrail_notes)
