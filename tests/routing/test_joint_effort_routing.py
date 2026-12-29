"""Tests for BEST-Route style joint (model, reasoning_effort) competition."""

import pytest
from pydantic import ValidationError

from llm_proxy.config.types.smart_routing import RoutingCapabilityConfig
from llm_proxy.core.processing.stages.parameter_override import merge_routing_effort_override
from llm_proxy.routing.api import route
from llm_proxy.routing.config import DEFAULT_CONFIG
from llm_proxy.routing.selection.cost import _calc_cost
from llm_proxy.routing.selector import select_from_pool
from llm_proxy.routing.types import (
    BanditConfig,
    CandidatePool,
    ModelPricing,
    RoutingConstraints,
    RoutingDecision,
    RoutingMode,
    ServedQuality,
    Tier,
)


def _select(models: list[str], **overrides: object):
    kwargs: dict[str, object] = {
        "complexity": 0.5,
        "mode": RoutingMode.AUTO,
        "confidence": 0.8,
        "reasoning_text": "joint effort test",
        "available_models": list(models),
        "estimated_input_tokens": 1000,
        "max_output_tokens": 512,
        "prompt": "write a Python function to diff two trees",
        "pricing": {m: ModelPricing(1.0, 4.0) for m in models},
        "served_qualities": {m: ServedQuality.BALANCED for m in models},
        "bandit_config": BanditConfig(enabled=False),
    }
    kwargs.update(overrides)
    return select_from_pool(**kwargs)


def _cards_by_effort(dec: RoutingDecision) -> dict[str | None, dict[str, object]]:
    return {card["reasoning_effort"]: card for card in dec.candidate_scorecards}


def test_capability_config_joint_effort_defaults_and_validation():
    cfg = RoutingCapabilityConfig()
    assert cfg.joint_effort is True
    assert cfg.effort_cost_multipliers["low"] < cfg.effort_cost_multipliers["medium"]
    assert cfg.effort_cost_multipliers["medium"] < cfg.effort_cost_multipliers["high"]
    assert cfg.effort_cost_multipliers["high"] < cfg.effort_cost_multipliers["max"]
    assert 0.0 <= cfg.effort_quality_lifts["low"] <= cfg.effort_quality_lifts["high"] <= 1.0
    assert cfg.effort_quality_lifts["max"] <= 1.0

    with pytest.raises(ValidationError):
        RoutingCapabilityConfig(effort_cost_multipliers={"high": 0.0})
    with pytest.raises(ValidationError):
        RoutingCapabilityConfig(effort_quality_lifts={"high": 1.5})


def test_mid_model_high_effort_wins_over_flagship_low_under_favorable_cost_lift():
    models = ["mid", "flagship"]
    pricing = {"mid": ModelPricing(0.2, 0.8), "flagship": ModelPricing(1.0, 2.0)}
    effort_by_tier = {
        "mid": {"simple": "low", "medium": "medium", "complex": "high"},
        "flagship": {"simple": "minimal", "medium": "low", "complex": "medium"},
    }
    common = {
        "pricing": pricing,
        "effort_by_tier": effort_by_tier,
        "task_type": "coding",
        "quality_priors": {"mid": 0.55, "flagship": 0.78},
        "task_capabilities": {
            "mid": {"coding": 0.90},
            "flagship": {"coding": 0.60},
        },
    }

    mid_high = _select(
        models,
        mode=RoutingMode.AUTO,
        complexity=0.55,
        escalation_prob=0.85,
        **common,
    )
    assert mid_high.model == "mid"
    assert mid_high.reasoning_effort == "high"

    flagship_priors = {
        **common,
        "quality_priors": {"mid": 0.50, "flagship": 0.92},
        "task_capabilities": {
            "mid": {"coding": 0.50},
            "flagship": {"coding": 0.95},
        },
    }
    flagship_win = _select(
        models,
        mode=RoutingMode.AUTO,
        complexity=0.55,
        escalation_prob=0.90,
        **flagship_priors,
    )
    assert flagship_win.model == "flagship"
    assert flagship_win.reasoning_effort in {"low", "medium"}


def test_cost_multiplier_scales_output_only_and_monotonically():
    pricing = {"m": ModelPricing(1.0, 10.0)}
    base = _calc_cost("m", 1_000_000, 1_000_000, pricing)
    assert base == pytest.approx(11.0)
    # Input cost is never scaled by effort; output cost is.
    assert _calc_cost("m", 1_000_000, 0, pricing, output_cost_multiplier=4.0) == pytest.approx(1.0)
    for low, high in ((0.8, 1.15), (1.15, 1.6), (1.6, 2.4), (2.4, 4.0)):
        low_cost = _calc_cost("m", 1_000_000, 1_000_000, pricing, output_cost_multiplier=low)
        high_cost = _calc_cost("m", 1_000_000, 1_000_000, pricing, output_cost_multiplier=high)
        assert high_cost > low_cost

    dec = _select(
        ["m"],
        mode=RoutingMode.AUTO,
        complexity=0.5,
        effort_by_tier={"m": {"simple": "low", "medium": "medium", "complex": "high"}},
    )
    cards = _cards_by_effort(dec)
    assert cards["low"]["predicted_cost"] < cards["medium"]["predicted_cost"]
    assert cards["medium"]["predicted_cost"] < cards["high"]["predicted_cost"]


def test_escalation_probability_raises_relative_value_of_high_effort_arm():
    common = {
        "mode": RoutingMode.AUTO,
        "complexity": 0.5,
        "effort_by_tier": {"m": {"simple": "low", "medium": "medium", "complex": "high"}},
        "quality_priors": {"m": 0.60},
        "effort_cost_multipliers": {"low": 1.0, "medium": 1.3, "high": 1.8},
        "effort_quality_lifts": {"low": 0.0, "medium": 0.08, "high": 0.20},
    }

    def arm_gap(escalation_prob: float) -> float:
        dec = _select(["m"], escalation_prob=escalation_prob, **common)
        cards = _cards_by_effort(dec)
        return float(cards["high"]["total"]) - float(cards["low"]["total"])

    assert arm_gap(0.95) > arm_gap(0.05)


def test_explicit_client_effort_is_never_overwritten():
    decision = RoutingDecision(model="m", tier=Tier.COMPLEX, reasoning_effort="high")
    assert (
        merge_routing_effort_override(
            {}, decision, {"model": "auto", "reasoning_effort": "low"}, "openai"
        )
        == {}
    )
    assert (
        merge_routing_effort_override(
            {}, decision, {"model": "auto", "reasoning": {"effort": "low"}}, "openresponses"
        )
        == {}
    )
    assert (
        merge_routing_effort_override(
            {},
            decision,
            {"model": "auto", "output_config": {"effort": "low"}},
            "anthropic",
            fallback_effort="medium",
        )
        == {}
    )


def test_parameter_override_precedence_decision_effort_then_fallback():
    decision = RoutingDecision(model="m", tier=Tier.COMPLEX, reasoning_effort="high")
    assert merge_routing_effort_override(
        {}, decision, {"model": "auto"}, "openai", fallback_effort="medium"
    ) == {"reasoning_effort": "high"}

    fallback_only = RoutingDecision(model="m", tier=Tier.MEDIUM, reasoning_effort=None)
    assert merge_routing_effort_override(
        {}, fallback_only, {"model": "auto"}, "openai", fallback_effort="medium"
    ) == {"reasoning_effort": "medium"}


def _smart_pool() -> CandidatePool:
    return CandidatePool(
        available_models=["smart"],
        pricing={"smart": ModelPricing(1.0, 4.0)},
        served_qualities={"smart": ServedQuality.BALANCED},
        routing_assignments={},
        effort_by_tier={"smart": {"simple": "low", "medium": "medium", "complex": "high"}},
    )


def test_route_joint_effort_wins_over_tier_fallback_and_fallback_still_works():
    joint = route(
        messages=[{"role": "user", "content": "hi"}],
        features=None,
        pool=_smart_pool(),
        mode=RoutingMode.AUTO,
        config=DEFAULT_CONFIG,
        effort_cost_multipliers={"low": 1.0, "medium": 1.0, "high": 1.02},
        effort_quality_lifts={"low": 0.0, "medium": 0.0, "high": 0.50},
    )
    assert joint.tier is Tier.SIMPLE
    assert joint.reasoning_effort == "high"
    # Tier fallback for SIMPLE would be "low"; joint winner must win.
    assert merge_routing_effort_override({}, joint, {"model": "auto"}, "openai") == {
        "reasoning_effort": "high"
    }

    fallback = route(
        messages=[{"role": "user", "content": "hi"}],
        features=None,
        pool=_smart_pool(),
        mode=RoutingMode.AUTO,
        config=DEFAULT_CONFIG,
        joint_effort=False,
    )
    assert fallback.tier is Tier.SIMPLE
    assert fallback.reasoning_effort == "low"
    assert merge_routing_effort_override({}, fallback, {"model": "auto"}, "openai") == {
        "reasoning_effort": "low"
    }


def test_allowlist_and_tool_constraints_filter_before_arm_expansion():
    effort_by_tier = {
        "mid": {"simple": "low", "medium": "medium", "complex": "high"},
        "flagship": {"simple": "low", "medium": "medium", "complex": "high"},
    }
    pricing = {"mid": ModelPricing(0.2, 0.8), "flagship": ModelPricing(1.0, 2.0)}

    allowed = _select(
        ["mid", "flagship"],
        pricing=pricing,
        effort_by_tier=effort_by_tier,
        constraints=RoutingConstraints(allowed_models=("mid",)),
    )
    assert allowed.model == "mid"
    assert all(card["model"] == "mid" for card in allowed.candidate_scorecards)
    assert all(key.startswith("mid@") for key in allowed.candidate_scores)

    tool_filtered = _select(
        ["mid", "flagship"],
        pricing=pricing,
        effort_by_tier=effort_by_tier,
        tool_support={"flagship": False},
        requires_tools=True,
    )
    assert all(card["model"] == "mid" for card in tool_filtered.candidate_scorecards)


def test_single_or_unconfigured_effort_models_do_not_expand_into_extra_arms():
    dec = _select(
        ["plain", "single"],
        effort_by_tier={"single": {"simple": "high", "medium": "high", "complex": "high"}},
    )
    assert len(dec.candidate_scorecards) == 2
    assert all(card["reasoning_effort"] is None for card in dec.candidate_scorecards)
    assert set(dec.candidate_scores) == {"plain", "single"}
    assert dec.reasoning_effort is None


def test_joint_effort_disabled_reproduces_prior_selection():
    models = ["mid", "flagship"]
    pricing = {"mid": ModelPricing(0.2, 0.8), "flagship": ModelPricing(1.0, 2.0)}
    effort_by_tier = {
        "mid": {"simple": "low", "medium": "medium", "complex": "high"},
        "flagship": {"simple": "low", "medium": "medium", "complex": "high"},
    }
    common = {
        "mode": RoutingMode.AUTO,
        "complexity": 0.55,
        "pricing": pricing,
        "quality_priors": {"mid": 0.70, "flagship": 0.80},
    }
    baseline = _select(models, **common)
    disabled = _select(models, effort_by_tier=effort_by_tier, joint_effort=False, **common)
    assert disabled.model == baseline.model
    assert set(disabled.candidate_scores) == set(baseline.candidate_scores)
    for model in models:
        assert disabled.candidate_scores[model] == pytest.approx(baseline.candidate_scores[model])
    assert all(card["reasoning_effort"] is None for card in disabled.candidate_scorecards)
