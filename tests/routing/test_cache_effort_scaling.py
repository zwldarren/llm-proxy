"""Tests for prompt-cache economics and tool-loop step-role effort scaling."""

import json
from dataclasses import replace

import pytest

from llm_proxy.config.types.smart_routing import (
    RoutingCacheStickinessConfig,
    RoutingCapabilityConfig,
)
from llm_proxy.routing.features import extract_routing_features
from llm_proxy.routing.model_experience import ModelExperienceStore
from llm_proxy.routing.selector import (
    STEP_EFFORT_HIGH_RISK_NOTE,
    STEP_EFFORT_READ_OBSERVATION_NOTE,
    select_from_pool,
)
from llm_proxy.routing.types import (
    BanditConfig,
    ModelExperience,
    ModelPricing,
    RoutingDecision,
    RoutingFeatures,
    RoutingMode,
    ServedQuality,
)


def _tool_messages(command: str, output: str, *, call_id: str = "call-1") -> list[dict]:
    return [
        {"role": "user", "content": "inspect the repository"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "function": {
                        "name": "bash",
                        "arguments": json.dumps({"command": command}),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": call_id, "content": output},
    ]


def _warm_store(
    affinity: float = 0.85, models: tuple[str, ...] = ("inc/warm", "alt/other")
) -> ModelExperienceStore:
    store = ModelExperienceStore()
    store._cache = {
        model: ModelExperience(
            name=model,
            samples=50,
            reward_mean=0.5,
            cache_affinity=affinity,
        )
        for model in models
    }
    return store


def _parts(decision: RoutingDecision) -> tuple[str, ...]:
    return tuple(decision.reasoning.get("parts", ()))


def _cards(decision: RoutingDecision) -> dict[str, dict[str, object]]:
    return {str(card["model"]): card for card in decision.candidate_scorecards}


def _select(
    *,
    features: RoutingFeatures,
    pricing: dict[str, ModelPricing],
    models: list[str],
    context_tokens: int = 60_000,
    store: ModelExperienceStore | None = None,
    effort_by_tier: dict[str, dict[str, str]] | None = None,
    step_effort_scaling: bool = True,
    joint_effort: bool = True,
    mode: RoutingMode = RoutingMode.AUTO,
    complexity: float = 0.2,
    **overrides: object,
) -> RoutingDecision:
    kwargs: dict[str, object] = {
        "complexity": complexity,
        "mode": mode,
        "confidence": 0.8,
        "reasoning_text": "cache and effort test",
        "available_models": list(models),
        "estimated_input_tokens": context_tokens,
        "max_output_tokens": 100,
        "prompt": "short follow-up",
        "pricing": pricing,
        "routing_features": features,
        "model_experience": store or _warm_store(models=tuple(models)),
        "bandit_config": BanditConfig(enabled=False),
        "served_qualities": {model: ServedQuality.BALANCED for model in models},
        "effort_by_tier": effort_by_tier,
        "step_effort_scaling": step_effort_scaling,
        "joint_effort": joint_effort,
        "cache_stickiness": RoutingCacheStickinessConfig(ratchet_enabled=False),
    }
    kwargs.update(overrides)
    return select_from_pool(**kwargs)


# --- Feature extraction: tool-loop step roles -------------------------------


@pytest.mark.parametrize(
    ("command", "output"),
    [
        ("cat README.md", "project docs\n<returncode>0</returncode>"),
        ("grep -n routing src/app.py", "12:routing\n<returncode>0</returncode>"),
        ("ls -la src", "total 8\n<returncode>0</returncode>"),
        ("git diff --stat", "1 file changed\n<returncode>0</returncode>"),
        ("git status --short", " M src/app.py\n<returncode>0</returncode>"),
    ],
)
def test_read_only_observation_commands_extract_read_role(command: str, output: str):
    features = extract_routing_features(_tool_messages(command, output))
    assert features.step_type == "tool-result-followup"
    assert features.is_read_only_observation is True
    assert features.step_role == "read_observation"
    assert features.verification_failed is False
    tags = features.tags()
    assert "step-role:read_observation" in tags
    assert "read-only-observation" in tags


def test_tool_error_extracts_error_recovery_role():
    features = extract_routing_features(
        _tool_messages(
            "python manage.py migrate", "Traceback (most recent call last):\nRuntimeError: boom"
        )
    )
    assert features.step_risk == "high"
    assert features.step_role == "error_recovery"
    assert features.is_read_only_observation is False
    assert "step-role:error_recovery" in features.tags()
    assert "read-only-observation" not in features.tags()


def test_pytest_failure_extracts_verification_failure_role():
    output = (
        "=========================== short test summary info ============================\n"
        "FAILED tests/test_app.py::test_total - AssertionError: assert 1 == 2\n"
        "1 failed, 0 passed in 0.12s"
    )
    features = extract_routing_features(_tool_messages("pytest -q", output))
    assert features.verification_failed is True
    assert features.step_role == "verification_failure"
    assert features.is_read_only_observation is False
    assert "verification-failed" in features.tags()
    assert "step-role:verification_failure" in features.tags()


def test_successful_non_read_only_tool_extracts_tool_execution_role():
    features = extract_routing_features(_tool_messages("pytest -q", "2 passed in 0.12s"))
    assert features.step_role == "tool_execution"
    assert features.is_read_only_observation is False
    assert "step-role:tool_execution" in features.tags()


def test_plain_user_turn_keeps_general_role_and_no_step_tags():
    features = extract_routing_features([{"role": "user", "content": "hello"}])
    assert features.step_role == "general"
    assert features.is_read_only_observation is False
    assert "step-role:general" not in features.tags()
    assert "read-only-observation" not in features.tags()


# --- Real prompt-cache economics --------------------------------------------


def test_long_warm_context_incumbent_beats_nominally_cheaper_switcher():
    pricing = {
        # Nominal prices favor alt/other, but it must pay full prefill and a
        # cache-write premium because it cannot reuse inc/warm's prefix.
        "inc/warm": ModelPricing(1.5, 3.0, cached_read_price=0.15),
        "alt/other": ModelPricing(1.0, 2.0, cached_read_price=0.10),
    }
    models = list(pricing)
    warm = _select(
        features=RoutingFeatures(previous_model="inc/warm"),
        pricing=pricing,
        models=models,
    )
    assert warm.model == "inc/warm"
    cards = _cards(warm)
    assert float(cards["inc/warm"]["predicted_cost"]) < float(cards["alt/other"]["predicted_cost"])
    # The switcher's full prefill includes the 1.25x cache-write premium.
    switch_cost = float(cards["alt/other"]["predicted_cost"])
    expected_switch = (60_000 / 1_000_000) * 1.0 * 1.25 + (100 / 1_000_000) * 2.0
    assert switch_cost == pytest.approx(expected_switch)

    cold = _select(
        features=RoutingFeatures(previous_model="inc/warm"),
        pricing=pricing,
        models=models,
        store=_warm_store(affinity=0.0, models=tuple(models)),
    )
    assert cold.model == "alt/other"


def test_long_context_switch_cost_rises_with_cache_write_premium():
    pricing = {
        "inc/warm": ModelPricing(1.5, 3.0, cached_read_price=0.15),
        "alt/other": ModelPricing(1.0, 2.0, cached_read_price=0.10),
    }
    models = list(pricing)

    def switch_cost(ratio: float) -> float:
        decision = _select(
            features=RoutingFeatures(previous_model="inc/warm"),
            pricing=pricing,
            models=models,
            cache_stickiness=RoutingCacheStickinessConfig(
                ratchet_enabled=False,
                cache_write_premium_ratio=ratio,
            ),
        )
        return float(_cards(decision)["alt/other"]["predicted_cost"])

    baseline = switch_cost(1.0)
    premium = switch_cost(1.25)
    full_input_bill = (60_000 / 1_000_000) * pricing["alt/other"].input_price
    assert premium - baseline == pytest.approx(0.25 * full_input_bill)


def test_long_context_newest_turn_delta_bills_at_full_input_price():
    # Perfect affinity still leaves the newest 10% delta uncached.
    pricing = {
        "inc/warm": ModelPricing(1.5, 3.0, cached_read_price=0.15),
        "alt/other": ModelPricing(1.0, 2.0, cached_read_price=0.10),
    }
    decision = _select(
        features=RoutingFeatures(previous_model="inc/warm"),
        pricing=pricing,
        models=list(pricing),
        store=_warm_store(affinity=1.0),
    )
    cards = _cards(decision)
    cached_ratio = 0.15 / 1.5
    cached_share = 0.9  # 10% fresh delta is capped out of the cacheable prefix
    factor = 1.0 - (1.0 - cached_ratio) * cached_share
    expected_input = (60_000 / 1_000_000) * 1.5 * factor
    expected_output = (100 / 1_000_000) * 3.0
    assert float(cards["inc/warm"]["predicted_cost"]) == pytest.approx(
        expected_input + expected_output
    )


# --- Tool-loop step-role reasoning effort scaling ---------------------------


def _effort_pricing() -> dict[str, ModelPricing]:
    return {
        "inc/warm": ModelPricing(1.5, 3.0, cached_read_price=0.15),
        "alt/other": ModelPricing(1.0, 2.0, cached_read_price=0.10),
    }


def _effort_arms() -> dict[str, dict[str, str]]:
    tier_map = {"simple": "minimal", "medium": "low", "complex": "xhigh"}
    return {"inc/warm": tier_map, "alt/other": tier_map}


def test_warm_model_scales_effort_by_step_role_without_switching_model():
    models = ["inc/warm", "alt/other"]
    pricing = _effort_pricing()
    read_features = extract_routing_features(
        _tool_messages("cat README.md", "docs\n<returncode>0</returncode>")
    )
    verify_features = extract_routing_features(
        _tool_messages(
            "pytest -q",
            "FAILED tests/test_app.py::test_total - AssertionError\n1 failed, 0 passed",
        )
    )
    read_features = replace(read_features, previous_model="inc/warm")
    verify_features = replace(verify_features, previous_model="inc/warm")

    read_decision = _select(
        features=read_features,
        pricing=pricing,
        models=models,
        effort_by_tier=_effort_arms(),
        effort_cost_multipliers={"minimal": 1.0, "low": 1.1, "xhigh": 1.4},
        effort_quality_lifts={"minimal": 0.0, "low": 0.02, "xhigh": 0.20},
    )
    verify_decision = _select(
        features=verify_features,
        pricing=pricing,
        models=models,
        effort_by_tier=_effort_arms(),
        effort_cost_multipliers={"minimal": 1.0, "low": 1.1, "xhigh": 1.4},
        effort_quality_lifts={"minimal": 0.0, "low": 0.02, "xhigh": 0.20},
    )

    assert read_decision.model == verify_decision.model == "inc/warm"
    assert read_decision.reasoning_effort in {"none", "minimal", "low"}
    assert verify_decision.reasoning_effort in {"high", "xhigh", "max"}
    assert STEP_EFFORT_READ_OBSERVATION_NOTE in _parts(read_decision)
    assert STEP_EFFORT_HIGH_RISK_NOTE in _parts(verify_decision)


def test_high_risk_error_recovery_with_pressure_biases_high_effort():
    features = RoutingFeatures(
        step_type="tool-result-followup",
        has_tool_results=True,
        step_risk="high",
        step_role="error_recovery",
        agent_pressure=0.60,
        agent_step_count=18,
        previous_model="inc/warm",
    )
    decision = _select(
        features=features,
        pricing=_effort_pricing(),
        models=["inc/warm", "alt/other"],
        effort_by_tier=_effort_arms(),
        effort_cost_multipliers={"minimal": 1.0, "low": 1.1, "xhigh": 1.4},
        effort_quality_lifts={"minimal": 0.0, "low": 0.02, "xhigh": 0.20},
    )
    assert decision.model == "inc/warm"
    assert decision.reasoning_effort in {"high", "xhigh", "max"}
    assert STEP_EFFORT_HIGH_RISK_NOTE in _parts(decision)


def test_step_effort_scaling_disabled_disables_role_modulation():
    read_features = extract_routing_features(
        _tool_messages("ls -la src", "app.py\n<returncode>0</returncode>")
    )
    read_features = replace(read_features, previous_model="inc/warm")
    common = {
        "features": read_features,
        "pricing": _effort_pricing(),
        "models": ["inc/warm", "alt/other"],
        "effort_by_tier": _effort_arms(),
        "effort_cost_multipliers": {"minimal": 1.0, "low": 1.0, "xhigh": 1.0},
        "effort_quality_lifts": {"minimal": 0.0, "low": 0.0, "xhigh": 0.25},
    }
    scaled = _select(**common, step_effort_scaling=True)
    scaled_off = _select(**common, step_effort_scaling=False)

    assert scaled.model == "inc/warm"
    assert scaled.reasoning_effort in {"none", "minimal", "low"}
    assert STEP_EFFORT_READ_OBSERVATION_NOTE in _parts(scaled)

    assert scaled_off.model == "inc/warm"
    assert scaled_off.reasoning_effort in {"high", "xhigh", "max"}
    assert STEP_EFFORT_READ_OBSERVATION_NOTE not in _parts(scaled_off)
    assert STEP_EFFORT_HIGH_RISK_NOTE not in _parts(scaled_off)


def test_non_joint_arm_model_falls_back_to_simple_effort_on_read_observation():
    read_features = extract_routing_features(
        _tool_messages("grep -n main src/app.py", "1:def main():")
    )
    read_features = replace(read_features, previous_model="inc/warm")
    effort_by_tier = {
        "inc/warm": {"simple": "minimal", "medium": "low", "complex": "xhigh"},
    }
    common = {
        "features": read_features,
        "pricing": _effort_pricing(),
        "models": ["inc/warm"],
        "effort_by_tier": effort_by_tier,
        "joint_effort": False,
    }
    scaled = _select(**common, step_effort_scaling=True)
    scaled_off = _select(**common, step_effort_scaling=False)

    assert scaled.model == "inc/warm"
    assert scaled.reasoning_effort == "minimal"
    assert STEP_EFFORT_READ_OBSERVATION_NOTE in _parts(scaled)

    assert scaled_off.model == "inc/warm"
    assert scaled_off.reasoning_effort is None
    assert STEP_EFFORT_READ_OBSERVATION_NOTE not in _parts(scaled_off)


def test_capability_config_step_effort_scaling_defaults_on():
    assert RoutingCapabilityConfig().step_effort_scaling is True
    assert RoutingCapabilityConfig(step_effort_scaling=False).step_effort_scaling is False
