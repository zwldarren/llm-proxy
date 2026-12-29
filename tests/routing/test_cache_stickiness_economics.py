"""Prompt-cache economics: context-scaled stickiness, write premium, lane ratchet."""

import pytest

from llm_proxy.config.types.smart_routing import RoutingCacheStickinessConfig
from llm_proxy.routing.model_experience import ModelExperienceStore
from llm_proxy.routing.selector import (
    LEGACY_MODEL_STICKINESS,
    _cache_retention_input_factor,
    cache_stickiness_bonus,
    select_from_pool,
)
from llm_proxy.routing.types import (
    BanditConfig,
    ModelExperience,
    ModelPricing,
    RoutingConstraints,
    RoutingDecision,
    RoutingFeatures,
    RoutingMode,
    ServedQuality,
)

PRICING = {
    "econ/cheap": ModelPricing(0.5, 1.0, cached_read_price=0.05),
    "bal/mid": ModelPricing(1.0, 2.0, cached_read_price=0.1),
    "prem/pro": ModelPricing(5.0, 15.0, cached_read_price=0.5),
}
SERVED = {
    "econ/cheap": ServedQuality.ECONOMY,
    "bal/mid": ServedQuality.BALANCED,
    "prem/pro": ServedQuality.PREMIUM,
}
MODELS = list(PRICING)


def _store(
    *,
    cache_affinity: float = 0.8,
    bal_reward: float = 0.75,
    prem_reward: float = 0.95,
    econ_reward: float = 0.55,
    prem_quality_samples: int = 0,
) -> ModelExperienceStore:
    store = ModelExperienceStore()
    store._cache = {
        "econ/cheap": ModelExperience(
            name="econ/cheap", samples=50, reward_mean=econ_reward, cache_affinity=cache_affinity
        ),
        "bal/mid": ModelExperience(
            name="bal/mid", samples=50, reward_mean=bal_reward, cache_affinity=cache_affinity
        ),
        "prem/pro": ModelExperience(
            name="prem/pro",
            samples=50,
            reward_mean=prem_reward,
            cache_affinity=cache_affinity,
            quality_samples=prem_quality_samples,
        ),
    }
    return store


def _decide(
    *,
    complexity: float = 0.1,
    mode: RoutingMode = RoutingMode.AUTO,
    context_tokens: int = 40_000,
    previous_model: str | None = "prem/pro",
    stickiness: RoutingCacheStickinessConfig | None = None,
    store: ModelExperienceStore | None = None,
    models: list[str] | None = None,
    constraints: RoutingConstraints | None = None,
    served: dict[str, ServedQuality] | None = None,
    pricing: dict[str, ModelPricing] | None = None,
    **overrides: object,
) -> RoutingDecision:
    return select_from_pool(
        complexity=complexity,
        mode=mode,
        confidence=0.9,
        reasoning_text="cache economics test",
        available_models=list(models or MODELS),
        estimated_input_tokens=context_tokens,
        max_output_tokens=64,
        prompt="ok",
        pricing=PRICING if pricing is None else pricing,
        constraints=constraints,
        routing_features=RoutingFeatures(previous_model=previous_model),
        model_experience=store or _store(),
        bandit_config=BanditConfig(enabled=False),
        served_qualities=SERVED if served is None else served,
        cache_stickiness=stickiness,
        **overrides,
    )


def _parts(decision: RoutingDecision) -> tuple[str, ...]:
    return tuple(decision.reasoning.get("parts", ()))


def _cards(decision: RoutingDecision) -> dict[str, dict[str, object]]:
    return {str(card["model"]): card for card in decision.candidate_scorecards}


# --- 1. context-scaled stickiness -------------------------------------------


def test_stickiness_curve_is_monotonic_and_bounded():
    cfg = RoutingCacheStickinessConfig()
    samples = [0, 500, 4_000, 30_000, 100_000, 1_000_000]
    values = [cache_stickiness_bonus(cfg, tokens) for tokens in samples]
    assert all(later > earlier for earlier, later in zip(values, values[1:], strict=False))
    assert all(0.0 <= value <= cfg.max_stickiness for value in values)


def test_stickiness_near_legacy_for_short_prompt_and_near_cap_for_long_context():
    cfg = RoutingCacheStickinessConfig()
    short = cache_stickiness_bonus(cfg, 500)
    long = cache_stickiness_bonus(cfg, 100_000)
    assert short == pytest.approx(LEGACY_MODEL_STICKINESS, abs=0.01)
    assert long >= cfg.max_stickiness - 0.01
    assert long <= cfg.max_stickiness


def test_disabled_stickiness_restores_flat_legacy_bonus():
    cfg = RoutingCacheStickinessConfig(enabled=False)
    for tokens in (0, 500, 40_000, 500_000):
        assert cache_stickiness_bonus(cfg, tokens) == pytest.approx(LEGACY_MODEL_STICKINESS)


def test_long_context_incumbent_keeps_more_stickiness_in_scores():
    # Identical economics except the incumbent's served lane is reachable at
    # both context lengths; only the stickiness bonus differs.
    store = _store(econ_reward=0.55, prem_reward=0.55)
    short = _decide(
        complexity=0.5,
        context_tokens=500,
        previous_model="prem/pro",
        store=store,
        served={m: ServedQuality.PREMIUM for m in MODELS},
    )
    long = _decide(
        complexity=0.5,
        context_tokens=100_000,
        previous_model="prem/pro",
        store=store,
        served={m: ServedQuality.PREMIUM for m in MODELS},
    )
    short_margin = short.candidate_scores["prem/pro"] - short.candidate_scores["econ/cheap"]
    long_margin = long.candidate_scores["prem/pro"] - long.candidate_scores["econ/cheap"]
    assert long_margin == pytest.approx(short_margin + (0.1978 - 0.0629), abs=0.002)
    assert long_margin > short_margin


# --- 2. cache-write premium -------------------------------------------------


def test_cache_write_premium_raises_switch_penalty_and_staying_keeps_discount():
    pricing = ModelPricing(3.0, 15.0, cached_read_price=0.3)
    without_premium = _cache_retention_input_factor("prev", "other", 0.8, pricing, 1.0)
    with_premium = _cache_retention_input_factor("prev", "other", 0.8, pricing, 1.25)
    staying = _cache_retention_input_factor("prev", "prev", 0.8, pricing, 1.25)
    assert without_premium == pytest.approx(1.0)
    assert with_premium == pytest.approx(1.0 + 0.25 * 0.8)
    assert with_premium > without_premium
    assert staying == pytest.approx(1.0 - (1.0 - 0.1) * 0.8)


def test_cache_write_premium_requires_published_cache_pricing_and_stays_bounded():
    no_cache_pricing = ModelPricing(1.0, 2.0)
    assert _cache_retention_input_factor("prev", "other", 0.8, no_cache_pricing, 1.25) == 1.0
    priced = ModelPricing(1.0, 2.0, cached_read_price=0.10)
    # No warm cache to lose: the switch pays no write premium at all.
    assert _cache_retention_input_factor("prev", "other", 0.0, priced, 1.25) == 1.0
    # Absurd ratios clamp to the 2.0 ceiling.
    assert _cache_retention_input_factor("prev", "other", 1.0, priced, 99.0) <= 2.0
    assert _cache_retention_input_factor("prev", "other", 1.0, priced, float("nan")) == 1.0


def test_switch_cost_estimate_includes_write_premium():
    def switch_cost(ratio: float) -> float:
        decision = _decide(
            complexity=0.1,
            context_tokens=1_000,
            previous_model="prem/pro",
            stickiness=RoutingCacheStickinessConfig(
                cache_write_premium_ratio=ratio, ratchet_enabled=False
            ),
        )
        return float(_cards(decision)["econ/cheap"]["predicted_cost"])

    baseline = switch_cost(1.0)
    premium = switch_cost(1.25)
    # The premium adds (ratio - 1) * affinity of the full-price input bill;
    # output cost is untouched.
    full_input_bill = (1_000 / 1_000_000) * PRICING["econ/cheap"].input_price
    assert premium - baseline == pytest.approx(0.25 * 0.8 * full_input_bill)


# --- 3. long-context upward-only lane ratchet -------------------------------


def test_ratchet_blocks_downgrade_from_premium_incumbent_on_trivial_follow_up():
    decision = _decide(complexity=0.05, context_tokens=40_000, previous_model="prem/pro")
    assert decision.model == "prem/pro"
    assert "cache-ratchet=prem/pro" in _parts(decision)


def test_ratchet_is_off_below_threshold_and_when_disabled():
    below = _decide(complexity=0.05, context_tokens=10_000, previous_model="prem/pro")
    assert below.model == "econ/cheap"
    assert not any(part.startswith("cache-ratchet=") for part in _parts(below))

    disabled = _decide(
        complexity=0.05,
        context_tokens=40_000,
        previous_model="prem/pro",
        stickiness=RoutingCacheStickinessConfig(ratchet_min_tokens=0),
    )
    assert disabled.model == "econ/cheap"
    assert not any(part.startswith("cache-ratchet=") for part in _parts(disabled))


def test_ratchet_does_not_engage_without_a_proven_warm_cache():
    decision = _decide(
        complexity=0.05,
        context_tokens=40_000,
        previous_model="prem/pro",
        store=_store(cache_affinity=0.0),
    )
    assert decision.model == "econ/cheap"
    assert not any(part.startswith("cache-ratchet=") for part in _parts(decision))


def test_ratchet_permits_upgrade_to_higher_lane():
    # The incumbent is BALANCED and the cheaper, stronger model sits a lane up.
    pricing = {
        "econ/cheap": ModelPricing(0.1, 0.2, cached_read_price=0.01),
        "bal/mid": ModelPricing(5.0, 15.0, cached_read_price=0.5),
        "prem/pro": ModelPricing(0.05, 0.1, cached_read_price=0.005),
    }
    store = _store(bal_reward=0.35, prem_reward=0.99, econ_reward=0.2, prem_quality_samples=30)
    decision = _decide(
        complexity=0.1,
        mode=RoutingMode.BEST,
        context_tokens=40_000,
        previous_model="bal/mid",
        store=store,
        pricing=pricing,
    )
    assert decision.model == "prem/pro"
    assert "prem/pro" in decision.candidate_scores


def test_ratchet_never_overrides_allowed_models():
    decision = _decide(
        complexity=0.05,
        context_tokens=40_000,
        previous_model="prem/pro",
        constraints=RoutingConstraints(allowed_models=("econ/cheap",)),
    )
    assert decision.model == "econ/cheap"


def test_ratchet_never_overrides_max_cost_budget():
    decision = _decide(
        complexity=0.05,
        context_tokens=40_000,
        previous_model="prem/pro",
        constraints=RoutingConstraints(max_cost=0.05),
    )
    assert decision.model == "econ/cheap"
    assert any(part.startswith("cache-ratchet-skipped=budget") for part in _parts(decision))


def test_ratchet_falls_back_when_no_same_or_higher_lane_is_feasible():
    decision = _decide(
        complexity=0.05,
        context_tokens=40_000,
        previous_model="prem/pro",
        models=["econ/cheap"],
        served={"econ/cheap": ServedQuality.ECONOMY},
    )
    assert decision.model == "econ/cheap"


# --- 4. joint effort arms and quality_samples stay intact --------------------


def test_ratchet_keeps_joint_effort_arms_and_quality_sample_shrinkage():
    models = ["bal/mid", "prem/pro"]
    effort_by_tier = {
        "bal/mid": {"simple": "low", "medium": "high"},
        "prem/pro": {"simple": "low", "medium": "high"},
    }
    store = ModelExperienceStore()
    store._cache = {
        # HTTP volume only: must not dilute quality shrinkage.
        "bal/mid": ModelExperience(name="bal/mid", samples=500, reward_mean=0.1),
        "prem/pro": ModelExperience(
            name="prem/pro", samples=50, quality_samples=20, reward_mean=0.9, cache_affinity=0.8
        ),
    }
    decision = _decide(
        complexity=0.5,
        context_tokens=40_000,
        previous_model="bal/mid",
        models=models,
        store=store,
        served={"bal/mid": ServedQuality.BALANCED, "prem/pro": ServedQuality.BALANCED},
        effort_by_tier=effort_by_tier,
        joint_effort=True,
    )
    assert decision.model in models
    assert decision.reasoning_effort in {"low", "high"}
    keys = set(decision.candidate_scores)
    assert "bal/mid@low" in keys and "bal/mid@high" in keys
    assert "prem/pro@low" in keys and "prem/pro@high" in keys
    cards = _cards(decision)
    assert cards["bal/mid"]["quality_samples"] == 0
    assert cards["prem/pro"]["quality_samples"] == 20
