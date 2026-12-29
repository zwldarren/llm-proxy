"""Price-inferred served-quality lanes for auto-eligible candidate pools.

Every auto-eligible model needs a served quality. Explicit ``quality_tier`` tags
always win; untagged models fall back to lanes inferred from their price
ordering. The static cache must serve the same assignments as an uncached
rebuild.
"""

from llm_proxy.config.types.auth import ProxyAuthConfig
from llm_proxy.config.types.main import ProxyConfig, ServerParams
from llm_proxy.config.types.model import ModelConfig, ModelProviderConfig
from llm_proxy.routing.pool import StaticPoolCache, build_candidate_pool
from llm_proxy.routing.types import ServedQuality

CHEAP = (0.1, 0.4)
MID = (1.0, 4.0)
EXPENSIVE = (5.0, 20.0)

_RANK = {
    ServedQuality.ECONOMY: 0,
    ServedQuality.BALANCED: 1,
    ServedQuality.PREMIUM: 2,
}


def _model(
    input_cost: float,
    output_cost: float,
    *,
    quality_tier: str | None = None,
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
        auto_eligible=True,
        quality_tier=quality_tier,
        input_cost_per_1m=input_cost,
        output_cost_per_1m=output_cost,
    )


def _config(models: dict[str, ModelConfig]) -> ProxyConfig:
    return ProxyConfig(
        server_params=ServerParams(auth=ProxyAuthConfig(jwt_secret="test-secret")),
        models=models,
    )


def test_explicit_quality_tier_wins_over_price():
    pool = build_candidate_pool(
        _config(
            {
                "pricey-economy": _model(*EXPENSIVE, quality_tier="ECONOMY"),
                "cheap-premium": _model(*CHEAP, quality_tier="PREMIUM"),
                "mid-balanced": _model(*MID, quality_tier="BALANCED"),
            }
        )
    )

    assert pool.served_qualities == {
        "pricey-economy": ServedQuality.ECONOMY,
        "cheap-premium": ServedQuality.PREMIUM,
        "mid-balanced": ServedQuality.BALANCED,
    }


def test_untagged_models_get_distinct_price_ordered_lanes():
    # Deliberately not in price order: inference must follow price, not insertion order.
    pool = build_candidate_pool(
        _config(
            {
                "expensive": _model(*EXPENSIVE),
                "cheap": _model(*CHEAP),
                "mid": _model(*MID),
            }
        )
    )

    assert pool.served_qualities["cheap"] is ServedQuality.ECONOMY
    assert pool.served_qualities["mid"] is ServedQuality.BALANCED
    assert pool.served_qualities["expensive"] is ServedQuality.PREMIUM
    assert len(set(pool.served_qualities.values())) == 3


def test_mixed_explicit_and_untagged_respects_explicit_tags():
    pool = build_candidate_pool(
        _config(
            {
                "explicit-premium-cheap": _model(0.05, 0.2, quality_tier="PREMIUM"),
                "untagged-cheap": _model(0.1, 0.4),
                "untagged-mid": _model(*MID),
                "explicit-economy-pricey": _model(*EXPENSIVE, quality_tier="ECONOMY"),
                "untagged-expensive": _model(10.0, 40.0),
            }
        )
    )

    assert pool.served_qualities["explicit-premium-cheap"] is ServedQuality.PREMIUM
    assert pool.served_qualities["explicit-economy-pricey"] is ServedQuality.ECONOMY
    assert pool.served_qualities["untagged-cheap"] is ServedQuality.ECONOMY
    assert pool.served_qualities["untagged-expensive"] is ServedQuality.PREMIUM

    untagged_ranks = [
        _RANK[pool.served_qualities[name]]
        for name in ("untagged-cheap", "untagged-mid", "untagged-expensive")
    ]
    assert untagged_ranks == sorted(untagged_ranks)


def test_static_cache_matches_uncached_served_qualities():
    cfg = _config(
        {
            "cheap": _model(*CHEAP),
            "mid": _model(*MID),
            "expensive": _model(*EXPENSIVE),
        }
    )
    uncached = build_candidate_pool(cfg)
    cache = StaticPoolCache()

    cached_once = build_candidate_pool(cfg, static_cache=cache)
    cached_twice = build_candidate_pool(cfg, static_cache=cache)

    assert cached_once.served_qualities == uncached.served_qualities
    assert cached_twice.served_qualities == uncached.served_qualities
    assert cached_once.pricing == uncached.pricing
    assert cache.for_models(cfg.models) is cache.for_models(cfg.models)
    assert len(cache) == 1
