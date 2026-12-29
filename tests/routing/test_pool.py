"""Tests for routing.pool — build candidate pool from ProxyConfig."""

import pytest

from llm_proxy.config.types.auth import ProxyAuthConfig
from llm_proxy.config.types.main import ProxyConfig, ServerParams
from llm_proxy.config.types.model import ModelConfig, ModelProviderConfig
from llm_proxy.routing.pool import build_candidate_pool
from llm_proxy.routing.types import ServedQuality


def _proxy_config() -> ProxyConfig:
    eligible = ModelConfig(
        providers=[
            ModelProviderConfig(
                provider="p1",
                priority=0,
                provider_model_name="up-1",
                input_cost_per_1m=1.0,
                output_cost_per_1m=4.0,
            )
        ],
        auto_eligible=True,
        quality_tier="BALANCED",
    )
    not_eligible = ModelConfig(
        providers=[ModelProviderConfig(provider="p1", provider_model_name="up-2")]
    )
    return ProxyConfig(
        server_params=ServerParams(auth=ProxyAuthConfig(jwt_secret="test-secret")),
        models={"good": eligible, "other": not_eligible},
    )


def test_build_pool_only_includes_eligible():
    pool = build_candidate_pool(_proxy_config())
    assert pool.available_models == ["good"]
    assert "good" in pool.pricing
    assert pool.pricing["good"].input_price == 1.0
    assert pool.served_qualities["good"] == ServedQuality.BALANCED


def test_build_pool_defaults_to_economy_when_unset():
    cfg = _proxy_config()
    cfg.models["good"].quality_tier = None
    pool = build_candidate_pool(cfg)
    assert pool.served_qualities["good"] == ServedQuality.ECONOMY


def test_build_pool_omits_none_and_empty_routing_assignments():
    """None and [] both mean "all modes" and are omitted from the pool."""
    cfg = _proxy_config()
    cfg.models["good"].routing_assignments = None
    cfg.models["other"].auto_eligible = True
    cfg.models["other"].routing_assignments = []

    pool = build_candidate_pool(cfg)

    assert "good" not in pool.routing_assignments
    assert "other" not in pool.routing_assignments


def test_build_pool_populates_context_lengths():
    """context_lengths dict should be populated from model.context_length."""
    cfg = _proxy_config()
    cfg.models["good"].context_length = 200_000
    cfg.models["other"].auto_eligible = True
    cfg.models["other"].context_length = None

    pool = build_candidate_pool(cfg)

    assert pool.context_lengths["good"] == 200_000
    assert pool.context_lengths["other"] is None


def test_pricing_averages_the_top_priority_group_by_weight():
    """The routing cost estimate follows the weighted traffic split."""
    cfg = _proxy_config()
    cfg.models["good"].providers = [
        ModelProviderConfig(
            provider="p1",
            priority=10,
            weight=1,
            input_cost_per_1m=1.0,
            output_cost_per_1m=4.0,
        ),
        ModelProviderConfig(
            provider="p2",
            priority=10,
            weight=3,
            input_cost_per_1m=9.0,
            output_cost_per_1m=20.0,
        ),
        ModelProviderConfig(
            provider="p3",
            priority=1,
            input_cost_per_1m=100.0,
            output_cost_per_1m=200.0,
        ),
    ]

    pool = build_candidate_pool(cfg)

    assert pool.pricing["good"].input_price == 7.0
    assert pool.pricing["good"].output_price == 16.0


def test_model_with_all_mappings_circuit_open_is_excluded():
    from llm_proxy.core.circuit_breaker import CircuitBreakerConfig, CircuitBreakerStore
    from llm_proxy.core.provider_selector import provider_mapping_keys

    cfg = _proxy_config()
    model = cfg.models["good"]
    store = CircuitBreakerStore(CircuitBreakerConfig(failure_threshold=1))
    for key in provider_mapping_keys(model):
        store.record_failure(key)

    pool = build_candidate_pool(cfg, circuit_breaker=store)

    assert "good" not in pool.available_models
    assert "good" not in pool.pricing


def test_pricing_uses_available_mapping_when_primary_group_is_open():
    from llm_proxy.core.circuit_breaker import CircuitBreakerConfig, CircuitBreakerStore
    from llm_proxy.core.provider_selector import (
        enumerate_provider_mapping_groups,
        provider_mapping_keys,
    )

    cfg = _proxy_config()
    model = cfg.models["good"]
    model.providers = [
        ModelProviderConfig(
            provider="p1",
            priority=10,
            input_cost_per_1m=1.0,
            output_cost_per_1m=4.0,
        ),
        ModelProviderConfig(
            provider="p2",
            priority=1,
            input_cost_per_1m=5.0,
            output_cost_per_1m=10.0,
        ),
    ]
    keys = provider_mapping_keys(model)
    top_key = next(
        key
        for group in enumerate_provider_mapping_groups(model)
        for provider, key in group
        if provider.priority == 10
    )
    assert top_key in keys
    store = CircuitBreakerStore(CircuitBreakerConfig(failure_threshold=1))
    store.record_failure(top_key)

    pool = build_candidate_pool(cfg, circuit_breaker=store)

    assert "good" in pool.available_models
    assert pool.pricing["good"].input_price == 5.0
    assert pool.pricing["good"].output_price == 10.0


def test_pricing_computes_weighted_cached_read_price():
    cfg = _proxy_config()
    cfg.models["good"].providers = [
        ModelProviderConfig(
            provider="p1",
            priority=10,
            weight=1,
            input_cost_per_1m=2.0,
            output_cost_per_1m=8.0,
            cached_read_cost_per_1m=0.0,
        ),
        ModelProviderConfig(
            provider="p2",
            priority=10,
            weight=3,
            input_cost_per_1m=2.0,
            output_cost_per_1m=8.0,
            cached_read_cost_per_1m=0.4,
        ),
    ]

    pool = build_candidate_pool(cfg)
    assert pool.pricing["good"].cached_read_price == pytest.approx(0.3)


def test_pricing_preserves_zero_cached_read_price_and_none_when_unset():
    cfg = _proxy_config()
    cfg.models["good"].cached_read_cost_per_1m = 0.0
    cfg.models["other"].auto_eligible = True
    cfg.models["other"].cached_read_cost_per_1m = None

    pool = build_candidate_pool(cfg)
    assert pool.pricing["good"].cached_read_price == 0.0
    assert pool.pricing["other"].cached_read_price is None
