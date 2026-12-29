"""Tests for routing pool static caching and new pool fields."""

from llm_proxy.config.types.auth import ProxyAuthConfig
from llm_proxy.config.types.main import ProxyConfig, ServerParams
from llm_proxy.config.types.model import ModelConfig, ModelProviderConfig
from llm_proxy.core.circuit_breaker import CircuitBreakerConfig, CircuitBreakerStore
from llm_proxy.core.provider_selector import enumerate_provider_mapping_groups
from llm_proxy.routing.pool import build_candidate_pool


def _config(models: dict[str, ModelConfig]) -> ProxyConfig:
    return ProxyConfig(
        server_params=ServerParams(auth=ProxyAuthConfig(jwt_secret="test-secret")),
        models=models,
    )


def _model(
    *,
    input_cost: float = 1.0,
    output_cost: float = 4.0,
    providers: list[ModelProviderConfig] | None = None,
) -> ModelConfig:
    return ModelConfig(
        providers=providers
        or [
            ModelProviderConfig(
                provider="p1",
                priority=0,
                provider_model_name="up",
                input_cost_per_1m=input_cost,
                output_cost_per_1m=output_cost,
            )
        ],
        auto_eligible=True,
        quality_tier="BALANCED",
    )


def test_pool_cache_reuses_static_and_reflects_models_replacement():
    cfg = _config({"good": _model(input_cost=1.0, output_cost=4.0)})
    pool1 = build_candidate_pool(cfg)
    pool2 = build_candidate_pool(cfg)
    assert pool1.pricing["good"].input_price == 1.0
    assert pool2.pricing["good"].input_price == 1.0

    # Replacing config.models (not mutating a model) must invalidate the cache.
    cfg.models = {"good": _model(input_cost=5.0, output_cost=20.0)}
    pool3 = build_candidate_pool(cfg)
    assert pool3.pricing["good"].input_price == 5.0
    assert pool3.pricing["good"].output_price == 20.0


def test_pool_cache_filters_mappings_under_breaker_changes():
    top = ModelProviderConfig(
        provider="p1",
        priority=10,
        provider_model_name="up",
        input_cost_per_1m=1.0,
        output_cost_per_1m=4.0,
    )
    fallback = ModelProviderConfig(
        provider="p2",
        priority=1,
        provider_model_name="up",
        input_cost_per_1m=5.0,
        output_cost_per_1m=10.0,
    )
    cfg = _config({"good": _model(providers=[top, fallback])})
    keys = [
        key for group in enumerate_provider_mapping_groups(cfg.models["good"]) for _, key in group
    ]

    unbroken = build_candidate_pool(cfg)
    assert unbroken.pricing["good"].input_price == 1.0
    assert unbroken.provider_mapping_keys["good"] == tuple(keys)

    breaker = CircuitBreakerStore(CircuitBreakerConfig(failure_threshold=1))
    breaker.record_failure(keys[0])
    degraded = build_candidate_pool(cfg, circuit_breaker=breaker)
    assert degraded.available_models == ["good"]
    assert degraded.pricing["good"].input_price == 5.0
    assert degraded.pricing["good"].output_price == 10.0

    breaker.record_failure(keys[1])
    excluded = build_candidate_pool(cfg, circuit_breaker=breaker)
    assert excluded.available_models == []
    assert "good" not in excluded.provider_mapping_keys


def test_pool_populates_task_capabilities_quality_priors_and_mapping_keys():
    coding = _model()
    coding.routing_capabilities = {"coding": 0.9, "math_reasoning": 0.6, "overall": 0.7}
    metadata = _model()
    metadata.metadata = {
        "routing_capabilities": {"factual_qa": 0.4, "overall": 0.55},
        "quality_prior": 0.66,
    }
    prior_only = _model()
    prior_only.metadata = {"quality_prior": 0.8}

    pool = build_candidate_pool(_config({"coding": coding, "meta": metadata, "prior": prior_only}))

    assert pool.task_capabilities["coding"] == {"coding": 0.9, "math_reasoning": 0.6}
    assert pool.task_capabilities["meta"] == {"factual_qa": 0.4}
    assert "prior" not in pool.task_capabilities
    # Explicit overall wins over metadata quality_prior; metadata routing caps
    # provide the overall fallback when the field is unset.
    assert pool.quality_priors["coding"] == 0.7
    assert pool.quality_priors["meta"] == 0.55
    assert pool.quality_priors["prior"] == 0.8
    assert pool.provider_mapping_keys["coding"] == ("p1:up:0",)
