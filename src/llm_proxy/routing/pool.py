"""Smart-routing candidate pool assembled from the proxy config.

Collects auto-eligible models with pricing, served quality, routing
assignments, and input capabilities. A supplied circuit breaker leaves out
models whose every provider mapping is currently unavailable.
"""

from typing import TYPE_CHECKING

from llm_proxy.config.types.main import ProxyConfig
from llm_proxy.config.types.model import ModelConfig, ModelProviderConfig
from llm_proxy.core.provider_selector import enumerate_provider_mapping_groups
from llm_proxy.routing.types import (
    CandidatePool,
    ModelPricing,
    ServedQuality,
)

if TYPE_CHECKING:
    from llm_proxy.core.circuit_breaker import CircuitBreakerStore


def build_candidate_pool(
    config: ProxyConfig,
    *,
    circuit_breaker: CircuitBreakerStore | None = None,
) -> CandidatePool:
    """Collect auto_eligible models with pricing/served quality/routing assignments.

    When a breaker is supplied, models whose every provider mapping is currently
    unavailable are left out of the pool: routing must not keep selecting a
    model that selection can only fail on.
    """
    available: list[str] = []
    pricing: dict[str, ModelPricing] = {}
    served: dict[str, ServedQuality] = {}
    routing_assignments: dict[str, list[str]] = {}
    media_inputs: dict[str, frozenset[str]] = {}
    context_lengths: dict[str, int | None] = {}

    for name, model in config.models.items():
        if not getattr(model, "auto_eligible", False):
            continue
        mapping_groups = enumerate_provider_mapping_groups(model)
        mappings = [entry for group in mapping_groups for entry in group]
        breaker = circuit_breaker
        if breaker is not None and mappings:
            mappings = [entry for entry in mappings if breaker.is_available(entry[1])]
            if not mappings:
                continue
        available.append(name)
        pricing[name] = _pricing_for(model, mappings or None)
        served[name] = _served_quality_for(name, model)
        assignments = getattr(model, "routing_assignments", None)
        if assignments:
            routing_assignments[name] = assignments
        declared = frozenset(
            kind
            for kind, supported in (
                ("image", model.supports_images),
                ("audio", model.supports_audio_input),
                ("video", model.supports_video_input),
            )
            if supported
        )
        if declared:
            media_inputs[name] = declared
        context_lengths[name] = getattr(model, "context_length", None)

    return CandidatePool(
        available_models=available,
        pricing=pricing,
        served_qualities=served,
        routing_assignments=routing_assignments,
        media_inputs=media_inputs,
        context_lengths=context_lengths,
    )


def _mapping_weight(provider: ModelProviderConfig) -> float:
    return max(0.0, float(provider.weight))


def _rate(provider: ModelProviderConfig, model: ModelConfig, attribute: str) -> float:
    """Mapping rate with model-level fallback, clamped to non-negative."""
    value = getattr(provider, attribute)
    if value is None:
        value = getattr(model, attribute)
    return max(0.0, float(value)) if value is not None else 0.0


def _weighted_rates(
    providers: list[ModelProviderConfig],
    model: ModelConfig,
    attribute: str,
) -> float:
    weights = [_mapping_weight(provider) for provider in providers]
    total = sum(weights)
    if total <= 0:
        weights = [1.0] * len(providers)
        total = float(len(providers))
    rates = [_rate(provider, model, attribute) for provider in providers]
    return sum(rate * weight for rate, weight in zip(rates, weights, strict=True)) / total


def _pricing_for(
    model: ModelConfig,
    mappings: list[tuple[ModelProviderConfig, str]] | None = None,
) -> ModelPricing:
    """Expected rates for the mapping group that normally serves the model.

    The highest-priority available group carries the traffic; its mapping rates
    are averaged by weight so a two-account split estimates the price the model
    actually charges instead of whichever mapping happened to be listed first.
    """
    if mappings is None:
        groups = enumerate_provider_mapping_groups(model)
        providers = [provider for group in groups for provider, _ in group]
    else:
        providers = [provider for provider, _ in mappings]
    if not providers:
        providers = list(model.providers)
    if not providers:
        return ModelPricing(
            input_price=model.input_cost_per_1m or 0.0,
            output_price=model.output_cost_per_1m or 0.0,
        )

    top_priority = max(provider.priority for provider in providers)
    top_group = [provider for provider in providers if provider.priority == top_priority]
    weighted_group = [provider for provider in top_group if _mapping_weight(provider) > 0]
    serving = weighted_group or top_group
    return ModelPricing(
        input_price=_weighted_rates(serving, model, "input_cost_per_1m"),
        output_price=_weighted_rates(serving, model, "output_cost_per_1m"),
    )


def _served_quality_for(name: str, model) -> ServedQuality:
    tier = getattr(model, "quality_tier", None)
    if tier:
        try:
            return ServedQuality(tier.lower())
        except ValueError:
            pass
    return ServedQuality.ECONOMY
