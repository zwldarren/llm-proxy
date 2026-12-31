"""Smart-routing candidate pool assembled from the proxy config.

Collects auto-eligible models with pricing, served quality, routing
assignments, and input capabilities. Static per-model facts are cached by the
``config.models`` object identity and the benchmark-prior store version; a
supplied circuit breaker filters the mappings per request without
re-enumerating them. Explicit model settings always win over auto-synced AA
benchmark priors, which in turn win over price-only fallbacks.
"""

import math
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from llm_proxy.config.types.main import ProxyConfig
from llm_proxy.config.types.model import ModelConfig, ModelProviderConfig
from llm_proxy.core.provider_selector import enumerate_provider_mapping_groups
from llm_proxy.routing.benchmark_sync import get_benchmark_store
from llm_proxy.routing.types import (
    LEGACY_TASK_TYPE_ALIASES,
    TASK_TYPES,
    CandidatePool,
    ModelPricing,
    ServedQuality,
)

if TYPE_CHECKING:
    from llm_proxy.core.circuit_breaker import CircuitBreakerStore

_STATIC_CACHE_MAX_ENTRIES = 16


@dataclass(frozen=True, slots=True)
class _StaticModel:
    """Config-independent facts precomputed for one auto-eligible model."""

    name: str
    model: ModelConfig
    mapping_groups: list[list[tuple[ModelProviderConfig, str]]]
    mappings: list[tuple[ModelProviderConfig, str]]
    pricing: ModelPricing
    served_quality: ServedQuality
    routing_assignments: Any
    media_inputs: frozenset[str]
    tool_support: bool | None
    effort_by_tier: dict[str, str] | None
    context_length: int | None
    task_capabilities: dict[str, float]
    explicit_task_capabilities: frozenset[str]
    agentic_prior: float | None
    quality_prior: float | None
    provider_mapping_keys: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _StaticPool:
    """Static pool facts keyed by one ``config.models`` mapping."""

    models_ref: dict[str, ModelConfig]
    models: list[_StaticModel]
    benchmark_version: int
    use_benchmarks: bool = True


class StaticPoolCache:
    """Bounded process-local cache of static pool facts keyed by ``config.models``.

    Owned by ``RuntimeServices.static_pool_cache()`` (ADR-0021); identity is
    checked so a replaced ``config.models`` mapping never serves stale facts,
    and the benchmark-prior store version is checked so a refreshed sync or
    ``auto_sync_benchmarks`` toggle rebuilds inferred lanes and priors on the
    next pool build.
    """

    def __init__(self, max_entries: int = _STATIC_CACHE_MAX_ENTRIES) -> None:
        self._entries: OrderedDict[int, _StaticPool] = OrderedDict()
        self._max_entries = max(1, int(max_entries))

    def for_models(
        self,
        config_models: dict[str, ModelConfig],
        *,
        use_benchmarks: bool = True,
    ) -> _StaticPool:
        cache_key = id(config_models)
        store = get_benchmark_store()
        if use_benchmarks:
            store.rematch_if_needed(config_models)
        expected_version = store.version if use_benchmarks else -1
        cached = self._entries.get(cache_key)
        if (
            cached is not None
            and cached.models_ref is config_models
            and cached.use_benchmarks is use_benchmarks
            and cached.benchmark_version == expected_version
        ):
            self._entries.move_to_end(cache_key)
            return cached
        entry = _build_static_pool(config_models, use_benchmarks=use_benchmarks)
        self._entries[cache_key] = entry
        self._entries.move_to_end(cache_key)
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)
        return entry

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


def _auto_sync_enabled_for_config(config: ProxyConfig) -> bool:
    smart_routing = getattr(config, "smart_routing", None)
    capabilities = getattr(smart_routing, "capabilities", None)
    return bool(getattr(capabilities, "auto_sync_benchmarks", True))


def build_candidate_pool(
    config: ProxyConfig,
    *,
    circuit_breaker: CircuitBreakerStore | None = None,
    static_cache: StaticPoolCache | None = None,
) -> CandidatePool:
    """Collect auto_eligible models with pricing/served quality/routing assignments.

    When a breaker is supplied, models whose every provider mapping is currently
    unavailable are left out of the pool: routing must not keep selecting a
    model that selection can only fail on.
    """
    use_benchmarks = _auto_sync_enabled_for_config(config)
    static = (
        static_cache.for_models(config.models, use_benchmarks=use_benchmarks)
        if static_cache is not None
        else _build_static_pool(config.models, use_benchmarks=use_benchmarks)
    )
    available: list[str] = []
    pricing: dict[str, ModelPricing] = {}
    served: dict[str, ServedQuality] = {}
    routing_assignments: dict[str, list[str]] = {}
    media_inputs: dict[str, frozenset[str]] = {}
    tool_support: dict[str, bool] = {}
    effort_by_tier: dict[str, dict[str, str]] = {}
    context_lengths: dict[str, int | None] = {}
    task_capabilities: dict[str, dict[str, float]] = {}
    explicit_task_capabilities: dict[str, frozenset[str]] = {}
    agentic_priors: dict[str, float] = {}
    quality_priors: dict[str, float] = {}
    provider_mapping_keys: dict[str, tuple[str, ...]] = {}

    for entry in static.models:
        if circuit_breaker is not None and entry.mappings:
            mappings = [item for item in entry.mappings if circuit_breaker.is_available(item[1])]
            if not mappings:
                continue
            model_pricing = (
                entry.pricing
                if len(mappings) == len(entry.mappings)
                else _pricing_for(entry.model, mappings)
            )
        else:
            model_pricing = entry.pricing

        name = entry.name
        available.append(name)
        pricing[name] = model_pricing
        served[name] = entry.served_quality
        if entry.routing_assignments:
            raw_assignments = entry.routing_assignments
            routing_assignments[name] = (
                list(raw_assignments)
                if isinstance(raw_assignments, (list, tuple))
                else raw_assignments
            )
        if entry.media_inputs:
            media_inputs[name] = entry.media_inputs
        if entry.tool_support is not None:
            tool_support[name] = entry.tool_support
        if entry.effort_by_tier is not None:
            effort_by_tier[name] = dict(entry.effort_by_tier)
        context_lengths[name] = entry.context_length
        if entry.task_capabilities:
            task_capabilities[name] = dict(entry.task_capabilities)
        if entry.explicit_task_capabilities:
            explicit_task_capabilities[name] = entry.explicit_task_capabilities
        if entry.agentic_prior is not None:
            agentic_priors[name] = entry.agentic_prior
        if entry.quality_prior is not None:
            quality_priors[name] = entry.quality_prior
        provider_mapping_keys[name] = entry.provider_mapping_keys

    return CandidatePool(
        available_models=available,
        pricing=pricing,
        served_qualities=served,
        routing_assignments=routing_assignments,
        media_inputs=media_inputs,
        tool_support=tool_support,
        effort_by_tier=effort_by_tier,
        context_lengths=context_lengths,
        task_capabilities=task_capabilities,
        explicit_task_capabilities=explicit_task_capabilities,
        agentic_priors=agentic_priors,
        quality_priors=quality_priors,
        provider_mapping_keys=provider_mapping_keys,
    )


def _build_static_pool(
    config_models: dict[str, ModelConfig],
    *,
    use_benchmarks: bool = True,
) -> _StaticPool:
    if use_benchmarks:
        store = get_benchmark_store()
        store.rematch_if_needed(config_models)
        (
            benchmark_version,
            benchmark_priors,
            benchmark_capabilities,
            benchmark_agentic,
        ) = store.full_snapshot()
    else:
        benchmark_version = -1
        benchmark_priors = {}
        benchmark_capabilities = {}
        benchmark_agentic = {}
    served_qualities = _infer_served_qualities(config_models, benchmark_priors)
    models: list[_StaticModel] = []
    for name, model in config_models.items():
        if not getattr(model, "auto_eligible", False):
            continue
        mapping_groups = enumerate_provider_mapping_groups(model)
        mappings = [item for group in mapping_groups for item in group]
        declared = frozenset(
            kind
            for kind, supported in (
                ("image", model.supports_images),
                ("audio", model.supports_audio_input),
                ("video", model.supports_video_input),
            )
            if supported
        )
        raw_effort = getattr(model, "routing_effort_by_tier", None)
        effort_by_tier = (
            {
                str(k).strip().lower(): str(v).strip().lower()
                for k, v in raw_effort.items()
                if v is not None and str(v).strip()
            }
            if isinstance(raw_effort, dict) and raw_effort
            else None
        )
        raw_tools = getattr(model, "supports_tools", None)
        task_capabilities, quality_prior, explicit_keys = _task_capabilities_for(
            name,
            model,
            benchmark_priors=benchmark_priors,
            benchmark_capabilities=benchmark_capabilities,
        )
        models.append(
            _StaticModel(
                name=name,
                model=model,
                mapping_groups=mapping_groups,
                mappings=mappings,
                pricing=_pricing_for(model, mappings or None),
                served_quality=served_qualities[name],
                routing_assignments=getattr(model, "routing_assignments", None),
                media_inputs=declared,
                tool_support=raw_tools if isinstance(raw_tools, bool) else None,
                effort_by_tier=effort_by_tier,
                context_length=getattr(model, "context_length", None),
                task_capabilities=task_capabilities,
                explicit_task_capabilities=explicit_keys,
                agentic_prior=benchmark_agentic.get(name),
                quality_prior=quality_prior,
                provider_mapping_keys=tuple(key for group in mapping_groups for _, key in group),
            )
        )
    return _StaticPool(
        models_ref=config_models,
        models=models,
        benchmark_version=benchmark_version,
        use_benchmarks=use_benchmarks,
    )


def describe_pool_routing_profiles(
    config: ProxyConfig,
    *,
    store: Any | None = None,
) -> dict[str, dict[str, Any]]:
    """Effective tier, source and benchmark priors for every auto-eligible model.

    Uses the same inference rules as :func:`build_candidate_pool` so admin UI
    views show the exact lanes and priors active in routing.
    """
    use_benchmarks = _auto_sync_enabled_for_config(config)
    active_store = store if store is not None else get_benchmark_store()
    if use_benchmarks:
        active_store.rematch_if_needed(config.models)
        status = active_store.status_snapshot()
        benchmark_priors: dict[str, float] = status["priors"]
        benchmark_capabilities: dict[str, dict[str, float]] = status["capabilities"]
        benchmark_agentic: dict[str, float] = status.get("agentic_priors", {})
        matched_slugs: dict[str, str] = status["matched_slugs"]
    else:
        benchmark_priors = {}
        benchmark_capabilities = {}
        benchmark_agentic = {}
        matched_slugs = {}

    served = _infer_served_qualities(config.models, benchmark_priors)
    profiles: dict[str, dict[str, Any]] = {}
    for name, model in config.models.items():
        if not getattr(model, "auto_eligible", False):
            continue
        explicit_tier = _explicit_served_quality(model)
        explicit_caps, explicit_overall = _explicit_routing_values(model)
        synced_overall = benchmark_priors.get(name)
        synced_caps = dict(benchmark_capabilities.get(name, {}))
        if explicit_tier is not None or explicit_overall is not None:
            tier_source = "manual"
        elif synced_overall is not None:
            tier_source = "benchmark"
        else:
            tier_source = "price"

        effective_caps, effective_overall, _explicit_keys = _task_capabilities_for(
            name,
            model,
            benchmark_priors=benchmark_priors,
            benchmark_capabilities=benchmark_capabilities,
        )
        raw_override = getattr(model, "routing_benchmark_slug", None)
        override = raw_override.strip() if isinstance(raw_override, str) else None
        profiles[name] = {
            "effective_quality_tier": served[name].value.upper(),
            "quality_tier_source": tier_source,
            "effective_overall_prior": effective_overall,
            "synced_overall_prior": synced_overall,
            "synced_task_capabilities": synced_caps,
            "effective_task_capabilities": effective_caps,
            "synced_agentic_prior": benchmark_agentic.get(name),
            "has_manual_overrides": bool(explicit_tier or explicit_caps or explicit_overall),
            "benchmark_slug_override": override or None,
            "matched_slug": matched_slugs.get(name),
        }
    return profiles


def _explicit_routing_values(model: ModelConfig) -> tuple[dict[str, float], float | None]:
    """Operator routing_capabilities / metadata overrides, sanitized to [0, 1]."""
    raw: dict[str, Any] = {}
    metadata = getattr(model, "metadata", None)
    if isinstance(metadata, dict):
        meta_caps = metadata.get("routing_capabilities")
        if isinstance(meta_caps, dict):
            raw.update(meta_caps)
    explicit = getattr(model, "routing_capabilities", None)
    if isinstance(explicit, dict):
        raw.update(explicit)

    capabilities: dict[str, float] = {}
    legacy_expansions: list[tuple[tuple[str, ...], float]] = []
    overall: float | None = None
    for raw_key, raw_value in raw.items():
        if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
            continue
        key = str(raw_key).strip().lower()
        value = max(0.0, min(1.0, float(raw_value)))
        if key == "overall":
            overall = value
        elif key in TASK_TYPES:
            capabilities[key] = value
        elif key in LEGACY_TASK_TYPE_ALIASES:
            legacy_expansions.append((LEGACY_TASK_TYPE_ALIASES[key], value))
    for targets, value in legacy_expansions:
        for target in targets:
            capabilities.setdefault(target, value)

    if overall is None and isinstance(metadata, dict):
        raw_prior = metadata.get("quality_prior")
        if (
            isinstance(raw_prior, (int, float))
            and not isinstance(raw_prior, bool)
            and math.isfinite(float(raw_prior))
        ):
            overall = max(0.0, min(1.0, float(raw_prior)))
    return capabilities, overall


def _task_capabilities_for(
    name: str,
    model: ModelConfig,
    *,
    benchmark_priors: Mapping[str, float],
    benchmark_capabilities: Mapping[str, Mapping[str, float]],
) -> tuple[dict[str, float], float | None, frozenset[str]]:
    """Per-task priors, optional overall prior, and explicit override keys.

    Synced overall feeds ``quality_prior``; ``task_capabilities`` merges only
    task-distinct synced scores plus explicit operator per-task overrides.
    """
    synced_overall = benchmark_priors.get(name)
    synced_caps = benchmark_capabilities.get(name, {})
    capabilities = {
        key: val
        for key, val in synced_caps.items()
        if synced_overall is None or abs(val - synced_overall) > 1e-6
    }
    explicit_capabilities, explicit_overall = _explicit_routing_values(model)
    capabilities.update(explicit_capabilities)
    overall = explicit_overall if explicit_overall is not None else synced_overall
    return capabilities, overall, frozenset(explicit_capabilities)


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


def _weighted_optional_rates(
    providers: list[ModelProviderConfig],
    model: ModelConfig,
    attribute: str,
) -> float | None:
    """Weighted average over mappings that set (or inherit) an optional rate."""
    model_default = getattr(model, attribute)
    entries: list[tuple[float, float]] = []
    for provider in providers:
        raw = getattr(provider, attribute)
        if raw is None:
            raw = model_default
        if raw is None:
            continue
        entries.append((max(0.0, float(raw)), _mapping_weight(provider)))
    if not entries:
        return None
    total_weight = sum(weight for _, weight in entries)
    if total_weight <= 0:
        return sum(rate for rate, _ in entries) / len(entries)
    return sum(rate * weight for rate, weight in entries) / total_weight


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
            cached_read_price=(
                max(0.0, float(model.cached_read_cost_per_1m))
                if model.cached_read_cost_per_1m is not None
                else None
            ),
        )

    top_priority = max(provider.priority for provider in providers)
    top_group = [provider for provider in providers if provider.priority == top_priority]
    weighted_group = [provider for provider in top_group if _mapping_weight(provider) > 0]
    serving = weighted_group or top_group
    return ModelPricing(
        input_price=_weighted_rates(serving, model, "input_cost_per_1m"),
        output_price=_weighted_rates(serving, model, "output_cost_per_1m"),
        cached_read_price=_weighted_optional_rates(serving, model, "cached_read_cost_per_1m"),
    )


def _explicit_served_quality(model) -> ServedQuality | None:
    tier = getattr(model, "quality_tier", None)
    if not tier:
        return None
    try:
        return ServedQuality(str(tier).lower())
    except ValueError:
        return None


def _price_lane(rank: int, count: int) -> ServedQuality:
    """Map an untagged model's price rank within its peers to a quality lane.

    A lone untagged model has no peer to rank against and defaults to ECONOMY;
    two models split ECONOMY/PREMIUM; three or more fill the bottom, middle and
    top price thirds with ECONOMY, BALANCED and PREMIUM respectively.
    """
    if count <= 1:
        return ServedQuality.ECONOMY
    if count == 2:
        return ServedQuality.ECONOMY if rank == 0 else ServedQuality.PREMIUM
    if rank * 3 < count:
        return ServedQuality.ECONOMY
    if rank * 3 < 2 * count:
        return ServedQuality.BALANCED
    return ServedQuality.PREMIUM


def _infer_served_qualities(
    config_models: dict[str, ModelConfig],
    benchmark_priors: Mapping[str, float] | None = None,
) -> dict[str, ServedQuality]:
    """Served-quality lane per auto-eligible model.

    An explicit ``quality_tier`` wins. Untagged models rank by their effective
    overall prior (explicit override, else the synced AA prior) ascending,
    breaking ties by price; when only some carry a prior, the rest are imputed
    from their price rank as ``(rank + 1) / (n + 1)`` among untagged peers. With
    no priors at all this is exactly the original price-rank ordering, so a
    store-free pool keeps its legacy lanes.
    """
    priors = benchmark_priors or {}
    untagged: list[tuple[float, int, str, float | None]] = []
    inferred: dict[str, ServedQuality] = {}
    for index, (name, model) in enumerate(config_models.items()):
        if not getattr(model, "auto_eligible", False):
            continue
        explicit = _explicit_served_quality(model)
        if explicit is not None:
            inferred[name] = explicit
            continue
        pricing = _pricing_for(model)
        price = pricing.input_price + pricing.output_price
        _, explicit_overall = _explicit_routing_values(model)
        effective_prior = explicit_overall if explicit_overall is not None else priors.get(name)
        untagged.append((price, index, name, effective_prior))

    if not any(prior is not None for _, _, _, prior in untagged):
        untagged.sort(key=lambda item: (item[0], item[1]))
        for rank, (_, _, name, _) in enumerate(untagged):
            inferred[name] = _price_lane(rank, len(untagged))
        return inferred

    count = len(untagged)
    price_order = sorted(range(count), key=lambda pos: (untagged[pos][0], untagged[pos][1]))
    price_rank = {pos: rank for rank, pos in enumerate(price_order)}
    ranked: list[tuple[float, float, int, str]] = []
    for pos, (price, index, name, prior) in enumerate(untagged):
        score = prior if prior is not None else (price_rank[pos] + 1) / (count + 1)
        ranked.append((score, price, index, name))
    ranked.sort(key=lambda item: (item[0], item[1], item[2]))
    for rank, (_, _, _, name) in enumerate(ranked):
        inferred[name] = _price_lane(rank, count)
    return inferred


def _served_quality_for(name: str, model) -> ServedQuality:
    """Explicit ``quality_tier``, or ECONOMY when a model is untagged."""
    return _explicit_served_quality(model) or ServedQuality.ECONOMY
