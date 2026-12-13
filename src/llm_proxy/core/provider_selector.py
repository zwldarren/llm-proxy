"""Provider selector for priority-based provider selection and fallback."""

import hashlib
import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from llm_proxy.config.types.model import (
    DEFAULT_PROVIDER_SELECTION_STRATEGY,
    ModelConfig,
    ModelProviderConfig,
    ProviderSelectionStrategy,
)
from llm_proxy.config.types.provider import ProviderConfig
from llm_proxy.core.attempt_tracker import ProviderAttempt
from llm_proxy.core.constants import DEFAULT_MAX_FALLBACK_ATTEMPTS, DEFAULT_MAX_RETRIES
from llm_proxy.core.errors import (
    ErrorCategory,
    classify_error,
)
from llm_proxy.core.exceptions import ProviderError
from llm_proxy.core.provider_stats import DEFAULT_LATENCY_KIND, LatencyKind
from llm_proxy.core.provider_strategy import (
    StrategyContext,
    pick_provider,
    resolve_sticky_key,
)
from llm_proxy.core.selection_state import SelectionState
from llm_proxy.observability.logger import get_logger

if TYPE_CHECKING:
    from llm_proxy.core.circuit_breaker import CircuitBreakerStore
    from llm_proxy.core.provider_stats import ProviderStatsStore

logger = get_logger(__name__)


@dataclass
class ProviderSelectionResult:
    """Result of provider selection."""

    provider_name: str
    provider_config: ProviderConfig
    provider_model_name: str | None
    priority: int
    parameter_overrides: dict[str, Any] = field(default_factory=dict)
    max_retries: int = 3  # Resolved effective retry count for this provider


def _get_provider_mapping_key(provider: ModelProviderConfig, index: int) -> str:
    """Unique key for a provider mapping: provider, upstream model, canonical index.

    The index is the position in the canonical enumeration built by
    ``_get_providers_by_priority_with_keys``, never in arrival order. The
    three colon-separated parts are a contract read by the circuit-breaker router.
    """
    return f"{provider.provider}:{provider.provider_model_name or ''}:{index}"


def _overrides_fingerprint(overrides: dict[str, Any] | None) -> str:
    """Short, order-independent digest of a mapping's parameter overrides.

    Overrides are part of a mapping's identity; sorted JSON makes the digest
    independent of dict insertion order.
    """
    if not overrides:
        return ""
    payload = json.dumps(overrides, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:8]


def _mapping_order_key(provider: ModelProviderConfig) -> tuple[str, str, str]:
    """Canonical ordering key for the mappings of one priority group.

    Mapping keys carry a positional index that the circuit breaker, latency
    store, and sticky pins are keyed by, so enumeration must depend on which
    mappings exist, never on database or submission order. Mappings that
    compare equal are indistinguishable upstream, so their order is harmless.
    """
    return (
        provider.provider,
        provider.provider_model_name or "",
        _overrides_fingerprint(provider.parameter_overrides),
    )


#: Statuses that reject the request rather than report provider ill health.
_REQUEST_REJECTED_STATUSES: frozenset[int] = frozenset({400, 404, 409, 413, 422})


@dataclass
class ProviderSelector:
    """Priority-based provider selection with fallback.

    Per-request mutable state lives in ``SelectionState``; create a fresh one
    per request. ``strategy`` orders candidates within the highest available
    priority group.
    """

    model_config: ModelConfig
    provider_configs: dict[str, ProviderConfig]
    max_fallback_attempts: int = DEFAULT_MAX_FALLBACK_ATTEMPTS
    default_max_retries: int = DEFAULT_MAX_RETRIES
    state: SelectionState = field(default_factory=SelectionState)
    circuit_breaker: CircuitBreakerStore | None = None
    strategy: ProviderSelectionStrategy = DEFAULT_PROVIDER_SELECTION_STRATEGY
    model_name: str = ""
    conversation_key: str | None = None
    redis: Any | None = None
    stats_store: ProviderStatsStore | None = None
    latency_kind: LatencyKind = DEFAULT_LATENCY_KIND

    @property
    def attempt_count(self) -> int:
        """Number of provider attempts made so far."""
        return self.state.attempt_count

    def _get_providers_by_priority_with_keys(
        self,
    ) -> list[list[tuple[ModelProviderConfig, str]]]:
        """Group providers by priority, with keys in canonical enumeration order.

        Reproducible indices keep breaker state, latency samples, and sticky
        pins attached to the same mapping across reloads and workers.
        """
        grouped: dict[int, list[ModelProviderConfig]] = {}
        for prov in self.model_config.get_providers_by_priority():
            grouped.setdefault(prov.priority, []).append(prov)

        # Sort by priority descending, then by mapping content inside a group.
        ordered: list[ModelProviderConfig] = []
        for priority in sorted(grouped, reverse=True):
            ordered.extend(sorted(grouped[priority], key=_mapping_order_key))

        priority_groups: dict[int, list[tuple[ModelProviderConfig, str]]] = {}
        for idx, prov in enumerate(ordered):
            key = _get_provider_mapping_key(prov, idx)
            priority_groups.setdefault(prov.priority, []).append((prov, key))

        return [priority_groups[p] for p in sorted(priority_groups, reverse=True)]

    def _strategy_context(self) -> StrategyContext:
        """Assemble the per-request strategy inputs."""
        return StrategyContext(
            model_config=self.model_config,
            model_name=self.model_name,
            conversation_key=self.conversation_key,
            redis=self.redis,
            stats_store=self.stats_store,
            latency_kind=self.latency_kind,
        )

    def _first_available_group(self) -> list[tuple[ModelProviderConfig, str]]:
        """Return the available candidates of the highest-priority non-empty group."""
        for group in self._get_providers_by_priority_with_keys():
            available = [
                (p, k)
                for p, k in group
                if k not in self.state.used_provider_keys
                and (self.circuit_breaker is None or self.circuit_breaker.is_available(k))
            ]
            if available:
                return available
        return []

    async def prepare(self) -> None:
        """Resolve per-request async selection inputs before the first pick.

        For ``session_sticky`` with Redis, resolves and pins the conversation's
        mapping key. Skips a single-candidate group: a Redis round trip would
        only add latency.
        """
        if self.strategy is not ProviderSelectionStrategy.SESSION_STICKY:
            return
        if not self.conversation_key or self.redis is None:
            return
        available = self._first_available_group()
        if len(available) < 2:
            return
        self.state.sticky_key = await resolve_sticky_key(available, self._strategy_context())

    def select_next_provider(self) -> ProviderSelectionResult | None:
        """Select the next provider to try, or ``None`` when exhausted."""
        if self.state.exhausted:
            return None

        if self.state.attempt_count >= self.max_fallback_attempts:
            logger.warning(
                f"Max fallback attempts ({self.max_fallback_attempts}) reached for model"
            )
            self.state.exhausted = True
            return None

        priority_groups = self._get_providers_by_priority_with_keys()
        for group in priority_groups:
            available = [
                (p, k)
                for p, k in group
                if k not in self.state.used_provider_keys
                and (self.circuit_breaker is None or self.circuit_breaker.is_available(k))
            ]
            if available:
                picked = pick_provider(
                    available,
                    self.strategy,
                    self._strategy_context(),
                    sticky_key=self.state.sticky_key,
                )
                if picked is None:
                    continue
                selected, selected_key = picked
                self.state.used_provider_keys.add(selected_key)
                self.state.last_selected_key = selected_key
                provider_config = self.provider_configs.get(selected.provider)
                if not provider_config:
                    logger.warning(f"Provider config not found for '{selected.provider}'")
                    continue
                provider_model_name = selected.provider_model_name or self.model_config.model_name

                # Merge overrides from least to most specific: provider, model, mapping.
                provider_overrides = getattr(provider_config, "parameter_overrides", {}) or {}
                merged_overrides = {
                    **provider_overrides,
                    **(self.model_config.parameter_overrides or {}),
                    **(selected.parameter_overrides or {}),
                }

                # Resolve effective retry count: model-level overrides global default
                effective_max_retries = (
                    self.model_config.max_retries
                    if self.model_config.max_retries is not None
                    else self.default_max_retries
                )

                return ProviderSelectionResult(
                    provider_name=selected.provider,
                    provider_config=provider_config,
                    provider_model_name=provider_model_name,
                    priority=selected.priority,
                    parameter_overrides=merged_overrides,
                    max_retries=effective_max_retries,
                )
        self.state.exhausted = True
        return None

    def should_retry(
        self,
        error: Exception | None = None,
        status_code: int | None = None,
    ) -> bool:
        """Whether to retry with another provider.

        Any error is eligible while another mapping remains; classification
        only detects the developer-to-system role transform and enriches the
        log, because upstreams often return misleading generic statuses.
        """
        if self.state.exhausted:
            return False

        error_category = classify_error(error, status_code)

        # A role rejection is handled on the same provider first: normalize and
        # retry before spending a fallback.
        if error_category == ErrorCategory.ROLE_ERROR and not self.state.role_transformed:
            logger.info("Unsupported role detected, will retry with role transformation")
            return True

        if self._has_available_candidate():
            logger.info(
                f"Provider error ({error_category.value}, status={status_code}), "
                "attempting fallback to next provider"
            )
            return True

        logger.info(
            f"Provider error ({error_category.value}, status={status_code}) and no "
            "further provider available, not attempting fallback"
        )
        return False

    def _has_available_candidate(self) -> bool:
        """Whether another provider mapping can still be tried.

        Mirrors the filter in ``select_next_provider`` so the retry decision
        agrees with the selection that follows it.
        """
        for group in self._get_providers_by_priority_with_keys():
            for _provider, key in group:
                if key in self.state.used_provider_keys:
                    continue
                if self.circuit_breaker is not None and not self.circuit_breaker.is_available(key):
                    continue
                return True
        return False

    def record_last_failure(self, status_code: int | None = None) -> None:
        """Record a failure for the last selected provider in the circuit breaker.

        A rejected-request status (400/404/409/413/422) says this body was
        inadmissible, not that the provider is unhealthy; the proxy itself can
        manufacture one (a credential the target cannot accept), and counting it
        would open the circuit against an innocent provider.
        """
        if status_code is not None and status_code in _REQUEST_REJECTED_STATUSES:
            return
        if self.circuit_breaker is not None and self.state.last_selected_key is not None:
            self.circuit_breaker.record_failure(self.state.last_selected_key)

    def record_last_success(
        self,
        duration_ms: float | None = None,
        kind: LatencyKind = DEFAULT_LATENCY_KIND,
    ) -> None:
        """Record a success for the last selected provider and observe its latency."""
        key = self.state.last_selected_key
        if key is None:
            return
        if self.circuit_breaker is not None:
            self.circuit_breaker.record_success(key)
        if duration_ms is not None and self.stats_store is not None:
            self.stats_store.observe(key, duration_ms, kind)

    def needs_role_transform(self, error: Exception | None = None) -> bool:
        """Whether the request needs the developer-to-system role transform."""
        if self.state.role_transformed:
            return False
        return classify_error(error) == ErrorCategory.ROLE_ERROR

    def mark_role_transformed(self) -> None:
        """Mark that role transformation has been performed."""
        self.state.role_transformed = True
        self.state.used_provider_keys.clear()
        logger.info("Role transformation (developer -> system) applied, retrying request")

    @property
    def exhausted(self) -> bool:
        """Check if the selector is exhausted."""
        return self.state.exhausted

    @property
    def last_error(self) -> ProviderError | None:
        """Get the last recorded error."""
        return self.state.last_error

    def reset_stream_state(self) -> None:
        """Reset stream state for a new provider attempt."""
        self.state.stream_started = False


def create_provider_selector(
    model_config: ModelConfig,
    provider_configs: dict[str, ProviderConfig],
    max_fallback_attempts: int = DEFAULT_MAX_FALLBACK_ATTEMPTS,
    default_max_retries: int = DEFAULT_MAX_RETRIES,
    circuit_breaker: CircuitBreakerStore | None = None,
    strategy: ProviderSelectionStrategy = DEFAULT_PROVIDER_SELECTION_STRATEGY,
    model_name: str = "",
    conversation_key: str | None = None,
    redis: Any | None = None,
    stats_store: ProviderStatsStore | None = None,
    latency_kind: LatencyKind = DEFAULT_LATENCY_KIND,
) -> ProviderSelector:
    """Create a ProviderSelector for a model."""
    return ProviderSelector(
        model_config=model_config,
        provider_configs=provider_configs,
        max_fallback_attempts=max_fallback_attempts,
        default_max_retries=default_max_retries,
        circuit_breaker=circuit_breaker,
        strategy=strategy,
        model_name=model_name,
        conversation_key=conversation_key,
        redis=redis,
        stats_store=stats_store,
        latency_kind=latency_kind,
    )


__all__ = [
    "DEFAULT_MAX_FALLBACK_ATTEMPTS",
    "DEFAULT_MAX_RETRIES",
    "ErrorCategory",
    "ProviderAttempt",
    "ProviderSelectionResult",
    "ProviderSelector",
    "SelectionState",
    "classify_error",
    "create_provider_selector",
]
