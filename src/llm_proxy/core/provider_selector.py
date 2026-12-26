"""Provider selector for priority-based provider selection and fallback."""

import hashlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import orjson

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
    counts_toward_circuit_breaker,
    is_key_level_status,
)
from llm_proxy.core.exceptions import ProviderError
from llm_proxy.core.provider_keys import (
    KeySlot,
    ProviderKeyRuntime,
    key_slots_from_provider,
    provider_requires_key,
)
from llm_proxy.core.provider_stats import DEFAULT_LATENCY_KIND, LatencyKind
from llm_proxy.core.provider_strategy import (
    StrategyContext,
    persist_sticky_key,
    pick_provider,
    resolve_sticky_key,
)
from llm_proxy.core.selection_state import SelectionState
from llm_proxy.models.conversation import RoleName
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
    # Resolved upstream credential for this attempt (None = use provider_config.api_key).
    api_key: str | None = None
    api_key_id: int | None = None
    api_key_label: str | None = None


def _get_provider_mapping_key(provider: ModelProviderConfig, index: int) -> str:
    """Unique key for a provider mapping: provider, upstream model, canonical index.

    The index is the position in the canonical enumeration built by
    :func:`enumerate_provider_mapping_groups`, never in arrival order. The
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
    payload = orjson.dumps(overrides, option=orjson.OPT_SORT_KEYS, default=str).decode()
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


def enumerate_provider_mapping_groups(
    model_config: ModelConfig,
) -> list[list[tuple[ModelProviderConfig, str]]]:
    """Group mappings by priority with their canonical keys, highest priority first.

    Reproducible indices keep breaker state, latency samples, and sticky pins
    attached to the same mapping across reloads and workers. Shared by the
    selector, the routing pool, and config-reload pruning so all three compute
    the same identity.
    """
    grouped: dict[int, list[ModelProviderConfig]] = {}
    for prov in model_config.get_providers_by_priority():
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


def provider_mapping_keys(model_config: ModelConfig) -> list[str]:
    """Every canonical mapping key of one model, in selection order."""
    return [key for group in enumerate_provider_mapping_groups(model_config) for _, key in group]


@dataclass
class ProviderSelector:
    """Priority-based provider selection with fallback.

    Per-request mutable state lives in ``SelectionState``; create a fresh one
    per request. ``strategy`` orders candidates within the highest available
    priority group.
    """

    model_config: ModelConfig
    provider_configs: dict[str, ProviderConfig]
    key_runtime: ProviderKeyRuntime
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
    _key_slots_cache: dict[str, tuple[KeySlot, ...]] = field(default_factory=dict)

    @property
    def attempt_count(self) -> int:
        """Number of provider attempts made so far."""
        return self.state.attempt_count

    def _key_slots(
        self, provider_name: str, provider_config: ProviderConfig
    ) -> tuple[KeySlot, ...]:
        slots = self._key_slots_cache.get(provider_name)
        if slots is None:
            slots = key_slots_from_provider(provider_config)
            self._key_slots_cache[provider_name] = slots
        return slots

    def _key_available(self, provider_name: str, provider_config: ProviderConfig) -> bool:
        slots = self._key_slots(provider_name, provider_config)
        if not slots:
            return not provider_requires_key(provider_config)
        return self.key_runtime.has_available_key(provider_name, slots)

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

    def _candidate_available(self, key: str, provider: ModelProviderConfig | None = None) -> bool:
        """Whether *key* is untried, its circuit allows a request, and a key is usable."""
        if key in self.state.used_provider_keys:
            return False
        if self.circuit_breaker is not None and not self.circuit_breaker.is_available(key):
            return False
        if provider is not None:
            provider_config = self.provider_configs.get(provider.provider)
            if provider_config is not None and not self._key_available(
                provider.provider, provider_config
            ):
                return False
        return True

    def _first_available_group(self) -> list[tuple[ModelProviderConfig, str]]:
        """Return the available candidates of the highest-priority non-empty group."""
        for group in enumerate_provider_mapping_groups(self.model_config):
            available = [(p, k) for p, k in group if self._candidate_available(k, p)]
            if available:
                return available
        return []

    def _current_result(self, slot: KeySlot | None) -> ProviderSelectionResult:
        """Build a selection result for the stored current mapping and *slot*."""
        mapping = self.state.current_mapping
        provider_config = self.state.current_provider_config
        assert mapping is not None and provider_config is not None
        return ProviderSelectionResult(
            provider_name=mapping.provider,
            provider_config=provider_config,
            provider_model_name=self.state.current_provider_model_name,
            priority=mapping.priority,
            parameter_overrides=dict(self.state.current_parameter_overrides),
            max_retries=self.state.current_max_retries,
            api_key=slot.api_key if slot is not None else None,
            api_key_id=slot.id if slot is not None else None,
            api_key_label=slot.label if slot is not None else None,
        )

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
        self.state.sticky_active = True
        self.state.sticky_key = await resolve_sticky_key(available, self._strategy_context())

    def select_next_provider(self, *, acquire_probe: bool = True) -> ProviderSelectionResult | None:
        """Select the next provider to try, or ``None`` when exhausted.

        ``acquire_probe=False`` gives a read-only breaker view for callers that
        never report outcomes back (internal judge calls, token counting); they
        must not consume a HALF_OPEN probe slot they cannot resolve.
        """
        if self.state.exhausted:
            return None

        if self._at_attempt_cap():
            return None

        for group in enumerate_provider_mapping_groups(self.model_config):
            available = [(p, k) for p, k in group if self._candidate_available(k, p)]
            while available:
                picked = pick_provider(
                    available,
                    self.strategy,
                    self._strategy_context(),
                    sticky_key=self.state.sticky_key,
                )
                if picked is None:
                    break
                selected, selected_key = picked
                if (
                    acquire_probe
                    and self.circuit_breaker is not None
                    and not self.circuit_breaker.try_acquire(selected_key)
                ):
                    # The availability scan is synchronous, so this is defensive;
                    # drop the candidate rather than selecting it without a probe.
                    available = [(p, k) for p, k in available if k != selected_key]
                    continue
                provider_config = self.provider_configs.get(selected.provider)
                if not provider_config:
                    logger.warning(f"Provider config not found for '{selected.provider}'")
                    available = [(p, k) for p, k in available if k != selected_key]
                    continue
                provider_model_name = selected.provider_model_name or self.model_config.model_name
                key_slots = self._key_slots(selected.provider, provider_config)
                key_order = (
                    self.key_runtime.order_keys(selected.provider, key_slots, self.conversation_key)
                    if key_slots
                    else []
                )
                if key_slots and not key_order:
                    # All keys cooled between the scan and the pick; drop this
                    # mapping and let the strategy choose another candidate.
                    available = [(p, k) for p, k in available if k != selected_key]
                    continue
                self.state.used_provider_keys.add(selected_key)
                self.state.last_selected_key = selected_key
                selected_slot = key_order[0] if key_order else None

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

                self.state.current_mapping = selected
                self.state.current_provider_config = provider_config
                self.state.current_provider_model_name = provider_model_name
                self.state.current_mapping_key = selected_key
                self.state.current_parameter_overrides = merged_overrides
                self.state.current_max_retries = effective_max_retries
                self.state.current_key_slots = key_slots
                self.state.current_key_order = key_order
                self.state.current_key_index = 0 if key_order else -1
                self.state.current_key = selected_slot
                self.state.last_selected_key_id = (
                    selected_slot.id if selected_slot is not None else None
                )
                self.state.last_selected_key_label = (
                    selected_slot.label if selected_slot is not None else None
                )

                self.state.attempts.append(
                    ProviderAttempt(
                        provider_name=selected.provider,
                        provider_model_name=provider_model_name,
                        priority=selected.priority,
                        attempt_number=len(self.state.attempts) + 1,
                        key_id=selected_slot.id if selected_slot is not None else None,
                        key_label=selected_slot.label if selected_slot is not None else None,
                    )
                )
                return self._current_result(selected_slot)
        self.state.exhausted = True
        return None

    def has_next_key(self) -> bool:
        """Whether the current mapping has another untried, non-cooling key."""
        mapping = self.state.current_mapping
        slots = self.state.current_key_slots
        if mapping is None or not slots:
            return False
        order = self.state.current_key_order
        start = self.state.current_key_index + 1
        return any(
            not self.key_runtime.is_cooling(mapping.provider, slot) for slot in order[start:]
        )

    def select_next_key(self) -> ProviderSelectionResult | None:
        """Advance the current mapping to its next untried, non-cooling key."""
        mapping = self.state.current_mapping
        if mapping is None:
            return None
        order = self.state.current_key_order
        index = self.state.current_key_index
        while index + 1 < len(order):
            index += 1
            slot = order[index]
            if self.key_runtime.is_cooling(mapping.provider, slot):
                continue
            self.state.current_key_index = index
            self.state.current_key = slot
            self.state.last_selected_key_id = slot.id
            self.state.last_selected_key_label = slot.label
            if self.state.attempts:
                self.state.attempts[-1].key_id = slot.id
                self.state.attempts[-1].key_label = slot.label
            return self._current_result(slot)
        return None

    def record_key_failure(
        self,
        error: Exception | None = None,
        status_code: int | None = None,
    ) -> float:
        """Cool the current key after a key-level failure, without touching the mapping breaker."""
        mapping = self.state.current_mapping
        slot = self.state.current_key
        if mapping is None or slot is None:
            return 0.0
        status = status_code if status_code is not None else getattr(error, "status_code", None)
        retry_after = None
        original = getattr(error, "original_error", None)
        if isinstance(original, dict):
            retry_after = original.get("retry_after")
        ttl = self.key_runtime.record_failure(
            mapping.provider, slot, status, retry_after=retry_after
        )
        entry: dict[str, Any] = {
            "provider": mapping.provider,
            "key_id": slot.id,
            "key_label": slot.label,
            "status_code": status,
            "error_message": str(error) if error is not None else None,
            "cooldown_seconds": round(ttl, 1),
        }
        error_type = getattr(error, "error_type", None)
        if error_type:
            entry["error_type"] = error_type
        self.state.key_attempts.append(entry)
        logger.info(
            f"Provider key {slot.id if slot.id is not None else 'legacy'} failed for "
            f"'{mapping.provider}' (status={status}); cooled for {ttl:.0f}s"
        )
        return ttl

    def should_retry(
        self,
        error: Exception | None = None,
        status_code: int | None = None,
    ) -> bool:
        """Whether to retry with another provider.

        Any error is eligible while another mapping remains; classification
        only detects role rejections (developer->system or system->developer)
        and enriches the log, because upstreams often return misleading
        generic statuses.
        """
        if self.state.exhausted:
            return False

        error_category = classify_error(error, status_code)

        # A role rejection is handled on the same provider first: normalize and
        # retry before spending a fallback.
        if error_category == ErrorCategory.ROLE_ERROR and not self.state.role_transformed:
            logger.info("Unsupported role detected, will retry with role transformation")
            return True

        if self._at_attempt_cap():
            return False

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

    def _at_attempt_cap(self) -> bool:
        """Whether the fallback-attempt cap is reached, marking the selector exhausted."""
        if self.state.attempt_count < self.max_fallback_attempts:
            return False
        logger.warning(f"Max fallback attempts ({self.max_fallback_attempts}) reached for model")
        self.state.exhausted = True
        return True

    def _has_available_candidate(self) -> bool:
        """Whether another provider mapping can still be tried.

        Mirrors the filter in ``select_next_provider`` so the retry decision
        agrees with the selection that follows it. Read-only: checking for a
        candidate must not acquire its HALF_OPEN probe.
        """
        for group in enumerate_provider_mapping_groups(self.model_config):
            for provider, key in group:
                if self._candidate_available(key, provider):
                    return True
        return False

    def record_last_failure(self, status_code: int | None = None) -> None:
        """Record a failure for the last selected provider in the circuit breaker.

        The breaker-exemption rule (request-rejection statuses) lives in
        ``core.errors.classification`` beside the retry classifications.
        """
        attempt = self.state.attempts[-1] if self.state.attempts else None
        if attempt is not None:
            attempt.success = False
            attempt.status_code = status_code
        if not counts_toward_circuit_breaker(status_code):
            return
        if is_key_level_status(status_code):
            # A single credential's failure must not open the mapping breaker; it
            # cools that key only, leaving sibling keys usable.
            mapping = self.state.current_mapping
            slot = self.state.current_key
            if (
                mapping is not None
                and slot is not None
                and not self.key_runtime.is_cooling(mapping.provider, slot)
            ):
                self.key_runtime.record_failure(mapping.provider, slot, status_code)
            return
        if self.circuit_breaker is not None and self.state.last_selected_key is not None:
            self.circuit_breaker.record_failure(self.state.last_selected_key)

    def record_last_latency(
        self,
        duration_ms: float | None,
        kind: LatencyKind = DEFAULT_LATENCY_KIND,
    ) -> None:
        """Observe the last selected provider's latency without declaring success.

        Streaming calls this once the first chunk arrives (TTFT) so latency
        ranking stays fresh while the circuit breaker waits for the real stream
        outcome.
        """
        key = self.state.last_selected_key
        if key is None or duration_ms is None or self.stats_store is None:
            return
        self.stats_store.observe(key, duration_ms, kind)

    def record_last_success(
        self,
        duration_ms: float | None = None,
        kind: LatencyKind = DEFAULT_LATENCY_KIND,
    ) -> None:
        """Record a success for the last selected provider and observe its latency."""
        key = self.state.last_selected_key
        if key is None:
            return
        attempt = self.state.attempts[-1] if self.state.attempts else None
        if attempt is not None:
            attempt.success = True
        if self.circuit_breaker is not None:
            self.circuit_breaker.record_success(key)
        self.record_last_latency(duration_ms, kind)

    async def pin_last_selected_provider(self) -> None:
        """Persist the fallback-served mapping as the conversation's sticky pin."""
        key = self.state.last_selected_key
        if key is None or self.strategy is not ProviderSelectionStrategy.SESSION_STICKY:
            return
        if not self.state.sticky_active or key == self.state.sticky_key:
            return
        self.state.sticky_key = key
        await persist_sticky_key(key, self._strategy_context())

    def needs_role_transform(self, error: Exception | None = None) -> bool:
        """Whether the request needs a role transform retry."""
        if self.state.role_transformed:
            return False
        return classify_error(error) == ErrorCategory.ROLE_ERROR

    def mark_role_transformed(self, target_role: RoleName = "system") -> None:
        """Mark that role transformation has been performed."""
        self.state.role_transformed = True
        self.state.role_transform_target = target_role
        self.state.used_provider_keys.clear()
        logger.info(f"Role transformation (target={target_role}) applied, retrying request")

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
    key_runtime: ProviderKeyRuntime,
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
        key_runtime=key_runtime,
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
    "ProviderKeyRuntime",
    "ProviderSelectionResult",
    "ProviderSelector",
    "SelectionState",
    "classify_error",
    "create_provider_selector",
    "enumerate_provider_mapping_groups",
    "provider_mapping_keys",
]
