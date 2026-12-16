"""Mutable selection state, extracted from ``ProviderSelector``."""

from dataclasses import dataclass, field
from typing import Any

from llm_proxy.core.attempt_tracker import ProviderAttempt
from llm_proxy.core.exceptions import ProviderError
from llm_proxy.models.conversation import RoleName


@dataclass
class SelectionState:
    """Mutable state for a single provider selection session.

    Tracks which providers were tried, exhaustion, timing and error history.
    ``sticky_key`` is the pinned provider for the ``session_sticky`` strategy,
    resolved once per request from Redis; ``last_selected_key`` is what the
    circuit breaker attributes failures/successes to. NOT thread-safe: each
    concurrent request needs its own instance.
    """

    used_provider_keys: set[str] = field(default_factory=set)
    exhausted: bool = False
    attempts: list[ProviderAttempt] = field(default_factory=list)
    last_error: ProviderError | None = None
    stream_started: bool = False
    role_transformed: bool = False
    #: Target role applied by the role transform (``system`` or ``developer``),
    #: so a fallback re-parse reapplies the same one.
    role_transform_target: RoleName | None = None
    start_time: float | None = None
    last_selected_key: str | None = None
    sticky_key: str | None = None
    # True when prepare() resolved this request's sticky pin; a single-candidate
    # group skips Redis, so a successful request must not start writing pins.
    sticky_active: bool = False
    # Current provider mapping and its per-request key ring ordering.
    current_mapping: Any | None = None
    current_provider_config: Any | None = None
    current_provider_model_name: str | None = None
    current_mapping_key: str | None = None
    current_parameter_overrides: dict[str, Any] = field(default_factory=dict)
    current_max_retries: int = 0
    current_key_slots: tuple[Any, ...] = ()
    current_key_order: list[Any] = field(default_factory=list)
    current_key_index: int = -1
    current_key: Any | None = None
    last_selected_key_id: int | None = None
    last_selected_key_label: str | None = None
    #: Key-level failover attempts recorded separately from provider fallback count.
    key_attempts: list[dict[str, Any]] = field(default_factory=list)

    @property
    def attempt_count(self) -> int:
        return len(self.attempts)


__all__ = ["SelectionState"]
