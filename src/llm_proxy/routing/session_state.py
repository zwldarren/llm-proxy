"""Process-local per-conversation routing state shared by the router and cascade.

Keeps model stickiness and the last System One judge verdict (task type,
probabilities, tier and escalation prior) alive across skipped judge turns.
``ConversationSessionCache`` also backs ``routing_session_cache()`` on
``RuntimeServices``; ``orchestrator`` re-exports it for legacy imports.
"""

import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Any

from llm_proxy.routing.types import Tier

_SESSION_TTL_SECONDS = 1800
_SESSION_CACHE_MAX_ENTRIES = 4096


@dataclass
class SessionRoutingState:
    """Latest known routing verdict and judge budget counters for one session."""

    model: str | None = None
    task_type: str | None = None
    task_probs: dict[str, float] | None = None
    base_tier: Tier | None = None
    escalation_prob: float | None = None
    judge_calls: int = 0
    #: Zero-based index of the last judged turn; -1 means never judged.
    last_judge_step: int = -1
    #: Number of completed routing turns in this session.
    step_count: int = 0
    last_user_text: str = ""
    updated_at: float = 0.0


@dataclass
class _CacheEntry:
    model: str | None
    state: SessionRoutingState | None
    expires_at: float


def _copy_state(state: SessionRoutingState) -> SessionRoutingState:
    probs = dict(state.task_probs) if state.task_probs is not None else None
    return replace(state, task_probs=probs)


class ConversationSessionCache:
    """Bounded process-local conversation continuity cache.

    Owned by ``RuntimeServices.routing_session_cache()`` so the router and
    cascade share one instance. ``get``/``put`` track the last model; state
    methods track the richer per-session verdict without losing either view.
    """

    def __init__(
        self,
        *,
        ttl_seconds: float = _SESSION_TTL_SECONDS,
        max_entries: int = _SESSION_CACHE_MAX_ENTRIES,
    ) -> None:
        self._entries: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._ttl_seconds = float(ttl_seconds)
        self._max_entries = max(1, int(max_entries))

    def _live_entry(self, key: str | None) -> _CacheEntry | None:
        if not key:
            return None
        entry = self._entries.get(key)
        if entry is None:
            return None
        if entry.expires_at <= time.monotonic():
            self._entries.pop(key, None)
            return None
        self._entries.move_to_end(key)
        return entry

    def _store(
        self,
        key: str,
        model: str | None,
        state: SessionRoutingState | None,
    ) -> None:
        self._entries[key] = _CacheEntry(
            model=model,
            state=state,
            expires_at=time.monotonic() + self._ttl_seconds,
        )
        self._entries.move_to_end(key)
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)

    def get(self, key: str | None) -> str | None:
        entry = self._live_entry(key)
        return entry.model if entry is not None else None

    def put(self, key: str, model: str) -> None:
        entry = self._live_entry(key)
        state = entry.state if entry is not None else None
        if state is not None:
            state.model = model
        self._store(key, model, state)

    def get_state(self, key: str | None) -> SessionRoutingState | None:
        entry = self._live_entry(key)
        if entry is None or entry.state is None:
            return None
        return _copy_state(entry.state)

    def put_state(self, key: str, state: SessionRoutingState) -> None:
        entry = self._live_entry(key)
        stored = _copy_state(state)
        if stored.updated_at <= 0:
            stored.updated_at = time.time()
        model = stored.model if stored.model is not None else (entry.model if entry else None)
        stored.model = model
        self._store(key, model, stored)

    def update_state(
        self,
        key: str | None,
        state: SessionRoutingState | None = None,
        **changes: Any,
    ) -> SessionRoutingState | None:
        if not key:
            return None
        base = state if state is not None else (self.get_state(key) or SessionRoutingState())
        updated = replace(base, **changes, updated_at=time.time())
        self.put_state(key, updated)
        return self.get_state(key)

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)
