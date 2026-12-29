"""Smart-routing orchestration: virtual-model resolution with conversation
continuity for ``auto``/``fast``/``best``.

The conversation key is computed even without Redis: outcome measurement must
not depend on the continuity cache being available (ADR-0018). The per-API-key
model-restriction re-check stays in ``llm_proxy.api.context`` so this module
never depends on ``llm_proxy.api``.
"""

import asyncio
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from llm_proxy.config.manager import DatabaseConfigManager
from llm_proxy.config.types.main import ProxyConfig
from llm_proxy.core.conversation_key import sticky_conversation_key
from llm_proxy.core.exceptions import ConfigurationError
from llm_proxy.core.request_type import RequestType
from llm_proxy.routing.config import routing_mode_from_model
from llm_proxy.routing.implicit_feedback import record_implicit_feedback
from llm_proxy.routing.message_extract import extract_messages_for_routing
from llm_proxy.routing.resolver import resolve_virtual_model
from llm_proxy.routing.types import RoutingDecision
from llm_proxy.services import RuntimeServices

logger = logging.getLogger("llm-proxy.routing.orchestrator")

_SESSION_TTL_SECONDS = 1800
_SESSION_CACHE_MAX_ENTRIES = 4096


class ConversationSessionCache:
    """Bounded process-local conversation continuity cache.

    Maps ``conversation key -> (model, monotonic expiry)``; owned by
    ``RuntimeServices.routing_session_cache()`` so the router and cascade share
    one instance and tests can isolate state per app.
    """

    def __init__(
        self,
        *,
        ttl_seconds: float = _SESSION_TTL_SECONDS,
        max_entries: int = _SESSION_CACHE_MAX_ENTRIES,
    ) -> None:
        self._entries: OrderedDict[str, tuple[str, float]] = OrderedDict()
        self._ttl_seconds = float(ttl_seconds)
        self._max_entries = max(1, int(max_entries))

    def get(self, key: str | None) -> str | None:
        if not key:
            return None
        entry = self._entries.get(key)
        if entry is None:
            return None
        model, expires_at = entry
        if expires_at <= time.monotonic():
            self._entries.pop(key, None)
            return None
        self._entries.move_to_end(key)
        return model

    def put(self, key: str, model: str) -> None:
        self._entries[key] = (model, time.monotonic() + self._ttl_seconds)
        self._entries.move_to_end(key)
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


@dataclass
class SmartRoutingResult:
    resolved_model: str
    routing_decision: RoutingDecision
    requested_model: str


def conversation_session_key(conversation_key: str | None) -> str | None:
    """Redis/process-cache key that pins a conversation's previous model."""
    return f"routing:conv:{conversation_key}:last_model" if conversation_key else None


def remember_session_model(
    conversation_key: str | None,
    model: str,
    *,
    services: RuntimeServices,
    redis: Any | None = None,
) -> None:
    """Point conversation stickiness at *model* (e.g. after cascade escalation)."""
    key = conversation_session_key(conversation_key)
    if key is None or not isinstance(model, str) or not model:
        return
    services.routing_session_cache().put(key, model)
    if redis is not None:
        _spawn_session_write(services, redis, key, model)


def _spawn_session_write(services: RuntimeServices, redis: Any, key: str, model: str) -> None:
    async def _write() -> None:
        try:
            await redis.setex(key, _SESSION_TTL_SECONDS, model)
        except Exception as exc:  # noqa: BLE001 - continuity cache degrades open
            logger.warning(
                "Redis conversation-continuity persist failed for key %s: %s",
                key,
                exc,
            )

    tasks = services.background_tasks()
    task = asyncio.create_task(_write())
    tasks.add(task)
    task.add_done_callback(tasks.discard)


async def orchestrate_smart_routing(
    *,
    model_name: str,
    request: Any,
    request_type: RequestType | None,
    config: ProxyConfig,
    config_manager: DatabaseConfigManager,
    services: RuntimeServices,
    request_id: str | None,
    session_id: str | None,
    redis: Any | None,
    header_session_id: str | None = None,
    allowed_models: list[str] | None = None,
) -> SmartRoutingResult | None:
    """Resolve a virtual model request to a concrete model.

    Returns ``None`` when ``model_name`` is not a virtual model. Raises
    :class:`ConfigurationError` when smart routing is disabled or a non-chat
    request targets a virtual model.
    """
    routing_mode = routing_mode_from_model(model_name)
    if routing_mode is None:
        return None

    smart_cfg = await config_manager.get_smart_routing_config()
    if not smart_cfg.enabled:
        raise ConfigurationError(
            f"Smart routing is disabled; '{model_name}' is a virtual model. "
            "Enable smart routing in the admin UI or request a concrete model."
        )
    if request_type != RequestType.CHAT:
        raise ConfigurationError(f"Virtual model '{model_name}' only supports chat completions.")

    messages = extract_messages_for_routing(request)

    # Match provider selection's conversation handle (ADR-0054) so client
    # session headers survive history compaction and keep model continuity.
    conv_key = sticky_conversation_key(
        request,
        messages,
        header_session_id=header_session_id,
        proxy_session_id=session_id,
    )
    session_cache = services.routing_session_cache()
    session_key = conversation_session_key(conv_key)
    previous_model: str | None = session_cache.get(session_key)
    if redis is not None and session_key:
        try:
            prev = await redis.get(session_key)
            if prev:
                previous_model = prev.decode("utf-8") if isinstance(prev, bytes) else prev
                session_cache.put(session_key, previous_model)
        except Exception as exc:
            # Degrade gracefully to the local cache, leaving a diagnostic trace.
            logger.warning(
                "Redis conversation-continuity lookup failed for key %s: %s",
                conv_key,
                exc,
            )

    # Resolution itself is I/O-free apart from the judge: the experience store
    # is process-lifetime (``RuntimeServices.experience_store``) and persists
    # through its own completion-time session.
    routing_decision = await resolve_virtual_model(
        mode=routing_mode,
        messages=messages,
        request=request,
        config=config,
        config_manager=config_manager,
        services=services,
        request_id=request_id,
        mode_weights=smart_cfg.mode_weights,
        previous_model=previous_model,
        conversation_key=conv_key,
        allowed_models=allowed_models,
    )

    experience_store = services.experience_store()
    reasons = (
        record_implicit_feedback(
            routing_decision,
            messages,
            experience_store,
            requested_model=model_name,
            config=config,
            tracker=services.implicit_feedback_tracker(),
        )
        if experience_store is not None
        else []
    )
    if reasons:
        routing_decision.guardrail_notes.extend(f"implicit-feedback:{r}" for r in reasons)

    if session_key:
        remember_session_model(conv_key, routing_decision.model, services=services, redis=redis)

    return SmartRoutingResult(
        resolved_model=routing_decision.model,
        routing_decision=routing_decision,
        requested_model=model_name,
    )
