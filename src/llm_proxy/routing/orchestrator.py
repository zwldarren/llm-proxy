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
from dataclasses import dataclass
from typing import Any

from llm_proxy.config.manager import DatabaseConfigManager
from llm_proxy.config.types.main import ProxyConfig
from llm_proxy.core.conversation_key import sticky_conversation_key
from llm_proxy.core.exceptions import ConfigurationError
from llm_proxy.core.request_type import RequestType
from llm_proxy.routing.config import routing_mode_from_model
from llm_proxy.routing.implicit_feedback import record_implicit_feedback
from llm_proxy.routing.message_extract import extract_messages_for_routing, message_text
from llm_proxy.routing.resolver import resolve_virtual_model
from llm_proxy.routing.session_state import ConversationSessionCache, SessionRoutingState
from llm_proxy.routing.types import RoutingDecision, Tier
from llm_proxy.services import RuntimeServices

logger = logging.getLogger("llm-proxy.routing.orchestrator")

_SESSION_TTL_SECONDS = 1800

__all__ = [
    "ConversationSessionCache",
    "SessionRoutingState",
    "SmartRoutingResult",
    "conversation_session_key",
    "orchestrate_smart_routing",
    "remember_session_model",
]


def _latest_user_text(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if isinstance(message, dict) and message.get("role") == "user":
            text = message_text(message).strip()
            if text:
                return text[:4000]
    return ""


def _next_session_state(
    prior: SessionRoutingState | None,
    decision: RoutingDecision,
    messages: list[dict[str, Any]],
) -> SessionRoutingState:
    base = prior if prior is not None else SessionRoutingState()
    votes = decision.signal_votes if isinstance(decision.signal_votes, dict) else {}
    task_type = votes.get("task_type") or decision.task_type or base.task_type
    raw_probs = votes.get("task_probs")
    task_probs = (
        {str(k): float(v) for k, v in raw_probs.items() if isinstance(v, int | float)}
        if isinstance(raw_probs, dict)
        else base.task_probs
    )
    base_tier = decision.tier if isinstance(decision.tier, Tier) else base.base_tier
    escalation_prob = (
        decision.escalation_prob
        if decision.escalation_prob is not None
        else votes.get("escalation_prob", base.escalation_prob)
    )
    consulted = decision.judge is not None
    return SessionRoutingState(
        model=decision.model,
        task_type=task_type if isinstance(task_type, str) else None,
        task_probs=task_probs,
        base_tier=base_tier,
        escalation_prob=(
            float(escalation_prob) if isinstance(escalation_prob, int | float) else None
        ),
        judge_calls=base.judge_calls + (1 if consulted else 0),
        last_judge_step=base.step_count if consulted else base.last_judge_step,
        step_count=base.step_count + 1,
        last_user_text=_latest_user_text(messages) or base.last_user_text,
        updated_at=time.time(),
    )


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
    session_state = session_cache.get_state(session_key)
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
        session_state=session_state,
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
        session_cache.put_state(
            session_key,
            _next_session_state(session_state, routing_decision, messages),
        )
        remember_session_model(conv_key, routing_decision.model, services=services, redis=redis)

    return SmartRoutingResult(
        resolved_model=routing_decision.model,
        routing_decision=routing_decision,
        requested_model=model_name,
    )
