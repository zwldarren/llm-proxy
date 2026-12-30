"""Request-context assembly for the unified processing pipeline.

Builds the per-request :class:`RequestContext`: resolves virtual models via
:mod:`llm_proxy.routing.orchestrator`, re-checks per-API-key model restrictions
against the resolved concrete model, and wires the provider selector, response
store, web-search interceptor and per-user tracing registry. Pure FastAPI
dependency providers stay in :mod:`llm_proxy.api.dependencies`, which this
module imports one-directionally to avoid import cycles.
"""

import time
from typing import Any, Protocol

from fastapi import Request

from llm_proxy.api.dependencies import (
    create_adapter_for_provider,
    extract_session_id,
    extract_trace_id,
    extract_user_id,
    get_config_manager,
)
from llm_proxy.api.middleware.model_restriction import check_model_restriction
from llm_proxy.core.conversation_key import sticky_conversation_key
from llm_proxy.core.exceptions import (
    AuthenticationFailedError,
    ModelNotFoundError,
    ValidationError,
)
from llm_proxy.core.processing import RequestContext
from llm_proxy.core.provider_stats import KIND_TOTAL, KIND_TTFT
from llm_proxy.core.request_facts import facts_for, get_request_identity
from llm_proxy.core.request_type import RequestType
from llm_proxy.core.request_utils import peer_is_trusted_proxy
from llm_proxy.observability.logger import get_logger
from llm_proxy.routing.orchestrator import orchestrate_smart_routing
from llm_proxy.services import runtime_services

logger = get_logger(__name__)


def _peer_is_trusted_proxy(request: Request) -> bool:
    """Thin wrapper over :func:`peer_is_trusted_proxy`, for call-site readability."""
    return peer_is_trusted_proxy(request)


class HasModel(Protocol):
    """Protocol for objects that have a model attribute."""

    model: str


def _get_model(request: Any) -> str:
    if isinstance(request, dict):
        return request.get("model", "")
    return getattr(request, "model", "")


def _prompt_excerpt(request: Any, event_context: Any) -> str:
    """Latest user-turn text for the async auditor, preferring raw wire messages."""
    from llm_proxy.routing.message_extract import (
        extract_messages_for_routing,
        message_text,
    )

    body = getattr(event_context, "request_body", None)
    raw_messages = body.get("messages") if isinstance(body, dict) else None
    candidates: list[Any] = raw_messages if isinstance(raw_messages, list) else []
    for item in reversed(candidates):
        if isinstance(item, dict) and item.get("role") == "user":
            text = message_text(item).strip()
            if text:
                return text
    for item in reversed(extract_messages_for_routing(request)):
        if item.get("role") == "user":
            text = message_text(item).strip()
            if text:
                return text
    return ""


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            block["text"]
            for block in content
            if isinstance(block, dict) and isinstance(block.get("text"), str)
        )
    return ""


def _response_excerpt(event_context: Any) -> str:
    """Best-effort assistant text from captured response shapes (never raises)."""
    direct = getattr(event_context, "response_text", None)
    if isinstance(direct, str) and direct.strip():
        return direct
    for body in (
        getattr(event_context, "assembled_response_body", None),
        getattr(event_context, "response_body", None),
    ):
        if not isinstance(body, dict):
            continue
        choices = body.get("choices")
        if isinstance(choices, list):
            parts = []
            for choice in choices:
                if not isinstance(choice, dict):
                    continue
                message = (
                    choice.get("message") if isinstance(choice.get("message"), dict) else choice
                )
                text = _content_text(message.get("content"))
                if text:
                    parts.append(text)
            if parts:
                return "\n".join(parts)
        content = _content_text(body.get("content"))
        if content:
            return content
    return ""


def _optional_number(value: Any) -> float | None:
    """Return ``value`` as a float, or None when it is not a real number.

    Booleans are excluded deliberately (they are ints in Python), and None means
    "not reported", which is not the same fact as 0.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _log_judge_call(
    req: Request,
    decision: Any,
    *,
    request_id: str,
    requested_model: str | None,
    session_id: str | None,
) -> None:
    """Record a routing judge consultation as its own log row and usage record.

    The call was made and billed while routing ran, so its record must not depend
    on the parent request succeeding; the judge's spend stays out of that request's
    own cost (ADR-0018). A consultation without a provider never reached an
    upstream: nothing was billed.
    """
    judge = getattr(decision, "judge", None)
    if not isinstance(judge, dict) or not judge.get("provider"):
        return

    from llm_proxy.core.request_utils import get_client_ip
    from llm_proxy.observability.log_intake import InternalCallLogEntry, record_internal_call

    input_tokens = _optional_number(judge.get("input_tokens"))
    output_tokens = _optional_number(judge.get("output_tokens"))
    total_tokens = (
        int((input_tokens or 0.0) + (output_tokens or 0.0))
        if input_tokens is not None or output_tokens is not None
        else None
    )
    latency_ms = _optional_number(judge.get("latency_ms"))
    started_at = _optional_number(judge.get("started_at"))

    identity = get_request_identity(req)
    entry = InternalCallLogEntry(
        # Deterministic child id: the same parent can never write two judge rows.
        request_id=f"{request_id}:judge",
        timestamp=started_at if started_at is not None else time.time(),
        model=str(judge.get("model") or ""),
        provider=judge["provider"],
        provider_model_name=judge.get("provider_model_name"),
        # A billed HTTP call is a success even when the verdict abstains; only a
        # call that never came back (deadline, transport error) has no status.
        status_code=200 if judge.get("error") is None else None,
        response_time_ms=int(latency_ms) if latency_ms is not None else None,
        prompt_tokens=int(input_tokens) if input_tokens is not None else None,
        completion_tokens=int(output_tokens) if output_tokens is not None else None,
        total_tokens=total_tokens,
        cost_usd=_optional_number(judge.get("cost")),
        error_message=judge.get("error"),
        log_metadata={
            "internal_call": "routing_judge",
            "parent_request_id": request_id,
            "requested_model": requested_model,
            "resolved_model": getattr(decision, "model", None),
            "conversation_key": getattr(decision, "conversation_key", None),
            "judge": dict(judge),
        },
    )
    try:
        record_internal_call(
            entry,
            user_id=identity.user_id,
            user_identity=identity.user,
            api_key_name=identity.api_key_name,
            auth_method=identity.auth_method,
            session_id=session_id,
            client_ip=get_client_ip(req),
            user_agent=req.headers.get("user-agent"),
        )
    except Exception:  # noqa: BLE001 - accounting must never fail the request
        logger.warning("Failed to record routing judge call", exc_info=True)


async def _build_request_context(
    request: Any,
    req: Request,
    request_type: RequestType | None = None,
    protocol_name: str | None = None,
) -> RequestContext:
    from llm_proxy.core.processing.base import ServiceDependencies
    from llm_proxy.core.provider_selector import create_provider_selector
    from llm_proxy.protocols.openresponses.store import ResponseStore

    model_name = _get_model(request)
    config_manager = get_config_manager(req)
    config = await config_manager.get_config()

    peer_trusted = _peer_is_trusted_proxy(req)
    session_id = extract_session_id(req) if peer_trusted else None
    services = runtime_services(req)
    redis = services.redis_client()

    # The request id must exist before routing: a judge call made during routing
    # is logged as its own row and must name the request it belongs to. The logging
    # middleware normally mints it outside every auth gate.
    facts = facts_for(req)
    request_id = facts.request_id
    facts.session_id = session_id

    from llm_proxy.providers.session_headers import get_client_upstream_session_id

    header_session_id = get_client_upstream_session_id()

    routing_decision = None
    requested_model = None
    routing_result = await orchestrate_smart_routing(
        model_name=model_name,
        request=request,
        request_type=request_type,
        config=config,
        config_manager=config_manager,
        services=services,
        request_id=request_id,
        session_id=session_id,
        redis=redis,
        header_session_id=header_session_id,
        allowed_models=facts.allowed_models,
    )
    if routing_result is not None:
        routing_decision = routing_result.routing_decision
        requested_model = routing_result.requested_model
        model_name = routing_result.resolved_model

        # Record the judge call before any later failure can discard it.
        _log_judge_call(
            req,
            routing_decision,
            request_id=request_id,
            requested_model=requested_model,
            session_id=session_id,
        )

        # The middleware only validates the virtual model name the client asked for,
        # so the per-API-key restriction is re-checked against the resolved model.
        allowed_models: list[str] | None = facts.allowed_models
        if isinstance(allowed_models, list):
            api_key_name: str = get_request_identity(req).api_key_name or "unknown"
            is_allowed, error_msg = check_model_restriction(
                api_key_name,
                allowed_models,
                model_name,
            )
            if not is_allowed:
                raise AuthenticationFailedError(
                    message=error_msg or "Model not allowed",
                    code="forbidden",
                    status_code=403,
                )
    model_config = await config_manager.get_model_config(model_name)

    if model_config is None:
        raise ModelNotFoundError(model_name)

    # System One and Decisions are evaluation endpoints, not chat: only models
    # marked ``supports_systemone`` may serve them, otherwise a chat model would
    # resolve to an adapter that does not implement the endpoint and fail with an
    # opaque 500 instead of a clear 400.
    if (
        request_type in (RequestType.SYSTEMONE, RequestType.DECISIONS)
        and not model_config.supports_systemone
    ):
        raise ValidationError(
            message=(
                f"Model '{model_name}' is not marked as a decision model "
                "(supports_systemone). Mark it as a decision model in Models "
                f"to serve /v1/{request_type.value}."
            ),
            code="invalid_request_error",
            status_code=400,
        )

    # Rerank is a retrieval capability: only models marked as rerankers may serve
    # /v1/rerank, otherwise the upstream has no rerank route and the client would
    # see an opaque 404/500 instead of a clear 400.
    if request_type is RequestType.RERANK and not model_config.supports_rerank:
        raise ValidationError(
            message=(
                f"Model '{model_name}' is not marked as a reranker model "
                "(supports_rerank). Mark it as a reranker in Models "
                "to serve /v1/rerank."
            ),
            code="invalid_request_error",
            status_code=400,
        )

    # ``get_model_config`` may have refreshed the snapshot when a peer worker added
    # the model (multi-worker deployments); re-read it so the provider configs and
    # selection/retry settings match the resolved model.
    config = await config_manager.get_config()

    circuit_breaker = services.circuit_breaker()

    # The strategy is one global setting (server_config: provider_selection). The
    # conversation key always feeds key-ring affinity (prompt-cache safety); the
    # provider strategy itself only reads it for ``session_sticky``. It prefers the
    # client's own session header (ADR-0052) over a hash of the first user message.
    strategy = config.provider_selection.strategy
    from llm_proxy.routing.message_extract import extract_messages_for_routing

    conv_key = sticky_conversation_key(
        request,
        extract_messages_for_routing(request),
        header_session_id=header_session_id,
        proxy_session_id=session_id,
    )

    orchestrator = create_provider_selector(
        model_config=model_config,
        provider_configs=config.provider_configs,
        max_fallback_attempts=config.server_params.max_fallback_attempts,
        default_max_retries=config.server_params.max_retries,
        circuit_breaker=circuit_breaker,
        strategy=strategy,
        model_name=model_name,
        conversation_key=conv_key,
        redis=redis,
        stats_store=services.provider_stats(),
        key_runtime=services.provider_keys(),
        # A balanced comparison needs like with like: a streamed request is judged
        # by time to first token, everything else by total duration.
        latency_kind=KIND_TTFT if getattr(request, "stream", False) else KIND_TOTAL,
    )
    # Resolve async per-request selection inputs (the session_sticky provider
    # mapping) before the pipeline starts; a no-op for other strategies.
    await orchestrator.prepare()

    trace_id = extract_trace_id(req) if peer_trusted else None
    user_id = extract_user_id(req)

    response_store: ResponseStore | None = None
    if redis is not None:
        response_store = ResponseStore(redis_client=redis)

    ctx = RequestContext(
        orchestrator=orchestrator,
        services=ServiceDependencies(
            adapter_factory=lambda r, s: create_adapter_for_provider(r, s),
            config_manager=config_manager,
        ),
        process_request=None,
        process_response=None,
        trace_id=trace_id,
        session_id=session_id,
        user_id=user_id,
        response_store=response_store,
        verbose_routing_logs=getattr(
            getattr(config.server_params, "logging", None), "verbose_routing_logs", False
        ),
        logging_config=config.server_params.logging,
    )

    if routing_decision is not None:
        ctx.routing_decision = routing_decision
        # Post-request EWMA observation lives in the routing package, wired here as
        # a callback so core never imports routing. The process-lifetime store is
        # captured now: its warm cache is what feeds this request's outcome back
        # into the next selection.
        from llm_proxy.routing.model_experience import (
            ModelExperienceStore,
            observe_model_experience,
        )

        experience_store = services.experience_store() or ModelExperienceStore()
        provider_stats = services.provider_stats()

        async def _observe_completion(event_context: Any, success: bool) -> None:
            state = orchestrator.state
            mapping_key = state.last_selected_key or state.current_mapping_key
            await observe_model_experience(
                experience_store,
                event_context,
                ctx,
                success=success,
                stats_store=provider_stats,
                mapping_key=mapping_key,
            )

            decision = getattr(ctx, "routing_decision", None) or routing_decision
            if decision is None:
                return
            auditor_cfg = getattr(getattr(config, "smart_routing", None), "async_auditor", None)
            disconnected = bool(
                facts_for(req).client_disconnected
                or getattr(event_context, "client_disconnected", False)
            )
            if not disconnected and not (
                success and auditor_cfg is not None and auditor_cfg.is_configured
            ):
                return

            from llm_proxy.routing.implicit_feedback import record_client_abort

            try:
                if disconnected:
                    record_client_abort(
                        getattr(decision, "conversation_key", None),
                        getattr(decision, "model", None),
                        tracker=services.implicit_feedback_tracker(),
                    )
                    return
                from llm_proxy.routing.async_auditor import schedule_async_audit

                guardrail_notes = getattr(decision, "guardrail_notes", None) or ()
                implicit_anomaly = any(
                    isinstance(note, str)
                    and note.startswith("implicit-feedback:")
                    and not note.endswith(("clean-verification", "error-to-clean-verification"))
                    for note in guardrail_notes
                )
                schedule_async_audit(
                    config=config,
                    decision=decision,
                    prompt=_prompt_excerpt(request, event_context),
                    response_text=_response_excerpt(event_context),
                    services=services,
                    implicit_anomaly=implicit_anomaly,
                )
            except Exception as exc:  # noqa: BLE001 - post-response signals fail open
                logger.debug(f"Post-completion routing feedback skipped: {exc}")

        ctx.on_request_completed = _observe_completion
    if requested_model is not None:
        ctx.requested_model = requested_model
        # Preserve the user-facing virtual model so early-failure error logs record
        # it even before ProviderSelectionStage.
        facts.model = requested_model

    # The interceptor is process-local: resolve it from the runtime against the
    # snapshot fetched above, since a reload listener may still be swapping it and
    # the runtime rebuilds under its own lock.
    from llm_proxy.web_search.runtime import ensure_web_search_interceptor

    web_search_interceptor = await ensure_web_search_interceptor(
        req.app, config.server_params.web_search
    )
    if web_search_interceptor is not None:
        ctx.web_search_interceptor = web_search_interceptor
        if hasattr(request, "tools") and request.tools:
            from llm_proxy.web_search.interceptor import WebSearchInterceptor

            if isinstance(web_search_interceptor, WebSearchInterceptor):
                ctx.web_search_tool_config = web_search_interceptor.extract_web_search_tool_config(
                    request.tools
                )

    # A user with a personal tracing config gets a dedicated registry (their
    # backends plus the shared internal handlers). Without one the request uses the
    # global registry, so it is never traced by another user's Langfuse.
    owner_user_id = get_request_identity(req).user_id
    if owner_user_id is not None:
        from llm_proxy.observability.user_tracing import get_user_tracing_manager

        user_registry = await get_user_tracing_manager().get_registry(owner_user_id)
        if user_registry is not None:
            ctx.tracing_registry = user_registry

    if request_type:
        ctx.request_type = request_type
    if protocol_name:
        ctx.protocol_name = protocol_name
    return ctx


async def build_embeddings_request_context(
    request: HasModel,
    req: Request,
) -> RequestContext:
    return await _build_request_context(request, req, request_type=RequestType.EMBEDDING)


async def build_rerank_request_context(
    request: HasModel,
    req: Request,
) -> RequestContext:
    return await _build_request_context(request, req, request_type=RequestType.RERANK)


async def build_images_request_context(
    request: HasModel,
    req: Request,
    *,
    request_type: RequestType = RequestType.IMAGE_GENERATION,
) -> RequestContext:
    return await _build_request_context(request, req, request_type=request_type)


async def build_speech_request_context(
    request: HasModel,
    req: Request,
) -> RequestContext:
    return await _build_request_context(
        request, req, request_type=RequestType.SPEECH, protocol_name="speech"
    )


async def build_transcription_request_context(
    request: HasModel,
    req: Request,
) -> RequestContext:
    return await _build_request_context(
        request, req, request_type=RequestType.TRANSCRIPTION, protocol_name="transcription"
    )


async def build_translation_request_context(
    request: HasModel,
    req: Request,
) -> RequestContext:
    return await _build_request_context(
        request, req, request_type=RequestType.TRANSLATION, protocol_name="translation"
    )


async def build_systemone_request_context(
    request: HasModel,
    req: Request,
) -> RequestContext:
    return await _build_request_context(
        request, req, request_type=RequestType.SYSTEMONE, protocol_name="systemone"
    )


async def build_decisions_request_context(
    request: HasModel,
    req: Request,
) -> RequestContext:
    return await _build_request_context(
        request, req, request_type=RequestType.DECISIONS, protocol_name="openai_decisions"
    )


async def build_request_context(
    request: HasModel,
    req: Request,
    protocol_name: str | None = None,
) -> RequestContext:
    return await _build_request_context(
        request, req, request_type=RequestType.CHAT, protocol_name=protocol_name
    )
