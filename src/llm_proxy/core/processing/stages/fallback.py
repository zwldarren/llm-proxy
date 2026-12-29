"""Shared fallback plumbing for provider retry logic.

Used by both the non-streaming execution path and the streaming path so that
retry classification, role-transform detection, failure recording and provider
swapping behave identically across both. It lives inside ``stages`` so it can
import ``stages.composition`` at module level without an import cycle (ADR-0008).
"""

from contextlib import AsyncExitStack, suppress
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from fastapi import Request

from llm_proxy.core.errors.classification import is_key_level_status
from llm_proxy.core.exceptions import LLMProxyError, ProviderError
from llm_proxy.core.processing.stages.composition import rerun_per_provider_stages
from llm_proxy.core.processing.stages.parameter_override import merge_routing_effort_override
from llm_proxy.core.request_facts import facts_for
from llm_proxy.observability.event_context import EventContext
from llm_proxy.observability.logger import get_logger

if TYPE_CHECKING:
    from llm_proxy.core.adapter import BaseAdapter
    from llm_proxy.core.processing.base import RequestContext
    from llm_proxy.core.processing.stages.parameter_override import ParameterOverrideService
    from llm_proxy.core.provider_selector import ProviderSelector
    from llm_proxy.models import InternalRequest

logger = get_logger(__name__)


class FallbackAction(StrEnum):
    ABORT = "abort"
    RETRY_ROLE_TRANSFORM = "retry_role_transform"
    RETRY_NEXT_PROVIDER = "retry_next_provider"
    RETRY_NEXT_KEY = "retry_next_key"


@dataclass
class FallbackDecision:
    """Result of :func:`plan_fallback`."""

    action: FallbackAction
    error: ProviderError
    provider_name: str


def plan_fallback(
    error: Exception,
    orchestrator: ProviderSelector,
    provider_name: str,
) -> FallbackDecision:
    """Classify an error and decide the unified fallback action.

    Raw exceptions are wrapped into a 500 ``ProviderError`` so both paths reason
    about one error type. ``RETRY_ROLE_TRANSFORM`` retries the *same* provider
    with the rejected role normalized (developer->system or system->developer);
    ``RETRY_NEXT_PROVIDER`` falls back to the next priority provider; ``ABORT``
    is terminal.
    """
    if isinstance(error, ProviderError):
        wrapped = error
    else:
        wrapped = ProviderError(
            message=f"Unexpected error from provider: {type(error).__name__}: {error}",
            error_type="api_error",
            status_code=500,
            provider_name=provider_name,
        )

    if is_key_level_status(wrapped.status_code) and orchestrator.has_next_key():
        return FallbackDecision(FallbackAction.RETRY_NEXT_KEY, wrapped, provider_name)
    if not orchestrator.should_retry(error=wrapped, status_code=wrapped.status_code):
        return FallbackDecision(FallbackAction.ABORT, wrapped, provider_name)
    if orchestrator.needs_role_transform(wrapped):
        return FallbackDecision(FallbackAction.RETRY_ROLE_TRANSFORM, wrapped, provider_name)
    return FallbackDecision(FallbackAction.RETRY_NEXT_PROVIDER, wrapped, provider_name)


def record_fallback(
    decision: FallbackDecision,
    orchestrator: ProviderSelector,
    event_context: EventContext | None,
    *,
    provider_type: str | None,
) -> None:
    """Record a fallback to a *different* provider.

    Only for ``RETRY_NEXT_PROVIDER``: a same-provider role-transform retry is not
    a fallback and is deliberately not recorded.
    """
    orchestrator.record_last_failure(decision.error.status_code)
    record_fallback_attempt(
        event_context,
        decision.provider_name,
        decision.error,
        status_code=decision.error.status_code,
        provider_type=provider_type,
    )


async def swap_adapters(
    exit_stack: AsyncExitStack,
    old_adapter: BaseAdapter,
    new_adapter: BaseAdapter,
) -> None:
    await old_adapter.close()
    old = exit_stack.pop_all()
    await old.aclose()
    await exit_stack.enter_async_context(new_adapter)


async def execute_key_failover(
    decision: FallbackDecision,
    orchestrator: ProviderSelector,
    *,
    event_context: EventContext | None,
    exit_stack: AsyncExitStack,
    current_adapter: BaseAdapter,
    req: Request,
    unified_request: InternalRequest,
    context: RequestContext,
) -> tuple[BaseAdapter, InternalRequest] | None:
    """Cool the failed key and swap in the next key of the same provider mapping.

    The request body is unchanged (only the credential rotates), so no re-parse
    or per-provider stage rerun is needed; a fresh adapter carries the new key.
    """
    orchestrator.record_key_failure(decision.error, decision.error.status_code)
    selection = orchestrator.select_next_key()
    if selection is None:
        return None
    adapter = await context.adapter_factory(req, selection)
    if event_context is not None:
        adapter.set_retry_recorder(event_context.retry_attempts.append)
        event_context.provider_key_id = selection.api_key_id
        event_context.provider_key_label = selection.api_key_label
    facts_for(req).provider = selection.provider_name
    await swap_adapters(exit_stack, current_adapter, adapter)
    return adapter, unified_request


async def execute_fallback(
    decision: FallbackDecision,
    orchestrator: ProviderSelector,
    *,
    event_context: EventContext | None,
    provider_type: str | None,
    exit_stack: AsyncExitStack,
    current_adapter: BaseAdapter,
    req: Request,
    unified_request: InternalRequest,
    raw_request_data: dict[str, Any],
    context: RequestContext,
    param_override_service: ParameterOverrideService,
    process_request: Any = None,
) -> tuple[BaseAdapter, InternalRequest] | None:
    """Record the failure and swap in the next priority provider.

    ``raw_request_data`` must be the pristine client body
    (``PipelineState.original_raw_data``), never the override-modified copy.

    Returns ``None`` when no further provider is available.
    """
    record_fallback(
        decision,
        orchestrator,
        event_context,
        provider_type=provider_type,
    )
    selection = orchestrator.select_next_provider()
    if selection is None:
        return None
    result = await setup_fallback_provider(
        selection,
        req,
        unified_request,
        raw_request_data,
        context,
        param_override_service,
    )
    if result is None:
        return None
    new_adapter, new_request = result
    await swap_adapters(exit_stack, current_adapter, new_adapter)
    if process_request is not None:
        new_request = await process_request(new_request, new_adapter)
    return new_adapter, new_request


def record_fallback_attempt(
    event_context: EventContext | None,
    provider_name: str,
    error: Exception,
    status_code: int | None = None,
    provider_type: str | None = None,
) -> None:
    if event_context is None:
        return

    error_info: dict[str, Any] = {
        "provider": provider_name,
        "error_message": str(error),
        "status_code": status_code,
    }

    if provider_type is not None:
        error_info["provider_type"] = provider_type

    if isinstance(error, ProviderError):
        error_info["error_type"] = error.error_type
        error_info["provider_error_name"] = error.provider_name

    event_context.fallback_attempts.append(error_info)
    logger.info(
        f"Recorded fallback attempt: provider={provider_name}, "
        f"type={provider_type}, "
        f"error={error_info.get('error_type', type(error).__name__)}"
    )


async def _create_fallback_adapter(
    selection: Any, req: Any, context: RequestContext
) -> BaseAdapter:
    """Create the adapter for a fallback selection and bind it to the context.

    Surfaces the new adapter's same-provider retries into the ``EventContext`` so
    they reach log_metadata and the frontend logs page.
    """
    adapter = await context.adapter_factory(req, selection)
    event_context = context.event_context
    if event_context is not None:
        adapter.set_retry_recorder(event_context.retry_attempts.append)
        event_context.provider = selection.provider_name
        event_context.provider_key_id = getattr(selection, "api_key_id", None)
        event_context.provider_key_label = getattr(selection, "api_key_label", None)
        if selection.provider_model_name:
            event_context.provider_model_name = selection.provider_model_name
    facts_for(req).provider = selection.provider_name
    return adapter


def _rebuild_fallback_request(
    selection: Any,
    req: Any,
    unified_request: InternalRequest,
    raw_request_data: dict[str, Any],
    context: RequestContext,
    param_override_service: ParameterOverrideService,
) -> tuple[dict[str, Any], InternalRequest]:
    """Re-parse the pristine body with this provider's parameter overrides.

    Always re-parses, even with no overrides, so the failed provider's overridden
    values are shed from the request object.
    """
    effective_overrides = merge_routing_effort_override(
        selection.parameter_overrides,
        context.routing_decision,
        raw_request_data,
        protocol_name=getattr(unified_request.metadata, "protocol_name", None),
    )
    new_raw_data, new_request = param_override_service.apply(
        raw_data=raw_request_data,
        unified_request=unified_request,
        parameter_overrides=effective_overrides,
        provider_model_name=selection.provider_model_name,
        request_id=facts_for(req).request_id,
    )
    if context.event_context is not None:
        context.event_context.request_body = new_raw_data
    return new_raw_data, new_request


async def setup_fallback_provider(
    selection: Any,
    req: Any,
    unified_request: InternalRequest,
    raw_request_data: dict[str, Any],
    context: RequestContext,
    param_override_service: ParameterOverrideService,
) -> tuple[BaseAdapter, InternalRequest] | None:
    """Set up a fallback provider after the primary provider fails.

    The request is rebuilt from ``raw_request_data``, which MUST be the pristine
    client body (``PipelineState.original_raw_data``), then the per-provider
    stages re-run on the fresh parse via :func:`rerun_per_provider_stages`.
    Providers whose stage re-run rejects the request (e.g. a proxy-local
    ``previous_response_id`` the upstream cannot resolve) are skipped.

    Returns ``None`` when no viable provider remains.
    """
    # Guard against a selector that re-offers the same mapping: the contract is
    # that it eventually exhausts, and a violation would loop forever whenever
    # the stage re-run keeps rejecting the request.
    seen: set[tuple[Any, Any]] = set()
    while selection is not None:
        selection_key = (
            selection.provider_name,
            getattr(selection, "provider_model_name", None),
        )
        if selection_key in seen:
            logger.error(
                f"Provider selector re-offered {selection_key} during fallback "
                "setup; aborting fallback"
            )
            return None
        seen.add(selection_key)
        adapter = await _create_fallback_adapter(selection, req, context)
        new_raw_data, new_request = _rebuild_fallback_request(
            selection,
            req,
            unified_request,
            raw_request_data,
            context,
            param_override_service,
        )

        try:
            await rerun_per_provider_stages(
                selection, adapter, req, new_request, new_raw_data, context
            )
        except LLMProxyError as e:
            # This provider cannot serve the rebuilt request (e.g. an unresolvable
            # proxy-local previous_response_id on a non-native upstream), so
            # record the attempt and try the next provider instead of aborting.
            logger.info(
                f"Fallback provider {selection.provider_name} rejected the request "
                f"during stage re-run: {e}; trying next provider"
            )
            record_fallback_attempt(
                context.event_context,
                selection.provider_name,
                e,
                status_code=getattr(e, "status_code", None),
                provider_type=adapter.provider_name,
            )
            with suppress(Exception):
                await adapter.close()
            selection = context.orchestrator.select_next_provider()
            continue

        return adapter, new_request

    return None
