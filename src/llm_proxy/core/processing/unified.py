"""Unified request processor for ProtocolEndpoint classes.

Runs an ``InternalRequest`` through a stage pipeline: ProviderSelection ->
ParameterOverride -> the per-provider block from ``stages.composition`` ->
RequestExecution. The composition owner is shared with the fallback re-parse
path; role normalization is applied on-demand during retry.
"""

import asyncio
import time
import uuid
from typing import TYPE_CHECKING, Any, NoReturn

from fastapi import Request, Response

from llm_proxy.config.manager import load_logging_config
from llm_proxy.core.errors import get_error_handler
from llm_proxy.core.errors.protocols import protocol_for_name
from llm_proxy.core.exceptions import (
    ClientDisconnectedError,
    LLMProxyError,
    ValidationError,
)
from llm_proxy.core.processing.base import RequestContext
from llm_proxy.core.processing.stages import (
    ParameterOverrideService,
    ParameterOverrideStage,
    PipelineState,
    ProviderSelectionStage,
    RequestExecutionStage,
)
from llm_proxy.core.processing.stages.composition import create_per_provider_stages
from llm_proxy.core.processing.strategies import ProcessingStrategy, get_strategy
from llm_proxy.core.processing.streaming_processor import StreamingProcessor
from llm_proxy.core.request_facts import facts_for, get_request_identity
from llm_proxy.core.request_type import RequestType
from llm_proxy.core.request_utils import get_client_ip
from llm_proxy.models import InternalRequest
from llm_proxy.observability.event_context import EventContext
from llm_proxy.observability.logger import get_logger
from llm_proxy.observability.observation.policy import ContentPolicy
from llm_proxy.observability.sampling import make_sampling_decision
from llm_proxy.observability.tracing.handlers import get_tracing_registry
from llm_proxy.protocols.registry import get_protocol_serializer
from llm_proxy.streaming.handler import StreamingHandler, StreamingResponseConfig

if TYPE_CHECKING:
    from llm_proxy.protocols.base import ProtocolEndpoint

logger = get_logger(__name__)


def _requested_service_tier(unified_request: InternalRequest) -> str | None:
    """The service tier the client asked this turn to be served at.

    Billing reads it: a tier the provider publishes a rate list for (``flex``,
    ``priority``, ...) prices the turn from that list instead of standard rates.
    """
    params = unified_request.params
    for protocol_params in (params.openai, params.anthropic):
        tier = getattr(protocol_params, "service_tier", None)
        if isinstance(tier, str) and tier.strip():
            return tier.strip()
    return None


class UnifiedProcessor:
    """Drive one ``InternalRequest`` through the stage pipeline.

    Each stage is independently testable; the per-provider block is composed once
    in ``stages.composition`` and consumed by the main pipeline and the fallback
    re-parse alike.
    """

    def __init__(
        self,
        protocol_endpoint: ProtocolEndpoint,
        streaming_handler: StreamingHandler | None = None,
    ):
        self.protocol_endpoint = protocol_endpoint
        self.protocol_name = protocol_endpoint.name
        self._serializer = get_protocol_serializer(self.protocol_name)
        self.streaming_handler = streaming_handler or StreamingHandler()
        self._error_handler = get_error_handler()

        # Shared by the pipeline and the streaming processor.
        self._param_override_service = ParameterOverrideService(self._serializer)
        self._param_override_stage = ParameterOverrideStage(self._param_override_service)

        self._streaming_processor = StreamingProcessor(
            protocol_endpoint=protocol_endpoint,
            streaming_handler=self.streaming_handler,
            error_handler=self._error_handler,
            param_override_service=self._param_override_service,
        )

        # The per-provider block (previous-response resolution, web search, tool
        # search) comes from the shared composition owner, so a stage added there
        # runs on BOTH this path and the fallback re-parse (ADR-0008).
        self._stages = [
            ProviderSelectionStage(),
            self._param_override_stage,
            *create_per_provider_stages(),
            RequestExecutionStage(
                protocol_name=self.protocol_name,
                protocol_endpoint=protocol_endpoint,
                serializer=self._serializer,
                streaming_processor=self._streaming_processor,
                param_override_service=self._param_override_service,
            ),
        ]

    def _handle_unexpected_error(self, e: Exception, req: Request) -> NoReturn:
        facts = facts_for(req)
        request_id = facts.request_id
        provider = facts.provider
        model = facts.model

        logger.error(
            f"Unexpected error [request_id={request_id}] "
            f"[provider={provider}] [model={model}]: {e}",
            exc_info=e,
        )

        raise LLMProxyError(
            message=f"An internal error occurred: {e!s}",
            code="internal_error",
        ) from e

    async def _create_event_context(
        self,
        request: Request,
        unified_request: InternalRequest,
        raw_request_data: dict[str, Any],
        trace_id: str,
        context: RequestContext,
    ) -> EventContext:
        logging_config = context.logging_config
        if logging_config is None:
            config_manager = context.config_manager
            if config_manager is not None:
                logging_config = (await config_manager.get_config()).server_params.logging
            else:
                logging_config = load_logging_config()

        sampling = make_sampling_decision(
            config=logging_config,
            request=request,
            path=request.url.path,
        )

        should_log_input_output = logging_config.log_input_output
        # The one content policy every observability sink reads (ADR-0044): master
        # switch plus the masking switch and the key set to mask.
        content_policy = ContentPolicy.resolve(logging_config)

        # Headers are metadata, not content: always snapshot them (credentials are
        # masked by the handler), so a body-less row still carries content-type,
        # routing and attribution headers.
        request_headers = dict(request.headers)
        identity = get_request_identity(request)

        return EventContext(
            request_id=facts_for(request).request_id,
            trace_id=trace_id,
            model=unified_request.model,
            internal_model=unified_request.model,
            provider=None,
            service_tier=_requested_service_tier(unified_request),
            session_id=context.session_id,
            user_id=context.user_id or identity.user,
            auth_user_id=identity.user_id,
            request_type=RequestType(unified_request.request_type),
            log_type=sampling.log_type.value,
            is_api_endpoint=request.url.path.startswith("/api/"),
            should_capture_full_body=sampling.should_capture_full_body,
            should_capture_raw_stream=sampling.should_capture_raw_stream,
            should_log_input_output=should_log_input_output,
            mask_sensitive_data=logging_config.mask_sensitive_data,
            sensitive_keys=content_policy.sensitive_keys,
            start_time=time.perf_counter(),
            start_timestamp=time.time(),
            request_headers=request_headers,
            request_body=raw_request_data,
            client_ip=get_client_ip(request),
            user_agent=request.headers.get("user-agent"),
            api_key_name=identity.api_key_name,
            auth_method=identity.auth_method,
            metadata={
                "endpoint": request.url.path,
                "method": request.method,
                "request_type": str(unified_request.request_type),
            },
        )

    async def process(
        self,
        protocol_request: Any,
        req: Request,
        context: RequestContext,
        *,
        previous_response_materialized: bool = False,
    ) -> Response:
        """Parse the protocol request and run it through the pipeline.

        ``previous_response_materialized`` states that the caller already spliced
        the referenced response into the body (the WebSocket path resolves ids
        before the pipeline runs), so the body must be rebuilt rather than
        forwarded verbatim.
        """
        if hasattr(protocol_request, "model_dump"):
            if self.protocol_name == "openresponses":
                # OpenResponses distinguishes an omitted field from an explicit
                # null (e.g. text.format.strict); exclude_unset keeps explicit nulls.
                raw_request_data = protocol_request.model_dump(exclude_unset=True)
            else:
                raw_request_data = protocol_request.model_dump(exclude_none=True)
        else:
            raw_request_data = {k: v for k, v in dict(protocol_request).items() if v is not None}

        # Inject file bytes from wrapper objects into request data for audio protocols
        file = getattr(protocol_request, "file", None)
        filename = getattr(protocol_request, "filename", None)
        if file is not None and isinstance(file, (bytes, bytearray)):
            raw_request_data["file"] = file
            if filename:
                raw_request_data["filename"] = filename

        # Set format context before parsing so parse_request can enrich it (e.g.
        # namespace_map from tool conversion).
        if self.protocol_endpoint.on_parse_request is not None:
            self.protocol_endpoint.on_parse_request(raw_request_data)

        unified_request = self._serializer.parse_request(raw_request_data)
        tenant_id = get_request_identity(req).api_key_name
        unified_request.tenant_id = tenant_id
        if self.protocol_name == "openresponses":
            from llm_proxy.protocols.openresponses.handler import update_format_context

            update_format_context(tenant_id=tenant_id)

        if previous_response_materialized:
            unified_request.previous_response_materialized = True
        unified_request.metadata.protocol_name = self.protocol_name
        unified_request._raw_protocol_data = raw_request_data

        strategy = get_strategy(unified_request.request_type)
        if strategy is None:
            raise ValidationError(message=f"Unknown request type: {unified_request.request_type}")

        return await self._run_pipeline(
            strategy=strategy,
            unified_request=unified_request,
            raw_request_data=raw_request_data,
            req=req,
            context=context,
        )

    async def _run_pipeline(
        self,
        strategy: ProcessingStrategy,
        unified_request: Any,
        raw_request_data: dict[str, Any],
        req: Request,
        context: RequestContext,
    ) -> Response:
        # The logging middleware already minted a 32-hex request id; reuse it as the
        # trace id (``uuid4().hex`` is a valid OTel/Langfuse trace id) so the request
        # log and the Langfuse trace name one turn. WebSocket turns carry a prefixed
        # id, which is not a valid trace id.
        request_id = facts_for(req).request_id
        trace_id = context.trace_id or (request_id if len(request_id) == 32 else uuid.uuid4().hex)

        event_context = await self._create_event_context(
            request=req,
            unified_request=unified_request,
            raw_request_data=raw_request_data,
            trace_id=trace_id,
            context=context,
        )
        context.event_context = event_context

        state = PipelineState(
            raw_data=raw_request_data,
            unified_request=unified_request,
            req=req,
            strategy=strategy,
            trace_id=trace_id,
            event_context=event_context,
            original_raw_data=raw_request_data,
        )

        try:
            for stage in self._stages:
                await stage.process(state, context)
                if state.response is not None or state.error is not None:
                    break

            if state.error is not None:
                return self._error_handler.format_response(
                    state.error,
                    protocol=protocol_for_name(self.protocol_name, facts_for(req).provider_type),
                )

            if state.response is not None:
                return state.response

            raise LLMProxyError(
                message="Pipeline completed without producing a response",
                code="internal_error",
            )
        except LLMProxyError:
            raise
        except asyncio.CancelledError:
            # Cancellation for a client disconnect (see
            # await_with_disconnect_monitor / keepalive in api/keepalive.py) is the
            # "invisible 524": the origin keeps generating for a client that is
            # gone. Record the abandonment so it logs as a failed (499) request.
            if facts_for(req).client_disconnected:
                decision = getattr(context, "routing_decision", None)
                if decision is not None:
                    from llm_proxy.routing.implicit_feedback import record_client_abort
                    from llm_proxy.services import runtime_services

                    try:
                        record_client_abort(
                            getattr(decision, "conversation_key", None),
                            getattr(decision, "model", None),
                            tracker=runtime_services(req).implicit_feedback_tracker(),
                        )
                    except Exception as exc:  # noqa: BLE001 - telemetry must not mask cancellation
                        logger.debug(f"Failed to record client abort: {exc}")
                error = ClientDisconnectedError()
                tracing_registry = context.tracing_registry or get_tracing_registry()
                await asyncio.shield(
                    tracing_registry.on_error(state.unified_request, error, event_context)
                )
            raise
        except Exception as e:
            tracing_registry = context.tracing_registry or get_tracing_registry()
            await tracing_registry.on_error(state.unified_request, e, event_context)
            event_context.error_message = str(e)
            facts_for(req).audit_log_written = True
            self._handle_unexpected_error(e, req)
        finally:
            await asyncio.shield(state.exit_stack.aclose())


def create_unified_processor(
    protocol_endpoint: ProtocolEndpoint,
    streaming_config: StreamingResponseConfig | None = None,
) -> UnifiedProcessor:
    streaming_handler = StreamingHandler(streaming_config) if streaming_config else None

    return UnifiedProcessor(
        protocol_endpoint=protocol_endpoint,
        streaming_handler=streaming_handler,
    )
