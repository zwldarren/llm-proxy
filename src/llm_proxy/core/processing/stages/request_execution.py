"""Request execution stage with retry/fallback and streaming support."""

from typing import TYPE_CHECKING, Any

import orjson
from fastapi import Response

from llm_proxy.core.context import RequestUserContext
from llm_proxy.core.errors import get_error_handler
from llm_proxy.core.errors.protocols import protocol_for_name
from llm_proxy.core.exceptions import (
    ConfigurationError,
    LLMProxyError,
    ProviderError,
)
from llm_proxy.core.processing.base import RequestContext, mirror_conversion_tier
from llm_proxy.core.processing.finish_reason import record_response_finish_reason
from llm_proxy.core.processing.stages.base import PipelineStage, PipelineState
from llm_proxy.core.processing.stages.fallback import (
    FallbackAction,
    execute_fallback,
    execute_key_failover,
    plan_fallback,
)
from llm_proxy.core.processing.stages.parameter_override import ParameterOverrideService
from llm_proxy.core.processing.stages.role_normalization import apply_role_transform_retry
from llm_proxy.core.processing.strategies import StreamingResponseMarker
from llm_proxy.core.processing.streaming_processor import StreamingProcessor
from llm_proxy.core.processing.web_search_streaming import (
    MAX_CONTINUATION_DEPTH,
    WebSearchStreamProcessor,
)
from llm_proxy.core.request_type import RequestType
from llm_proxy.models import InternalResponse
from llm_proxy.observability.cost import calculate_event_cost
from llm_proxy.observability.event_context import EventContext
from llm_proxy.observability.logger import get_logger
from llm_proxy.observability.tracing.handlers import get_tracing_registry
from llm_proxy.routing.cascade import (
    EscalationOutcome,
    allowed_models_for,
    current_routing_model,
    escalate_model,
    inspect_response,
    load_cascade_config,
    plan_expected_cost_direct_strong,
    plan_target_model,
)
from llm_proxy.serialization.usage import add_usage
from llm_proxy.web_search.counter import SearchCounter

if TYPE_CHECKING:
    from llm_proxy.protocols.base import ProtocolEndpoint
    from llm_proxy.protocols.serializer_base import ProtocolSerializer

logger = get_logger(__name__)


def _format_attempt_summary(attempt: dict, last_error: ProviderError) -> str:
    provider = attempt.get("provider", "unknown")
    provider_type = attempt.get("provider_type")
    label = f"{provider} [{provider_type}]" if provider_type else provider
    error_type = attempt.get("error_type", type(last_error).__name__)
    return f"{label} ({error_type}: {attempt.get('error_message', '')})"


def _apply_attempt_state(
    state: PipelineState,
    adapter: Any,
    request: Any,
    selection: Any = None,
) -> None:
    """Keep PipelineState on the live attempt, including its raw wire body."""
    state.adapter = adapter
    state.unified_request = request
    if selection is not None:
        state.selection = selection
    raw_fn = getattr(request, "raw_protocol_data", None)
    current_raw = raw_fn() if callable(raw_fn) else None
    state.raw_data = current_raw if current_raw is not None else state.fallback_raw_data


class RetryExecutor:
    """Retry/fallback loop around one strategy execution.

    Owns provider fallback and the role-transform retry so the stage only
    handles happy-path response formatting.
    """

    def __init__(self, param_override_service: ParameterOverrideService) -> None:
        self._param_override_service = param_override_service

    async def _direct_strong_override(
        self, state: PipelineState, context: RequestContext
    ) -> tuple[EscalationOutcome, str] | None:
        """Skip the weak attempt when expected-cost analysis favors direct strong."""
        loaded = await load_cascade_config(context)
        if loaded is None:
            return None
        config, cfg = loaded
        decision = getattr(context, "routing_decision", None)
        if decision is None:
            return None
        current_model = current_routing_model(decision, state.event_context, state.unified_request)
        if current_model is None:
            return None
        req = getattr(state, "req", None)
        circuit_breaker = getattr(getattr(context, "orchestrator", None), "circuit_breaker", None)
        target = plan_expected_cost_direct_strong(
            cfg=cfg,
            decision=decision,
            request=state.unified_request,
            requested_model=getattr(context, "requested_model", None),
            allowed_models=allowed_models_for(context, req, decision),
            config=config,
            current_model=current_model,
            circuit_breaker=circuit_breaker,
        )
        if target is None:
            return None
        outcome = await escalate_model(
            target_model=target,
            reason="expected_cost",
            context=context,
            req=req,
            exit_stack=state.exit_stack,
            current_adapter=state.adapter,
            current_request=state.unified_request,
            raw_request_data=state.fallback_raw_data,
            param_override_service=self._param_override_service,
            event_context=state.event_context,
            config=config,
            record_source_failure=False,
        )
        if outcome is None:
            return None
        return outcome, current_model

    async def execute(
        self,
        state: PipelineState,
        context: RequestContext,
    ) -> tuple[Any, Exception | None]:
        """Run the strategy with retries and fallback.

        Returns ``(result, error)``; exactly one is ``None``.
        """
        current_adapter = state.adapter
        current_request = state.unified_request
        cascade_tried: set[str] = set()
        cascade_escalations = 0

        direct_strong = await self._direct_strong_override(state, context)
        if direct_strong is not None:
            outcome, weak_model = direct_strong
            current_adapter = outcome.adapter
            current_request = outcome.request
            cascade_tried = {weak_model, outcome.model}
            cascade_escalations = 1
            _apply_attempt_state(state, current_adapter, current_request, outcome.selection)

        while True:
            try:
                result = await state.strategy.execute(current_request, current_adapter, context)
                if (
                    context.web_search_interceptor is not None
                    and context.proxy_web_search_active
                    and hasattr(result, "usage")
                    and isinstance(result, InternalResponse)
                ):
                    counter = SearchCounter()
                    (
                        result,
                        search_results,
                    ) = await context.web_search_interceptor.inject_results_into_response(
                        response=result,
                        tool_config=context.web_search_tool_config,
                        request_id=state.trace_id,
                        counter=counter,
                        user=RequestUserContext.from_event_context(state.event_context),
                    )
                    first_searches = sum(
                        executed.web_search_count for _, executed in search_results
                    )
                    if first_searches:
                        # Monotonic like ``merge_usage``: a fallback attempt's
                        # searches are billed too, so a retry must not lower it.
                        state.event_context.web_search_requests = max(
                            state.event_context.web_search_requests or 0, first_searches
                        )
                    # Non-streaming counterpart of the streaming continuation
                    # loop: re-call the provider so the client gets the model's
                    # answer, not raw server_tool_use/web_search_result blocks.
                    if search_results:
                        result = await self._continue_web_search(
                            response=result,
                            search_results=search_results,
                            original_request=current_request,
                            adapter=current_adapter,
                            context=context,
                            state=state,
                            counter=counter,
                        )

                # A deterministic cascade escalates a defective response from an
                # under-tiered routed model to the next served-quality tier.
                cascade = await self._try_cascade(
                    state=state,
                    context=context,
                    result=result,
                    current_adapter=current_adapter,
                    current_request=current_request,
                    tried_models=cascade_tried,
                    escalations=cascade_escalations,
                )
                if cascade is not None:
                    outcome, tried = cascade
                    cascade_tried = tried
                    cascade_escalations += 1
                    current_adapter = outcome.adapter
                    current_request = outcome.request
                    _apply_attempt_state(state, current_adapter, current_request, outcome.selection)
                    continue

                # A streaming marker only announces that the stream path owns the
                # attempt; its lifecycle settles latency and breaker success once
                # the stream produces content and finishes.
                if not isinstance(result, StreamingResponseMarker):
                    context.orchestrator.record_last_success(state.event_context.latency_ms)
                    await context.orchestrator.pin_last_selected_provider()
                return result, None

            except ConfigurationError:
                raise
            except Exception as e:
                decision = plan_fallback(e, context.orchestrator, current_adapter.provider_name)

                if decision.action is FallbackAction.ABORT:
                    context.orchestrator.record_last_failure(decision.error.status_code)
                    return None, decision.error

                if decision.action is FallbackAction.RETRY_ROLE_TRANSFORM:
                    apply_role_transform_retry(
                        current_request, decision.error, current_adapter, context.orchestrator
                    )
                    continue

                if decision.action is FallbackAction.RETRY_NEXT_KEY:
                    key_swapped = await execute_key_failover(
                        decision,
                        context.orchestrator,
                        event_context=state.event_context,
                        exit_stack=state.exit_stack,
                        current_adapter=current_adapter,
                        req=state.req,
                        unified_request=current_request,
                        context=context,
                    )
                    if key_swapped is not None:
                        current_adapter, current_request = key_swapped
                        state.adapter = current_adapter
                        state.unified_request = current_request
                        continue
                    return None, decision.error

                logger.debug(
                    f"Provider {current_adapter.provider_name} failed, trying next provider"
                )
                swapped = await execute_fallback(
                    decision,
                    context.orchestrator,
                    event_context=state.event_context,
                    provider_type=current_adapter.provider_name,
                    exit_stack=state.exit_stack,
                    current_adapter=current_adapter,
                    req=state.req,
                    unified_request=current_request,
                    raw_request_data=state.fallback_raw_data,
                    context=context,
                    param_override_service=self._param_override_service,
                    process_request=context.process_request,
                )
                if swapped is not None:
                    current_adapter, current_request = swapped
                    # Keep the pipeline state on the live attempt so downstream
                    # consumers (echo, tracing, response store) see the provider
                    # that actually served the request.
                    _apply_attempt_state(state, current_adapter, current_request)
                    continue

                return None, decision.error

    async def _try_cascade(
        self,
        *,
        state: PipelineState,
        context: RequestContext,
        result: Any,
        current_adapter: Any,
        current_request: Any,
        tried_models: set[str],
        escalations: int,
    ) -> tuple[EscalationOutcome, set[str]] | None:
        """Inspect a non-streaming response and escalate once if defective."""
        if not isinstance(result, InternalResponse):
            return None
        loaded = await load_cascade_config(context)
        if loaded is None:
            return None
        config, cfg = loaded
        decision = getattr(context, "routing_decision", None)
        if decision is None:
            return None

        current_model = current_routing_model(decision, state.event_context, current_request)
        if current_model is None:
            return None

        reason = inspect_response(result, request=current_request, cfg=cfg, decision=decision)
        if reason is None:
            return None

        tried = set(tried_models)
        tried.add(current_model)
        req = getattr(state, "req", None)
        allowed_models = allowed_models_for(context, req, decision)
        circuit_breaker = getattr(getattr(context, "orchestrator", None), "circuit_breaker", None)
        raw_request_data = state.fallback_raw_data

        target = plan_target_model(
            cfg=cfg,
            decision=decision,
            request=current_request,
            requested_model=getattr(context, "requested_model", None),
            allowed_models=allowed_models,
            config=config,
            current_model=current_model,
            tried_models=tried,
            escalations=escalations,
            circuit_breaker=circuit_breaker,
        )
        while target is not None:
            outcome = await escalate_model(
                target_model=target,
                reason=reason,
                context=context,
                req=req,
                exit_stack=state.exit_stack,
                current_adapter=current_adapter,
                current_request=current_request,
                raw_request_data=raw_request_data,
                param_override_service=self._param_override_service,
                event_context=state.event_context,
                config=config,
            )
            if outcome is not None:
                tried.add(target)
                return outcome, tried
            tried.add(target)
            target = plan_target_model(
                cfg=cfg,
                decision=decision,
                request=current_request,
                requested_model=getattr(context, "requested_model", None),
                allowed_models=allowed_models,
                config=config,
                current_model=current_model,
                tried_models=tried,
                escalations=escalations,
                circuit_breaker=circuit_breaker,
            )
        return None

    async def _continue_web_search(
        self,
        response: InternalResponse,
        search_results: list[Any],
        original_request: Any,
        adapter: Any,
        context: RequestContext,
        state: PipelineState,
        counter: SearchCounter,
    ) -> InternalResponse:
        """Re-call the provider with injected search results until it answers.

        Non-streaming counterpart of
        ``WebSearchStreamProcessor.generate_continuation``. The final response
        replaces the intermediate one; usage from every upstream call is summed
        into it because each call is billed separately.
        """
        depth = 0
        total_usage = response.usage
        total_search_count = state.event_context.web_search_requests or 0
        # The caller only invokes this with an active interceptor.
        interceptor = context.web_search_interceptor
        assert interceptor is not None

        while search_results and depth < MAX_CONTINUATION_DEPTH:
            if not WebSearchStreamProcessor.needs_continuation(response.output):
                break

            continuation_req = WebSearchStreamProcessor.build_continuation_request(
                original_request=original_request,
                accumulated_output=response.output,
                search_results=search_results,
                web_search_interceptor=interceptor,
                stream=False,
            )
            response = await adapter.chat_completion(continuation_req)

            # The follow-up turn may call web_search again; inject and repeat.
            (
                response,
                search_results,
            ) = await interceptor.inject_results_into_response(
                response=response,
                tool_config=context.web_search_tool_config,
                request_id=state.trace_id,
                counter=counter,
                user=RequestUserContext.from_event_context(state.event_context),
            )
            # Count what was billed, not what the budget charged: a failed search
            # spends a use but reaches the provider with nothing.
            hop_searches = sum(executed.web_search_count for _, executed in search_results)
            if hop_searches:
                total_search_count += hop_searches
                state.event_context.web_search_requests = total_search_count

            if response.usage is not None:
                if total_usage is not None:
                    # ``add_usage`` folds into its first argument; the record that
                    # survives must be the final call's.
                    add_usage(response.usage, total_usage)
                total_usage = response.usage
            elif total_usage is not None:
                response.usage = total_usage
            depth += 1

        # At the cap the model is still calling web_search: one final call without
        # the search tool so the user gets the answer instead of raw tool calls.
        if search_results and WebSearchStreamProcessor.needs_continuation(response.output):
            continuation_req = WebSearchStreamProcessor.build_continuation_request(
                original_request=original_request,
                accumulated_output=response.output,
                search_results=search_results,
                web_search_interceptor=interceptor,
                stream=False,
                include_web_search_tool=False,
            )
            response = await adapter.chat_completion(continuation_req)
            if response.usage is not None:
                if total_usage is not None:
                    add_usage(response.usage, total_usage)
                total_usage = response.usage
            elif total_usage is not None:
                response.usage = total_usage

        # Report the accumulated web-search count on the final response so
        # billing consumers reading provider_info see the total.
        if total_search_count > 0:
            server_tool_use = response.provider_info.get("server_tool_use", {})
            server_tool_use["web_search_requests"] = total_search_count
            response.provider_info["server_tool_use"] = server_tool_use

        return response


class RequestExecutionStage(PipelineStage):
    def __init__(
        self,
        protocol_name: str,
        protocol_endpoint: ProtocolEndpoint,
        serializer: ProtocolSerializer,
        streaming_processor: StreamingProcessor,
        param_override_service: ParameterOverrideService,
    ):
        self.protocol_name = protocol_name
        self._protocol_endpoint = protocol_endpoint
        self._serializer = serializer
        self._streaming_processor = streaming_processor
        self._error_handler = get_error_handler()
        self._retry_executor = RetryExecutor(param_override_service)

    async def process(self, state: PipelineState, context: RequestContext) -> None:
        tracing_registry = context.tracing_registry or get_tracing_registry()

        try:
            await tracing_registry.on_request_start(state.unified_request, state.event_context)

            self._populate_unit_billing_dimensions(state)

            # Protocol-specific adjustments now that the upstream is known
            # (e.g. drop Claude Code's billing header for non-Anthropic providers).
            if self._protocol_endpoint.on_provider_selected is not None:
                self._protocol_endpoint.on_provider_selected(
                    state.unified_request, state.adapter.provider_name, state.req
                )

            result, final_error = await self._retry_executor.execute(state, context)

            # Mirror the live attempt's conversion tier into logs/audit; the
            # streaming branch stamps later, inside StreamingProcessor, once its
            # body is built.
            mirror_conversion_tier(
                state.unified_request, state.event_context, state.adapter.provider_name
            )

            if final_error is not None:
                if isinstance(final_error, ProviderError):
                    enhanced = self._build_exhausted_error(final_error, state.event_context)
                    state.event_context.error_message = str(enhanced)
                    await tracing_registry.on_error(
                        state.unified_request, enhanced, state.event_context
                    )
                    state.response = self._create_error_response(enhanced, state)
                else:
                    wrapped = ProviderError(
                        message=(f"Unexpected error: {type(final_error).__name__}: {final_error}"),
                        error_type="api_error",
                        status_code=500,
                    )
                    state.event_context.error_message = str(wrapped)
                    await tracing_registry.on_error(
                        state.unified_request, wrapped, state.event_context
                    )
                    state.response = self._create_error_response(wrapped, state)

                if context.on_request_completed is not None:
                    await context.on_request_completed(state.event_context, False)

                return

            if result is None:
                raise LLMProxyError(
                    message="Request processing produced no result",
                    code="internal_error",
                )

            if isinstance(result, StreamingResponseMarker):
                streaming_stack = state.exit_stack.pop_all()
                state.response = await self._streaming_processor.process(
                    streaming_marker=result,
                    raw_request_data=state.fallback_raw_data,
                    req=state.req,
                    context=context,
                    trace_id=state.trace_id,
                    event_context=state.event_context,
                    exit_stack=streaming_stack,
                )
                return

            if context.process_response is not None:
                result = await context.process_response(
                    result, state.adapter, context.config_manager
                )

            # Echo the client-requested alias so stream and non-stream responses
            # agree. Passthrough bodies are rewritten in _build_passthrough_response
            # instead.
            user_facing_model = state.unified_request.user_facing_model
            if (
                user_facing_model
                and hasattr(result, "model")
                and not result.provider_info.get("_raw_response_body")
            ):
                result.model = user_facing_model

            if hasattr(result, "usage") and result.usage:
                state.event_context.update_usage(result.usage)
            if hasattr(result, "provider_info") and result.provider_info:
                state.event_context.update_provider_info(result.provider_info)
            # A log fact of its own: token counts and the reassembled body cannot
            # tell a finished turn from a truncated one.
            record_response_finish_reason(state.event_context, result, self.protocol_name)
            self._populate_response_billing_dimensions(state, result)
            state.event_context.response_status_code = 200

            response = await state.strategy.format_response(
                result, self._serializer, self.protocol_name
            )

            rate_limit_headers = getattr(result, "provider_info", {}).get("_rate_limit_headers")
            if rate_limit_headers:
                for key, value in rate_limit_headers.items():
                    response.headers[key] = value

            if self._protocol_endpoint.on_format_done is not None:
                self._protocol_endpoint.on_format_done()

            if context.response_store is not None and hasattr(response, "body") and response.body:
                try:
                    response_data = orjson.loads(response.body)
                    # Background responses are persisted by the background task
                    # under the pollable id it returns up front; storing here too
                    # would orphan an entry under an unreachable id.
                    from llm_proxy.protocols.openresponses.handler import (
                        client_requested_store,
                    )

                    if (
                        not getattr(context, "skip_response_store", False)
                        and client_requested_store(state.unified_request, response_data)
                        and not response_data.get("background")
                    ):
                        response_id = response_data.get("id")
                        api_key_name = state.event_context.api_key_name
                        if response_id and api_key_name:
                            # Protocol-specific enrichment before persistence (e.g.
                            # OpenResponses stores the materialized conversation).
                            if self._protocol_endpoint.on_response_store is not None:
                                response_data = self._protocol_endpoint.on_response_store(
                                    response_data, state.unified_request, state.raw_data
                                )
                            await context.response_store.store(
                                api_key_name, response_id, response_data
                            )
                        elif response_id and not api_key_name:
                            logger.debug("Skipping response store: api_key_name is not available")
                except Exception:
                    logger.debug("Failed to store response", exc_info=True)

            state.event_context.response_headers = dict(response.headers)
            if hasattr(response, "body") and response.body:
                try:
                    state.event_context.response_body = orjson.loads(response.body)
                except Exception:
                    logger.debug("Failed to parse response body as JSON", exc_info=True)
                    state.event_context.response_body = {
                        "raw": True,
                        "size": len(response.body),
                    }

            try:
                await calculate_event_cost(state.event_context, context.config_manager)
            except Exception:
                logger.debug("Failed to calculate event cost", exc_info=True)

            if context.on_request_completed is not None:
                await context.on_request_completed(state.event_context, True)

            await tracing_registry.on_request_end(
                state.unified_request, result, state.event_context
            )

            trace_id = tracing_registry.get_trace_id()
            if trace_id:
                response.headers[tracing_registry.get_trace_header_name()] = trace_id

            state.response = response

        except ProviderError as e:
            state.event_context.error_message = str(e)
            await tracing_registry.on_error(state.unified_request, e, state.event_context)
            state.response = self._create_error_response(e, state)
        except ConfigurationError:
            raise

    @staticmethod
    def _populate_unit_billing_dimensions(state: PipelineState) -> None:
        """TTS bills per input character and reports no usage, so the count
        comes from the request text.
        """
        request = state.unified_request
        if getattr(request, "request_type", None) == RequestType.SPEECH:
            input_text = getattr(request, "input", None)
            if input_text:
                state.event_context.tts_characters = len(input_text)

    @staticmethod
    def _populate_response_billing_dimensions(state: PipelineState, result: Any) -> None:
        """Providers without token usage bill image generation/edit per image,
        counted from the generated images in ``data``.
        """
        if getattr(state.unified_request, "request_type", None) in (
            RequestType.IMAGE_GENERATION,
            RequestType.IMAGE_EDIT,
        ):
            data = getattr(result, "data", None)
            if data:
                state.event_context.images_generated = len(data)

    def _create_error_response(self, e: ProviderError, state: Any | None = None) -> Response:
        provider_type = getattr(getattr(state, "adapter", None), "_adapter_type", None)
        return self._error_handler.format_response(
            e, protocol=protocol_for_name(self.protocol_name, provider_type)
        )

    @staticmethod
    def _build_exhausted_error(
        last_error: ProviderError, event_context: EventContext
    ) -> ProviderError:
        if not event_context.fallback_attempts:
            return last_error

        summary_parts = [
            _format_attempt_summary(a, last_error) for a in event_context.fallback_attempts
        ]
        composite_message = (
            f"All {len(event_context.fallback_attempts)} providers failed: "
            + ", ".join(summary_parts)
        )

        return ProviderError(
            message=composite_message,
            error_type=last_error.error_type,
            provider_name=last_error.provider_name,
            status_code=last_error.status_code,
            original_error=last_error.original_error,
        )
