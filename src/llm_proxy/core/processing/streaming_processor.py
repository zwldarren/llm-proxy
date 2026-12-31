"""Streaming request processing: chat-completion SSE with provider fallback."""

import asyncio
import base64
import inspect
import uuid
from contextlib import AsyncExitStack
from functools import lru_cache
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from llm_proxy.config.manager import DatabaseConfigManager
    from llm_proxy.core.provider_selector import ProviderSelector
    from llm_proxy.protocols.base import ProtocolEndpoint

import orjson
from fastapi import Request, Response
from fastapi.responses import StreamingResponse

from llm_proxy.billing.image_stream_usage import ImageStreamUsageTracker
from llm_proxy.billing.transcription_stream_usage import TranscriptionStreamUsageTracker
from llm_proxy.core.adapter import BaseAdapter
from llm_proxy.core.conversion import NativePassthroughHandler, plan_conversion
from llm_proxy.core.errors.handler import ErrorHandler
from llm_proxy.core.errors.protocols import protocol_for_name
from llm_proxy.core.exceptions import (
    ConfigurationError,
    ProviderError,
)
from llm_proxy.core.processing.base import RequestContext, mirror_conversion_tier
from llm_proxy.core.processing.stages.fallback_handler import FallbackHandler
from llm_proxy.core.processing.stages.parameter_override import ParameterOverrideService
from llm_proxy.core.processing.strategies import StreamingResponseMarker
from llm_proxy.core.processing.strategies.chunk_parser import OpenAIStreamChunkParser
from llm_proxy.core.processing.stream_lifecycle import (
    DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    SSE_KEEPALIVE_COMMENT,
    GenericStreamLifecycle,
    StreamLifecycle,
    close_stream_quietly,
)
from llm_proxy.core.processing.stream_prefetch import (
    NATIVE_BLOCKS,
    ConvertedStreamDecoder,
    NativeProtocolPolicy,
    PrefetchPolicy,
    ProtocolNativeDecoder,
    prefetch_stream,
)
from llm_proxy.core.processing.web_search_streaming import (
    WebSearchStreamProcessor,
)
from llm_proxy.models import (
    ConversionTier,
    InternalImageEditRequest,
    InternalImageRequest,
    InternalRequest,
    InternalSpeechRequest,
    InternalTranscriptionRequest,
)
from llm_proxy.observability.event_context import EventContext
from llm_proxy.observability.logger import get_logger
from llm_proxy.routing.cascade import (
    allowed_models_for,
    current_routing_model,
    escalate_model,
    inspect_stream_chunks,
    load_cascade_config,
    plan_target_model,
)
from llm_proxy.streaming.handler import StreamingHandler

logger = get_logger(__name__)

#: Stream-id prefixes the proxy mints for itself, per client protocol. An
#: Anthropic client keys on ``msg_``; upstream ids are never rewritten.
_STREAM_ID_PREFIX: frozendict[str, str] = frozendict({"anthropic": "msg_"})
_DEFAULT_STREAM_ID_PREFIX = "chatcmpl-"


async def _speech_sse_events(stream: Any) -> Any:
    """Relay native speech SSE or encode raw audio chunks as speech.audio events."""
    is_native: bool | None = None
    async for chunk in stream:
        if chunk is None:
            continue
        probe = bytes(chunk) if isinstance(chunk, (bytes, bytearray)) else chunk.encode("utf-8")
        if is_native is None:
            stripped = probe.lstrip()
            is_native = stripped.startswith((b"data:", b"event:", b":"))
        if is_native:
            yield chunk
            continue
        if not probe:
            continue
        payload = {
            "type": "speech.audio.delta",
            "audio": base64.b64encode(probe).decode("ascii"),
        }
        yield (f"event: speech.audio.delta\ndata: {orjson.dumps(payload).decode('utf-8')}\n\n")
    if is_native is False:
        yield 'event: speech.audio.done\ndata: {"type":"speech.audio.done"}\n\n'


def stream_response_id(protocol_name: str | None) -> str:
    """Mint the proxy's own stream id in the client protocol's id dialect."""
    prefix = _STREAM_ID_PREFIX.get(protocol_name or "", _DEFAULT_STREAM_ID_PREFIX)
    return f"{prefix}{uuid.uuid4().hex[:29]}"


@lru_cache(maxsize=64)
def _transformer_init_params(transformer_cls: type[Any]) -> frozenset[str]:
    """Constructor parameters of a streaming transformer class, cached.

    ``inspect.signature`` is measurable at saturation and transformer classes
    are fixed after import.
    """
    return frozenset(inspect.signature(transformer_cls.__init__).parameters)


class StreamingProcessor:
    """Owns the chat-completion SSE attempt loop and the generic stream paths."""

    def __init__(
        self,
        protocol_endpoint: ProtocolEndpoint,
        streaming_handler: StreamingHandler,
        error_handler: ErrorHandler,
        param_override_service: ParameterOverrideService,
        chunk_parser: OpenAIStreamChunkParser | None = None,
        web_search_processor: WebSearchStreamProcessor | None = None,
    ):
        self.protocol_endpoint = protocol_endpoint
        self.streaming_handler = streaming_handler
        self._error_handler = error_handler
        # Precomputed once: streaming-path errors must be shaped for the
        # protocol the client speaks, not the OpenAI default.
        self._error_protocol = protocol_for_name(protocol_endpoint.name)
        self._param_override_service = param_override_service
        self._chunk_parser = chunk_parser or OpenAIStreamChunkParser()
        self._prefetch_policy = PrefetchPolicy(self._chunk_parser)
        self._web_search_processor = web_search_processor or WebSearchStreamProcessor()
        self._fallback_handler = FallbackHandler(
            error_handler,
            param_override_service,
            error_protocol=self._error_protocol,
        )
        self._native_passthrough_handler = NativePassthroughHandler()

    async def _maybe_cascade_stream(
        self,
        *,
        context: RequestContext,
        req: Request,
        event_context: EventContext | None,
        unified_request: Any,
        current_adapter: BaseAdapter,
        stream: Any,
        prefetch: Any,
        cascade_config: Any,
        cascade_cfg: Any,
        cascade_tried: set[str],
        cascade_escalations: int,
        exit_stack: AsyncExitStack,
        raw_request_data: dict[str, Any],
    ) -> tuple[bool, Any, Any, set[str], int, Exception | None, Response | None]:
        """Inspect the prefetched stream and escalate once if it is defective.

        Returns ``(retry, adapter, request, tried, escalations, error, response)``.
        ``retry`` re-enters the stream attempt loop on a new provider attempt;
        a 502 ``response`` is produced only when an escalation was attempted and
        the stream had already started.
        """
        decision = getattr(context, "routing_decision", None)
        current_model = current_routing_model(decision, event_context, unified_request)
        if decision is None or cascade_cfg is None or current_model is None:
            return (
                False,
                current_adapter,
                unified_request,
                cascade_tried,
                cascade_escalations,
                None,
                None,
            )
        cascade_reason = inspect_stream_chunks(
            prefetch.first_chunks,
            self._chunk_parser,
            unified_request,
            cascade_cfg,
            stream_started=prefetch.stream_started,
            decision=decision,
        )
        if cascade_reason is None:
            return (
                False,
                current_adapter,
                unified_request,
                cascade_tried,
                cascade_escalations,
                None,
                None,
            )
        tried = set(cascade_tried)
        tried.add(current_model)
        circuit_breaker = getattr(context.orchestrator, "circuit_breaker", None)
        target = plan_target_model(
            cfg=cascade_cfg,
            decision=decision,
            request=unified_request,
            requested_model=getattr(context, "requested_model", None),
            allowed_models=allowed_models_for(context, req, decision),
            config=cascade_config,
            current_model=current_model,
            tried_models=tried,
            escalations=cascade_escalations,
            circuit_breaker=circuit_breaker,
        )
        outcome = None
        attempted_escalation = False
        while target is not None:
            attempted_escalation = True
            await close_stream_quietly(stream)
            stream = None
            try:
                outcome = await escalate_model(
                    target_model=target,
                    reason=cascade_reason,
                    context=context,
                    req=req,
                    exit_stack=exit_stack,
                    current_adapter=current_adapter,
                    current_request=unified_request,
                    raw_request_data=raw_request_data,
                    param_override_service=self._param_override_service,
                    event_context=event_context,
                    config=cascade_config,
                )
            except Exception as exc:  # noqa: BLE001 - keep stream state clean
                logger.debug("Cascade escalation attempt raised", exc_info=True)
                outcome = None
                escalation_error = exc
            else:
                escalation_error = None
            if outcome is not None:
                current_adapter = outcome.adapter
                unified_request = outcome.request
                cascade_tried = tried
                cascade_tried.add(target)
                cascade_escalations += 1
                context.orchestrator.reset_stream_state()
                return (
                    True,
                    current_adapter,
                    unified_request,
                    cascade_tried,
                    cascade_escalations,
                    None,
                    None,
                )
            if escalation_error is not None:
                break
            tried.add(target)
            target = plan_target_model(
                cfg=cascade_cfg,
                decision=decision,
                request=unified_request,
                requested_model=getattr(context, "requested_model", None),
                allowed_models=allowed_models_for(context, req, decision),
                config=cascade_config,
                current_model=current_model,
                tried_models=tried,
                escalations=cascade_escalations,
                circuit_breaker=circuit_breaker,
            )
        if attempted_escalation and prefetch.stream_started:
            final_error = ProviderError(
                message="Cascade escalation failed",
                error_type="api_error",
                status_code=502,
                provider_name=current_adapter.provider_name,
            )
            response = self._error_handler.format_response(
                final_error, protocol=self._error_protocol
            )
            return (
                False,
                current_adapter,
                unified_request,
                cascade_tried,
                cascade_escalations,
                final_error,
                response,
            )
        return (
            False,
            current_adapter,
            unified_request,
            cascade_tried,
            cascade_escalations,
            None,
            None,
        )

    async def process(
        self,
        streaming_marker: StreamingResponseMarker,
        raw_request_data: dict[str, Any],
        req: Request,
        context: RequestContext,
        trace_id: str,
        event_context: EventContext | None = None,
        exit_stack: AsyncExitStack | None = None,
    ) -> Response:
        """Process a streaming chat completion request with provider fallback.

        Fallback is available during initialization and until the first chunk
        arrives; after that the proxy is committed to the provider, because
        streaming is stateful and cannot be retried mid-stream.
        """
        unified_request = streaming_marker.request
        current_adapter = streaming_marker.adapter

        if isinstance(unified_request, (InternalImageEditRequest, InternalImageRequest)):
            return await self._process_image_streaming(
                streaming_marker, unified_request, context, exit_stack
            )
        if isinstance(unified_request, InternalSpeechRequest):
            return await self._process_speech_streaming(
                streaming_marker, unified_request, context, exit_stack
            )
        if isinstance(unified_request, InternalTranscriptionRequest):
            return await self._process_transcription_streaming(
                streaming_marker, unified_request, context, exit_stack
            )

        _exit_stack = exit_stack or AsyncExitStack()
        protocol_name = context.protocol_name
        response_id = stream_response_id(protocol_name)
        # The client-visible model echoed in stream chunks: the client-requested
        # alias, never the resolved provider model name.
        model = (
            event_context.model if event_context and event_context.model else unified_request.model
        )
        tracing_registry = context.tracing_registry or self._get_tracing_registry()

        stream_cancel_token = asyncio.Event()

        result_response: Response | None = None
        final_error: Exception | None = None

        stream = None
        should_clean_stream = True
        should_clean_exit_stack = True

        cascade_loaded = await load_cascade_config(context)
        cascade_config = cascade_loaded[0] if cascade_loaded is not None else None
        cascade_cfg = cascade_loaded[1] if cascade_loaded is not None else None
        cascade_streaming = cascade_cfg is not None and bool(
            getattr(cascade_cfg, "streaming", True)
        )
        cascade_tried: set[str] = set()
        cascade_escalations = 0

        try:
            while True:
                transformer_cls = self.protocol_endpoint.get_streaming_transformer()
                if transformer_cls is None:
                    raise ConfigurationError(
                        f"Protocol {self.protocol_endpoint.name} does not support streaming"
                    )

                # Re-read on every attempt: provider fallback re-runs
                # WebSearchStage, which recomputes the flag per provider.
                proxy_web_search_active = context.proxy_web_search_active

                stream_plan = plan_conversion(current_adapter, unified_request)
                # Server-side web-search interception needs the transformer to see
                # every chunk, so it pins the attempt to the converted path even
                # when the plan allows native passthrough.
                native = (
                    stream_plan.stream_mode == ConversionTier.NATIVE_PASSTHROUGH
                    and not proxy_web_search_active
                )
                # Streaming responses miss the non-stream chokepoints, so
                # mirror_conversion_tier reads the tier stamped here.
                unified_request.response_tier = (
                    stream_plan.stream_mode if native else ConversionTier.FULL_CONVERSION
                )

                include_obfuscation = None
                include_usage = False
                if hasattr(unified_request, "stream_options") and unified_request.stream_options:
                    include_obfuscation = unified_request.stream_options.include_obfuscation
                    include_usage = bool(unified_request.stream_options.include_usage)

                # Values are heterogeneous (str, bool, int), so the mapping is typed
                # loosely; the kwargs are filtered by ``init_params`` above.
                transformer_kwargs: dict[str, Any] = {
                    "model": model,
                    "request_id": response_id,
                }
                init_params = _transformer_init_params(transformer_cls)
                if include_obfuscation is not None and "include_obfuscation" in init_params:
                    transformer_kwargs["include_obfuscation"] = include_obfuscation
                if "include_usage" in init_params:
                    transformer_kwargs["include_usage"] = include_usage

                # Tells the transformer to intercept server-side or emit to the client.
                if "intercept_web_search" in init_params:
                    transformer_kwargs["intercept_web_search"] = proxy_web_search_active

                # The Anthropic wire reports the prompt count in its FIRST event
                # (``message_start.usage``), before the upstream count is known, so
                # the converted tier emits an estimate. Never on the native tier,
                # where the tokenizer pass would be paid for nothing; it runs off
                # the event loop.
                estimator = self.protocol_endpoint.estimate_input_tokens
                if estimator is not None and not native and "estimated_input_tokens" in init_params:
                    transformer_kwargs["estimated_input_tokens"] = await asyncio.to_thread(
                        estimator, raw_request_data
                    )

                transformer = transformer_cls(**transformer_kwargs)

                stream = None
                try:
                    if native:
                        stream = await current_adapter.stream_chat_completion_native(
                            unified_request, cancel_token=stream_cancel_token
                        )
                        native_protocol = protocol_name or self.protocol_endpoint.name
                        if native_protocol == "openai":
                            native_decoder = NATIVE_BLOCKS
                            native_policy = self._prefetch_policy
                        else:
                            # Native Anthropic/Responses streams need their own event
                            # vocabulary to spot content and fallback signals, but HTTP
                            # errors on generator start must still fall back before the
                            # response commits.
                            native_decoder = ProtocolNativeDecoder(native_protocol)
                            native_policy = NativeProtocolPolicy(native_protocol)
                        # Prefetch the leading blocks so upstream failures (HTTP
                        # errors on generator start, retryable finish reasons,
                        # empty or error-payload streams) still trigger the
                        # fallback handlers before any byte reaches the client.
                        # The rest of the stream flows through verbatim.
                        prefetch = await prefetch_stream(
                            stream, decoder=native_decoder, policy=native_policy
                        )
                    else:
                        stream = await current_adapter.stream_chat_completion(
                            unified_request, cancel_token=stream_cancel_token
                        )

                        prefetch = await prefetch_stream(
                            stream,
                            decoder=ConvertedStreamDecoder(self._chunk_parser, transformer),
                            policy=self._prefetch_policy,
                        )

                    first_chunks = prefetch.first_chunks
                    stream_started = prefetch.stream_started
                    context_exceeded = prefetch.context_exceeded
                    context_exceeded_reason = prefetch.context_exceeded_reason
                    retryable_stream_finish_reason = prefetch.retryable_stream_finish_reason

                    if cascade_streaming and cascade_cfg is not None:
                        (
                            cascade_retry,
                            current_adapter,
                            unified_request,
                            cascade_tried,
                            cascade_escalations,
                            cascade_error,
                            cascade_response,
                        ) = await self._maybe_cascade_stream(
                            context=context,
                            req=req,
                            event_context=event_context,
                            unified_request=unified_request,
                            current_adapter=current_adapter,
                            stream=stream,
                            prefetch=prefetch,
                            cascade_config=cascade_config,
                            cascade_cfg=cascade_cfg,
                            cascade_tried=cascade_tried,
                            cascade_escalations=cascade_escalations,
                            exit_stack=_exit_stack,
                            raw_request_data=raw_request_data,
                        )
                        if cascade_retry:
                            stream = None
                            continue
                        if cascade_error is not None and cascade_response is not None:
                            final_error = cascade_error
                            result_response = cascade_response
                            break

                    if context_exceeded and context_exceeded_reason:
                        await close_stream_quietly(stream)
                        stream = None
                        should_continue = await self._fallback_handler.handle_context_exceeded(
                            context_exceeded_reason,
                            current_adapter,
                            context,
                            unified_request,
                            raw_request_data,
                            req,
                        )
                        if should_continue:
                            await self._fallback_handler.switch_adapter(
                                _exit_stack, current_adapter, should_continue[0]
                            )
                            current_adapter = should_continue[0]
                            unified_request = should_continue[1]
                            continue
                        final_error = self._error_handler.create_context_length_error(
                            current_adapter.provider_name, context_exceeded_reason
                        )
                        result_response = self._error_handler.format_response(
                            final_error, protocol=self._error_protocol
                        )
                        break

                    if retryable_stream_finish_reason:
                        await close_stream_quietly(stream)
                        stream = None
                        should_continue = (
                            await self._fallback_handler.handle_retryable_finish_reason(
                                retryable_stream_finish_reason,
                                current_adapter,
                                context,
                                unified_request,
                                raw_request_data,
                                req,
                            )
                        )
                        if should_continue:
                            await self._fallback_handler.switch_adapter(
                                _exit_stack, current_adapter, should_continue[0]
                            )
                            current_adapter = should_continue[0]
                            unified_request = should_continue[1]
                            continue
                        final_error = self._error_handler.create_retryable_stream_error(
                            current_adapter.provider_name, retryable_stream_finish_reason
                        )
                        if prefetch.retryable_error:
                            upstream = prefetch.retryable_error
                            final_error = ProviderError(
                                message=str(upstream.get("message") or final_error.message),
                                error_type=str(
                                    upstream.get("type") or final_error.error_type or "api_error"
                                ),
                                param=upstream.get("param")
                                if isinstance(upstream.get("param"), str)
                                else None,
                                code=upstream.get("code")
                                if isinstance(upstream.get("code"), str)
                                else None,
                                status_code=502,
                                provider_name=current_adapter.provider_name,
                                original_error=upstream,
                            )
                        result_response = self._error_handler.format_response(
                            final_error, protocol=self._error_protocol
                        )
                        break

                    if not stream_started:
                        await close_stream_quietly(stream)
                        stream = None
                        should_continue = await self._fallback_handler.handle_empty_stream(
                            current_adapter,
                            context,
                            unified_request,
                            raw_request_data,
                            req,
                        )
                        if should_continue:
                            await self._fallback_handler.switch_adapter(
                                _exit_stack, current_adapter, should_continue[0]
                            )
                            current_adapter = should_continue[0]
                            unified_request = should_continue[1]
                            continue
                        final_error = self._error_handler.create_empty_stream_error(
                            current_adapter.provider_name
                        )
                        result_response = self._error_handler.format_response(
                            final_error, protocol=self._error_protocol
                        )
                        break

                    should_clean_stream = False
                    should_clean_exit_stack = False

                    # Mirror the serving attempt's conversion tier into the
                    # EventContext for logs and audit.
                    mirror_conversion_tier(
                        unified_request,
                        event_context,
                        current_adapter.provider_name,
                        stream=True,
                    )

                    # Latency and breaker success are settled in StreamLifecycle:
                    # TTFT when the first chunk is actually replayed, success when
                    # the stream finishes (a mid-stream failure must count).

                    return await self._create_streaming_response(
                        first_chunks=first_chunks,
                        stream=stream,
                        transformer=transformer,
                        web_search_interceptor=context.web_search_interceptor,
                        web_search_tool_config=context.web_search_tool_config,
                        proxy_web_search_active=proxy_web_search_active,
                        current_adapter=current_adapter,
                        trace_id=trace_id,
                        tracing_registry=tracing_registry,
                        unified_request=unified_request,
                        event_context=event_context,
                        protocol_name=protocol_name,
                        exit_stack=_exit_stack,
                        req=req,
                        cancel_token=stream_cancel_token,
                        native_streaming=native,
                        config_manager=context.config_manager,
                        response_store=context.response_store,
                        on_request_completed=context.on_request_completed,
                        orchestrator=context.orchestrator,
                    )

                except Exception as e:
                    await close_stream_quietly(stream)
                    stream = None
                    result = await self._fallback_handler.handle_stream_error(
                        e,
                        current_adapter,
                        context,
                        unified_request,
                        raw_request_data,
                        req,
                        event_context,
                        _exit_stack,
                    )
                    if result is not None:
                        if isinstance(result, Response):
                            final_error = e
                            result_response = result
                            break
                        current_adapter, unified_request = result
                        continue
                    final_error = e
                    if not isinstance(e, ProviderError):
                        e = ProviderError(
                            message=f"Streaming error: {e}",
                            error_type="api_error",
                            status_code=500,
                        )
                    result_response = self._error_handler.format_response(
                        e, protocol=self._error_protocol
                    )
                    break

            if event_context is not None and context.on_request_completed is not None:
                await context.on_request_completed(event_context, final_error is None)

            if final_error is not None and event_context is not None:
                event_context.error_message = str(final_error)
                await tracing_registry.on_error(unified_request, final_error, event_context)

            assert result_response is not None
            return result_response

        finally:

            async def run_cleanup():
                if should_clean_stream and stream is not None:
                    await close_stream_quietly(stream)
                if should_clean_exit_stack and _exit_stack is not None:
                    await _exit_stack.aclose()

            await asyncio.shield(run_cleanup())

    def _get_tracing_registry(self):
        from llm_proxy.observability.tracing.handlers import get_tracing_registry

        return get_tracing_registry()

    async def _process_image_streaming(
        self,
        streaming_marker: StreamingResponseMarker,
        unified_request: InternalImageRequest | InternalImageEditRequest,
        context: RequestContext,
        exit_stack: AsyncExitStack | None,
    ) -> Response:
        adapter = streaming_marker.adapter
        tracing_registry = context.tracing_registry or self._get_tracing_registry()

        async def stream_coro():
            if isinstance(unified_request, InternalImageEditRequest):
                return await adapter.stream_image_edit(unified_request)
            return await adapter.stream_image_generation(
                cast(InternalImageRequest, unified_request)
            )

        # Parse provider SSE chunks to capture actual image counts and token usage;
        # the n-based fallback is set first, the tracker overwrites it.
        tracker = ImageStreamUsageTracker()
        ctx = context.event_context
        n_fallback = getattr(unified_request, "n", 1) or 1
        if ctx is not None:
            ctx.images_generated = n_fallback

        def _img_observer(chunk: Any) -> None:
            tracker.observe(chunk)
            if ctx is not None:
                tracker.apply_to(ctx)

        return await self._run_generic_stream(
            adapter,
            unified_request,
            context,
            tracing_registry,
            exit_stack,
            stream_coro,
            self.streaming_handler.create_response,
            trace_chunks=True,
            chunk_observer=_img_observer,
        )

    async def _process_speech_streaming(
        self,
        streaming_marker: StreamingResponseMarker,
        unified_request: InternalSpeechRequest,
        context: RequestContext,
        exit_stack: AsyncExitStack | None,
    ) -> Response:
        adapter = streaming_marker.adapter
        tracing_registry = context.tracing_registry or self._get_tracing_registry()

        is_sse = unified_request.stream_format == "sse"

        def _build_response(gen):
            if is_sse:
                return StreamingResponse(gen, media_type="text/event-stream")
            media_type = adapter.speech_stream_media_type(unified_request)
            if not isinstance(media_type, str) or not media_type:
                media_type = f"audio/{unified_request.response_format}"
                if unified_request.response_format == "mp3":
                    media_type = "audio/mpeg"
            return StreamingResponse(gen, media_type=media_type)

        async def stream_coro():
            stream = await adapter.stream_speech(unified_request)
            if is_sse:
                return _speech_sse_events(stream)
            return stream

        return await self._run_generic_stream(
            adapter,
            unified_request,
            context,
            tracing_registry,
            exit_stack,
            stream_coro,
            _build_response,
        )

    async def _process_transcription_streaming(
        self,
        streaming_marker: StreamingResponseMarker,
        unified_request: InternalTranscriptionRequest,
        context: RequestContext,
        exit_stack: AsyncExitStack | None,
    ) -> Response:
        adapter = streaming_marker.adapter
        tracing_registry = context.tracing_registry or self._get_tracing_registry()

        async def stream_coro():
            return await adapter.stream_transcription(unified_request)

        tracker = TranscriptionStreamUsageTracker()
        ctx = context.event_context

        def _stt_observer(chunk: Any) -> None:
            tracker.observe(chunk)
            if ctx is not None:
                tracker.apply_to(ctx)

        return await self._run_generic_stream(
            adapter,
            unified_request,
            context,
            tracing_registry,
            exit_stack,
            stream_coro,
            self.streaming_handler.create_response,
            chunk_observer=_stt_observer,
        )

    async def _run_generic_stream(
        self,
        adapter: BaseAdapter,
        unified_request: Any,
        context: RequestContext,
        tracing_registry: Any,
        exit_stack: AsyncExitStack | None,
        stream_coro,
        build_response,
        trace_chunks: bool = False,
        chunk_observer: Any | None = None,
    ) -> Response:
        _exit_stack = exit_stack or AsyncExitStack()
        event_context = context.event_context
        try:
            stream = await stream_coro()
            streaming_stack = _exit_stack.pop_all()
            _exit_stack = None

            lifecycle = GenericStreamLifecycle(
                stream=stream,
                stream_request=unified_request,
                event_context=event_context,
                tracing_registry=tracing_registry,
                streaming_stack=streaming_stack,
                config_manager=context.config_manager,
                on_request_completed=context.on_request_completed,
                orchestrator=context.orchestrator,
                trace_chunks=trace_chunks,
                chunk_observer=chunk_observer,
            )
            response = build_response(lifecycle.events())
            pop_headers = getattr(adapter, "pop_stream_response_headers", None)
            if callable(pop_headers):
                for key, value in pop_headers().items():
                    response.headers.setdefault(key, value)
            return response
        except Exception as e:
            if event_context:
                event_context.error_message = str(e)
            context.orchestrator.record_last_failure(getattr(e, "status_code", None))
            await tracing_registry.on_error(unified_request, e, event_context)
            error = (
                e
                if isinstance(e, ProviderError)
                else ProviderError(
                    message=f"Streaming error: {e}",
                    error_type="api_error",
                    provider_name=adapter.provider_name,
                    status_code=500,
                )
            )
            return self._error_handler.format_response(error, protocol=self._error_protocol)
        finally:
            if _exit_stack is not None:
                await asyncio.shield(_exit_stack.aclose())

    async def _create_streaming_response(
        self,
        first_chunks: list[str],
        stream,
        transformer,
        web_search_interceptor,
        web_search_tool_config,
        current_adapter: BaseAdapter,
        trace_id: str,
        tracing_registry,
        unified_request: InternalRequest,
        event_context: EventContext | None,
        exit_stack: AsyncExitStack,
        protocol_name: str | None = None,
        req: Request | None = None,
        cancel_token: asyncio.Event | None = None,
        native_streaming: bool = False,
        config_manager: DatabaseConfigManager | None = None,
        proxy_web_search_active: bool = False,
        response_store: Any | None = None,
        on_request_completed: Any | None = None,
        orchestrator: ProviderSelector | None = None,
    ) -> Response:
        _should_intercept_web_search = proxy_web_search_active

        # CDN keepalive on the streaming side: while the upstream is silent, emit
        # SSE comment frames. Parsers ignore comments by definition, so this is
        # safe for every protocol and not gated on the non-streaming toggle.
        heartbeat_interval = DEFAULT_HEARTBEAT_INTERVAL_SECONDS
        if config_manager is not None:
            try:
                from llm_proxy.config.manager import resolve_keepalive_params

                heartbeat_interval = max(
                    resolve_keepalive_params(config_manager).interval_seconds, 0.5
                )
            except Exception:  # noqa: BLE001 - heartbeat tuning must never break streaming
                logger.debug(
                    "Failed to resolve keepalive params for stream heartbeat", exc_info=True
                )
        heartbeat_comment = (
            SSE_KEEPALIVE_COMMENT
            if self.streaming_handler.config.media_type == "text/event-stream"
            else None
        )

        lifecycle = StreamLifecycle(
            first_chunks=first_chunks,
            stream=stream,
            transformer=transformer,
            stream_request=unified_request,
            event_context=event_context,
            tracing_registry=tracing_registry,
            exit_stack=exit_stack,
            req=req,
            cancel_token=cancel_token,
            native_streaming=native_streaming,
            protocol_name=protocol_name,
            config_manager=config_manager,
            response_store=response_store,
            on_request_completed=on_request_completed,
            heartbeat_interval=heartbeat_interval,
            heartbeat_comment=heartbeat_comment,
            web_search_interceptor=web_search_interceptor,
            web_search_tool_config=web_search_tool_config,
            should_intercept_web_search=_should_intercept_web_search,
            proxy_web_search_active=proxy_web_search_active,
            current_adapter=current_adapter,
            orchestrator=orchestrator,
            web_search_processor=self._web_search_processor,
            native_passthrough_handler=self._native_passthrough_handler,
        )

        response = self.streaming_handler.create_response(lifecycle.events())

        # Forward headers the adapter captured at stream start (x-request-id,
        # rate-limit headers); setdefault lets the proxy's own headers win.
        upstream_headers = current_adapter.pop_stream_response_headers()
        if upstream_headers:
            for key, value in upstream_headers.items():
                response.headers.setdefault(key, value)

        # Expose the proxy's own request_id separately so dashboards can look up
        # the request log even when an upstream provider returned x-request-id.
        if req is not None:
            from llm_proxy.core.request_facts import facts_for

            response.headers["X-Proxy-Request-Id"] = facts_for(req).request_id

        trace_id = tracing_registry.get_trace_id()
        trace_header_name = tracing_registry.get_trace_header_name()
        if trace_id is not None:
            response.headers[trace_header_name] = trace_id

        if event_context is not None:
            event_context.response_headers = dict(response.headers)

        return response
