"""Streaming response lifecycle for chat completions and generic streams.

``StreamLifecycle`` owns the chat-completions SSE response: first-chunk
replay, heartbeat-gated provider pump, native passthrough shaping, web-search
continuation, finalize/persistence, error framing, and teardown.
``GenericStreamLifecycle`` is the same skeleton for image, speech, and
transcription streams, passing raw provider chunks through unchanged.
"""

import asyncio
from collections.abc import AsyncIterator
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import orjson

from llm_proxy.core.constants import DEFAULT_DISCONNECT_CHECK_INTERVAL
from llm_proxy.core.context import RequestUserContext
from llm_proxy.core.conversion import NativePassthroughHandler
from llm_proxy.core.exceptions import ClientDisconnectedError
from llm_proxy.core.processing.finish_reason import record_native_frame_finish_reason
from llm_proxy.core.processing.stream_assembly import (
    accumulate_native_frame,
    assemble_stream_response_body,
    can_accumulate_native_frames,
    collect_accumulated_choices,
    collect_accumulated_output,
    first_native_log_body,
    flush_pending_accumulation,
    terminal_finish_reason,
    terminal_provider_info,
)
from llm_proxy.core.processing.web_search_streaming import (
    ContinuationState,
    WebSearchStreamProcessor,
    merge_continuation_usage,
)
from llm_proxy.core.provider_stats import KIND_TTFT
from llm_proxy.core.reasoning_cache import try_cache_reasoning_from_blocks
from llm_proxy.core.utils import quiet_aclose
from llm_proxy.observability.cost import finalize_event_cost
from llm_proxy.observability.event_context import EventContext
from llm_proxy.observability.logger import get_logger
from llm_proxy.streaming.handler import ClientDisconnectWatcher
from llm_proxy.streaming.sse_parse import contains_sse_event, parse_sse_data_line

if TYPE_CHECKING:
    from llm_proxy.core.provider_selector import ProviderSelector

logger = get_logger(__name__)

# Emitted while the upstream is silent so fronting CDNs (e.g. Cloudflare) keep
# the connection open while the model ponders.
SSE_KEEPALIVE_COMMENT = ": keep-alive\n\n"

# Default heartbeat interval, overridden by the UI-managed keepalive config.
DEFAULT_HEARTBEAT_INTERVAL_SECONDS = 15.0

# How long the pump teardown waits for a just-finishing provider iteration to
# record its exhaustion before cancelling it (see StreamPumpExhaustion).
_PUMP_SETTLE_GRACE_SECONDS = 0.05


async def safe_cleanup(coro: Any, description: str) -> None:
    """Safely run a cleanup coroutine, logging exceptions but never raising."""
    try:
        await coro
    except asyncio.CancelledError:
        pass
    except Exception as e:
        logger.warning(f"{description}: {e}")


async def close_stream_quietly(stream: Any) -> None:
    """Close a provider stream, swallowing close-time errors."""
    if stream is None:
        return
    with suppress(Exception, asyncio.CancelledError):
        await asyncio.shield(quiet_aclose(stream))


def _experience_counts_as_success(error: Exception | None) -> bool:
    """Whether a finished stream counts as a success for model-experience EWMA.

    A client walking away mid-response is not the model failing.
    """
    return error is None or isinstance(error, ClientDisconnectedError)


def _record_provider_outcome(
    orchestrator: ProviderSelector | None,
    error: Exception | None,
) -> None:
    """Settle the provider circuit breaker for a finished stream.

    Chat streams only get here after first content was prefetched; the breaker
    success/failure must reflect the whole stream, not the marker that started
    it. A client disconnect is neither a provider failure nor a clean proof the
    provider finished, so it is treated as success (the provider was serving).
    """
    if orchestrator is None:
        return
    if _experience_counts_as_success(error):
        orchestrator.record_last_success()
    else:
        orchestrator.record_last_failure(getattr(error, "status_code", None))


async def check_client_disconnect(
    req: Any,
    chunk_count: int,
    interval: int = DEFAULT_DISCONNECT_CHECK_INTERVAL,
    watcher: ClientDisconnectWatcher | None = None,
) -> bool:
    """Poll the client connection every *interval* chunks (and on the first).

    Reports the disconnect only; stopping the provider is the caller's job.
    """
    # Check the first chunk too: the pre-response pipeline can run for minutes.
    if req is None or (chunk_count % interval != 0 and chunk_count != 1):
        return False
    try:
        if watcher is not None:
            disconnected = await watcher.poll()
        else:
            from llm_proxy.streaming.handler import check_client_disconnected

            disconnected = await check_client_disconnected(req)
    except Exception:
        logger.debug("Failed to check client disconnect", exc_info=True)
        return False
    if not disconnected:
        return False
    logger.debug("Client disconnected during stream")
    return True


@dataclass
class StreamPumpExhaustion:
    """Liveness of the pump behind :func:`iterate_chunks_with_comments`.

    The pump records exhaustion itself because its task state is gone by the
    time a client close is processed.
    """

    provider_done: bool = False
    # Chunks the pump has queued that the consumer has not handed on yet.
    pending: int = 0
    # The pump task itself, so a close verdict taken *while* the pump is
    # finishing can wait for that last step (see :meth:`settle`).
    task: asyncio.Task[Any] | None = None

    @property
    def exhausted(self) -> bool:
        """True once the provider stream is fully pumped and fully drained."""
        return self.provider_done and self.pending == 0

    async def settle(self) -> None:
        """Give a pump that is at its very end a bounded moment to record it.

        A close can land one task step before exhaustion; waiting that step
        keeps the last delivered chunk from being logged as an abandonment.
        The wait is bounded so an idle provider still reads as abandoned.
        """
        task = self.task
        if self.provider_done or task is None or task.done():
            return
        # ``asyncio.wait`` reports done/pending and never re-raises the task's error.
        await asyncio.wait({task}, timeout=_PUMP_SETTLE_GRACE_SECONDS)


async def iterate_chunks_with_comments(
    stream: AsyncIterator[Any],
    *,
    interval: float,
    comment: str | None,
    exhaustion: StreamPumpExhaustion | None = None,
):
    """Iterate chunks, emitting an SSE comment frame during silent gaps.

    One pump task owns the upstream iterator and feeds a bounded queue, so slow
    clients still backpressure the provider. ``exhaustion`` may be shared with
    the caller to read liveness at teardown.
    """
    if interval <= 0:
        interval = DEFAULT_HEARTBEAT_INTERVAL_SECONDS
    if exhaustion is None:
        exhaustion = StreamPumpExhaustion()

    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue(maxsize=256)

    async def _pump() -> None:
        try:
            async for chunk in stream:
                exhaustion.pending += 1
                await queue.put(("chunk", chunk))
            # Recorded before the end marker: the latch survives a teardown cancel.
            exhaustion.provider_done = True
            await queue.put(("end", None))
        except Exception as e:
            await queue.put(("error", e))

    pump_task = asyncio.ensure_future(_pump())
    exhaustion.task = pump_task
    try:
        while True:
            try:
                kind, payload = await asyncio.wait_for(queue.get(), timeout=interval)
            except TimeoutError:
                if pump_task.done() and queue.empty():
                    # Dead pump without end/error (external cancel): stop
                    # instead of heartbeating forever.
                    return
                if comment is not None:
                    # Comments are raw SSE, not protocol data.
                    yield ("comment", comment)
                continue
            if kind == "end":
                return
            if kind == "error":
                raise payload
            exhaustion.pending -= 1
            yield ("chunk", payload)
    finally:
        if not pump_task.done():
            # Give a provider one event-loop turn to record exhaustion, so a
            # clean close racing EOF is not logged as an abandonment.
            if not exhaustion.provider_done:
                with suppress(Exception, asyncio.CancelledError):
                    await asyncio.wait_for(
                        asyncio.shield(pump_task), timeout=_PUMP_SETTLE_GRACE_SECONDS
                    )
            if not pump_task.done():
                pump_task.cancel()
            with suppress(Exception, asyncio.CancelledError):
                await pump_task


class StreamLifecycle:
    """SSE lifecycle for a streaming chat-completion response.

    Every branch of the old ``stream_generator`` closure is a method here; one
    instance drives exactly one response.
    """

    def __init__(
        self,
        *,
        first_chunks: list[str],
        stream: Any,
        transformer: Any,
        stream_request: Any,
        event_context: EventContext | None,
        tracing_registry: Any,
        exit_stack: Any,
        req: Any = None,
        cancel_token: asyncio.Event | None = None,
        native_streaming: bool = False,
        protocol_name: str | None = None,
        config_manager: Any = None,
        response_store: Any = None,
        on_request_completed: Any = None,
        heartbeat_interval: float = DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
        heartbeat_comment: str | None = None,
        web_search_interceptor: Any = None,
        web_search_tool_config: Any = None,
        should_intercept_web_search: bool = False,
        proxy_web_search_active: bool = False,
        current_adapter: Any = None,
        orchestrator: ProviderSelector | None = None,
        web_search_processor: WebSearchStreamProcessor | None = None,
        native_passthrough_handler: NativePassthroughHandler | None = None,
    ) -> None:
        self.first_chunks = first_chunks
        self.stream = stream
        self.transformer = transformer
        self.stream_request = stream_request
        self.event_context = event_context
        self.tracing_registry = tracing_registry
        self.exit_stack = exit_stack
        self.req = req
        self.cancel_token = cancel_token
        # Watches the ASGI receive channel on a background task, so the pump
        # never blocks on a disconnect that is not coming.
        self.disconnect_watcher = ClientDisconnectWatcher(req) if req is not None else None
        self.native_streaming = native_streaming
        self.protocol_name = protocol_name
        self.config_manager = config_manager
        self.response_store = response_store
        self.on_request_completed = on_request_completed
        self.heartbeat_interval = heartbeat_interval
        self.heartbeat_comment = heartbeat_comment
        self.web_search_interceptor = web_search_interceptor
        self.web_search_tool_config = web_search_tool_config
        self.should_intercept_web_search = should_intercept_web_search
        self.proxy_web_search_active = proxy_web_search_active
        self.current_adapter = current_adapter
        self.orchestrator = orchestrator
        self.web_search_processor = web_search_processor or WebSearchStreamProcessor()
        self.native_passthrough_handler = native_passthrough_handler or NativePassthroughHandler()

        # Mutable lifecycle state (one instance drives exactly one response).
        self.stream_error: Exception | None = None
        # The socket is gone: stop pumping and skip client-facing work.
        self.client_gone = False
        # The abandonment verdict (a 499): a close that actually cost the client
        # output, unlike a clean close after the full payload.
        self.client_disconnected = False
        self.chunk_count = 0
        self.first_chunk_time: datetime | None = None
        # All success frames yielded: a close from here is clean, not a 499.
        self._terminal_frames_delivered = False
        # Native OpenResponses upstreams may already end with the literal [DONE].
        self._saw_done_marker = False
        # Read before ``finalize()`` clears it (protocols reset their pending reason there).
        self._finish_reason: str | None = None
        # Provider extras (stop_sequence, stop_details, container, diagnostics).
        self._terminal_provider_info: dict[str, Any] | None = None
        # Read at teardown to tell a complete delivery from an abandonment.
        self._pump_exhaustion = StreamPumpExhaustion()
        self.state = ContinuationState(transformer=transformer, stream_request=stream_request)

    async def events(self) -> AsyncIterator[str]:
        """Yield the SSE frames for this response."""
        try:
            if self.event_context is not None:
                self.event_context.is_streaming = True
                self.event_context.transformer = self.transformer
                # Native frames bypass the transformer; protocols that cannot
                # reassemble a log body keep raw SSE instead.
                if (
                    self.native_streaming
                    and self._native_raw_capture_needed()
                    and self.event_context.should_capture_full_body
                ):
                    self.event_context.should_capture_raw_stream = True
            await self.tracing_registry.on_stream_start(self.stream_request, self.event_context)

            async for frame in self._replay_first_chunks():
                yield frame

            async for frame in self._pump_provider_stream():
                yield frame

            async for frame in self._pump_web_search_continuation():
                yield frame

            if (
                self.native_streaming
                and self.protocol_name == "openresponses"
                and not self._cancel_requested()
                and not self.client_gone
            ):
                terminal_seen = bool(
                    getattr(getattr(self.transformer, "state", None), "native_terminal_seen", False)
                )
                if not terminal_seen:
                    missing = getattr(self.transformer, "native_missing_terminal_frames", None)
                    if callable(missing):
                        frames = missing()
                        if frames:
                            yield frames
                if not self._saw_done_marker:
                    yield "data: [DONE]\n\n"

            if not self.native_streaming and not self.client_disconnected:
                # The finalize frame carries [DONE], which some SDKs act on by
                # dropping the socket while persistence is still running. Arm
                # the verdict before yielding: the work it depends on is done.
                self._terminal_frames_delivered = True
                async for frame in self._finalize_and_cache():
                    # A client that hung up holding the full response gets no
                    # more bytes, but finalizing still runs and logs a success.
                    if not self.client_gone:
                        yield frame
            elif self.native_streaming and not self.client_disconnected:
                # Native tiers skip ``_finalize_and_cache`` but still cache the
                # reasoning accumulated from the forwarded frames.
                self._cache_native_reasoning()

            # Persist store=true responses for previous_response_id and
            # GET /v1/responses/{id}. Skipped on abandonment (partial snapshot).
            await self._persist_response()
        except asyncio.CancelledError, GeneratorExit:
            # A close after the full payload is a success, even if the SDK
            # dropped the socket on [DONE] while persistence was still running.
            if self._markable_abandonment():
                self._mark_disconnected()
            raise
        except Exception as e:
            async for frame in self._handle_stream_error(e):
                yield frame
        finally:
            await self._teardown()

    # -- state helpers ------------------------------------------------

    @staticmethod
    def _is_terminal_frame(frame: str) -> bool:
        """Whether an SSE frame is a protocol terminal, not model text.

        Matching whole-frame substrings would let model-authored text fake a
        completion and suppress the abandonment accounting.
        """
        for raw_line in frame.splitlines():
            line = raw_line.strip()
            if not line.startswith("data:") and not line.startswith("event:"):
                continue
            field, _, value = line.partition(":")
            value = value.strip()
            if field == "event":
                if value == "message_stop":
                    return True
                continue
            if value == "[DONE]":
                return True
            if not value.startswith("{"):
                continue
            try:
                parsed = orjson.loads(value)
            except orjson.JSONDecodeError:
                continue
            if isinstance(parsed, dict) and parsed.get("type") in (
                "response.completed",
                "response.done",
                "message_stop",
                # A truncated or failed turn still arrives as a complete frame:
                # the client holds the whole answer (or error), so it is clean.
                "response.incomplete",
                "response.failed",
            ):
                return True
        return False

    def _note_terminal_frame(self, frame: Any) -> None:
        """Arm the delivered verdict before a terminal frame is yielded.

        Once the client holds the full response, a socket it drops afterwards
        (the SDK acting on [DONE]/message_stop) is a clean close, not a 499.
        """
        if self._terminal_frames_delivered or self.client_gone:
            return
        if isinstance(frame, str) and self._is_terminal_frame(frame):
            self._terminal_frames_delivered = True

    def _markable_abandonment(self) -> bool:
        """Whether a premature close is a real abandonment.

        False once every success frame was delivered, or once the pump ran dry
        with everything it queued delivered: the client has the full response.
        """
        if self._terminal_frames_delivered:
            return False
        return not self._pump_exhaustion.exhausted

    def _mark_disconnected(self) -> None:
        """Record the abandonment (client_gone + client_disconnected + error) once."""
        self.client_gone = True
        self.client_disconnected = True
        if self.stream_error is None:
            self.stream_error = ClientDisconnectedError()

    def _cancel_requested(self) -> bool:
        return self.cancel_token is not None and self.cancel_token.is_set()

    def _stop_provider(self) -> None:
        """Tell the provider-side stream loops to stop pushing data.

        Only safe after the abandonment verdict is on record: the loops react
        by breaking out of their read loop, which reaches the pump as a natural
        end-of-stream and would forge the exhaustion the verdict reads.
        """
        if self.cancel_token is not None:
            self.cancel_token.set()

    # -- lifecycle phases ---------------------------------------------

    async def _replay_first_chunks(self) -> AsyncIterator[str]:
        for chunk in self.first_chunks:
            if self.native_streaming:
                # Peeked native blocks need the same bookkeeping as pumped ones.
                chunk = self._shape_native_chunk(chunk)
                if chunk is None:
                    continue
            is_first_chunk = self.first_chunk_time is None
            if is_first_chunk:
                self.first_chunk_time = datetime.now(UTC)
            if self.event_context is not None:
                self.event_context.first_chunk_time = self.first_chunk_time
                if (
                    is_first_chunk
                    and self.orchestrator is not None
                    and self.event_context.ttft_ms is not None
                ):
                    self.orchestrator.record_last_latency(
                        self.event_context.ttft_ms, kind=KIND_TTFT
                    )
            await self.tracing_registry.on_stream_chunk(
                self.stream_request, chunk, self.event_context
            )
            self._note_terminal_frame(chunk)
            yield chunk

    async def _pump_provider_stream(self) -> AsyncIterator[str]:
        async for kind, payload in iterate_chunks_with_comments(
            self.stream,
            interval=self.heartbeat_interval,
            comment=self.heartbeat_comment,
            exhaustion=self._pump_exhaustion,
        ):
            if kind == "comment":
                if not self.client_gone and not self._cancel_requested():
                    yield payload
                continue
            chunk = payload
            if not isinstance(chunk, (str, dict)):
                continue
            if self._cancel_requested():
                logger.debug("Stream cancelled by cancel_token, stopping chunk iteration")
                return

            if self.native_streaming:
                chunk = self._shape_native_chunk(chunk)
                if chunk is None:
                    # Bookkeeping-only frame (e.g. usage the client did not ask for).
                    continue
                self._note_terminal_frame(chunk)
                await self.tracing_registry.on_stream_chunk(
                    self.stream_request, chunk, self.event_context
                )
                yield chunk
                self.chunk_count += 1
                if await self._poll_disconnect():
                    return
                continue

            transformed = self.transformer.transform(chunk)
            if transformed:
                self._note_terminal_frame(transformed)
                await self.tracing_registry.on_stream_chunk(
                    self.stream_request, transformed, self.event_context
                )
                yield transformed
                self.chunk_count += 1
                if await self._poll_disconnect():
                    return

        # Reached only on natural exhaustion. Transformed protocols still owe
        # the finalize() frame, whose call site arms the verdict itself.
        if self.native_streaming and not self.should_intercept_web_search:
            self._terminal_frames_delivered = True

    def _shape_native_chunk(self, chunk: Any) -> Any:
        """Rewrite a native passthrough chunk per protocol before emitting.

        Returns the frame to emit, or ``None`` for bookkeeping-only frames.
        """
        handler = self.native_passthrough_handler
        if isinstance(chunk, str) and contains_sse_event(chunk, "message_start"):
            # Mask the upstream's internal model name with the client's alias.
            chunk = handler.inject_model_into_anthropic_message_start(
                chunk, self.stream_request.echo_model
            )
        # Feed the request-log accumulator; each transformer decides what it can
        # rebuild from native frames.
        self._accumulate_native_chunk(chunk)
        # Native tiers skip the transformer, so read the terminal reason off
        # the wire frame before the protocol branches below.
        if self.event_context is not None:
            record_native_frame_finish_reason(self.event_context, self.protocol_name, chunk)
        if self.protocol_name == "anthropic":
            handler.maybe_capture_native_streaming_usage(chunk, self.event_context)
        elif self.protocol_name == "openai":
            chunk = handler.handle_native_openai_chunk(
                chunk, self.stream_request, self.event_context, self.current_adapter
            )
        elif self.protocol_name == "openresponses":
            observe = getattr(self.transformer, "observe_native_frame", None)
            if callable(observe):
                observe(chunk)
            # Rewrite the snapshot's model to the client-requested alias.
            rewritten = handler.maybe_capture_native_openresponses(
                chunk,
                self.transformer,
                self.event_context,
                model=self.stream_request.echo_model,
            )
            if rewritten is not None:
                chunk = rewritten
            if isinstance(chunk, str) and any(
                parse_sse_data_line(line) == "[DONE]" for line in chunk.splitlines()
            ):
                self._saw_done_marker = True
        return chunk

    def _accumulate_native_chunk(self, chunk: Any) -> None:
        """Feed a native frame to the transformer's accumulator.

        Runs for the request log when full-body capture is on, and always for
        the reasoning cache on delta protocols (whose accumulation is the only
        reasoning source at stream end). Snapshot protocols write the cache
        from their terminal snapshot, so their accumulation stays log-gated.
        """
        context = self.event_context
        if context is None:
            return
        logging_needs_accumulation = (
            context.should_capture_full_body and not context.should_capture_raw_stream
        )
        if not logging_needs_accumulation and self.protocol_name not in (
            "openai",
            "anthropic",
        ):
            return
        accumulate_native_frame(self.transformer, chunk)

    def _native_raw_capture_needed(self) -> bool:
        """Whether a native stream must buffer raw SSE because its transformer
        cannot rebuild a body from native frames.
        """
        return not can_accumulate_native_frames(self.transformer)

    async def _poll_disconnect(self) -> bool:
        """Check for client disconnect; on a real abandonment, record it.

        Uses the teardown verdict, and settles the pump race first, so a client
        that hangs up after the last chunk is a clean close. The provider is
        stopped only after the verdict is on record.
        """
        disconnected = await check_client_disconnect(
            self.req, self.chunk_count, watcher=self.disconnect_watcher
        )
        if not disconnected:
            return False
        self.client_gone = True
        await self._pump_exhaustion.settle()
        if self._markable_abandonment():
            self._mark_disconnected()
            self._stop_provider()
        return True

    async def _pump_web_search_continuation(self) -> AsyncIterator[str]:
        if not self.should_intercept_web_search or self.client_gone:
            return
        # A continuation round generates more tokens: a close from here is a
        # real abandonment until the round's frames are all out.
        self._terminal_frames_delivered = False
        self._pump_exhaustion = StreamPumpExhaustion()
        async for kind, payload in iterate_chunks_with_comments(
            self.web_search_processor.generate_continuation(
                self.state,
                web_search_interceptor=self.web_search_interceptor,
                web_search_tool_config=self.web_search_tool_config,
                proxy_web_search_active=self.proxy_web_search_active,
                current_adapter=self.current_adapter,
                tracing_registry=self.tracing_registry,
                event_context=self.event_context,
                cancel_token=self.cancel_token,
            ),
            interval=self.heartbeat_interval,
            comment=self.heartbeat_comment,
            exhaustion=self._pump_exhaustion,
        ):
            if kind == "comment":
                # Same gating as the main loop: comments stop once the client is gone.
                if not self.client_gone and not self._cancel_requested():
                    yield payload
                continue
            if self._cancel_requested():
                return
            yield payload
        # The continuation round finished: its frames are all out.
        self._terminal_frames_delivered = True

    def _hop_transformers(self) -> list[Any]:
        """Every transformer that served a hop of this response, in order."""
        hops: list[Any] = []
        for candidate in (*self.state.transformers, self.transformer, self.state.transformer):
            if candidate is None:
                continue
            if not any(existing is candidate for existing in hops):
                hops.append(candidate)
        return hops

    async def _finalize_and_cache(self) -> AsyncIterator[str]:
        state = self.state
        hops = self._hop_transformers()
        if state.depth > 0 and len(hops) > 1:
            for hop in hops:
                if hop is not state.transformer:
                    merge_continuation_usage(hop, state.transformer)

        # Read before finalize(): protocols clear their pending stop reason there.
        self._finish_reason = terminal_finish_reason(state.transformer)
        self._terminal_provider_info = terminal_provider_info(state.transformer)
        # The converted tier's reason is already in the client's vocabulary.
        if self.event_context is not None:
            self.event_context.record_finish_reason(self._finish_reason)
            self.event_context.update_provider_info(self._terminal_provider_info)
        final_chunk = state.transformer.finalize()
        if final_chunk:
            await self.tracing_registry.on_stream_chunk(
                state.stream_request, final_chunk, self.event_context
            )
            yield final_chunk

        # Cache real reasoning paired with its tool calls so a later turn can
        # restore it even when the client strips reasoning. Continuations split
        # the output across several transformers, so flush and cache every hop.
        flush_pending_accumulation(hops)
        self._cache_accumulated_reasoning(*hops)

    def _cache_native_reasoning(self) -> None:
        """Cache reasoning accumulated from native-passthrough frames.

        Native tiers skip ``_finalize_and_cache``, so the reasoning cache is
        fed from the frames accumulated for the request log.
        """
        transformers = self._hop_transformers()
        flush_pending_accumulation(transformers)
        self._cache_accumulated_reasoning(*transformers)

    def _cache_accumulated_reasoning(self, *transformers: Any) -> None:
        """Cache reasoning from each transformer's accumulated output.

        The output can be split across two transformers, and the same
        transformer may be passed twice; cache each exactly once. Never fatal.
        """
        seen: set[int] = set()
        for target in transformers:
            if id(target) in seen:
                continue
            seen.add(id(target))
            try_cache_reasoning_from_blocks(
                target.get_accumulated_output(),
                response_id=getattr(target, "response_id", "") or "",
                tenant=getattr(self.stream_request, "tenant_id", None)
                or (self.event_context.api_key_name if self.event_context is not None else None),
            )

    async def _persist_response(self) -> None:
        # Gated on the abandonment verdict, not socket liveness: a fully
        # received response is persisted even if the client hung up on the last
        # frame, so previous_response_id continuations remain reachable.
        if (
            self.response_store is not None
            and not self.client_disconnected
            and not self._cancel_requested()
        ):
            await safe_cleanup(
                self.transformer.finalize_persistence(
                    self.stream_request,
                    self.response_store,
                    self.event_context,
                ),
                "Failed to persist streamed response",
            )

    async def _handle_stream_error(self, e: Exception) -> AsyncIterator[str]:
        self.stream_error = e
        if self.event_context is not None:
            self.event_context.error_message = str(e)
        await self.tracing_registry.on_error(self.state.stream_request, e, self.event_context)
        # Error wire shaping is owned by each protocol-side transformer.
        for frame in self.transformer.error_frames(e):
            yield frame
        if self.should_intercept_web_search:
            user = (
                RequestUserContext.from_event_context(self.event_context)
                if self.event_context is not None
                else None
            )
            await self.web_search_processor.process_streaming_web_search(
                self.transformer,
                self.web_search_interceptor,
                self.web_search_tool_config,
                user=user,
            )

    def _assemble_logged_response_body(self) -> None:
        """Reassemble the streamed response for the request log.

        Skipped when raw capture is on, or when the native tier cannot rebuild
        the body. Best-effort: a marker is stored if reassembly fails.
        """
        context = self.event_context
        if context is None or not context.should_capture_full_body:
            return
        if context.should_capture_raw_stream:
            # Per-chunk capture already holds the raw SSE text.
            return
        transformers = self._hop_transformers()
        # A stream cut before its terminal event (client abort, upstream cut)
        # must flush its buffered content; finalize() clears the buffers.
        flush_pending_accumulation(transformers)
        if self.native_streaming:
            # A protocol that carries the whole response on its terminal event
            # needs no reassembly; the raw-capture case returned above.
            snapshot = first_native_log_body(transformers)
            if snapshot is not None:
                context.assembled_response_body = snapshot
                return
        context.assembled_response_body = assemble_stream_response_body(
            context,
            protocol_name=self.protocol_name,
            response_id=getattr(self.transformer, "response_id", "") or "",
            model=getattr(self.stream_request, "user_facing_model", None) or context.model or "",
            output=collect_accumulated_output(transformers),
            finish_reason=self._finish_reason or terminal_finish_reason(self.state.transformer),
            provider_info=self._terminal_provider_info
            or terminal_provider_info(self.state.transformer),
            choices=collect_accumulated_choices(transformers),
        )

    async def _teardown(self) -> None:
        if self.event_context is not None:
            info = self._terminal_provider_info
            if info is None:
                info = terminal_provider_info(self.transformer)
            if info:
                self.event_context.update_provider_info(info)
        if self.disconnect_watcher is not None:
            await safe_cleanup(
                self.disconnect_watcher.aclose(),
                "Failed to stop client disconnect watcher",
            )
        if self.stream is not None:
            await safe_cleanup(
                asyncio.shield(quiet_aclose(self.stream)),
                f"Failed to close provider stream for {self.state.stream_request.model}",
            )
        await safe_cleanup(
            asyncio.shield(self.exit_stack.aclose()),
            "Failed to close adapter exit stack",
        )
        if self.event_context is not None and self.config_manager is not None:
            await safe_cleanup(
                finalize_event_cost(self.event_context, self.config_manager),
                "Failed to finalize event cost",
            )
        # Fire the post-request hook only after the stream finished.
        _record_provider_outcome(self.orchestrator, self.stream_error)
        if self.orchestrator is not None and _experience_counts_as_success(self.stream_error):
            await safe_cleanup(
                self.orchestrator.pin_last_selected_provider(),
                "Failed to persist sticky provider",
            )
        if self.event_context is not None and self.on_request_completed is not None:
            await safe_cleanup(
                self.on_request_completed(
                    self.event_context, _experience_counts_as_success(self.stream_error)
                ),
                "Failed to call on_request_completed",
            )
        # Reassemble the body after cost finalization, so usage is on the context.
        self._assemble_logged_response_body()
        await safe_cleanup(
            self.tracing_registry.on_stream_end(
                self.state.stream_request,
                self.event_context,
                error=self.stream_error,
            ),
            "Failed to call on_stream_end for tracing registry",
        )


class GenericStreamLifecycle:
    """Lifecycle for the generic streams: image, speech, transcription.

    Reuses the ``StreamLifecycle`` skeleton (tracing, teardown, post-request
    hook) but passes raw provider chunks through: generic streams have no
    transformer and may carry binary payloads.
    """

    def __init__(
        self,
        *,
        stream: Any,
        stream_request: Any,
        event_context: EventContext | None,
        tracing_registry: Any,
        streaming_stack: Any,
        config_manager: Any = None,
        on_request_completed: Any = None,
        orchestrator: ProviderSelector | None = None,
        trace_chunks: bool = False,
        chunk_observer: Any = None,
    ) -> None:
        self.stream = stream
        self.stream_request = stream_request
        self.event_context = event_context
        self.tracing_registry = tracing_registry
        self.streaming_stack = streaming_stack
        self.config_manager = config_manager
        self.on_request_completed = on_request_completed
        self.orchestrator = orchestrator
        self.trace_chunks = trace_chunks
        self.chunk_observer = chunk_observer
        # Capture the stream error so it can be forwarded to on_stream_end.
        self.stream_error: Exception | None = None
        # The last payload was handed over: a close from here is clean.
        self._response_fully_delivered = False
        # Read at teardown; one stream per instance.
        self._pump_exhaustion = StreamPumpExhaustion()

    def _record_abandonment(self) -> None:
        """Record a client abandonment (499) when the payload was cut short.

        A fully pumped and drained stream delivered its complete output; only a
        still-open or under-drained pump becomes a ClientDisconnectedError.
        """
        if self._response_fully_delivered or self._pump_exhaustion.exhausted:
            return
        self.stream_error = ClientDisconnectedError()
        if self.event_context is not None:
            self.event_context.error_message = str(self.stream_error)

    async def events(self) -> AsyncIterator[Any]:
        if self.event_context is not None and self.trace_chunks:
            # Generic streams have no transformer and no reassembly step, so the
            # raw SSE frames are the only body the request log can store.
            self.event_context.should_capture_raw_stream = (
                self.event_context.should_capture_full_body
            )
        await self.tracing_registry.on_stream_start(self.stream_request, self.event_context)
        try:
            async for kind, payload in iterate_chunks_with_comments(
                self.stream,
                # No heartbeat comment: this interval only paces the queue read.
                interval=DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
                comment=None,
                exhaustion=self._pump_exhaustion,
            ):
                if kind != "chunk":
                    continue
                if self.trace_chunks:
                    await self.tracing_registry.on_stream_chunk(
                        self.stream_request, payload, self.event_context
                    )
                if self.chunk_observer is not None:
                    with suppress(Exception):
                        self.chunk_observer(payload)
                yield payload
            # Fully pumped and drained: the client has the complete output.
            self._response_fully_delivered = True
        except asyncio.CancelledError, GeneratorExit:
            # A close after the full payload stays a clean success.
            self._record_abandonment()
            raise
        except Exception as e:
            self.stream_error = e
            if self.event_context:
                self.event_context.error_message = str(e)
            await self.tracing_registry.on_error(self.stream_request, e, self.event_context)
            raise
        finally:
            with suppress(Exception, asyncio.CancelledError):
                if self.stream is not None:
                    await asyncio.shield(quiet_aclose(self.stream))
                if self.event_context is not None:
                    await finalize_event_cost(self.event_context, self.config_manager)
                # Post-request hook (model-experience observation).
                _record_provider_outcome(self.orchestrator, self.stream_error)
                if self.orchestrator is not None and _experience_counts_as_success(
                    self.stream_error
                ):
                    await safe_cleanup(
                        self.orchestrator.pin_last_selected_provider(),
                        "Failed to persist sticky provider",
                    )
                if self.event_context is not None and self.on_request_completed is not None:
                    await self.on_request_completed(
                        self.event_context, _experience_counts_as_success(self.stream_error)
                    )
                await self.tracing_registry.on_stream_end(
                    self.stream_request, self.event_context, error=self.stream_error
                )
                await asyncio.shield(self.streaming_stack.aclose())
