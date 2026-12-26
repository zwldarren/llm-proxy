"""Unit tests for the native passthrough tier's read-ahead.

The prefetch parses only the leading SSE blocks of a Chat Completions-shaped
stream so the provider-fallback signals of the converted path (context-length /
retryable finish reasons, empty streams, upstream HTTP errors) keep working;
everything after the prefetch stays verbatim.
"""

import pytest

from llm_proxy.core.processing.strategies.chunk_parser import OpenAIStreamChunkParser
from llm_proxy.core.processing.stream_prefetch import (
    NATIVE_BLOCKS,
    NativeProtocolPolicy,
    PrefetchPolicy,
    ProtocolNativeDecoder,
    prefetch_stream,
)

pytestmark = pytest.mark.asyncio


async def _prefetch(stream):
    return await prefetch_stream(
        stream,
        decoder=NATIVE_BLOCKS,
        policy=PrefetchPolicy(OpenAIStreamChunkParser()),
    )


def _block(payload: str) -> str:
    return f"data: {payload}\n\n"


def _role_block() -> str:
    return _block('{"id":"1","model":"m","choices":[{"index":0,"delta":{"role":"assistant"}}]}')


def _content_block(text: str = "hi") -> str:
    payload = f'{{"id":"1","model":"m","choices":[{{"index":0,"delta":{{"content":"{text}"}}}}]}}'
    return _block(payload)


def _finish_block(reason: str) -> str:
    return _block(
        f'{{"id":"1","model":"m","choices":[{{"index":0,"delta":{{}},"finish_reason":"{reason}"}}]}}'
    )


async def _stream(*blocks: str):
    for block in blocks:
        yield block


class TestPrefetchNativeBlocks:
    async def test_stops_at_first_meaningful_content(self) -> None:
        stream = _stream(_role_block(), _content_block(), _content_block("rest"))

        result = await _prefetch(stream)

        assert result.stream_started is True
        assert result.context_exceeded is False
        assert result.retryable_stream_finish_reason is None
        # Only the leading blocks are consumed; the rest stays in the stream.
        assert result.first_chunks == [_role_block(), _content_block()]
        remaining = [block async for block in stream]
        assert remaining == [_content_block("rest")]

    async def test_empty_stream_reports_not_started(self) -> None:
        result = await _prefetch(_stream())

        assert result.stream_started is False
        assert result.first_chunks == []

    async def test_error_payload_stream_counts_as_started(self) -> None:
        """A 200-with-error-payload body mirrors the converted path: the
        error key counts as meaningful content (the converted path would
        transform it into an in-band error frame rather than triggering the
        empty-stream fallback), so the prefetch stops and the frame flows to
        the client verbatim."""
        error_block = _block('{"error":{"message":"upstream exploded","code":500}}')

        result = await _prefetch(_stream(error_block))

        assert result.stream_started is True
        assert result.first_chunks == [error_block]

    async def test_done_only_stream_reports_not_started(self) -> None:
        result = await _prefetch(_stream("data: [DONE]\n\n"))

        assert result.stream_started is False

    async def test_context_length_finish_reason_detected(self) -> None:
        result = await _prefetch(_stream(_role_block(), _finish_block("context_length_exceeded")))

        assert result.context_exceeded is True
        assert result.context_exceeded_reason == "context_length_exceeded"
        # A fallback signal ends the read-ahead before the signalling block is
        # replayed: the attempt is about to be replaced or reported, and the
        # caller discards the replay buffer on both branches.
        assert result.stream_started is False
        assert result.first_chunks == [_role_block()]

    async def test_retryable_finish_reason_detected(self) -> None:
        result = await _prefetch(_stream(_role_block(), _finish_block("server_error")))

        assert result.retryable_stream_finish_reason == "server_error"
        assert result.stream_started is False
        assert result.first_chunks == [_role_block()]

    async def test_content_wins_over_later_signals(self) -> None:
        """A stream that reaches meaningful content before any finish reason
        is healthy — the prefetch stops there."""
        result = await _prefetch(
            _stream(_role_block(), _content_block(), _finish_block("context_length_exceeded"))
        )

        assert result.stream_started is True
        assert result.context_exceeded is False

    async def test_upstream_exception_propagates(self) -> None:
        """HTTP errors raised when the generator starts (status check) must
        reach the streaming processor's fallback handler."""

        async def _failing():
            raise RuntimeError("HTTP 502 from upstream")
            yield  # pragma: no cover - marks this as a generator

        with pytest.raises(RuntimeError, match="HTTP 502"):
            await _prefetch(_failing())


def _native_frame(event_type: str, payload: str) -> str:
    return f"event: {event_type}\ndata: {payload}\n\n"


def _native_prefetch(stream, protocol_name: str):
    return prefetch_stream(
        stream,
        decoder=ProtocolNativeDecoder(protocol_name),
        policy=NativeProtocolPolicy(protocol_name),
    )


class TestAnthropicNativePrefetch:
    async def test_stops_at_first_content_and_replays_raw_frames(self) -> None:
        frames = [
            _native_frame(
                "message_start",
                '{"type":"message_start","message":{"id":"msg_1","model":"m"}}',
            ),
            _native_frame("ping", '{"type":"ping"}'),
            _native_frame(
                "content_block_start",
                '{"type":"content_block_start","index":0,'
                '"content_block":{"type":"text","text":""}}',
            ),
            _native_frame(
                "content_block_delta",
                '{"type":"content_block_delta","index":0,'
                '"delta":{"type":"text_delta","text":"Hi"}}',
            ),
            _native_frame(
                "content_block_delta",
                '{"type":"content_block_delta","index":0,'
                '"delta":{"type":"text_delta","text":" there"}}',
            ),
        ]
        stream = _stream(*frames)

        result = await _native_prefetch(stream, "anthropic")

        assert result.stream_started is True
        assert result.first_chunks == frames[:4]
        assert [frame async for frame in stream] == frames[4:]

    async def test_in_band_error_event_is_a_fallback_signal(self) -> None:
        start = _native_frame(
            "message_start",
            '{"type":"message_start","message":{"id":"msg_1","model":"m"}}',
        )
        error = _native_frame(
            "error",
            '{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}',
        )

        result = await _native_prefetch(_stream(start, error), "anthropic")

        assert result.stream_started is False
        assert result.retryable_stream_finish_reason == "overloaded_error"
        assert result.first_chunks == [start]

    async def test_context_stop_reason_is_a_context_signal(self) -> None:
        frame = _native_frame(
            "message_delta",
            '{"type":"message_delta","delta":{"stop_reason":"model_context_window_exceeded"}}',
        )
        decoded = ProtocolNativeDecoder("anthropic").decode(frame)

        signal = NativeProtocolPolicy("anthropic").classify(decoded.payloads)

        assert signal is not None
        assert signal.context_exceeded_reason == "model_context_window_exceeded"

    async def test_payload_type_names_the_event_without_an_event_line(self) -> None:
        frame = 'data: {"type":"content_block_delta","delta":{"text":"Hi"}}\n\n'

        result = await _native_prefetch(_stream(frame), "anthropic")

        assert result.stream_started is True
        assert result.first_chunks == [frame]


class TestResponsesNativePrefetch:
    async def test_stops_at_first_output_delta(self) -> None:
        frames = [
            _native_frame(
                "response.created",
                '{"type":"response.created","response":{"id":"resp_1"}}',
            ),
            _native_frame(
                "response.in_progress",
                '{"type":"response.in_progress","response":{"id":"resp_1"}}',
            ),
            _native_frame(
                "response.output_item.added",
                '{"type":"response.output_item.added","output_index":0,'
                '"item":{"type":"message","role":"assistant","content":[]}}',
            ),
            _native_frame(
                "response.output_text.delta",
                '{"type":"response.output_text.delta","output_index":0,"delta":"Hi"}',
            ),
            _native_frame(
                "response.output_text.delta",
                '{"type":"response.output_text.delta","output_index":0,"delta":" there"}',
            ),
        ]
        stream = _stream(*frames)

        result = await _native_prefetch(stream, "openresponses")

        assert result.stream_started is True
        assert result.first_chunks == frames[:4]
        assert [frame async for frame in stream] == frames[4:]

    async def test_response_failed_is_a_fallback_signal(self) -> None:
        created = _native_frame(
            "response.created",
            '{"type":"response.created","response":{"id":"resp_1"}}',
        )
        failed = _native_frame(
            "response.failed",
            '{"type":"response.failed","response":{"status":"failed",'
            '"error":{"code":"server_error","message":"boom"}}}',
        )

        result = await _native_prefetch(_stream(created, failed), "openresponses")

        assert result.stream_started is False
        assert result.retryable_stream_finish_reason == "server_error"
        assert result.first_chunks == [created]

    async def test_empty_stream_is_not_started(self) -> None:
        result = await _native_prefetch(_stream(), "openresponses")

        assert result.stream_started is False
        assert result.first_chunks == []

    async def test_done_event_without_content_does_not_trigger_empty_fallback(self) -> None:
        completed = _native_frame(
            "response.completed",
            '{"type":"response.completed","response":{"status":"completed"}}',
        )

        result = await _native_prefetch(_stream(completed), "openresponses")

        assert result.stream_started is True
        assert result.first_chunks == [completed]
