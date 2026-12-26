"""The terminal finish reason reaches ``log_metadata`` from every tier.

A row's token counts cannot say whether the model finished or the gateway cut
the turn, so each tier records the reason it observed: the converted stream from
the transformer, a native stream from the terminal frame, a non-streaming
response from the response object (or the verbatim body the passthrough tier
keeps in ``provider_info``).

The upstream's own reason is kept beside the normalized one where the provider
reports both — an OpenRouter ``native_finish_reason`` turns a Gemini
``MALFORMED_RESPONSE`` (reported as a plain ``stop``) into a visible fact.
"""

from llm_proxy.core.processing.finish_reason import (
    record_native_frame_finish_reason,
    record_response_finish_reason,
)
from llm_proxy.models.internal import InternalResponse
from llm_proxy.observability.event_context import EventContext


def _context() -> EventContext:
    return EventContext(request_id="req-1", trace_id="trace-1", model="m")


def _raw_response(body: dict) -> InternalResponse:
    """A passthrough response: no parsed blocks, the upstream body preserved."""
    return InternalResponse(
        id="r1",
        model="m",
        output=[],
        provider_info={"_raw_response_body": body},
    )


class TestRecordFinishReason:
    """The capture object's own merge rule."""

    def test_a_reason_lands_in_the_metadata(self):
        context = _context()
        context.record_finish_reason("stop")
        assert context.metadata["finish_reason"] == "stop"

    def test_the_upstream_reason_rides_alongside(self):
        context = _context()
        context.record_finish_reason("stop", native="MALFORMED_RESPONSE")
        assert context.metadata["finish_reason"] == "stop"
        assert context.metadata["native_finish_reason"] == "MALFORMED_RESPONSE"

    def test_a_repeated_terminal_frame_keeps_the_reason(self):
        """Providers repeat the reason on the usage frame; later wins, same value."""
        context = _context()
        context.record_finish_reason("tool_calls")
        context.record_finish_reason("tool_calls")
        assert context.metadata["finish_reason"] == "tool_calls"

    def test_an_empty_observation_cannot_withdraw_a_reason(self):
        context = _context()
        context.record_finish_reason("length")
        context.record_finish_reason(None)
        context.record_finish_reason("", native="")
        assert context.metadata["finish_reason"] == "length"


class TestRecordResponseFinishReason:
    """The non-streaming response object (parsed or verbatim)."""

    def test_a_parsed_response_carries_its_own_reason(self):
        context = _context()
        response = InternalResponse(id="r1", model="m", output=[], finish_reason="length")
        record_response_finish_reason(context, response)
        assert context.metadata["finish_reason"] == "length"

    def test_a_passthrough_body_is_read_for_the_reason(self):
        """The passthrough tiers never build parsed blocks: the reason is on the wire."""
        context = _context()
        response = _raw_response({"choices": [{"finish_reason": "stop"}]})
        record_response_finish_reason(context, response, "openai")
        assert context.metadata["finish_reason"] == "stop"

    def test_the_upstream_reason_reaches_the_row(self):
        context = _context()
        response = response_with_native_reason(["MALFORMED_RESPONSE"])
        record_response_finish_reason(context, response)
        assert context.metadata["native_finish_reason"] == "MALFORMED_RESPONSE"

    def test_an_empty_native_list_is_not_a_reason(self):
        context = _context()
        response = response_with_native_reason([])
        record_response_finish_reason(context, response)
        assert "native_finish_reason" not in context.metadata


def response_with_native_reason(reasons: list[str]) -> InternalResponse:
    return InternalResponse(
        id="r1",
        model="m",
        output=[],
        finish_reason="stop",
        provider_info={"native_finish_reasons": reasons},
    )


class TestRecordNativeFrameFinishReason:
    """The native passthrough tiers read the reason off the frame itself."""

    def test_a_chat_frame(self):
        context = _context()
        frame = (
            'data: {"choices":[{"delta":{},"finish_reason":"tool_calls",'
            '"native_finish_reason":"completed"}]}\n\n'
        )
        record_native_frame_finish_reason(context, "openai", frame)
        assert context.metadata["finish_reason"] == "tool_calls"
        assert context.metadata["native_finish_reason"] == "completed"

    def test_a_delta_frame_is_left_alone(self):
        """Every chat delta carries ``finish_reason: null``; none of them parses."""
        context = _context()
        for null in ('"finish_reason":null', '"finish_reason": null'):
            frame = f'data: {{"choices":[{{"delta":{{"content":"hi"}},{null}}}]}}\n\n'
            record_native_frame_finish_reason(context, "openai", frame)
        assert "finish_reason" not in context.metadata

    def test_a_responses_delta_is_left_alone(self):
        """A Responses delta restates a status on every event; only terminal ones count."""
        context = _context()
        frame = (
            "event: response.in_progress\n"
            'data: {"type":"response.in_progress","response":{"status":"in_progress"}}\n\n'
        )
        record_native_frame_finish_reason(context, "openresponses", frame)
        assert "finish_reason" not in context.metadata

    def test_an_anthropic_message_delta(self):
        context = _context()
        frame = (
            'event: message_delta\ndata: {"type":"message_delta",'
            '"delta":{"stop_reason":"max_tokens"}}\n\n'
        )
        record_native_frame_finish_reason(context, "anthropic", frame)
        assert context.metadata["finish_reason"] == "max_tokens"

    def test_an_openresponses_terminal_snapshot(self):
        context = _context()
        frame = (
            "event: response.incomplete\n"
            'data: {"type":"response.incomplete","response":{"status":"incomplete",'
            '"incomplete_details":{"reason":"max_output_tokens"}}}\n\n'
        )
        record_native_frame_finish_reason(context, "openresponses", frame)
        assert context.metadata["finish_reason"] == "incomplete"
        assert context.metadata["native_finish_reason"] == "max_output_tokens"

    def test_a_non_sse_chunk_is_ignored(self):
        context = _context()
        record_native_frame_finish_reason(context, "openai", {"choices": []})
        assert "finish_reason" not in context.metadata


class TestLogMetadataCarriesIt:
    """The row's ``log_metadata`` is where the fact has to end up."""

    def test_metadata_flows_into_the_row(self):
        from llm_proxy.config.types.logging_config import LoggingConfig
        from llm_proxy.observability.store import build_log_metadata

        context = _context()
        context.record_finish_reason("length", native="max_output_tokens")

        log_metadata = build_log_metadata(
            metadata=context.metadata,
            is_api_endpoint=False,
            request_type="chat",
            config=LoggingConfig(),
        )

        assert log_metadata["finish_reason"] == "length"
        assert log_metadata["native_finish_reason"] == "max_output_tokens"


class TestBatchedFinishReasonFrames:
    def test_batched_frame_with_null_increment_and_terminal_value(self):
        context = _context()
        frame = (
            'data: {"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":null}]}\n\n'
            'data: {"choices":[{"index":0,"delta":{},"finish_reason":"length"}]}\n\n'
        )
        record_native_frame_finish_reason(context, "openai", frame)
        assert context.metadata["finish_reason"] == "length"
