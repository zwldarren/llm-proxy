"""Native chat-completions streaming passthrough (openai protocol).

Covers the OpenAICompatibleBase native stream tier: capability gating
(``native_passthrough`` flag, reasoning-echo veto), body preparation (the native
stream sends the body the converted-path builder produced, including the forced
``include_usage`` — the forcing itself lives on the shared convergence point and
is covered by ``tests/core/test_conversion_tiers.py``), and the verbatim-frame
bookkeeping in ``NativePassthroughHandler.handle_native_openai_chunk``.
"""

import copy
from typing import Any
from unittest.mock import MagicMock

import pytest

from llm_proxy.core.conversion import NativePassthroughHandler, plan_conversion
from llm_proxy.models import (
    ConversationContext,
    ConversionTier,
    InternalRequest,
    Message,
    TextBlock,
)
from llm_proxy.models.types import StreamOptions
from llm_proxy.observability.event_context import EventContext
from llm_proxy.providers.openai_compatible._base import OpenAICompatibleBase


def _record(ctx: Any) -> Any:
    """The usage record the capture path wrote."""
    assert ctx.usage is not None, "no usage record was captured"
    return ctx.usage


def _context() -> EventContext:
    """A real capture object for the usage bookkeeping.

    A ``MagicMock`` accepted the old unconditional attribute assignments and
    would swallow a projection rule change; the real object distinguishes
    ``None`` (not reported) from a reported zero.
    """
    return EventContext(request_id="req_native", trace_id="trace_native", model="test-model")


def _adapter(**kwargs) -> OpenAICompatibleBase:
    return OpenAICompatibleBase(
        api_key="test-key",
        base_url="https://upstream.example/v1",
        **kwargs,
    )


def _request(model: str = "glm-5") -> MagicMock:
    req = MagicMock()
    req.model = model
    req.protocol_name = "openai"
    req.native_request_disabled = False
    req.previous_response_materialized = False
    req._raw_protocol_data = None
    return req


def _request_with_stash(
    raw: dict, model: str = "glm-5", stream_options: StreamOptions | None = None
) -> InternalRequest:
    """A real request (not a MagicMock) so ``_stream_body`` can actually build.

    The native-stream tests below must exercise the real builder: the forced
    ``include_usage`` is applied on the shared convergence point inside it, and a
    stubbed ``_stream_body`` would test a path that no longer exists.
    """
    req = InternalRequest(
        model=model,
        conversation=ConversationContext(
            messages=[Message(role="user", content=[TextBlock(text="hi")])]
        ),
        stream=True,
        stream_options=stream_options,
    )
    req.metadata.protocol_name = "openai"
    req._raw_protocol_data = copy.deepcopy(raw)
    return req


class TestNativeStreamingGate:
    def test_openai_protocol_supported_by_default(self) -> None:
        assert _adapter().supports_native_streaming("openai") is True

    def test_kill_switch_disables(self) -> None:
        assert _adapter(native_passthrough=False).supports_native_streaming("openai") is False

    def test_other_protocols_unaffected(self) -> None:
        # The plain base declares no Anthropic/Responses native endpoints.
        assert _adapter().supports_native_streaming("anthropic") is False

    def test_plan_native_for_regular_model(self) -> None:
        plan = plan_conversion(_adapter(), _request("glm-5"))
        assert plan.stream_mode == ConversionTier.NATIVE_PASSTHROUGH

    def test_plan_converted_for_reasoning_echo_model(self) -> None:
        # DeepSeek-style models keep the converted stream so the transformer's
        # accumulation feeds the reasoning cache used by the next turn.
        plan = plan_conversion(_adapter(), _request("deepseek-reasoner"))
        assert plan.stream_mode == ConversionTier.FULL_CONVERSION

    def test_reasoning_echo_veto_is_chat_only(self) -> None:
        """The echo guarantee covers the rebuilt Chat Completions body only.

        A native Anthropic/Responses body forwards the client's own reasoning
        blocks and never runs ``_enforce_reasoning_echo``, so vetoing those
        streams would only split the request and stream tiers apart.
        """
        adapter = _adapter()
        req = _request("deepseek-reasoner")
        assert adapter.native_streaming_veto(req) is True
        req.protocol_name = "openresponses"
        assert adapter.native_streaming_veto(req) is False
        req.protocol_name = "anthropic"
        assert adapter.native_streaming_veto(req) is False

    def test_plan_converted_when_disabled(self) -> None:
        req = _request("glm-5")
        req.native_request_disabled = True
        plan = plan_conversion(_adapter(), req)
        assert plan.stream_mode == ConversionTier.FULL_CONVERSION


class TestNativeStreamBody:
    async def test_body_is_the_builder_output_with_forced_include_usage(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The native stream sends exactly what the converted-path builder built:
        a client body that omitted ``stream_options`` arrives with
        ``include_usage`` forced on."""
        adapter = _adapter()
        captured: dict = {}

        def fake_raw_sse(url, body, cancel_token=None):
            captured["url"] = url
            captured["body"] = body

            async def gen():
                yield "data: [DONE]\n\n"
                return

            return gen()

        monkeypatch.setattr(adapter, "_stream_raw_sse", fake_raw_sse)

        req = _request_with_stash(
            {
                "model": "glm-5",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
            }
        )
        stream = await adapter.stream_chat_completion_native(req)
        assert [chunk async for chunk in stream] == ["data: [DONE]\n\n"]

        assert captured["url"] == "https://upstream.example/v1/chat/completions"
        assert captured["body"]["stream_options"] == {"include_usage": True}

    async def test_preserves_client_stream_options(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A client's other ``stream_options`` keys survive the forced-usage rule
        (it overrides ``include_usage`` only)."""
        adapter = _adapter()
        captured: dict = {}

        def fake_raw_sse(url, body, cancel_token=None):
            captured["body"] = body

            async def gen():
                return
                yield

            return gen()

        monkeypatch.setattr(adapter, "_stream_raw_sse", fake_raw_sse)

        req = _request_with_stash(
            {
                "model": "glm-5",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
                "stream_options": {"include_usage": False, "include_obfuscation": False},
            },
            stream_options=StreamOptions(include_usage=False, include_obfuscation=False),
        )
        stream = await adapter.stream_chat_completion_native(req)
        assert [chunk async for chunk in stream] == []
        assert captured["body"]["stream_options"] == {
            "include_usage": True,
            "include_obfuscation": False,
        }


class TestHandleNativeOpenAIChunk:
    def _request(self, model: str, echo_model: str | None) -> MagicMock:
        req = MagicMock()
        req.model = model
        req.echo_model = echo_model or model
        return req

    def test_delta_frame_forwarded_verbatim_when_names_match(self) -> None:
        frame = 'data: {"id":"1","model":"glm-5","choices":[{"delta":{"content":"hi"}}]}\n\n'
        out = NativePassthroughHandler.handle_native_openai_chunk(
            frame, self._request("glm-5", "glm-5"), None
        )
        assert out == frame

    def test_model_rewritten_to_client_alias(self) -> None:
        frame = 'data: {"id":"1","model":"upstream-m","choices":[{"delta":{"content":"hi"}}]}\n\n'
        out = NativePassthroughHandler.handle_native_openai_chunk(
            frame, self._request("upstream-m", "alias-m"), None
        )
        assert '"model":"alias-m"' in out
        assert '"model":"upstream-m"' not in out

    def test_model_rewrite_with_spaced_json(self) -> None:
        frame = 'data: {"id": "1", "model": "upstream-m", "choices": []}\n\n'
        out = NativePassthroughHandler.handle_native_openai_chunk(
            frame, self._request("upstream-m", "alias-m"), None
        )
        assert '"model": "alias-m"' in out

    def test_only_first_model_field_rewritten(self) -> None:
        # Content echoing the same shape later in the frame stays untouched:
        # the top-level model field precedes choices in serialization order.
        frame = (
            'data: {"model":"upstream-m","choices":[{"delta":{"content":"'
            'say \\"model\\":\\"upstream-m\\" please"}}]}\n\n'
        )
        out = NativePassthroughHandler.handle_native_openai_chunk(
            frame, self._request("upstream-m", "alias-m"), None
        )
        assert out.count('"model":"alias-m"') == 1
        assert '\\"model\\":\\"upstream-m\\"' in out

    def test_usage_frame_captured_and_forwarded(self) -> None:
        frame = (
            'data: {"id":"1","model":"glm-5","choices":[],"usage":'
            '{"prompt_tokens":3,"completion_tokens":5,"total_tokens":8,'
            '"prompt_tokens_details":{"cached_tokens":2},'
            '"completion_tokens_details":{"reasoning_tokens":1}}}\n\n'
        )
        ctx = _context()
        out = NativePassthroughHandler.handle_native_openai_chunk(
            frame, self._request("glm-5", "glm-5"), ctx
        )
        assert out == frame
        assert _record(ctx).input_tokens == 3
        assert _record(ctx).output_tokens == 5
        assert _record(ctx).total_tokens == 8
        assert _record(ctx).cache_read_input_tokens == 2
        assert _record(ctx).reasoning_tokens == 1

    def test_usage_sniff_does_not_break_regular_frames(self) -> None:
        # A content string containing the word usage still triggers the cheap
        # substring sniff, but the frame carries no usage dict, so nothing
        # is written.
        frame = 'data: {"id":"1","model":"glm-5","choices":[{"delta":{"content":"usage"}}]}\n\n'
        ctx = _context()
        NativePassthroughHandler.handle_native_openai_chunk(
            frame, self._request("glm-5", "glm-5"), ctx
        )
        assert ctx.usage is None

    def test_done_frame_forwarded_verbatim(self) -> None:
        frame = "data: [DONE]\n\n"
        out = NativePassthroughHandler.handle_native_openai_chunk(
            frame, self._request("glm-5", "alias-m"), None
        )
        assert out == frame

    def test_non_str_chunk_passthrough(self) -> None:
        chunk = {"raw": "dict"}
        out = NativePassthroughHandler.handle_native_openai_chunk(
            chunk, self._request("glm-5", "glm-5"), None
        )
        assert out is chunk

    def test_reasoning_field_renamed_and_preference_learned(self) -> None:
        """The load-bearing rename runs here, and teaches the request side."""
        adapter = _adapter()
        base_url = "https://upstream.example/v1"
        frame = (
            'data: {"id":"c1","model":"glm-5","choices":'
            '[{"index":0,"delta":{"reasoning":"plan"}}]}\n\n'
        )
        try:
            out = NativePassthroughHandler.handle_native_openai_chunk(
                frame, self._request("glm-5", "glm-5"), None, adapter
            )

            assert '"reasoning_content":"plan"' in out
            assert '"reasoning":' not in out
            builder = adapter._get_request_builder()
            assert builder.get_reasoning_field_preference(base_url, "glm-5") == "reasoning"
        finally:
            adapter._get_request_builder().clear_reasoning_field_preference(base_url)

    def test_reasoning_field_renamed_without_adapter(self) -> None:
        """The adapter only supplies the preference; the rename does not need it."""
        frame = 'data: {"choices":[{"delta":{"reasoning":"plan"}}]}\n\n'
        out = NativePassthroughHandler.handle_native_openai_chunk(
            frame, self._request("glm-5", "glm-5"), None
        )
        assert '"reasoning_content":"plan"' in out
        assert '"reasoning":' not in out

    def test_reasoning_event_prefix_preserved(self) -> None:
        """A rewritten frame keeps its ``event:`` annotation."""
        frame = 'event: chunk\ndata: {"choices":[{"delta":{"reasoning":"p"}}]}\n\n'
        out = NativePassthroughHandler.handle_native_openai_chunk(
            frame, self._request("glm-5", "glm-5"), None
        )
        assert out.startswith("event: chunk\ndata: ")
        assert '"reasoning_content":"p"' in out

    def test_reasoning_details_key_is_not_rewritten(self) -> None:
        """The exact-key guard keeps ``reasoning_details`` frames verbatim."""
        frame = 'data: {"choices":[{"delta":{"reasoning_details":[{"x":1}]}}]}\n\n'
        out = NativePassthroughHandler.handle_native_openai_chunk(
            frame, self._request("glm-5", "glm-5"), None, _adapter()
        )
        assert out == frame

    def test_frame_without_reasoning_is_untouched(self) -> None:
        """Ordinary frames stay on the verbatim fast path."""
        frame = 'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
        out = NativePassthroughHandler.handle_native_openai_chunk(
            frame, self._request("glm-5", "glm-5"), None, _adapter()
        )
        assert out == frame

    def test_non_data_sse_fields_are_preserved(self) -> None:
        """Only the ``data:`` line is rewritten; ``id:``/comments survive."""
        frame = 'id: 42\nevent: chunk\ndata: {"choices":[{"delta":{"reasoning":"p"}}]}\n\n'
        out = NativePassthroughHandler.handle_native_openai_chunk(
            frame, self._request("glm-5", "glm-5"), None
        )
        assert (
            out
            == 'id: 42\nevent: chunk\ndata: {"choices":[{"delta":{"reasoning_content":"p"}}]}\n\n'
        )


class TestNativeUsageFrameBilling:
    """Provider-reported cost and web-search counts on the native stream tier.

    Native frames bypass the streaming transformer, so this capture is the only
    route by which OpenRouter's ``usage.cost`` reaches the billing pipeline.
    """

    def _request(self, model: str, echo_model: str | None) -> MagicMock:
        req = MagicMock()
        req.model = model
        req.echo_model = echo_model or model
        return req

    def test_usage_frame_captures_cost_and_web_search(self) -> None:
        from llm_proxy.observability.event_context import EventContext

        ctx = EventContext(request_id="r", trace_id="t", model="anthropic/claude-sonnet-4.5")
        frame = (
            'data: {"id":"gen-1","choices":[],"usage":{"prompt_tokens":10,'
            '"completion_tokens":20,"total_tokens":30,"cost":0.0123,'
            '"is_byok":false,"server_tool_use":{"web_search_requests":2}}}\n\n'
        )

        out = NativePassthroughHandler.handle_native_openai_chunk(
            frame, self._request("anthropic/claude-sonnet-4.5", "claude-sonnet-4.5"), ctx
        )

        assert out == frame
        assert _record(ctx).input_tokens == 10
        assert ctx.provider_reported_cost == 0.0123
        assert ctx.web_search_requests == 2

    def test_zero_cost_is_not_treated_as_reported(self) -> None:
        """A 0.0 cost must not replace local estimation with a fake zero."""
        ctx = _context()
        frame = 'data: {"id":"1","choices":[],"usage":{"prompt_tokens":5,"cost":0.0}}\n\n'

        NativePassthroughHandler.handle_native_openai_chunk(
            frame, self._request("glm-5", "glm-5"), ctx
        )

        assert ctx.provider_reported_cost is None

    def test_a_later_frame_cannot_withdraw_earlier_facts(self) -> None:
        """Usage is cumulative within a turn, so a sparse frame only adds.

        Upstreams repeat the terminal frame, and some repeat it with fewer
        fields. The converted tier's ``PendingTerminalState.fold_usage`` already
        states the rule (a later zero never clobbers an earlier non-zero); the
        native capture now follows it through the EventContext projection, so a
        repeated frame cannot zero the turn's tokens.
        """
        ctx = _context()
        first = (
            'data: {"id":"1","choices":[],"usage":{"prompt_tokens":10,'
            '"completion_tokens":5,"total_tokens":15,"cost":0.01}}\n\n'
        )
        repeated = 'data: {"id":"1","choices":[],"usage":{"cost":0.02}}\n\n'

        for frame in (first, repeated):
            NativePassthroughHandler.handle_native_openai_chunk(
                frame, self._request("glm-5", "glm-5"), ctx
            )

        assert (
            _record(ctx).input_tokens,
            _record(ctx).output_tokens,
            _record(ctx).total_tokens,
        ) == (10, 5, 15)
        # A cost is not cumulative: the later report replaces the earlier one.
        assert ctx.provider_reported_cost == 0.02


class TestMultiEventModelRewrite:
    def test_model_rewritten_in_every_event_block(self) -> None:
        req = MagicMock()
        req.model = "upstream"
        req.echo_model = "alias"
        frame = (
            'data: {"id":"1","model":"upstream","choices":[{"delta":{"content":"a"}}]}\n\n'
            'data: {"id":"1","model":"upstream","choices":[{"delta":{"content":"b"}}]}\n\n'
        )
        out = NativePassthroughHandler.handle_native_openai_chunk(frame, req, None)
        assert '"model":"alias"' in out
        assert out.count('"model":"alias"') == 2
        assert '"model":"upstream"' not in out
