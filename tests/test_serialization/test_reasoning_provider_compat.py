"""Cross-provider reasoning compatibility fixes.

Covers Gemini's OpenAI-compatible tool-call thought signature carrier
(``extra_content.google.thought_signature``), the reasoning cache restore for
assistant turns without tool calls, and Kimi K3's reasoning_effort levels.
"""

import json

import pytest

from llm_proxy.core import reasoning_cache
from llm_proxy.core.exceptions import ValidationError
from llm_proxy.core.reasoning_admission import WireDialect, admission_for, sanitize_wire_body
from llm_proxy.core.reasoning_cache import cache_reasoning_from_response
from llm_proxy.models import (
    ConversationContext,
    InternalRequest,
    InternalResponse,
    TextBlock,
    ThinkingBlock,
    ToolUseBlock,
)
from llm_proxy.protocols.openai.serializer import OpenAIProtocolSerializer
from llm_proxy.protocols.openai.streaming import OpenAIStreamingTransformer
from llm_proxy.providers.anthropic.adapter import (
    merge_anthropic_beta,
    needs_interleaved_thinking_beta,
)
from llm_proxy.providers.moonshot.adapter import MoonshotAdapter
from llm_proxy.providers.qwen.adapter import QwenAdapter
from llm_proxy.providers.reasoning import ensure_reasoning_echo
from llm_proxy.serialization.openai.components.response_parser import OpenAIResponseParser


@pytest.fixture(autouse=True)
def _clear_cache():
    reasoning_cache.clear()
    yield
    reasoning_cache.clear()


class TestGeminiExtraContentThoughtSignature:
    def test_client_tool_call_extra_content_is_gemini_origin(self):
        request = OpenAIProtocolSerializer().parse_request(
            {
                "model": "gemini-3.5-flash",
                "messages": [
                    {"role": "user", "content": "weather?"},
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": "{}"},
                                "extra_content": {"google": {"thought_signature": "SIGNATURE_A"}},
                            }
                        ],
                    },
                    {"role": "user", "content": "ok"},
                ],
            }
        )
        tool_call = next(
            block
            for message in request.conversation.messages
            for block in message.content
            if isinstance(block, ToolUseBlock)
        )
        assert tool_call.thought_signature == "SIGNATURE_A"
        assert tool_call.thought_signature_origin == "gemini"

    def test_response_parser_reads_extra_content_signature(self):
        result = OpenAIResponseParser().parse(
            {
                "id": "cmpl-1",
                "model": "gemini-3.5-flash",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "f", "arguments": "{}"},
                                    "extra_content": {"google": {"thought_signature": "SIG_B"}},
                                }
                            ],
                        },
                    }
                ],
            }
        )
        tool_call = next(block for block in result.output if isinstance(block, ToolUseBlock))
        assert tool_call.thought_signature == "SIG_B"
        assert tool_call.thought_signature_origin == "gemini"

    def test_gemini_tool_call_formats_both_carriers(self):
        response = InternalResponse(
            id="resp-1",
            model="gemini-3.5-flash",
            output=[
                ToolUseBlock(
                    id="call_1",
                    name="f",
                    input={},
                    extra={"thought_signature": "SIG_C"},
                    thought_signature_origin="gemini",
                )
            ],
        )
        body = OpenAIProtocolSerializer().format_response(response)
        tool_call = body["choices"][0]["message"]["tool_calls"][0]
        assert tool_call["extra_content"] == {"google": {"thought_signature": "SIG_C"}}
        assert tool_call["thought_signature"].startswith("llmp1.gemini.")

    def test_stream_delta_uses_extra_content_and_hides_internal_origin(self):
        transformer = OpenAIStreamingTransformer(model="gemini-3.5-flash", request_id="resp-1")
        frame = transformer.transform(
            {
                "id": "resp-1",
                "object": "chat.completion.chunk",
                "model": "gemini-3.5-flash",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": None,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "f", "arguments": "{}"},
                                    "thought_signature": "SIG_D",
                                    "thought_signature_origin": "gemini",
                                }
                            ]
                        },
                    }
                ],
            }
        )
        assert frame is not None
        payload = json.loads(frame.removeprefix("data: ").strip())
        tool_call = payload["choices"][0]["delta"]["tool_calls"][0]
        assert tool_call["extra_content"] == {"google": {"thought_signature": "SIG_D"}}
        assert tool_call["thought_signature"].startswith("llmp1.gemini.")
        assert "thought_signature_origin" not in tool_call


class TestPlainAssistantTurnReasoningCache:
    def _seed(self):
        cache_reasoning_from_response(
            InternalResponse(
                id="resp_1",
                model="deepseek-v4-pro",
                output=[ThinkingBlock(thinking="the chain"), TextBlock(text="the answer")],
            ),
            tenant="t1",
        )

    def test_chat_echo_restores_a_turn_without_tool_calls(self):
        self._seed()
        request = InternalRequest(model="deepseek-v4-pro", conversation=ConversationContext())
        request.tenant_id = "t1"
        body = {
            "model": "deepseek-v4-pro",
            "tools": [{"type": "function", "function": {"name": "f"}}],
            "messages": [
                {"role": "assistant", "content": "the answer"},
                {"role": "user", "content": "next"},
            ],
        }
        result = ensure_reasoning_echo(body, "reasoning_content", request)
        assert result["messages"][0]["reasoning_content"] == "the chain"

    def test_anthropic_wire_inserts_the_cached_block_on_a_plain_turn(self):
        self._seed()
        body = {
            "model": "deepseek-v4-pro",
            "messages": [
                {"role": "assistant", "content": [{"type": "text", "text": "the answer"}]}
            ],
        }
        sanitize_wire_body(
            body,
            wire=WireDialect.ANTHROPIC_MESSAGES,
            admission=admission_for(WireDialect.ANTHROPIC_MESSAGES, "deepseek", tenant_id="t1"),
        )
        assert body["messages"][0]["content"][0] == {
            "type": "thinking",
            "thinking": "the chain",
        }


class TestKimiK3ReasoningEffort:
    @pytest.mark.parametrize(
        ("model", "requested", "expected"),
        [
            ("kimi-k3.2-flash", "minimal", "low"),
            ("kimi-k3.2-flash", "medium", "medium"),
            ("kimi-k3.2-flash", "xhigh", "xhigh"),
            ("kimi-k3.1-pro", "minimal", "low"),
            ("kimi-k3.1-pro", "medium", "high"),
            ("kimi-k3.1-pro", "xhigh", "max"),
        ],
    )
    def test_effort_maps_to_documented_levels(self, model, requested, expected):
        body = MoonshotAdapter(api_key="k").native_body_hook(
            {
                "model": model,
                "input": [{"role": "user", "content": "hi"}],
                "reasoning_effort": requested,
            }
        )
        assert body["reasoning_effort"] == expected

    def test_none_cannot_disable_k3_thinking(self):
        with pytest.raises(ValidationError) as exc_info:
            MoonshotAdapter(api_key="k").native_body_hook(
                {"model": "kimi-k3", "input": [], "reasoning_effort": "none"}
            )
        assert exc_info.value.status_code == 400
        assert "cannot be disabled" in exc_info.value.message

    def test_anthropic_wire_thinking_field_passes_through(self):
        body = MoonshotAdapter(api_key="k").native_body_hook(
            {
                "model": "kimi-k3",
                "max_tokens": 1024,
                "messages": [{"role": "user", "content": "hi"}],
                "thinking": {"type": "enabled", "budget_tokens": 2048},
                "temperature": 0.6,
            }
        )
        assert body["thinking"] == {"type": "enabled", "budget_tokens": 2048}
        assert "temperature" not in body


class TestThinkingDisableToggles:
    def test_qwen_disable_uses_enable_thinking(self):
        raw = {
            "model": "qwen4-max",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "none",
        }
        request = OpenAIProtocolSerializer().parse_request(raw)
        request.metadata.protocol_name = "openai"
        request._raw_protocol_data = raw
        body = QwenAdapter(api_key="k")._build_request_body(request)
        assert body["enable_thinking"] is False
        assert "reasoning_effort" not in body

    def test_kimi_k2_6_disable_uses_thinking_toggle(self):
        raw = {
            "model": "kimi-k2.6",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "none",
        }
        request = OpenAIProtocolSerializer().parse_request(raw)
        request.metadata.protocol_name = "openai"
        request._raw_protocol_data = raw
        body = MoonshotAdapter(api_key="k")._build_request_body(request)
        assert body["thinking"] == {"type": "disabled"}
        assert "reasoning_effort" not in body


class TestAnthropicInterleavedBeta:
    def test_legacy_enabled_thinking_needs_the_beta(self):
        assert needs_interleaved_thinking_beta({"thinking": {"type": "enabled"}})
        assert not needs_interleaved_thinking_beta({"thinking": {"type": "adaptive"}})
        assert not needs_interleaved_thinking_beta({"thinking": {"type": "disabled"}})

    def test_beta_is_appended_and_deduplicated(self):
        headers = {"anthropic-beta": "prompt-caching-2024-07-31"}
        merge_anthropic_beta(headers, "interleaved-thinking-2025-05-14")
        assert headers["anthropic-beta"] == (
            "prompt-caching-2024-07-31,interleaved-thinking-2025-05-14"
        )
        merge_anthropic_beta(headers, "interleaved-thinking-2025-05-14")
        assert headers["anthropic-beta"].count("interleaved-thinking-2025-05-14") == 1
