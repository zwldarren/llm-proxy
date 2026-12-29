"""Regression coverage for the OpenAI-compatible dialect audit (report 06)."""

import base64
import struct

import pytest

from llm_proxy.core.exceptions import ProviderError, ValidationError
from llm_proxy.models import (
    ConversationContext,
    GenerationParams,
    InternalEmbeddingRequest,
    InternalRequest,
    Message,
    OpenAISpecificParams,
    TextBlock,
)
from llm_proxy.protocols.anthropic.serializer import AnthropicProtocolSerializer
from llm_proxy.protocols.openai.serializer import OpenAIProtocolSerializer
from llm_proxy.providers.chutes.adapter import ChutesAdapter
from llm_proxy.providers.deepseek.adapter import DeepSeekAdapter
from llm_proxy.providers.kimi_code.adapter import KimiCodeAdapter
from llm_proxy.providers.minimax.adapter import MiniMaxAdapter
from llm_proxy.providers.minimax.errors import base_resp_error
from llm_proxy.providers.mistral.adapter import MistralAdapter
from llm_proxy.providers.moonshot.adapter import MoonshotAdapter
from llm_proxy.providers.nanogpt.adapter import NanoGPTAdapter
from llm_proxy.providers.nanogpt.serializer import NanoGPTProviderSerializer
from llm_proxy.providers.openrouter.adapter import OpenRouterAdapter
from llm_proxy.providers.qwen.adapter import QwenAdapter
from llm_proxy.providers.vllm.adapter import VLLMAdapter
from llm_proxy.providers.xai.adapter import XAIAdapter
from llm_proxy.providers.zai.adapter import ZAIAdapter
from llm_proxy.serialization.openai.components.response_parser import OpenAIResponseParser
from llm_proxy.serialization.providers import get_provider_serializer
from providers.helpers import make_request, raw_anthropic

_OPENAI = OpenAIProtocolSerializer()


def _chat_request(raw: dict, *, stash: bool = False) -> InternalRequest:
    request = _OPENAI.parse_request(raw)
    request.metadata.protocol_name = "openai"
    if stash:
        request._raw_protocol_data = raw
    return request


# OAI-01 ------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "upstream",
    [
        {
            "id": "gen-bad",
            "error": {
                "code": 502,
                "message": "Provider disconnected",
                "metadata": {"error_type": "provider_unavailable"},
            },
        },
        {
            "id": "gen-bad",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "error",
                    "error": {
                        "code": 502,
                        "message": "Provider disconnected",
                        "metadata": {"error_type": "provider_unavailable"},
                    },
                }
            ],
        },
    ],
)
async def test_oai01_openrouter_http_200_body_error_raises(mock_response_cls, upstream):
    adapter = OpenRouterAdapter(api_key="k", response_passthrough=False)

    async def fake_post(*_args, **_kwargs):
        return mock_response_cls(json_data=upstream)

    adapter._post_json_response_with_retry = fake_post
    request = InternalRequest(
        model="openai/gpt-4o",
        conversation=ConversationContext(
            messages=[Message(role="user", content=[TextBlock(text="hi")])]
        ),
    )
    with pytest.raises(ProviderError) as exc_info:
        await adapter.chat_completion(request)
    assert exc_info.value.status_code == 502
    assert exc_info.value.message == "Provider disconnected"
    assert exc_info.value.error_type == "provider_unavailable"


def test_oai01_openrouter_stream_error_chunk_raises():
    adapter = OpenRouterAdapter(api_key="k")
    chunk = {
        "choices": [
            {
                "index": 0,
                "delta": {},
                "finish_reason": "error",
                "error": {"code": 503, "message": "gone", "metadata": {"error_type": "x"}},
            }
        ]
    }
    with pytest.raises(ProviderError) as exc_info:
        adapter._stream_transform_chunk(chunk, {"model": "openai/gpt-4o"})
    assert exc_info.value.error_type == "x"


@pytest.mark.asyncio
async def test_oai01_openrouter_native_stream_error_frame_raises():
    adapter = OpenRouterAdapter(api_key="k")
    request = InternalRequest(
        model="openai/gpt-4o",
        conversation=ConversationContext(
            messages=[Message(role="user", content=[TextBlock(text="hi")])]
        ),
    )
    request.metadata.protocol_name = "openai"

    async def fake_raw_sse(*_args, **_kwargs):
        yield (
            'data: {"error":{"code":502,"message":"gone",'
            '"metadata":{"error_type":"provider_unavailable"}}}\n\n'
        )

    adapter._stream_raw_sse = fake_raw_sse
    frames = await adapter.stream_chat_completion_native(request)
    with pytest.raises(ProviderError) as exc_info:
        async for _ in frames:
            pass
    assert exc_info.value.error_type == "provider_unavailable"


# OAI-02 ------------------------------------------------------------------


def test_oai02_reasoning_precedes_text_and_tool_calls_for_anthropic():
    internal = OpenAIResponseParser().parse(
        {
            "id": "x",
            "model": "grok-4.7",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "calling",
                        "reasoning_content": "need tool",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {"name": "f", "arguments": "{}"},
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
        }
    )
    assert [type(b).__name__ for b in internal.output] == [
        "ThinkingBlock",
        "TextBlock",
        "ToolUseBlock",
    ]
    # Give the thinking block a credential so the client-facing Anthropic
    # formatter keeps it; the order is what this finding fixes.
    internal.output[0].signature = "sig"
    formatted = AnthropicProtocolSerializer().format_response(internal)
    assert [block["type"] for block in formatted["content"]] == [
        "thinking",
        "text",
        "tool_use",
    ]


# OAI-04 ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("adapter", "model", "expected_field"),
    [
        (DeepSeekAdapter(api_key="k"), "deepseek-chat", "max_tokens"),
        (MistralAdapter(api_key="k"), "mistral-large-latest", "max_tokens"),
        (QwenAdapter(api_key="k"), "qwen3.7-plus", "max_tokens"),
        (XAIAdapter(api_key="k"), "grok-4.7", "max_completion_tokens"),
    ],
)
def test_oai04_max_completion_tokens_respects_provider_dialect(adapter, model, expected_field):
    raw = {
        "model": model,
        "messages": [{"role": "user", "content": "hi"}],
        "max_completion_tokens": 1024,
    }
    for stash in (False, True):
        body = adapter._build_request_body(_chat_request(raw, stash=stash))
        assert body[expected_field] == 1024
        other = (
            "max_tokens" if expected_field == "max_completion_tokens" else "max_completion_tokens"
        )
        assert other not in body


def test_oai04_equal_fields_prefer_provider_dialect():
    request = InternalRequest(
        model="deepseek-chat",
        conversation=ConversationContext(
            messages=[Message(role="user", content=[TextBlock(text="hi")])]
        ),
        params=GenerationParams(
            max_tokens=500,
            openai=OpenAISpecificParams(max_completion_tokens=500),
        ),
    )
    body = DeepSeekAdapter(api_key="k")._build_request_body(request)
    assert body["max_tokens"] == 500
    assert "max_completion_tokens" not in body


# OAI-05 ------------------------------------------------------------------


@pytest.mark.parametrize("adapter_cls", [MoonshotAdapter, KimiCodeAdapter])
def test_oai05_kimi_k3_fixed_sampling_fields_are_dropped(adapter_cls):
    raw = {
        "model": "kimi-k3.1-pro",
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0.6,
        "top_p": 0.8,
        "n": 2,
        "presence_penalty": 0.5,
        "frequency_penalty": 0.2,
        "reasoning_effort": "high",
    }
    adapter = adapter_cls(api_key="k")
    for stash in (False, True):
        body = adapter._build_request_body(_chat_request(raw, stash=stash))
        for field in (
            "temperature",
            "top_p",
            "n",
            "presence_penalty",
            "frequency_penalty",
        ):
            assert field not in body, field
        assert body["reasoning_effort"] == "high"


@pytest.mark.parametrize("adapter_cls", [MoonshotAdapter, KimiCodeAdapter])
def test_oai05_kimi_k3_rejects_thinking_field(adapter_cls):
    raw = {
        "model": "kimi-k3",
        "messages": [{"role": "user", "content": "hi"}],
        "thinking": {"type": "enabled"},
    }
    with pytest.raises(ValidationError) as exc_info:
        adapter_cls(api_key="k")._build_request_body(_chat_request(raw))
    assert exc_info.value.status_code == 400
    assert "thinking" in exc_info.value.message


def test_oai05_non_k3_kimi_keeps_sampling_fields():
    raw = {
        "model": "kimi-k2.5",
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0.6,
    }
    body = MoonshotAdapter(api_key="k")._build_request_body(_chat_request(raw))
    assert body["temperature"] == 0.6


# OAI-06 ------------------------------------------------------------------


def test_oai06_xai_reasoning_model_drops_stop_and_penalties():
    raw = {
        "model": "grok-4.7",
        "messages": [{"role": "user", "content": "hi"}],
        "stop": ["END"],
        "presence_penalty": 0.5,
        "frequency_penalty": 0.2,
        "reasoning_effort": "high",
        "max_completion_tokens": 512,
    }
    adapter = XAIAdapter(api_key="k")
    for stash in (False, True):
        body = adapter._build_request_body(_chat_request(raw, stash=stash))
        assert "stop" not in body
        assert "presence_penalty" not in body
        assert "frequency_penalty" not in body
        assert body["reasoning_effort"] == "high"
        assert body["max_completion_tokens"] == 512


def test_oai06_xai_legacy_model_keeps_stop_but_drops_penalties():
    raw = {
        "model": "grok-2",
        "messages": [{"role": "user", "content": "hi"}],
        "stop": ["END"],
        "presence_penalty": 0.5,
    }
    body = XAIAdapter(api_key="k")._build_request_body(_chat_request(raw))
    assert body["stop"] == ["END"]
    assert "presence_penalty" not in body


# OAI-07 / OAI-17 ---------------------------------------------------------


@pytest.mark.asyncio
async def test_oai07_nanogpt_adapter_uses_own_serializer_and_pricing(
    monkeypatch, mock_response_cls
):
    adapter = NanoGPTAdapter(api_key="k")
    assert isinstance(adapter._get_serializer(), NanoGPTProviderSerializer)

    upstream = {
        "id": "c1",
        "model": "gpt-4",
        "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        "x_nanogpt_pricing": {"inputTokens": 100, "outputTokens": 50, "cost": 0.3},
    }

    async def fake_post(*_args, **_kwargs):
        return mock_response_cls(json_data=upstream)

    monkeypatch.setattr(adapter, "_post_json_response_with_retry", fake_post)
    result = await adapter.chat_completion(
        InternalRequest(
            model="gpt-4",
            conversation=ConversationContext(
                messages=[Message(role="user", content=[TextBlock(text="hi")])]
            ),
        )
    )
    assert result.usage is not None
    assert result.usage.input_tokens == 100
    assert result.usage.output_tokens == 50
    assert result.usage.total_tokens == 150
    assert result.provider_info["nanogpt_cost"] == 0.3


def test_oai17_nanogpt_default_base_url_is_documented_host():
    assert NanoGPTAdapter(api_key="k")._base_url == "https://api.nano-gpt.com/api/v1"


# OAI-08 / OAI-09 ---------------------------------------------------------


def test_oai08_minimax_us_hosting_moves_anthropic_and_count_tokens():
    adapter = MiniMaxAdapter(api_key="k", base_url="https://api-us.minimax.io/v1")
    assert adapter._anthropic_messages_url() == ("https://api-us.minimax.io/anthropic/v1/messages")
    assert adapter._count_tokens_url() == (
        "https://api-us.minimax.io/anthropic/v1/messages/count_tokens"
    )
    assert adapter._responses_url() == "https://api-us.minimax.io/v1/responses"


def test_oai09_moonshot_custom_host_moves_anthropic():
    adapter = MoonshotAdapter(api_key="k", base_url="https://api.moonshot.cn/v1")
    assert adapter._anthropic_messages_url() == ("https://api.moonshot.cn/anthropic/v1/messages")
    assert adapter._responses_url() == "https://api.moonshot.cn/v1/responses"


# OAI-10 ------------------------------------------------------------------


def test_oai10_deepseek_rejects_json_schema_response_format():
    raw = {
        "model": "deepseek-chat",
        "messages": [{"role": "user", "content": "hi"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "x", "schema": {"type": "object"}},
        },
    }
    adapter = DeepSeekAdapter(api_key="k")
    for stash in (False, True):
        with pytest.raises(ValidationError) as exc_info:
            adapter._build_request_body(_chat_request(raw, stash=stash))
        assert exc_info.value.status_code == 400
        assert "json_schema" in exc_info.value.message


# OAI-11 / OAI-12 ---------------------------------------------------------


def test_oai11_mistral_magistral_uses_thinking_content_array():
    request = AnthropicProtocolSerializer().parse_request(
        {
            "model": "magistral-medium-2509",
            "max_tokens": 100,
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "internal trace"},
                        {"type": "text", "text": "answer"},
                    ],
                },
                {"role": "user", "content": "next"},
            ],
        }
    )
    body = MistralAdapter(api_key="k")._build_request_body(request)
    assistant = next(m for m in body["messages"] if m["role"] == "assistant")
    assert assistant["content"] == [
        {"type": "thinking", "thinking": [{"type": "text", "text": "internal trace"}]},
        {"type": "text", "text": "answer"},
    ]
    assert "reasoning_content" not in assistant


def test_oai11b_mistral_reasoning_content_chunks_parse_to_thinking_block():
    response = {
        "id": "cmpl-1",
        "model": "mistral-small-2603",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": [{"type": "text", "text": "reasoning trace"}],
                            "signature": "sig-1",
                        },
                        {"type": "text", "text": "final answer"},
                    ],
                },
            }
        ],
    }
    result = OpenAIResponseParser().parse(response, model="mistral-small-2603")
    assert [type(block).__name__ for block in result.output] == ["ThinkingBlock", "TextBlock"]
    assert result.output[0].thinking == "reasoning trace"
    assert result.output[0].signature == "sig-1"
    assert result.output[1].text == "final answer"


def test_oai11c_mistral_reasoning_chunks_replay_with_their_signature():
    request = AnthropicProtocolSerializer().parse_request(
        {
            "model": "mistral-small-2603",
            "max_tokens": 100,
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": "internal trace",
                            "signature": "sig-1",
                        },
                        {"type": "text", "text": "answer"},
                    ],
                },
                {"role": "user", "content": "next"},
            ],
        }
    )
    body = MistralAdapter(api_key="k")._build_request_body(request)
    assistant = next(m for m in body["messages"] if m["role"] == "assistant")
    assert assistant["content"][0] == {
        "type": "thinking",
        "thinking": [{"type": "text", "text": "internal trace"}],
        "signature": "sig-1",
    }
    assert "reasoning_content" not in assistant
    assert "reasoning_signature" not in assistant


def test_oai11d_mistral_streamed_content_chunks_split_into_reasoning_and_text():
    adapter = MistralAdapter(api_key="k")
    chunk = {
        "id": "cmpl-1",
        "model": "mistral-small-2603",
        "choices": [
            {
                "index": 0,
                "delta": {
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": [{"type": "text", "text": "plan"}],
                            "signature": "sig-1",
                        },
                        {"type": "text", "text": "answer"},
                    ]
                },
            }
        ],
    }
    out = adapter._stream_transform_chunk(chunk, {"model": "mistral-small-2603"})
    delta = out["choices"][0]["delta"]
    assert delta["reasoning_content"] == "plan"
    assert delta["reasoning_signature"] == "sig-1"
    assert delta["signature_origin"] == "mistral"
    assert delta["content"] == "answer"


def test_oai12_mistral_assistant_prefix_survives_rebuild_and_reuse():
    raw = {
        "model": "mistral-large-latest",
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "The answer is", "prefix": True},
            {"role": "user", "content": "continue"},
        ],
    }
    adapter = MistralAdapter(api_key="k")
    full = adapter._build_request_body(_chat_request(raw))
    assert full["messages"][1]["prefix"] is True

    forced = _chat_request(raw, stash=True)
    forced.native_request_disabled = True
    assert adapter._build_request_body(forced)["messages"][1]["prefix"] is True

    reused = adapter._build_request_body(_chat_request(raw, stash=True))
    assert reused["messages"][1]["prefix"] is True


def test_oai12_prefix_is_not_emitted_to_other_providers():
    raw = {
        "model": "gpt-4o",
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "The answer is", "prefix": True},
        ],
    }
    body = NanoGPTAdapter(api_key="k")._build_request_body(_chat_request(raw))
    assert "prefix" not in body["messages"][1]


# OAI-13 ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "status", "error_type"),
    [
        (1040, 400, "invalid_request_error"),
        (1043, 400, "invalid_request_error"),
        (1045, 429, "rate_limit_error"),
        (2014, 400, "invalid_request_error"),
        (2022, 404, "not_found_error"),
        (2046, 429, "rate_limit_error"),
        (2069, 404, "not_found_error"),
        (2160, 503, "api_error"),
    ],
)
def test_oai13_minimax_official_error_codes_map_non_retryably(code, status, error_type):
    error = base_resp_error({"base_resp": {"status_code": code, "status_msg": "provider message"}})
    assert error is not None
    assert error.status_code == status
    assert error.error_type == error_type
    assert "provider message" in error.message


def test_oai13_minimax_unknown_code_uses_message_hints():
    error = base_resp_error(
        {"base_resp": {"status_code": 9999, "status_msg": "model is not exist"}}
    )
    assert error is not None
    assert error.status_code == 404
    assert error.error_type == "not_found_error"


# OAI-14 ------------------------------------------------------------------


@pytest.mark.parametrize("stash", [False, True])
def test_oai14_glm_preserves_native_thinking_disabled(stash):
    raw = {
        "model": "glm-5.2",
        "messages": [{"role": "user", "content": "hi"}],
        "thinking": {"type": "disabled"},
    }
    body = ZAIAdapter(api_key="k")._build_request_body(_chat_request(raw, stash=stash))
    assert body["thinking"] == {"type": "disabled"}
    assert "reasoning_effort" not in body


@pytest.mark.parametrize("model", ["glm-5.4", "glm-5.3", "glm-5.3-flash"])
def test_oai14_glm_forced_thinking_rejects_disabling(model):
    raw = {
        "model": model,
        "messages": [{"role": "user", "content": "hi"}],
        "thinking": {"type": "disabled"},
    }
    with pytest.raises(ValidationError) as exc_info:
        ZAIAdapter(api_key="k")._build_request_body(_chat_request(raw))
    assert exc_info.value.status_code == 400
    assert "cannot be disabled" in exc_info.value.message


def test_oai14_glm_forced_thinking_rejects_invalid_effort():
    raw = {
        "model": "glm-5.4",
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "medium",
    }
    with pytest.raises(ValidationError) as exc_info:
        ZAIAdapter(api_key="k")._build_request_body(_chat_request(raw))
    assert exc_info.value.status_code == 400
    assert "reasoning_effort" in exc_info.value.message


# OAI-15 ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_oai15_chutes_adapter_decodes_legacy_embedding(monkeypatch, mock_response_cls):
    adapter = ChutesAdapter(api_key="k")
    assert get_provider_serializer("chutes") is adapter._get_serializer()

    encoded = base64.b64encode(struct.pack("<ff", 1.0, 2.0)).decode()
    upstream = {"data": [{"embedding": encoded, "index": 0}]}

    async def fake_post(*_args, **_kwargs):
        return mock_response_cls(json_data=upstream)

    monkeypatch.setattr(adapter, "_post_json_response_with_retry", fake_post)
    result = await adapter.embeddings(
        InternalEmbeddingRequest(model="Qwen/Qwen3-Embedding-8B", input="hi")
    )
    assert result.data[0].embedding == pytest.approx([1.0, 2.0])


# OAI-16 ------------------------------------------------------------------


@pytest.mark.parametrize("stash", [False, True])
def test_oai16_qwen_rejects_thinking_with_required_or_object_tool_choice(stash):
    tools = [
        {
            "type": "function",
            "function": {"name": "f", "parameters": {"type": "object"}},
        }
    ]
    for tool_choice in (
        "required",
        {"type": "function", "function": {"name": "f"}},
    ):
        raw = {
            "model": "qwen3.7-plus",
            "messages": [{"role": "user", "content": "hi"}],
            "enable_thinking": True,
            "tools": tools,
            "tool_choice": tool_choice,
        }
        with pytest.raises(ValidationError) as exc_info:
            QwenAdapter(api_key="k")._build_request_body(_chat_request(raw, stash=stash))
        assert exc_info.value.status_code == 400
        assert "tool_choice" in exc_info.value.message


def test_oai16_qwen_thinking_with_auto_tool_choice_is_allowed():
    raw = {
        "model": "qwen3.7-plus",
        "messages": [{"role": "user", "content": "hi"}],
        "enable_thinking": True,
        "tools": [
            {
                "type": "function",
                "function": {"name": "f", "parameters": {"type": "object"}},
            }
        ],
        "tool_choice": "auto",
    }
    body = QwenAdapter(api_key="k")._build_request_body(_chat_request(raw))
    assert body["enable_thinking"] is True
    assert body["tool_choice"] == "auto"


# OAI-18 ------------------------------------------------------------------


def test_oai18_openrouter_error_uses_canonical_metadata_type_and_provider_code():
    body = {
        "error": {
            "code": 402,
            "message": "Payment required",
            "metadata": {
                "error_type": "payment_required",
                "provider_code": "openrouter_payment",
            },
        }
    }
    error = OpenRouterAdapter(api_key="k")._parse_error_response(402, body)
    assert error.status_code == 402
    assert error.error_type == "payment_required"
    assert error.provider_code == "openrouter_payment"
    assert error.metadata == body["error"]["metadata"]
    assert error.original_error is body


# OAI-19 ------------------------------------------------------------------


def test_oai19_vllm_native_rejects_zero_max_tokens():
    adapter = VLLMAdapter(api_key="k", native_passthrough=True)
    request = make_request(
        raw_anthropic(max_tokens=0), model="Qwen/Qwen3-8B", protocol_name="anthropic"
    )
    with pytest.raises(ValidationError) as exc_info:
        adapter._build_outbound_body(request, request_type="chat")
    assert exc_info.value.status_code == 400
    assert "max_tokens=0" in exc_info.value.message
