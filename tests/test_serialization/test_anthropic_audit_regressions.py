"""Regression tests for the Anthropic format-conversion audit findings."""

import asyncio
import re
from unittest.mock import MagicMock, patch

import orjson
import pytest

# Register the protocol serializers used below.
import llm_proxy.protocols.anthropic.handler  # noqa: F401, E402
import llm_proxy.protocols.openai.handler  # noqa: F401, E402
import llm_proxy.protocols.openresponses.handler  # noqa: F401, E402
from llm_proxy.core.exceptions import ProviderError, ValidationError
from llm_proxy.models import (
    CustomToolUseBlock,
    InternalRequest,
    InternalResponse,
    TextBlock,
)
from llm_proxy.models.finish_reasons import map_finish_reason, to_openai_finish_reason
from llm_proxy.protocols.anthropic.serializer import AnthropicProtocolSerializer
from llm_proxy.protocols.anthropic.streaming import AnthropicStreamingTransformer
from llm_proxy.protocols.registry import get_protocol_serializer
from llm_proxy.serialization.anthropic.mixin import AnthropicContentMixin
from llm_proxy.serialization.anthropic.serializer import (
    AnthropicProviderSerializer,
    normalize_anthropic_messages,
)
from llm_proxy.serialization.anthropic.streaming_converter import AnthropicChunkConverter
from llm_proxy.serialization.context import BuildContext
from llm_proxy.serialization.openai.components.response_parser import OpenAIResponseParser
from llm_proxy.serialization.usage import parse_usage


def _sse_events(sse: str) -> list[tuple[str | None, dict]]:
    parsed: list[tuple[str | None, dict]] = []
    for block in sse.split("\n\n"):
        if not block.strip():
            continue
        event = None
        data = None
        for line in block.splitlines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                raw = line.split(":", 1)[1].strip()
                if raw and raw != "[DONE]":
                    data = orjson.loads(raw)
        if data is not None:
            parsed.append((event, data))
    return parsed


def _run_anthropic_stream(events: list[dict]) -> str:
    converter = AnthropicChunkConverter(model="claude-x", request_id="msg_1")
    transformer = AnthropicStreamingTransformer(model="claude-x", request_id="msg_1")
    output = ""
    for event in events:
        chunk = converter.convert_chunk(event)
        if chunk is not None:
            output += transformer.transform(chunk) or ""
    output += transformer.finalize()
    return output


def _openai_request(messages: list[dict], **extra) -> InternalRequest:
    body = {"model": "claude-sonnet-4-6", "messages": messages, **extra}
    internal = get_protocol_serializer("openai").parse_request(body)
    internal.metadata.protocol_name = "openai"
    return internal


# ANT-01 -------------------------------------------------------------------


def test_schema_enforcement_failed_discards_output_and_is_preserved():
    raw = {
        "id": "m",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-6",
        "content": [{"type": "tool_use", "id": "t", "name": "f", "input": {}}],
        "stop_reason": "schema_enforcement_failed",
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
    internal = AnthropicProviderSerializer().parse_provider_response(raw, model="claude-sonnet-4-6")
    assert internal.finish_reason == "schema_enforcement_failed"
    assert internal.output == []
    formatted = AnthropicProtocolSerializer().format_response(internal)
    assert formatted["stop_reason"] == "schema_enforcement_failed"
    assert formatted["content"] == []
    assert to_openai_finish_reason(internal.finish_reason) == "content_filter"


def test_schema_enforcement_failed_stream_stop_reason_preserved():
    sse = _run_anthropic_stream(
        [
            {"type": "message_start", "message": {"id": "m", "usage": {"input_tokens": 1}}},
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "x"},
            },
            {"type": "content_block_stop", "index": 0},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "schema_enforcement_failed"},
                "usage": {"output_tokens": 1},
            },
            {"type": "message_stop"},
        ]
    )
    deltas = [d for e, d in _sse_events(sse) if e == "message_delta"]
    assert deltas[0]["delta"]["stop_reason"] == "schema_enforcement_failed"


# ANT-02 -------------------------------------------------------------------


def test_interleaved_tool_arguments_stay_with_their_own_call():
    transformer = AnthropicStreamingTransformer(model="m", request_id="r")
    output = ""
    chunks = [
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "t",
                                "type": "function",
                                "function": {"name": "f", "arguments": '{"x":'},
                            },
                            {
                                "index": 1,
                                "id": "u",
                                "type": "function",
                                "function": {"name": "g", "arguments": '{"y":'},
                            },
                        ]
                    },
                }
            ]
        },
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "function": {"arguments": "1}"}},
                            {"index": 1, "function": {"arguments": "2}"}},
                        ]
                    },
                }
            ]
        },
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
    ]
    for chunk in chunks:
        output += transformer.transform(chunk) or ""
    output += transformer.finalize()
    blocks = transformer.get_accumulated_output()
    assert [(b.id, b.name, b.input) for b in blocks] == [("t", "f", {"x": 1}), ("u", "g", {"y": 2})]
    starts = [d["content_block"] for e, d in _sse_events(output) if e == "content_block_start"]
    assert [b["id"] for b in starts] == ["t", "u"]
    assert '"partial_json":"1}"' in output


def test_split_tool_id_and_name_emits_a_valid_block():
    transformer = AnthropicStreamingTransformer(model="m", request_id="r")
    output = ""
    chunks = [
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "t",
                                "type": "function",
                                "function": {"arguments": ""},
                            }
                        ]
                    },
                }
            ]
        },
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [{"index": 0, "function": {"name": "f", "arguments": "{}"}}]
                    },
                }
            ]
        },
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
    ]
    for chunk in chunks:
        output += transformer.transform(chunk) or ""
    output += transformer.finalize()
    starts = [d["content_block"] for e, d in _sse_events(output) if e == "content_block_start"]
    assert starts and starts[0]["id"] == "t" and starts[0]["name"] == "f"


# ANT-03 -------------------------------------------------------------------


def test_parallel_tool_turns_rebuilt_for_anthropic_keep_all_messages():
    request = _openai_request(
        [
            {"role": "user", "content": "go"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "a",
                        "type": "function",
                        "function": {"name": "f", "arguments": "{}"},
                    },
                    {
                        "id": "b",
                        "type": "function",
                        "function": {"name": "f", "arguments": "{}"},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "a", "content": "A"},
            {"role": "tool", "tool_call_id": "b", "content": "B"},
        ]
    )
    body = AnthropicProviderSerializer().build_provider_request(request)
    assert [m["role"] for m in body["messages"]] == ["user", "assistant", "user"]
    assert [c["id"] for c in body["messages"][1]["content"]] == ["a", "b"]
    assert [c["tool_use_id"] for c in body["messages"][2]["content"]] == ["a", "b"]


# ANT-04 -------------------------------------------------------------------


def test_async_tool_running_history_is_preserved_native_and_rebuilt():
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "go"}]},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "toolu_01", "name": "run_tests", "input": {}}],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_01",
                    "content": "running",
                    "status": "running",
                }
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "toolu_02", "name": "wait", "input": {}}],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_02", "content": "ok"},
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_01",
                    "content": "227 passed, 1 failed: test_login",
                },
            ],
        },
    ]
    native = normalize_anthropic_messages(
        [{**m, "content": [dict(b) for b in m["content"]]} for m in messages]
    )
    assert len(native) == 5
    assert native[2]["content"][0]["status"] == "running"
    assert [b["tool_use_id"] for b in native[4]["content"]] == ["toolu_02", "toolu_01"]

    internal = get_protocol_serializer("anthropic").parse_request(
        {"model": "claude-opus-5-6", "max_tokens": 100, "messages": messages}
    )
    body = AnthropicProviderSerializer().build_provider_request(internal)
    assert len(body["messages"]) == 5
    assert body["messages"][2]["content"][0]["status"] == "running"
    assert [b["tool_use_id"] for b in body["messages"][4]["content"]] == ["toolu_02", "toolu_01"]


# ANT-05 -------------------------------------------------------------------


def test_json_schema_response_format_both_directions():
    schema = {
        "type": "object",
        "properties": {"a": {"type": "string"}},
        "required": ["a"],
        "additionalProperties": False,
    }
    chat = _openai_request(
        [{"role": "user", "content": "hi"}],
        max_tokens=100,
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "out", "strict": True, "schema": schema},
        },
    )
    body = AnthropicProviderSerializer().build_provider_request(chat)
    assert body["output_config"]["format"] == {"type": "json_schema", "schema": schema}

    responses = get_protocol_serializer("openresponses").parse_request(
        {
            "model": "claude-sonnet-4-6",
            "max_output_tokens": 100,
            "input": "hi",
            "text": {
                "format": {"type": "json_schema", "name": "out", "strict": True, "schema": schema}
            },
        }
    )
    body2 = AnthropicProviderSerializer().build_provider_request(responses)
    assert body2["output_config"]["format"] == {"type": "json_schema", "schema": schema}

    anthropic = get_protocol_serializer("anthropic").parse_request(
        {
            "model": "claude-sonnet-4-6",
            "max_tokens": 100,
            "messages": [{"role": "user", "content": "hi"}],
            "output_config": {"format": {"type": "json_schema", "schema": schema}},
        }
    )
    from llm_proxy.serialization import get_provider_serializer

    provider = get_provider_serializer("openai")
    ctx = BuildContext.from_request(anthropic, provider_name="openai", target_endpoint="responses")
    rev = provider.build_provider_request(anthropic, ctx)
    fmt = rev["text"]["format"]
    assert fmt["type"] == "json_schema"
    assert fmt["schema"] == schema
    assert fmt["name"].startswith("schema_")


def test_anthropic_rejects_json_object_response_format():
    chat = _openai_request(
        [{"role": "user", "content": "hi"}],
        max_tokens=100,
        response_format={"type": "json_object"},
    )
    with pytest.raises(ValidationError):
        AnthropicProviderSerializer().build_provider_request(chat)


# ANT-06 -------------------------------------------------------------------


def test_unsigned_reasoning_is_not_emitted_as_thinking_block():
    response = OpenAIResponseParser().parse(
        {
            "id": "c",
            "model": "gpt",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "reasoning_content": "R", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
        }
    )
    formatted = AnthropicProtocolSerializer().format_response(response)
    assert [b["type"] for b in formatted["content"]] == ["text"]

    transformer = AnthropicStreamingTransformer(model="m", request_id="r")
    out = transformer.transform({"choices": [{"index": 0, "delta": {"reasoning_content": "R"}}]})
    assert out is None or "thinking" not in out


# ANT-07 -------------------------------------------------------------------


def test_multiple_thinking_blocks_and_post_tool_thinking_preserved():
    sse = _run_anthropic_stream(
        [
            {"type": "message_start", "message": {"id": "m", "usage": {"input_tokens": 1}}},
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "thinking", "thinking": ""},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "thinking_delta", "thinking": "A"},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "signature_delta", "signature": "sigA"},
            },
            {"type": "content_block_stop", "index": 0},
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {"type": "thinking", "thinking": ""},
            },
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "thinking_delta", "thinking": "B"},
            },
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "signature_delta", "signature": "sigB"},
            },
            {"type": "content_block_stop", "index": 1},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {"output_tokens": 1},
            },
            {"type": "message_stop"},
        ]
    )
    starts = [d for e, d in _sse_events(sse) if e == "content_block_start"]
    assert [s["index"] for s in starts] == [0, 1]
    sigs = [
        (d["index"], d["delta"]["signature"])
        for e, d in _sse_events(sse)
        if e == "content_block_delta" and d["delta"]["type"] == "signature_delta"
    ]
    assert sigs == [(0, "sigA"), (1, "sigB")]


def test_empty_thinking_delta_is_preserved():
    sse = _run_anthropic_stream(
        [
            {"type": "message_start", "message": {"id": "m", "usage": {"input_tokens": 1}}},
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "thinking", "thinking": ""},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "thinking_delta", "thinking": ""},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "signature_delta", "signature": "sig"},
            },
            {"type": "content_block_stop", "index": 0},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {"output_tokens": 1},
            },
            {"type": "message_stop"},
        ]
    )
    deltas = [
        d["delta"]
        for e, d in _sse_events(sse)
        if e == "content_block_delta" and d["delta"]["type"] == "thinking_delta"
    ]
    assert deltas == [{"type": "thinking_delta", "thinking": ""}]


# ANT-08 / 09 / 10 ---------------------------------------------------------


def test_anthropic_first_stream_frame_carries_real_usage_and_cache_details():
    sse = _run_anthropic_stream(
        [
            {
                "type": "message_start",
                "message": {
                    "id": "m",
                    "usage": {
                        "input_tokens": 9,
                        "cache_read_input_tokens": 60,
                        "cache_creation_input_tokens": 30,
                        "cache_creation": {
                            "ephemeral_5m_input_tokens": 10,
                            "ephemeral_1h_input_tokens": 20,
                        },
                        "service_tier": "priority",
                        "inference_geo": "us",
                        "output_tokens": 1,
                    },
                },
            },
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "x"},
            },
            {"type": "content_block_stop", "index": 0},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {"output_tokens": 5},
            },
            {"type": "message_stop"},
        ]
    )
    events = _sse_events(sse)
    start = next(d for e, d in events if e == "message_start")
    usage = start["message"]["usage"]
    assert usage["input_tokens"] == 9
    assert usage["output_tokens"] == 1
    assert usage["cache_read_input_tokens"] == 60
    assert usage["cache_creation_input_tokens"] == 30
    assert usage["cache_creation"] == {
        "ephemeral_5m_input_tokens": 10,
        "ephemeral_1h_input_tokens": 20,
    }
    assert usage["service_tier"] == "priority"
    assert usage["inference_geo"] == "us"
    delta = next(d for e, d in events if e == "message_delta")
    assert set(delta["usage"]) <= {
        "input_tokens",
        "output_tokens",
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
        "output_tokens_details",
        "server_tool_use",
    }
    assert delta["usage"]["output_tokens"] == 5


def test_missing_usage_keeps_estimated_input_and_partial_cache_hit():
    transformer = AnthropicStreamingTransformer(
        model="m", request_id="r", estimated_input_tokens=100
    )
    out = transformer.transform({"choices": [{"index": 0, "delta": {"content": "OK"}}]}) or ""
    out += (
        transformer.transform({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
        or ""
    )
    out += transformer.finalize()
    deltas = [d for e, d in _sse_events(out) if e == "message_delta"]
    assert deltas[0]["usage"]["input_tokens"] == 100
    assert deltas[0]["usage"]["output_tokens"] == 0

    transformer = AnthropicStreamingTransformer(
        model="m", request_id="r", estimated_input_tokens=100
    )
    out = (
        transformer.transform(
            {
                "choices": [{"index": 0, "delta": {"content": "OK"}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 99,
                    "prompt_cache_hit_tokens": 60,
                    "completion_tokens": 5,
                },
            }
        )
        or ""
    )
    out += transformer.finalize()
    events = _sse_events(out)
    start_usage = next(d for e, d in events if e == "message_start")["message"]["usage"]
    delta_usage = next(d for e, d in events if e == "message_delta")["usage"]
    for usage in (start_usage, delta_usage):
        assert usage["input_tokens"] == 39
        assert usage["cache_read_input_tokens"] == 60


def test_one_hour_cache_write_is_tracked_for_billing():
    usage = parse_usage(
        "anthropic",
        {
            "usage": {
                "input_tokens": 100,
                "output_tokens": 10,
                "cache_read_input_tokens": 500,
                "cache_creation_input_tokens": 1500,
                "cache_creation": {
                    "ephemeral_5m_input_tokens": 500,
                    "ephemeral_1h_input_tokens": 1000,
                },
            }
        },
    )
    assert usage is not None
    assert usage.prompt_tokens_details is not None
    assert usage.prompt_tokens_details.cache_write_long_tokens == 1000


# ANT-11 -------------------------------------------------------------------


def test_pause_turn_and_server_timeout_preserved_and_folded():
    for reason, openai_reason in (
        ("pause_turn", "stop"),
        ("server_timeout", "length"),
    ):
        canonical = map_finish_reason(reason, "anthropic", "openai")
        assert canonical == reason
        assert map_finish_reason(canonical, "openai", "anthropic") == reason
        assert to_openai_finish_reason(canonical) == openai_reason


# ANT-12 -------------------------------------------------------------------


def test_refusal_stream_is_visible_and_stop_reason_refusal():
    transformer = AnthropicStreamingTransformer(model="m", request_id="r")
    out = transformer.transform({"choices": [{"index": 0, "delta": {"refusal": "no"}}]}) or ""
    out += (
        transformer.transform({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
        or ""
    )
    out += transformer.finalize()
    events = _sse_events(out)
    text = "".join(
        d["delta"]["text"]
        for e, d in events
        if e == "content_block_delta" and d["delta"]["type"] == "text_delta"
    )
    assert text == "no"
    delta = next(d for e, d in events if e == "message_delta")
    assert delta["delta"]["stop_reason"] == "refusal"


def test_nonstream_refusal_formats_as_text_with_refusal_stop_reason():
    response = OpenAIResponseParser().parse(
        {
            "id": "c",
            "model": "gpt",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": None, "refusal": "no"},
                    "finish_reason": "stop",
                }
            ],
        }
    )
    formatted = AnthropicProtocolSerializer().format_response(response)
    assert formatted["content"] == [{"type": "text", "text": "no"}]
    assert formatted["stop_reason"] == "refusal"


# ANT-13 -------------------------------------------------------------------


def test_non_object_tool_arguments_rejected_on_history_and_response():
    # OpenAI-dialect parsing preserves the raw argument string; the object-only
    # Anthropic target rejects it at conversion time.
    openai_request = get_protocol_serializer("openai").parse_request(
        {
            "model": "m",
            "messages": [
                {"role": "user", "content": "go"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "t",
                            "type": "function",
                            "function": {"name": "f", "arguments": "[1,2]"},
                        }
                    ],
                },
            ],
        }
    )
    with pytest.raises(ProviderError):
        AnthropicProviderSerializer().build_provider_request(openai_request)

    parsed = OpenAIResponseParser().parse(
        {
            "id": "c",
            "model": "gpt",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "t",
                                "type": "function",
                                "function": {"name": "f", "arguments": "null"},
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
        }
    )
    with pytest.raises(ProviderError):
        AnthropicContentMixin().format_content_blocks(parsed.output)


# ANT-14 -------------------------------------------------------------------


def test_custom_tool_use_wraps_raw_string_verbatim():
    mixin = AnthropicContentMixin()
    formatted = mixin.format_content_blocks([CustomToolUseBlock(id="c", name="f", input="[1,2]")])
    assert formatted == [{"type": "tool_use", "id": "c", "name": "f", "input": {"input": "[1,2]"}}]


# ANT-15 / 16 --------------------------------------------------------------


def test_cross_protocol_sampling_conflicts_rejected():
    with pytest.raises(ValidationError):
        AnthropicProviderSerializer().build_provider_request(
            _openai_request(
                [{"role": "user", "content": "hi"}],
                max_tokens=100,
                reasoning_effort="high",
                temperature=0.2,
            )
        )
    with pytest.raises(ValidationError):
        AnthropicProviderSerializer().build_provider_request(
            _openai_request(
                [{"role": "user", "content": "hi"}], max_tokens=100, temperature=0.2, top_p=0.8
            )
        )


def test_anthropic_display_and_effort_enums_are_mapped():
    from llm_proxy.core.thinking import convert_to_anthropic
    from llm_proxy.models import ThinkingConfig

    result = convert_to_anthropic(ThinkingConfig(type="adaptive", effort="minimal", display="auto"))
    assert result == {"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}}
    result = convert_to_anthropic(ThinkingConfig(type="adaptive", display="omitted"))
    assert result == {"thinking": {"type": "adaptive", "display": "omitted"}}


# ANT-17 -------------------------------------------------------------------


def test_tool_choice_none_has_no_disable_parallel_flag():
    request = _openai_request(
        [{"role": "user", "content": "hi"}],
        max_tokens=100,
        tools=[{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
        tool_choice="none",
        parallel_tool_calls=False,
    )
    body = AnthropicProviderSerializer().build_provider_request(request)
    assert body["tool_choice"] == {"type": "none"}


# ANT-18 -------------------------------------------------------------------


def test_invalid_tool_ids_are_sanitized_paired_and_bad_tool_names_rejected():
    request = _openai_request(
        [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "a:b",
                        "type": "function",
                        "function": {"name": "f", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "a:b", "content": "ok"},
        ],
        max_tokens=100,
    )
    body = AnthropicProviderSerializer().build_provider_request(request)
    block = body["messages"][1]["content"][0]
    result = body["messages"][2]["content"][0]
    assert re.match(r"^[a-zA-Z0-9_-]+$", block["id"])
    assert result["tool_use_id"] == block["id"]

    bad = _openai_request(
        [{"role": "user", "content": "hi"}],
        max_tokens=100,
        tools=[{"type": "function", "function": {"name": "a.b", "parameters": {"type": "object"}}}],
    )
    with pytest.raises(ValidationError):
        AnthropicProviderSerializer().build_provider_request(bad)


def test_intercepted_web_search_uses_legal_server_tool_id():
    transformer = AnthropicStreamingTransformer(model="m", request_id="r")
    output = (
        transformer.transform(
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "web_search",
                                        "arguments": '{"query":"x"}',
                                    },
                                }
                            ]
                        },
                    }
                ]
            }
        )
        or ""
    )
    output += (
        transformer.transform(
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}
        )
        or ""
    )
    output += transformer.finalize()
    starts = [d["content_block"] for e, d in _sse_events(output) if e == "content_block_start"]
    assert starts[0]["type"] == "server_tool_use"
    assert re.match(r"^srvtoolu_[a-zA-Z0-9_]+$", starts[0]["id"])
    blocks = transformer.get_accumulated_output()
    assert blocks[0].id == starts[0]["id"]


# ANT-19 / 20 --------------------------------------------------------------


def test_http_validation_errors_use_anthropic_400_envelope():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from llm_proxy.api.middleware.exceptions import register_exception_handlers
    from llm_proxy.api.routers.protocol import create_protocol_router, require_any_auth

    app = FastAPI()
    app.dependency_overrides[require_any_auth] = lambda: None
    register_exception_handlers(app)
    app.include_router(
        create_protocol_router(llm_proxy.protocols.anthropic.handler.anthropic_protocol)
    )
    with TestClient(app) as client:
        resp = client.post(
            "/v1/messages",
            json={"model": "claude-sonnet-4-6", "messages": [{"role": "user", "content": "go"}]},
        )
        assert resp.status_code == 400
        body = resp.json()
        assert body["type"] == "error"
        assert body["error"]["type"] == "invalid_request_error"
        assert "detail" not in body

        resp = client.post("/v1/messages/count_tokens", json={"model": "claude-sonnet-4-6"})
        assert resp.status_code == 400
        assert resp.json()["error"]["type"] == "invalid_request_error"


def test_count_tokens_propagates_request_error_but_estimates_on_timeout():
    from llm_proxy.protocols.anthropic import handler as anthropic_handler
    from llm_proxy.protocols.anthropic.schemas import CountTokensRequest

    request = CountTokensRequest(model="m", messages=[{"role": "user", "content": "hi"}])

    async def propagate(_request, _fastapi_request):
        raise ProviderError(
            message="invalid request",
            error_type="invalid_request_error",
            status_code=400,
            provider_name="anthropic",
        )

    async def timeout(_request, _fastapi_request):
        raise TimeoutError("upstream timeout")

    with (
        patch.object(anthropic_handler, "_forward_count_tokens", propagate),
        pytest.raises(ProviderError),
    ):
        asyncio.run(anthropic_handler.handle_count_tokens(request, MagicMock()))
    with patch.object(anthropic_handler, "_forward_count_tokens", timeout):
        result = asyncio.run(anthropic_handler.handle_count_tokens(request, MagicMock()))
    assert result.input_tokens > 0


# ANT-21 -------------------------------------------------------------------


def test_empty_content_shapes_stay_empty_and_empty_user_input_is_dropped():
    mixin = AnthropicContentMixin()
    blocks = mixin.parse_content_blocks(
        [{"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": []}]
    )
    assert mixin.format_content_blocks(blocks) == [
        {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": []}
    ]
    assert mixin.format_content_blocks([]) == []
    prewarm = AnthropicProtocolSerializer().format_response(
        InternalResponse(id="m", model="c", output=[], finish_reason="max_tokens")
    )
    assert prewarm["content"] == []


# ANT-22 -------------------------------------------------------------------


def test_streaming_citations_stay_on_their_own_text_block():
    sse = _run_anthropic_stream(
        [
            {"type": "message_start", "message": {"id": "m", "usage": {"input_tokens": 1}}},
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "before"},
            },
            {"type": "content_block_stop", "index": 0},
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {"type": "text", "text": ""},
            },
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "text_delta", "text": "cited"},
            },
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {
                    "type": "citations_delta",
                    "citation": {
                        "type": "char_location",
                        "cited_text": "cited",
                        "document_index": 0,
                        "start_char_index": 0,
                        "end_char_index": 5,
                    },
                },
            },
            {"type": "content_block_stop", "index": 1},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {"output_tokens": 1},
            },
            {"type": "message_stop"},
        ]
    )
    events = _sse_events(sse)
    starts = [d["index"] for e, d in events if e == "content_block_start"]
    assert starts == [0, 1]
    cited = [
        d["index"]
        for e, d in events
        if e == "content_block_delta" and d["delta"]["type"] == "citations_delta"
    ]
    assert cited == [1]


def test_native_log_citations_handles_null_and_does_not_mutate_event():
    transformer = AnthropicStreamingTransformer(
        model="m", request_id="r", intercept_web_search=False
    )
    transformer.accumulate_native_frame(
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": "", "citations": None},
        }
    )
    citation = {"type": "char_location", "cited_text": "x"}
    transformer.accumulate_native_frame(
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "citations_delta", "citation": citation},
        }
    )
    transformer.accumulate_native_frame({"type": "content_block_stop", "index": 0})
    blocks = transformer.get_accumulated_output()
    assert blocks[0].data["citations"] == [citation]


# ANT-23 -------------------------------------------------------------------


def test_url_citation_does_not_fabricate_char_location():
    from llm_proxy.serialization.anthropic.citations import to_anthropic_citation

    citation = {"type": "url_citation", "url_citation": {"url": "https://ex.org", "title": "Ex"}}
    assert to_anthropic_citation(citation) is None
    formatted = AnthropicContentMixin().format_content_blocks(
        [TextBlock(text="abc", citations=[citation])]
    )
    assert "citations" not in formatted[0]
    assert "https://ex.org" in formatted[0]["text"]


# ANT-24 -------------------------------------------------------------------


def test_stream_preserves_tool_caller_and_toolset_name():
    sse = _run_anthropic_stream(
        [
            {"type": "message_start", "message": {"id": "m", "usage": {"input_tokens": 1}}},
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {
                    "type": "tool_use",
                    "id": "t",
                    "name": "f",
                    "input": {},
                    "caller": {"type": "code_execution_20260120", "tool_id": "srvtoolu_X"},
                    "toolset_name": "fam",
                },
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": "{}"},
            },
            {"type": "content_block_stop", "index": 0},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use"},
                "usage": {"output_tokens": 1},
            },
            {"type": "message_stop"},
        ]
    )
    starts = [d["content_block"] for e, d in _sse_events(sse) if e == "content_block_start"]
    assert starts[0]["caller"] == {"type": "code_execution_20260120", "tool_id": "srvtoolu_X"}
    assert starts[0]["toolset_name"] == "fam"


# ANT-25 -------------------------------------------------------------------


def test_image_output_degrades_to_text_link_in_messages_response():
    from llm_proxy.models import ImageBlock
    from llm_proxy.models.types import ImageSource

    response = InternalResponse(
        id="m",
        model="c",
        output=[
            TextBlock(text="ok"),
            ImageBlock(source=ImageSource(type="url", data="https://example.org/a.png")),
        ],
    )
    formatted = AnthropicProtocolSerializer().format_response(response)
    assert all(block["type"] != "image" for block in formatted["content"])
    assert "https://example.org/a.png" in formatted["content"][1]["text"]


# ANT-26 -------------------------------------------------------------------


def test_truncated_stream_emits_error_not_normal_stop():
    transformer = AnthropicStreamingTransformer(model="m", request_id="r")
    out = transformer.transform({"choices": [{"index": 0, "delta": {"content": "ok"}}]}) or ""
    out += transformer.finalize()
    events = _sse_events(out)
    assert any(e == "error" for e, _ in events)
    assert not any(e == "message_stop" for e, _ in events)


# ANT-27 -------------------------------------------------------------------


def test_count_tokens_promotes_body_betas_and_workspace_like_messages_route():
    from llm_proxy.providers.anthropic.client_headers import (
        clear_client_headers,
        get_client_headers,
    )

    clear_client_headers()
    try:
        from llm_proxy.protocols.anthropic.handler import _merge_body_betas

        header = {"anthropic-beta": "files-api-2025-04-14"}
        from llm_proxy.providers.anthropic.client_headers import capture_client_headers

        capture_client_headers(header)
        body = {
            "model": "m",
            "messages": [],
            "betas": ["context-management-2025-06-27"],
            "workspace_id": "wrkspc_X",
        }
        _merge_body_betas(body)
        headers = get_client_headers()
        assert "files-api-2025-04-14" in headers["anthropic-beta"]
        assert "context-management-2025-06-27" in headers["anthropic-beta"]
        assert headers["anthropic-workspace-id"] == "wrkspc_X"
    finally:
        clear_client_headers()


# ANT-28 -------------------------------------------------------------------


def test_raw_blocks_and_system_blocks_are_isolated_between_builds():
    protocol = AnthropicProtocolSerializer()
    provider = AnthropicProviderSerializer()
    data = {
        "model": "m",
        "max_tokens": 10,
        "system": [
            {
                "type": "text",
                "text": "sys",
                "cache_control": {"type": "ephemeral", "ttl": "1h"},
            }
        ],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            {"role": "assistant", "content": [{"type": "compaction", "content": "xyz"}]},
            {"role": "user", "content": [{"type": "text", "text": "again"}]},
            {"role": "developer", "content": [{"type": "text", "text": "dev"}]},
        ],
    }
    request = protocol.parse_request(data)
    body1 = provider.build_provider_request(request)
    body2 = provider.build_provider_request(request)
    assert body1 == body2
    body1["messages"][1]["content"][0]["content"] = "NEW"
    body3 = provider.build_provider_request(request)
    assert body3["messages"][1]["content"][0]["content"] == "xyz"


# ANT-29 -------------------------------------------------------------------


def test_stream_error_frames_normalize_external_error_type():
    transformer = AnthropicStreamingTransformer(model="m", request_id="r")
    frames = transformer.error_frames(
        ProviderError(message="boom", error_type="server_error", provider_name="openai")
    )
    payload = orjson.loads(frames[0].split("data: ", 1)[1].strip())
    assert payload["error"]["type"] == "api_error"


# ANT-30 / 31 --------------------------------------------------------------


def test_no_argument_tool_streamed_to_chat_gets_empty_object():
    from llm_proxy.protocols.openai.streaming import OpenAIStreamingTransformer

    converter = AnthropicChunkConverter(model="m", request_id="r")
    transformer = OpenAIStreamingTransformer(model="m", request_id="r")
    output = ""
    for event in [
        {"type": "message_start", "message": {"id": "m", "usage": {"input_tokens": 1}}},
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "tool_use", "id": "abc", "name": "f", "input": {}},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use"},
            "usage": {"output_tokens": 1},
        },
        {"type": "message_stop"},
    ]:
        chunk = converter.convert_chunk(event)
        if chunk is not None:
            output += transformer.transform(chunk) or ""
    output += transformer.finalize()
    args = ""
    for _e, data in _sse_events(output):
        for choice in data.get("choices", []):
            for tc in choice.get("delta", {}).get("tool_calls", []):
                args += tc.get("function", {}).get("arguments", "")
    assert orjson.loads(args) == {}


def test_done_substring_in_model_text_is_not_dropped():
    transformer = AnthropicStreamingTransformer(model="m", request_id="r")
    out = transformer.transform('data: {"choices":[{"delta":{"content":"emit [DONE] now"}}]}')
    assert out is not None and "emit [DONE] now" in out
