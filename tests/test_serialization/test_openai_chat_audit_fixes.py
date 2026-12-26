"""Regression coverage for the OpenAI Chat Completions format audit (report 01)."""

from unittest.mock import MagicMock

import orjson
import pytest

from llm_proxy.core.conversion import NativePassthroughHandler
from llm_proxy.core.errors.handler import ErrorHandler
from llm_proxy.core.exceptions import ProviderError
from llm_proxy.core.processing.stream_assembly import (
    assemble_stream_response_body,
    collect_accumulated_choices,
)
from llm_proxy.models import (
    ConversationContext,
    InternalRequest,
    InternalResponse,
    Message,
    StreamOptions,
    TextBlock,
    ToolUseBlock,
)
from llm_proxy.observability.event_context import EventContext
from llm_proxy.protocols.anthropic.serializer import AnthropicProtocolSerializer
from llm_proxy.protocols.anthropic.streaming import AnthropicStreamingTransformer
from llm_proxy.protocols.openai.schemas import ChatCompletionRequest
from llm_proxy.protocols.openai.serializer import OpenAIProtocolSerializer
from llm_proxy.protocols.openai.streaming import OpenAIStreamingTransformer
from llm_proxy.protocols.openresponses.serializer import OpenResponsesProtocolSerializer
from llm_proxy.providers.cohere.adapter import CohereAdapter
from llm_proxy.providers.gemini.adapter import GeminiAdapter
from llm_proxy.serialization.anthropic.serializer import AnthropicProviderSerializer
from llm_proxy.serialization.context import BuildContext
from llm_proxy.serialization.gemini.serializer import GeminiProviderSerializer
from llm_proxy.serialization.ollama.serializer import OllamaProviderSerializer
from llm_proxy.serialization.openai.components.request_builder import OpenAIRequestBuilder
from llm_proxy.serialization.openai.components.response_parser import OpenAIResponseParser
from llm_proxy.serialization.openai.serializer import OpenAIResponsesProviderSerializer
from llm_proxy.serialization.openai.streaming_converter import OpenAIResponsesChunkConverter
from llm_proxy.serialization.openai.url_inline import inline_chat_document_urls

p = OpenAIProtocolSerializer()


def _chat_parse(raw: dict):
    return p.parse_request(raw)


def _openai_chat_ctx(provider_type: str = "openai-compatible", base_url: str | None = None):
    return BuildContext(
        provider_type=provider_type,
        provider_name=provider_type,
        base_url=base_url or "https://api.openai.com/v1/chat/completions",
        target_endpoint="chat_completions",
    )


def _sse_json(stream: str) -> list[dict]:
    return [
        orjson.loads(line[6:])
        for line in stream.splitlines()
        if line.startswith("data: ") and line[6:].strip() not in ("", "[DONE]")
    ]


# ---------------------------------------------------------------------------
# High findings OAI-01 .. OAI-09
# ---------------------------------------------------------------------------


def test_oai01_interleaved_tool_arguments_stay_with_their_tool():
    transformer = AnthropicStreamingTransformer(model="m", request_id="r")
    heads = [
        {"index": i, "id": v, "type": "function", "function": {"name": f"f{v}", "arguments": ""}}
        for i, v in [(3, "a"), (1, "b")]
    ]
    out = transformer.transform(
        {"choices": [{"index": 0, "delta": {"tool_calls": heads}, "finish_reason": None}]}
    )
    out += transformer.transform(
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {"tool_calls": [{"index": 3, "function": {"arguments": '{"a":1}'}}]},
                    "finish_reason": None,
                }
            ]
        }
    )
    out += transformer.transform(
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {"tool_calls": [{"index": 1, "function": {"arguments": '{"b":2}'}}]},
                    "finish_reason": None,
                }
            ]
        }
    )
    out += (
        transformer.transform(
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}
        )
        or ""
    )
    deltas = [
        (event["index"], event["delta"]["partial_json"])
        for event in _sse_json(out)
        if event.get("type") == "content_block_delta"
        and event["delta"]["type"] == "input_json_delta"
    ]
    assert deltas == [(0, '{"a":1}'), (1, '{"b":2}')]


def test_oai02_allowed_tools_filters_declarations_on_gemini_cohere_ollama():
    request = _chat_parse(
        {
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [
                {"type": "function", "function": {"name": n, "parameters": {"type": "object"}}}
                for n in ("f", "g")
            ],
            "tool_choice": {
                "type": "allowed_tools",
                "allowed_tools": {
                    "mode": "auto",
                    "tools": [{"type": "function", "function": {"name": "f"}}],
                },
            },
        }
    )
    gemini = GeminiProviderSerializer().build_provider_request(
        request, BuildContext(provider_name="gemini", model="gemini-2.5-flash")
    )
    assert [d["name"] for d in gemini["tools"][0]["function_declarations"]] == ["f"]
    assert gemini["toolConfig"] == {
        "functionCallingConfig": {"mode": "VALIDATED", "allowedFunctionNames": ["f"]}
    }

    cohere = CohereAdapter(api_key="d")._build_request_body(request)
    assert [t["function"]["name"] for t in cohere["tools"]] == ["f"]

    ollama = OllamaProviderSerializer().build_provider_request(
        request, BuildContext(provider_name="ollama", model="llama3.1")
    )
    assert [t["function"]["name"] for t in ollama["tools"]] == ["f"]

    none_request = _chat_parse(
        {
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}],
            "tool_choice": "none",
        }
    )
    ollama_none = OllamaProviderSerializer().build_provider_request(
        none_request, BuildContext(provider_name="ollama", model="m")
    )
    assert "tools" not in ollama_none

    required = _chat_parse(
        {
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}],
            "tool_choice": "required",
        }
    )
    with pytest.raises(ProviderError):
        OllamaProviderSerializer().build_provider_request(
            required, BuildContext(provider_name="ollama", model="m")
        )


def test_oai03_failed_responses_is_an_error_for_chat_not_stop():
    failed = {
        "id": "resp_1",
        "status": "failed",
        "error": {"code": "server_error", "message": "bad"},
        "output": [],
    }
    internal = OpenAIResponsesProviderSerializer().parse_provider_response(failed)
    with pytest.raises(ProviderError) as exc_info:
        OpenAIProtocolSerializer().format_response(internal)
    assert exc_info.value.message == "bad"
    assert exc_info.value.code == "server_error"

    # A mid-stream failure after content surfaces as a stream error.
    converter = OpenAIResponsesChunkConverter(model="m", request_id="r")
    converter.convert_chunk(
        {"event_type": "response.created", "response": {"id": "resp_1", "created_at": 123}}
    )
    converter.convert_chunk({"event_type": "response.output_text.delta", "delta": "A"})
    converter.convert_chunk(
        {
            "event_type": "response.failed",
            "response": {
                "id": "resp_1",
                "status": "failed",
                "error": {"code": "server_error", "message": "bad"},
                "output": [],
            },
        }
    )
    transformer = OpenAIStreamingTransformer(model="m", request_id="r")
    with pytest.raises(ProviderError) as stream_exc:
        for chunk in converter.finalize_chunks():
            transformer.transform(chunk)
    assert stream_exc.value.message == "bad"
    frames = transformer.error_frames(stream_exc.value)
    assert "bad" in "".join(frames)


def test_oai04_logprobs_null_lists_parse_and_format_both_choices():
    parser = OpenAIResponseParser()
    response = {
        "id": "x",
        "model": "m",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "A"},
                "finish_reason": "stop",
                "logprobs": {
                    "content": [{"token": "A", "logprob": -1, "bytes": [65], "top_logprobs": []}],
                    "refusal": None,
                },
            },
            {
                "index": 1,
                "message": {"role": "assistant", "content": "B"},
                "finish_reason": "stop",
                "logprobs": {"content": None, "refusal": None},
            },
        ],
    }
    internal = parser.parse(response)
    formatted = p.format_response(internal)
    assert formatted["choices"][0]["logprobs"]["refusal"] is None
    assert formatted["choices"][0]["logprobs"]["content"][0]["token"] == "A"
    assert formatted["choices"][1]["logprobs"] == {"content": None, "refusal": None}


def test_oai05_multiple_choices_keep_indices_payloads_and_finish_reasons():
    parser = OpenAIResponseParser()
    response = {
        "id": "x",
        "model": "m",
        "choices": [
            {
                "index": 1,
                "message": {"role": "assistant", "content": None},
                "finish_reason": "length",
                "logprobs": None,
            },
            {
                "index": 0,
                "message": {"role": "assistant", "content": "B"},
                "finish_reason": "stop",
                "logprobs": None,
            },
        ],
    }
    formatted = p.format_response(parser.parse(response))
    assert [c["index"] for c in formatted["choices"]] == [0, 1]
    assert formatted["choices"][0]["message"]["content"] == "B"
    assert formatted["choices"][1]["message"]["content"] is None
    assert [c["finish_reason"] for c in formatted["choices"]] == ["stop", "length"]

    single = parser.parse(
        {
            "id": "x",
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "only"},
                    "finish_reason": "stop",
                    "logprobs": None,
                }
            ],
        }
    )
    assert len(p.format_response(single, context=None)["choices"]) == 1


def test_oai06_custom_tools_roundtrip_nonstream_and_stream():
    # Outbound to the official Chat host preserves native custom declarations,
    # tool choice, and history call shape.
    request = _chat_parse(
        {
            "model": "m",
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "c0", "type": "custom", "custom": {"name": "exec", "input": "ls"}}
                    ],
                },
                {"role": "tool", "tool_call_id": "c0", "content": "ok"},
            ],
            "tools": [{"type": "custom", "custom": {"name": "exec", "format": {"type": "text"}}}],
            "tool_choice": {"type": "custom", "custom": {"name": "exec"}},
        }
    )
    body = OpenAIRequestBuilder().build(request, _openai_chat_ctx())
    assert body["tools"] == [
        {"type": "custom", "custom": {"name": "exec", "format": {"type": "text"}}}
    ]
    assert body["tool_choice"] == {"type": "custom", "custom": {"name": "exec"}}
    assert body["messages"][1]["tool_calls"][0]["type"] == "custom"

    # Non-streaming Responses custom_tool_call -> Chat custom tool call.
    internal = OpenAIResponsesProviderSerializer().parse_provider_response(
        {
            "id": "r",
            "status": "completed",
            "output": [
                {
                    "type": "custom_tool_call",
                    "id": "ctc_1",
                    "call_id": "c",
                    "name": "exec",
                    "input": "ls",
                }
            ],
        }
    )
    formatted = p.format_response(internal)
    assert formatted["choices"][0]["message"]["tool_calls"] == [
        {"id": "c", "type": "custom", "custom": {"name": "exec", "input": "ls"}}
    ]
    assert formatted["choices"][0]["finish_reason"] == "tool_calls"

    # Streaming Responses custom tool events are bridged to a Chat function call.
    converter = OpenAIResponsesChunkConverter(model="m", request_id="r")
    converter.convert_chunk(
        {
            "event_type": "response.output_item.added",
            "item": {"type": "custom_tool_call", "id": "ctc_1", "call_id": "c", "name": "exec"},
        }
    )
    converter.convert_chunk(
        {
            "event_type": "response.custom_tool_call_input.delta",
            "item_id": "ctc_1",
            "delta": "ls",
        }
    )
    emitted = converter.convert_chunk(
        {"event_type": "response.custom_tool_call_input.done", "item_id": "ctc_1", "input": "ls"}
    )
    converter.convert_chunk(
        {
            "event_type": "response.completed",
            "response": {"id": "r", "status": "completed", "output": []},
        }
    )
    stream_transformer = OpenAIStreamingTransformer(model="m", request_id="r")
    wire = stream_transformer.transform(emitted) or ""
    tool_chunks = [event for event in _sse_json(wire) if event.get("choices")]
    tc = tool_chunks[0]["choices"][0]["delta"]["tool_calls"][0]
    assert tc["type"] == "function"
    assert tc["function"]["name"] == "exec"


def test_oai07_malformed_tool_arguments_preserve_raw_string_and_fail_on_object_targets():
    malformed = '{"x":'
    request = _chat_parse(
        {
            "model": "m",
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c",
                            "type": "function",
                            "function": {"name": "f", "arguments": malformed},
                        }
                    ],
                },
            ],
        }
    )
    chat_body = OpenAIRequestBuilder().build(request, _openai_chat_ctx())
    assert chat_body["messages"][1]["tool_calls"][0]["function"]["arguments"] == malformed
    with pytest.raises(ProviderError):
        AnthropicProviderSerializer().build_provider_request(
            request, BuildContext(provider_name="anthropic", provider_type="anthropic")
        )

    internal = OpenAIResponseParser().parse(
        {
            "id": "x",
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "c",
                                "type": "function",
                                "function": {"name": "f", "arguments": malformed},
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                    "logprobs": None,
                }
            ],
        }
    )
    formatted = p.format_response(internal)
    assert formatted["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == malformed


def test_oai08_strict_json_schema_maps_both_directions_with_anthropic():
    schema = {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]}
    request = _chat_parse(
        {
            "model": "claude-sonnet-4-6",
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "N", "description": "D", "strict": True, "schema": schema},
            },
        }
    )
    anthropic_body = AnthropicProviderSerializer().build_provider_request(
        request, BuildContext(provider_name="anthropic", provider_type="anthropic")
    )
    assert anthropic_body["output_config"]["format"] == {"type": "json_schema", "schema": schema}

    reverse = AnthropicProtocolSerializer().parse_request(
        {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 150,
            "output_config": {"format": {"type": "json_schema", "schema": schema}},
        }
    )
    chat_body = OpenAIRequestBuilder().build(reverse, _openai_chat_ctx())
    wrapped = chat_body["response_format"]["json_schema"]
    assert wrapped["schema"] == schema
    assert wrapped["strict"] is True
    assert wrapped["name"]


def test_oai09_cross_protocol_o_series_uses_max_completion_tokens():
    anthropic_request = AnthropicProtocolSerializer().parse_request(
        {"model": "o3", "max_tokens": 120, "messages": [{"role": "user", "content": "hi"}]}
    )
    body = OpenAIRequestBuilder().build(anthropic_request, _openai_chat_ctx())
    assert body["max_completion_tokens"] == 120
    assert "max_tokens" not in body

    responses_request = OpenResponsesProtocolSerializer().parse_request(
        {"model": "o3", "max_output_tokens": 120, "input": [{"role": "user", "content": "hi"}]}
    )
    body2 = OpenAIRequestBuilder().build(responses_request, _openai_chat_ctx())
    assert body2["max_completion_tokens"] == 120
    assert "max_tokens" not in body2


# ---------------------------------------------------------------------------
# Medium / Low spot checks OAI-10 .. OAI-32
# ---------------------------------------------------------------------------


def test_oai10_developer_and_system_positions_names_preserved_for_official_chat():
    request = _chat_parse(
        {
            "model": "gpt-4o",
            "messages": [
                {"role": "developer", "name": "dev", "content": "D"},
                {"role": "user", "content": "hi"},
                {"role": "system", "name": "mid", "content": "S"},
                {"role": "user", "content": "yo"},
            ],
        }
    )
    body = OpenAIRequestBuilder().build(request, _openai_chat_ctx())
    assert body["messages"] == [
        {"role": "developer", "name": "dev", "content": "D"},
        {"role": "user", "content": "hi"},
        {"role": "system", "name": "mid", "content": "S"},
        {"role": "user", "content": "yo"},
    ]


def test_oai11_refusal_is_separate_and_content_is_preserved():
    request = _chat_parse(
        {
            "model": "m",
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": None,
                    "refusal": "no",
                    "tool_calls": [
                        {
                            "id": "c",
                            "type": "function",
                            "function": {"name": "f", "arguments": "{}"},
                        }
                    ],
                },
            ],
        }
    )
    rebuilt = OpenAIRequestBuilder().build(request, _openai_chat_ctx())["messages"][1]
    assert rebuilt["refusal"] == "no"
    assert rebuilt["tool_calls"][0]["id"] == "c"

    internal = OpenAIResponseParser().parse(
        {
            "id": "x",
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "txt",
                        "refusal": "no",
                        "tool_calls": [
                            {
                                "id": "c",
                                "type": "function",
                                "function": {"name": "f", "arguments": "{}"},
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                    "logprobs": None,
                }
            ],
        }
    )
    message = p.format_response(internal)["choices"][0]["message"]
    assert message["content"] == "txt"
    assert message["refusal"] == "no"


def test_oai12_legacy_function_call_history_roundtrips_and_pairs_ids():
    request = _chat_parse(
        {
            "model": "gpt-4o",
            "functions": [{"name": "f", "parameters": {"type": "object", "properties": {}}}],
            "function_call": "auto",
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": None,
                    "function_call": {"name": "f", "arguments": "{}"},
                },
                {"role": "function", "name": "f", "content": "42"},
            ],
        }
    )
    chat = OpenAIRequestBuilder().build(request, _openai_chat_ctx())
    assert chat["functions"] == [{"name": "f", "parameters": {"type": "object", "properties": {}}}]
    assert chat["function_call"] == "auto"
    assert chat["messages"][1]["function_call"] == {"name": "f", "arguments": "{}"}
    assert chat["messages"][2] == {"role": "function", "name": "f", "content": "42"}

    responses = OpenAIResponsesProviderSerializer().build_provider_request(
        request,
        BuildContext(provider_name="openai", target_endpoint="responses"),
    )
    call = next(i for i in responses["input"] if i["type"] == "function_call")
    output = next(i for i in responses["input"] if i["type"] == "function_call_output")
    assert call["call_id"] == output["call_id"]


def test_oai13_initial_tool_chunk_without_function_payload_is_kept():
    transformer = OpenAIStreamingTransformer(model="m", request_id="r")
    first = transformer.transform(
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {"tool_calls": [{"index": 1, "id": "abc", "type": "function"}]},
                }
            ]
        }
    )
    assert first is not None
    event = _sse_json(first)[0]
    assert event["choices"][0]["delta"]["tool_calls"] == [
        {"index": 1, "id": "abc", "type": "function"}
    ]
    transformer.transform(
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [{"index": 1, "function": {"name": "foo", "arguments": ""}}]
                    },
                }
            ]
        }
    )
    transformer.transform({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]})
    blocks = transformer.get_accumulated_output()
    assert isinstance(blocks[0], ToolUseBlock)
    assert blocks[0].id == "abc"


def test_oai14_client_usage_visibility_is_independent_of_billing_capture():
    hidden = OpenAIStreamingTransformer(model="m", request_id="r")
    usage_chunk = {
        "id": "x",
        "created": 1,
        "choices": [],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }
    assert hidden.transform(usage_chunk) is None
    assert hidden.finalize() == "data: [DONE]\n\n"
    assert hidden.get_usage().input_tokens == 10

    shown = OpenAIStreamingTransformer(model="m", request_id="r", include_usage=True)
    normal = shown.transform(
        {
            "id": "x",
            "created": 1,
            "choices": [{"index": 0, "delta": {"content": "hi"}}],
        }
    )
    assert _sse_json(normal)[0]["usage"] is None
    assert shown.transform(usage_chunk) is None
    assert shown.transform(usage_chunk) is None
    final = shown.finalize()
    usage_events = [e for e in _sse_json(final) if e.get("usage")]
    assert len(usage_events) == 1
    assert usage_events[0]["usage"]["total_tokens"] == 15

    request = InternalRequest(
        model="m",
        conversation=ConversationContext(
            messages=[Message(role="user", content=[TextBlock(text="hi")])]
        ),
        stream=True,
    )
    payload = orjson.dumps(
        {
            "id": "1",
            "model": "m",
            "choices": [],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
    ).decode()
    frame = f"data: {payload}\n\n"
    assert NativePassthroughHandler.handle_native_openai_chunk(frame, request, None) is None
    request.stream_options = StreamOptions(include_usage=True)
    assert NativePassthroughHandler.handle_native_openai_chunk(frame, request, None) is not None


def test_oai15_synthetic_usage_chunk_keeps_stream_id_and_created():
    transformer = OpenAIStreamingTransformer(
        model="m", request_id="req_x", include_usage=True, include_obfuscation=False
    )
    transformer.transform(
        {
            "id": "resp_1",
            "created": 123,
            "choices": [{"index": 0, "delta": {"content": "A"}}],
        }
    )
    transformer.transform(
        {
            "id": "resp_1",
            "created": 123,
            "choices": [],
            "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
        }
    )
    events = _sse_json(transformer.finalize())
    usage = next(e for e in events if e.get("usage"))
    assert usage["id"] == "resp_1"
    assert usage["created"] == 123


def test_oai16_flat_url_citations_become_nested_and_offsets_shift():
    internal = OpenAIResponsesProviderSerializer().parse_provider_response(
        {
            "id": "r",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "A",
                            "annotations": [
                                {
                                    "type": "url_citation",
                                    "url": "https://example.org",
                                    "title": "T",
                                    "start_index": 0,
                                    "end_index": 1,
                                }
                            ],
                        }
                    ],
                }
            ],
        }
    )
    message = p.format_response(internal)["choices"][0]["message"]
    assert message["annotations"] == [
        {
            "type": "url_citation",
            "url_citation": {
                "start_index": 0,
                "end_index": 1,
                "url": "https://example.org",
                "title": "T",
            },
        }
    ]

    two_blocks = InternalResponse(
        id="x",
        model="m",
        output=[
            TextBlock(
                text="foo",
                citations=[
                    {
                        "type": "url_citation",
                        "url": "https://e",
                        "title": "E",
                        "start_index": 0,
                        "end_index": 3,
                    }
                ],
            ),
            TextBlock(
                text="bar",
                citations=[
                    {
                        "type": "url_citation",
                        "url": "https://f",
                        "title": "F",
                        "start_index": 0,
                        "end_index": 3,
                    }
                ],
            ),
        ],
    )
    annotations = p.format_response(two_blocks)["choices"][0]["message"]["annotations"]
    assert [a["url_citation"]["start_index"] for a in annotations] == [0, 4]


def test_oai17_logprobs_include_required_fields_and_stream_probabilities():
    parser = OpenAIResponseParser()
    internal = parser.parse(
        {
            "id": "x",
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "A"},
                    "finish_reason": "stop",
                    "logprobs": {
                        "content": [
                            {
                                "token": "A",
                                "logprob": -1,
                                "bytes": None,
                                "top_logprobs": [{"token": "B", "logprob": -2, "bytes": [66]}],
                            }
                        ],
                        "refusal": None,
                    },
                }
            ],
        }
    )
    logprobs = p.format_response(internal)["choices"][0]["logprobs"]
    assert logprobs["content"][0] == {
        "token": "A",
        "logprob": -1,
        "bytes": None,
        "top_logprobs": [{"token": "B", "logprob": -2, "bytes": [66]}],
    }
    assert logprobs["refusal"] is None

    converter = OpenAIResponsesChunkConverter(model="m")
    chunk = converter.convert_chunk(
        {
            "event_type": "response.output_text.delta",
            "delta": "A",
            "logprobs": [{"token": "A", "logprob": -1, "bytes": [65], "top_logprobs": []}],
        }
    )
    assert chunk is not None
    assert chunk["choices"][0]["logprobs"]["content"][0]["token"] == "A"
    assert chunk["choices"][0]["logprobs"]["refusal"] is None


def test_oai18_content_filter_and_length_stay_distinct():
    for reason, expected in (
        ("content_filter", "content_filter"),
        ("max_output_tokens", "length"),
    ):
        internal = OpenAIResponsesProviderSerializer().parse_provider_response(
            {
                "id": "r",
                "status": "incomplete",
                "incomplete_details": {"reason": reason},
                "output": [],
            }
        )
        assert p.format_response(internal)["choices"][0]["finish_reason"] == expected


def test_oai19_audio_history_and_incomplete_audio_output_are_wire_safe():
    request = _chat_parse(
        {
            "model": "gpt-4o",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": None, "audio": {"id": "aud_1"}},
                {"role": "user", "content": "yo"},
            ],
        }
    )
    assert OpenAIRequestBuilder().build(request, _openai_chat_ctx())["messages"][1]["audio"] == {
        "id": "aud_1"
    }
    generic = OpenAIRequestBuilder().build(
        request, _openai_chat_ctx("openrouter", "https://openrouter.ai/api/v1/chat/completions")
    )
    assert "audio" not in generic["messages"][1]

    gemini_audio = GeminiProviderSerializer().parse_provider_response(
        {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "inlineData": {
                                    "mimeType": "audio/pcm;rate=24000",
                                    "data": "eA==",
                                }
                            }
                        ]
                    }
                }
            ]
        }
    )
    message = p.format_response(gemini_audio)["choices"][0]["message"]
    assert "audio" not in message
    assert "[Audio: audio/pcm;rate=24000]" in message["content"]

    with pytest.raises(ProviderError):
        OpenAIResponsesProviderSerializer().build_provider_request(
            _chat_parse(
                {
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "hi"}],
                    "modalities": ["text", "audio"],
                    "audio": {"voice": "alloy", "format": "wav"},
                }
            ),
            BuildContext(provider_name="openai", target_endpoint="responses"),
        )


def test_oai20_anthropic_tool_error_reaches_chat_tool_content():
    anthropic_request = AnthropicProtocolSerializer().parse_request(
        {
            "model": "claude-sonnet-4-6",
            "max_tokens": 100,
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "c", "name": "f", "input": {}}],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "c",
                            "is_error": True,
                            "content": "42",
                        },
                        {"type": "text", "text": "next"},
                    ],
                },
            ],
        }
    )
    messages = OpenAIRequestBuilder().build(anthropic_request, _openai_chat_ctx())["messages"]
    tool = next(m for m in messages if m["role"] == "tool")
    assert tool["content"] == "Error: 42"


async def test_oai21_nested_tool_result_pdf_is_downloaded_and_lifted(monkeypatch):
    async def fake_download(_client, url, **_kwargs):
        assert url == "https://example.org/x.pdf"
        return "data:application/pdf;base64,JVBERi0=", "application/pdf"

    monkeypatch.setattr("llm_proxy.http.media.download_image_as_base64", fake_download)
    request = OpenResponsesProtocolSerializer().parse_request(
        {
            "model": "gpt-4o",
            "input": [
                {"role": "user", "content": "hi"},
                {"type": "function_call", "call_id": "c", "name": "f", "arguments": "{}"},
                {
                    "type": "function_call_output",
                    "call_id": "c",
                    "output": [{"type": "input_file", "file_url": "https://example.org/x.pdf"}],
                },
            ],
        }
    )
    count = await inline_chat_document_urls(request, provider_type="openai", client=MagicMock())
    assert count == 1
    messages = OpenAIRequestBuilder().build(request, _openai_chat_ctx("openai"))["messages"]
    roles = [m["role"] for m in messages]
    assert roles[-1] == "user"
    assert messages[-1]["content"][1] == {
        "type": "file",
        "file": {"file_data": "data:application/pdf;base64,JVBERi0="},
    }


def test_oai22_explicit_strict_false_reaches_responses():
    request = _chat_parse(
        {
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "f",
                        "parameters": {"type": "object", "properties": {}},
                        "strict": False,
                    },
                }
            ],
        }
    )
    body = OpenAIResponsesProviderSerializer().build_provider_request(
        request, BuildContext(provider_name="openai", target_endpoint="responses")
    )
    assert body["tools"][0]["strict"] is False


def test_oai23_error_envelopes_have_required_nullable_keys_and_flat_stream_error():
    from llm_proxy.api.error_responses import ErrorResponseBuilder

    basic = ErrorResponseBuilder.create_openai_error("bad")
    assert basic == {"error": {"message": "bad", "type": "api_error", "param": None, "code": None}}
    gemini_error = GeminiAdapter(api_key="k")._parse_error_response(
        400, {"error": {"message": "bad", "code": 400, "status": "INVALID_ARGUMENT"}}
    )
    formatted = ErrorHandler().format_response(gemini_error, protocol="openai")
    assert formatted.status_code == 400
    body = orjson.loads(formatted.body)
    assert body["error"]["message"] == "bad"
    assert body["error"]["type"] == "invalid_request_error"
    assert body["error"]["param"] is None
    assert body["error"]["code"] is None

    chunk = OpenAIResponsesChunkConverter(model="m").convert_chunk(
        {"event_type": "error", "code": "bad", "message": "oops", "param": "x"}
    )
    assert chunk == {"error": {"type": "api_error", "code": "bad", "message": "oops", "param": "x"}}


def test_oai24_function_arguments_done_overrides_and_unknown_id_is_ignored():
    converter = OpenAIResponsesChunkConverter(model="m")
    converter.convert_chunk(
        {
            "event_type": "response.output_item.added",
            "item": {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "c",
                "name": "f",
                "arguments": "",
            },
        }
    )
    chunk = converter.convert_chunk(
        {
            "event_type": "response.function_call_arguments.done",
            "item_id": "fc_1",
            "arguments": '{"a":1}',
        }
    )
    assert chunk["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"] == '{"a":1}'

    converter2 = OpenAIResponsesChunkConverter(model="m")
    converter2.convert_chunk(
        {
            "event_type": "response.output_item.added",
            "item": {"type": "function_call", "id": "fc_1", "call_id": "c", "name": "f"},
        }
    )
    assert (
        converter2.convert_chunk(
            {
                "event_type": "response.function_call_arguments.done",
                "item_id": "unknown",
                "arguments": "{}",
            }
        )
        is None
    )


def test_oai25_encrypted_only_reasoning_chunk_is_internal():
    transformer = OpenAIStreamingTransformer(model="m", request_id="r")
    assert (
        transformer.transform({"encrypted_content": "blob", "signature_origin": "openai"}) is None
    )
    blocks = transformer.get_accumulated_output()
    assert len(blocks) == 1
    assert blocks[0].encrypted_content == "blob"

    converter = OpenAIResponsesChunkConverter(model="m")
    converter.convert_chunk(
        {"event_type": "response.created", "response": {"id": "resp_1", "created_at": 123}}
    )
    converter.convert_chunk(
        {
            "event_type": "response.completed",
            "response": {
                "id": "resp_1",
                "status": "completed",
                "output": [
                    {
                        "type": "reasoning",
                        "id": "rs_1",
                        "summary": [],
                        "encrypted_content": "blob",
                    }
                ],
            },
        }
    )
    for chunk in converter.finalize_chunks():
        if "choices" not in chunk:
            assert transformer.transform(chunk) is None


def test_oai26_reported_service_tier_reaches_chat_body_and_stream():
    internal = OpenAIResponsesProviderSerializer().parse_provider_response(
        {"id": "r", "status": "completed", "model": "m", "service_tier": "priority", "output": []}
    )
    assert internal.provider_info["service_tier"] == "priority"
    assert p.format_response(internal)["service_tier"] == "priority"

    converter = OpenAIResponsesChunkConverter(model="m")
    converter.convert_chunk(
        {"event_type": "response.created", "response": {"id": "r", "created_at": 1}}
    )
    converter.convert_chunk(
        {
            "event_type": "response.completed",
            "response": {"id": "r", "status": "completed", "service_tier": "default", "output": []},
        }
    )
    terminal = converter.finalize_chunks()[-1]
    assert terminal["service_tier"] == "default"
    wire = OpenAIStreamingTransformer(model="m", request_id="x").transform(terminal)
    assert _sse_json(wire)[0]["service_tier"] == "default"


def test_oai27_chat_n_gt_1_rejected_before_single_candidate_upstreams():
    for parser, builder in (
        (
            OpenAIProtocolSerializer(),
            lambda req: CohereAdapter(api_key="d")._build_request_body(req),
        ),
        (
            OpenAIProtocolSerializer(),
            lambda req: OpenAIResponsesProviderSerializer().build_provider_request(
                req, BuildContext(provider_name="openai", target_endpoint="responses")
            ),
        ),
        (
            OpenAIProtocolSerializer(),
            lambda req: GeminiProviderSerializer().build_provider_request(
                req, BuildContext(provider_name="gemini", model="gemini-2.5-flash")
            ),
        ),
        (
            OpenAIProtocolSerializer(),
            lambda req: OllamaProviderSerializer().build_provider_request(
                req, BuildContext(provider_name="ollama", model="llama3.1")
            ),
        ),
    ):
        request = parser.parse_request(
            {
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "n": 2,
            }
        )
        with pytest.raises(ProviderError):
            builder(request)


def test_oai28_obfuscation_at_top_level_and_stream_options_propagated():
    default = OpenAIStreamingTransformer(model="m", request_id="r")
    event = _sse_json(
        default.transform({"id": "x", "choices": [{"index": 0, "delta": {"content": "hi"}}]})
    )[0]
    assert "obfuscation" in event
    assert "obfuscation" not in event["choices"][0]["delta"]

    off = OpenAIStreamingTransformer(model="m", request_id="r", include_obfuscation=False)
    event_off = _sse_json(
        off.transform({"id": "x", "choices": [{"index": 0, "delta": {"content": "hi"}}]})
    )[0]
    assert "obfuscation" not in event_off

    existing = _sse_json(
        default.transform(
            {
                "id": "x",
                "obfuscation": "keepme",
                "choices": [{"index": 0, "delta": {"content": "hi"}}],
            }
        )
    )[0]
    assert existing["obfuscation"] == "keepme"

    request = _chat_parse(
        {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "stream_options": {"include_obfuscation": False, "include_usage": True},
        }
    )
    body = OpenAIResponsesProviderSerializer().build_provider_request(
        request,
        BuildContext(stream=True, provider_name="openai", target_endpoint="responses"),
    )
    assert body["stream_options"] == {"include_obfuscation": False}


def test_oai29_usage_details_survive_parse_and_format():
    internal = OpenAIResponseParser().parse(
        {
            "id": "x",
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "hi"},
                    "finish_reason": "stop",
                    "logprobs": None,
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "prompt_tokens_details": {
                    "text_tokens": 5,
                    "image_tokens": 5,
                    "cached_tokens": 2,
                },
                "completion_tokens_details": {"text_tokens": 4, "reasoning_tokens": 1},
            },
        }
    )
    usage = p.format_response(internal)["usage"]
    assert usage["prompt_tokens_details"] == {
        "cached_tokens": 2,
        "image_tokens": 5,
        "text_tokens": 5,
    }
    assert usage["completion_tokens_details"] == {"reasoning_tokens": 1, "text_tokens": 4}


def test_oai30_stream_null_is_accepted_as_non_streaming():
    model = ChatCompletionRequest.model_validate(
        {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}], "stream": None}
    )
    assert model.stream is None
    parsed = _chat_parse(
        {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}], "stream": None}
    )
    assert parsed.stream is False


def test_oai31_multi_choice_stream_keeps_per_choice_accumulators_and_finish_reasons():
    transformer = OpenAIStreamingTransformer(model="m", request_id="r")
    transformer.transform(
        {
            "id": "x",
            "created": 1,
            "choices": [{"index": 1, "delta": {"content": "B"}, "finish_reason": None}],
        }
    )
    transformer.transform(
        {
            "id": "x",
            "created": 1,
            "choices": [{"index": 0, "delta": {"content": "A"}, "finish_reason": None}],
        }
    )
    transformer.transform(
        {
            "id": "x",
            "created": 1,
            "choices": [{"index": 1, "delta": {}, "finish_reason": "stop"}],
        }
    )
    transformer.transform(
        {
            "id": "x",
            "created": 1,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
        }
    )
    transformer.flush_pending_accumulation()
    choices = collect_accumulated_choices([transformer])
    assert choices is not None
    context = EventContext(request_id="r", trace_id="t", model="m")
    body = assemble_stream_response_body(
        context,
        protocol_name="openai",
        response_id="r",
        model="m",
        output=transformer.get_accumulated_output(),
        finish_reason=transformer.get_finish_reason(),
        choices=choices,
    )
    assert body is not None
    assert [(c["index"], c["message"]["content"], c["finish_reason"]) for c in body["choices"]] == [
        (0, "A", "length"),
        (1, "B", "stop"),
    ]


def test_oai32_single_text_breakpoint_stays_a_content_part():
    breakpoint = {"mode": "explicit", "ttl": "30m"}
    request = _chat_parse(
        {
            "model": "gpt-4o",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "prefix", "prompt_cache_breakpoint": breakpoint}
                    ],
                }
            ],
        }
    )
    chat = OpenAIRequestBuilder().build(request, _openai_chat_ctx())
    assert chat["messages"][0]["content"] == [
        {"type": "text", "text": "prefix", "prompt_cache_breakpoint": breakpoint}
    ]
    responses = OpenAIResponsesProviderSerializer().build_provider_request(
        request,
        BuildContext(provider_name="openai", target_endpoint="responses"),
    )
    assert responses["input"][0]["content"] == [
        {"type": "input_text", "text": "prefix", "prompt_cache_breakpoint": breakpoint}
    ]
