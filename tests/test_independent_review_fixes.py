"""Regressions found by the independent review of the audit fixes."""

import json

import pytest

from llm_proxy.core.exceptions import ProviderError, ValidationError
from llm_proxy.core.request_type import RequestType
from llm_proxy.observability.event_context import EventContext
from llm_proxy.protocols.anthropic.streaming import AnthropicStreamingTransformer
from llm_proxy.protocols.openai.schemas import EmbeddingRequestSchema
from llm_proxy.protocols.openai.serializer import OpenAIProtocolSerializer
from llm_proxy.protocols.openresponses.handler import clear_format_context, set_format_context
from llm_proxy.protocols.openresponses.serializer import OpenResponsesProtocolSerializer
from llm_proxy.protocols.openresponses.streaming import OpenResponsesStreamingTransformer
from llm_proxy.protocols.registry import get_protocol_serializer
from llm_proxy.protocols.rerank.serializer import RerankProtocolSerializer
from llm_proxy.providers.nanogpt.adapter import NanoGPTAdapter
from llm_proxy.providers.openai_compatible._base import OpenAICompatibleBase
from llm_proxy.providers.zai_coding.adapter import ZAICodingAdapter
from llm_proxy.serialization.anthropic.serializer import AnthropicProviderSerializer
from llm_proxy.serialization.anthropic.streaming_converter import AnthropicChunkConverter
from llm_proxy.serialization.context import BuildContext
from llm_proxy.serialization.gemini.request_builder import sanitize_gemini_schema
from llm_proxy.serialization.ollama.serializer import OllamaProviderSerializer
from llm_proxy.serialization.openai.components.response_parser import OpenAIResponseParser
from llm_proxy.serialization.openai.serializer import OpenAIResponsesProviderSerializer
from llm_proxy.serialization.openai.streaming_converter import OpenAIResponsesChunkConverter
from llm_proxy.serialization.tool_arguments import tool_arguments_json, tool_arguments_object
from llm_proxy.serialization.usage import parse_usage
from llm_proxy.streaming.accumulation import SegmentAccumulator


def _events(stream: str) -> list[dict]:
    events = []
    for block in stream.split("\n\n"):
        if "data: " not in block:
            continue
        try:
            events.append(json.loads(block.split("data: ", 1)[1]))
        except ValueError:
            continue
    return events


def _drive_responses(events: list[dict]) -> list[dict]:
    set_format_context({"store": False, "include": ["reasoning.encrypted_content"]})
    try:
        converter = OpenAIResponsesChunkConverter(model="g", request_id="resp_1")
        transformer = OpenResponsesStreamingTransformer(model="g", request_id="resp_1")
        out = ""
        for event in events:
            chunk = converter.convert_chunk(dict(event, event_type=event["type"]))
            if chunk is not None:
                out += transformer.transform(chunk) or ""
        for chunk in converter.finalize_chunks():
            out += transformer.transform(chunk) or ""
        out += transformer.finalize()
        return _events(out)
    finally:
        clear_format_context()


# GEM-04 edges -------------------------------------------------------------


def test_gemini_schema_merges_type_union_and_anyof_in_any_key_order():
    schema = {"type": ["string", "integer"], "anyOf": [{"type": "boolean"}]}
    result = sanitize_gemini_schema(schema)
    assert {"type": "boolean"} in result["anyOf"]
    assert {"type": "string"} in result["anyOf"]
    assert {"type": "integer"} in result["anyOf"]


def test_gemini_schema_gives_object_and_cycle_nodes_valid_fallbacks():
    assert sanitize_gemini_schema({"type": "object"})["properties"]
    recursive = {
        "type": "object",
        "$defs": {"N": {"type": "object", "properties": {"c": {"$ref": "#/$defs/N"}}}},
        "properties": {"r": {"$ref": "#/$defs/N"}},
    }
    child = sanitize_gemini_schema(recursive)["properties"]["r"]["properties"]["c"]
    assert child != {}
    assert child["type"] in ("object", "string")


# Anthropic edges ----------------------------------------------------------


def test_anthropic_converted_stream_early_eof_is_error_not_end_turn():
    events = [
        {"type": "message_start", "message": {"id": "m", "usage": {"input_tokens": 9}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
    ]
    converter = AnthropicChunkConverter(model="m", request_id="r")
    transformer = AnthropicStreamingTransformer(model="m", request_id="r")
    out = ""
    for event in events:
        chunk = converter.convert_chunk(event)
        if chunk is not None:
            out += transformer.transform(chunk) or ""
    out += "".join(transformer.transform(c) or "" for c in converter.finalize_chunks())
    out += transformer.finalize()
    assert "event: error" in out
    assert "event: message_stop" not in out


def test_anthropic_streaming_rejects_non_object_tool_arguments():
    transformer = AnthropicStreamingTransformer(model="m", request_id="r")
    chunk = {
        "choices": [
            {
                "index": 0,
                "delta": {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "t",
                            "type": "function",
                            "function": {"name": "f", "arguments": "[1,2]"},
                        }
                    ]
                },
            }
        ]
    }
    with pytest.raises(ProviderError):
        transformer.transform(chunk)


def test_anthropic_refusal_visible_after_content_with_matching_substring():
    transformer = AnthropicStreamingTransformer(model="m", request_id="r")
    out = transformer.transform({"choices": [{"index": 0, "delta": {"content": "nope"}}]}) or ""
    out += transformer.transform({"choices": [{"index": 0, "delta": {"refusal": "no"}}]}) or ""
    assert 'text_delta","text":"no"' in out


def test_anthropic_display_detailed_maps_to_summarized():
    from llm_proxy.core.thinking import convert_to_anthropic
    from llm_proxy.models import ThinkingConfig

    result = convert_to_anthropic(ThinkingConfig(type="adaptive", display="detailed"))
    assert result["thinking"]["display"] == "summarized"


def test_anthropic_rejects_manual_thinking_for_opus_47():
    request = get_protocol_serializer("openresponses").parse_request(
        {
            "model": "claude-opus-4-7",
            "max_output_tokens": 4096,
            "input": "hi",
            "reasoning": {"max_tokens": 2048},
        }
    )
    request.metadata.protocol_name = "openresponses"
    with pytest.raises(ValidationError):
        AnthropicProviderSerializer().build_provider_request(request)


def test_anthropic_one_hour_cache_write_not_labelled_as_openai_12h():
    raw = {
        "id": "m",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-6",
        "content": [{"type": "text", "text": "x"}],
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 1,
            "output_tokens": 1,
            "cache_creation_input_tokens": 1500,
            "cache_creation": {
                "ephemeral_5m_input_tokens": 500,
                "ephemeral_1h_input_tokens": 1000,
            },
        },
    }
    response = AnthropicProviderSerializer().parse_provider_response(raw, model="claude-sonnet-4-6")
    details = OpenAIProtocolSerializer().format_response(response)["usage"]["prompt_tokens_details"]
    assert "cache_write_tokens_details" not in details


# OpenResponses edges -----------------------------------------------------


def test_openresponses_confirmed_final_ciphertext_supersedes_added_candidate():
    reasoning = {
        "id": "rs_a",
        "type": "reasoning",
        "summary": [],
        "content": [{"type": "reasoning_text", "text": "R"}],
    }
    out = _drive_responses(
        [
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": dict(reasoning, encrypted_content="early"),
            },
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": reasoning,
            },
            {
                "type": "response.completed",
                "response": {
                    "status": "completed",
                    "output": [dict(reasoning, encrypted_content="final")],
                },
            },
        ]
    )[-1]
    assert out["response"]["output"][0]["encrypted_content"] == "final"


def test_openresponses_streaming_keeps_content_and_summary_separate():
    reasoning = {
        "id": "rs_a",
        "type": "reasoning",
        "content": [{"type": "reasoning_text", "text": "R"}],
        "summary": [{"type": "summary_text", "text": "S"}],
    }
    out = _drive_responses(
        [
            {"type": "response.reasoning_text.delta", "item_id": "rs_a", "delta": "R"},
            {"type": "response.reasoning_summary_text.delta", "item_id": "rs_a", "delta": "S"},
            {"type": "response.output_item.done", "output_index": 0, "item": reasoning},
            {
                "type": "response.completed",
                "response": {"status": "completed", "output": [reasoning]},
            },
        ]
    )[-1]
    item = out["response"]["output"][0]
    assert item["content"] == [{"type": "reasoning_text", "text": "R"}]
    assert item["summary"] == [{"type": "summary_text", "text": "S"}]


def test_openresponses_tool_search_streaming_preserves_server_call_id_and_execution():
    item = {
        "id": "ts_a",
        "type": "tool_search_call",
        "call_id": None,
        "execution": "server",
        "arguments": {"q": "f"},
        "status": "completed",
    }
    out = _drive_responses(
        [
            {"type": "response.output_item.added", "output_index": 0, "item": dict(item)},
            {"type": "response.output_item.done", "output_index": 0, "item": item},
            {"type": "response.completed", "response": {"status": "completed", "output": [item]}},
        ]
    )
    added = next(e for e in out if e["type"] == "response.output_item.added")["item"]
    assert added["call_id"] is None
    assert added["execution"] == "server"
    assert "name" not in added
    assert out[-1]["response"]["output"][0]["call_id"] is None


def test_openresponses_namespace_flattens_tool_choice_like_tools():
    raw = {
        "model": "g",
        "input": [
            {"type": "message", "role": "user", "content": "hi"},
            {
                "type": "function_call",
                "call_id": "c",
                "name": "f",
                "namespace": "crm",
                "arguments": "{}",
            },
        ],
        "tools": [
            {
                "type": "namespace",
                "name": "crm",
                "tools": [{"type": "function", "name": "f", "parameters": {"type": "object"}}],
            }
        ],
        "tool_choice": {"type": "function", "name": "f", "namespace": "crm"},
    }
    request = OpenResponsesProtocolSerializer().parse_request(raw)
    serializer = OpenAIResponsesProviderSerializer()
    context = BuildContext(
        provider_name="openai",
        provider_type="openai",
        target_endpoint="responses",
        supported_content_blocks=serializer.supported_content_blocks,
        namespace_map=request._namespace_map,
    )
    body = serializer.build_provider_request(request, context)
    assert body["tool_choice"] == {"type": "function", "name": "crm__f"}
    assert body["input"][1]["name"] == "crm__f"


# OpenAI Chat edges --------------------------------------------------------


def test_ollama_allowed_tools_none_emits_no_tools():
    request = OpenAIProtocolSerializer().parse_request(
        {
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}],
            "tool_choice": {
                "type": "allowed_tools",
                "allowed_tools": {
                    "mode": "none",
                    "tools": [{"type": "function", "function": {"name": "f"}}],
                },
            },
        }
    )
    body = OllamaProviderSerializer().build_provider_request(
        request, BuildContext(provider_name="ollama", model="llama3.1")
    )
    assert "tools" not in body


def test_openai_empty_stream_arguments_preserve_empty_string_for_string_wires():
    accumulator = SegmentAccumulator()
    accumulator.feed(
        {
            "tool_calls": [
                {
                    "index": 0,
                    "id": "c",
                    "type": "function",
                    "function": {"name": "f", "arguments": ""},
                }
            ]
        }
    )
    accumulator.finish()
    block = accumulator.blocks()[0]
    assert tool_arguments_json(block) == ""
    assert tool_arguments_object(block, "anthropic") == {}


def test_openai_glm_citation_not_duplicated_on_chat_message():
    response = OpenAIResponseParser().parse(
        {
            "id": "x",
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "hello"},
                    "finish_reason": "stop",
                }
            ],
            "web_search": [{"link": "https://example.org", "title": "T"}],
        }
    )
    message = OpenAIProtocolSerializer().format_response(response)["choices"][0]["message"]
    assert message["content"].count("https://example.org") == 1


# Dialect edges ------------------------------------------------------------


@pytest.mark.asyncio
async def test_nanogpt_wire_reuse_keeps_pricing(monkeypatch):
    class Response:
        headers = {}

        def json(self):
            return {
                "id": "c1",
                "model": "gpt-4",
                "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                "x_nanogpt_pricing": {"inputTokens": 100, "outputTokens": 50, "cost": 0.3},
            }

    raw = {"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]}
    request = OpenAIProtocolSerializer().parse_request(raw)
    request.metadata.protocol_name = "openai"
    request._raw_protocol_data = raw
    adapter = NanoGPTAdapter(api_key="k")

    async def fake_post(*_args, **_kwargs):
        return Response()

    monkeypatch.setattr(adapter, "_post_json_response_with_retry", fake_post)
    result = await adapter.chat_completion(request)
    assert request.conversion_tier.value == "wire_reuse"
    assert result.usage.input_tokens == 100
    assert result.usage.output_tokens == 50
    assert result.provider_info["nanogpt_cost"] == 0.3


def test_kimi_k3_native_body_constraints():
    from llm_proxy.providers.moonshot.adapter import MoonshotAdapter

    body = MoonshotAdapter(api_key="k").native_body_hook({"model": "kimi-k3", "temperature": 0.6})
    assert "temperature" not in body
    with pytest.raises(ValidationError):
        MoonshotAdapter(api_key="k").native_body_hook(
            {"model": "kimi-k3", "thinking": {"type": "enabled"}}
        )


def test_glm_native_body_rejects_disabled_forced_thinking():
    with pytest.raises(ValidationError):
        ZAICodingAdapter(api_key="k").native_body_hook(
            {"model": "glm-5.4", "thinking": {"type": "disabled"}}
        )


# Non-chat edges -----------------------------------------------------------


def test_embedding_single_token_sequence_not_subject_to_batch_limit():
    schema = EmbeddingRequestSchema.model_validate({"model": "m", "input": list(range(2049))})
    assert len(schema.input) == 2049
    with pytest.raises(ValueError, match="at most 2048"):
        EmbeddingRequestSchema.model_validate({"model": "m", "input": ["x"] * 2049})


def test_generic_rerank_forwards_v1_ranking_controls():
    request = RerankProtocolSerializer().parse_request(
        {
            "model": "m",
            "query": "q",
            "documents": [{"title": "Paris", "text": "body"}],
            "rank_fields": ["title", "text"],
            "max_chunks_per_doc": 2,
        }
    )
    body = (
        OpenAICompatibleBase(api_key="k", base_url="https://cohere-v1.example/v1")
        ._build_outbound_body(request, request_type="rerank")
        .json_body
    )
    assert body["rank_fields"] == ["title", "text"]
    assert body["max_chunks_per_doc"] == 2


# Cross-cutting edges ------------------------------------------------------


def test_event_context_anthropic_usage_keeps_per_component_merge():
    context = EventContext(
        request_id="r", trace_id="t", model="claude", request_type=RequestType.CHAT
    )
    context.update_usage(
        parse_usage(
            "anthropic",
            {
                "type": "message_start",
                "message": {"usage": {"input_tokens": 100, "cache_read_input_tokens": 500}},
            },
        ),
        anthropic=True,
    )
    context.update_usage(
        parse_usage("anthropic", {"type": "message_delta", "usage": {"input_tokens": 250}}),
        anthropic=True,
    )
    assert context.usage.input_tokens == 750


def test_role_override_system_wins_over_developer_degradation():
    from llm_proxy.core.processing.stages.role_normalization import normalize_developer_roles
    from llm_proxy.models import ConversationContext, InternalRequest, Message, TextBlock
    from llm_proxy.providers.openrouter.adapter import OpenRouterAdapter

    request = InternalRequest(
        model="routed-model-id",
        conversation=ConversationContext(
            messages=[
                Message(role="developer", content=[TextBlock(text="You are precise.")]),
                Message(role="user", content=[TextBlock(text="hi")]),
            ]
        ),
    )
    normalize_developer_roles(request)
    body = (
        OpenRouterAdapter(api_key="k")._build_outbound_body(request, request_type="chat").json_body
    )
    assert body["messages"][0]["role"] == "system"


def test_openai_responses_explicit_strict_null_survives_model_dump():
    from llm_proxy.protocols.openresponses.schemas import ResponsesRequest

    request = ResponsesRequest.model_validate(
        {
            "model": "g",
            "input": "ok",
            "text": {"format": {"type": "json_schema", "name": "z", "schema": {}, "strict": None}},
        }
    )
    assert request.model_dump(exclude_unset=True)["text"]["format"]["strict"] is None
