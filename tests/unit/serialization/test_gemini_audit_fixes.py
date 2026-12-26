"""Regression tests for the Gemini audit findings (GEM-04 .. GEM-19)."""

import pytest

from llm_proxy.models import (
    ConversationContext,
    CustomToolUseBlock,
    GeminiSpecificParams,
    GenerationParams,
    InternalRequest,
    Message,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from llm_proxy.models.tools import (
    AllowedToolsConfig,
    CodeExecutionTool,
    CodeInterpreterTool,
    FunctionTool,
    HostedTool,
    ToolChoiceAllowedTools,
)
from llm_proxy.models.types import ResponseFormat
from llm_proxy.serialization.context import BuildContext
from llm_proxy.serialization.gemini.request_builder import sanitize_gemini_schema
from llm_proxy.serialization.gemini.serializer import GeminiProviderSerializer
from llm_proxy.serialization.gemini.streaming_converter import GeminiStreamingTransformer
from llm_proxy.serialization.gemini_interactions.serializer import (
    GeminiInteractionsProviderSerializer,
)
from llm_proxy.serialization.gemini_interactions.streaming_converter import (
    InteractionsStreamingTransformer,
)


@pytest.fixture
def gemini():
    return GeminiProviderSerializer()


@pytest.fixture
def interactions():
    return GeminiInteractionsProviderSerializer()


def _request(model: str, *, messages=None, **params):
    return InternalRequest(
        model=model,
        conversation=ConversationContext(
            messages=messages
            if messages is not None
            else [Message(role="user", content=[TextBlock(text="hi")])]
        ),
        params=GenerationParams(**params),
    )


# GEM-04: legacy OpenAPI-subset schema sanitization
def test_gemini_04_sanitizer_rewrites_type_arrays_refs_oneof_and_const():
    schema = {
        "type": "object",
        "$defs": {"Tag": {"type": "string"}},
        "properties": {
            "nullable_name": {"type": ["string", "null"]},
            "tag": {"$ref": "#/$defs/Tag"},
            "kind": {"const": "user"},
            "union": {"oneOf": [{"type": "string"}, {"type": "integer"}]},
            "multi": {"type": ["string", "integer"]},
        },
        "required": ["nullable_name", "tag", "kind", "union"],
    }
    result = sanitize_gemini_schema(schema)
    props = result["properties"]
    assert props["nullable_name"] == {"type": "string", "nullable": True}
    assert props["tag"] == {"type": "string"}
    assert props["kind"] == {"type": "string", "enum": ["user"]}
    assert props["union"] == {"anyOf": [{"type": "string"}, {"type": "integer"}]}
    assert props["multi"] == {"anyOf": [{"type": "string"}, {"type": "integer"}]}
    assert "$defs" not in result


def test_gemini_04_sanitizer_handles_recursive_refs():
    schema = {
        "type": "object",
        "$defs": {
            "Node": {
                "type": "object",
                "properties": {"child": {"$ref": "#/$defs/Node"}},
            }
        },
        "properties": {"root": {"$ref": "#/$defs/Node"}},
    }
    result = sanitize_gemini_schema(schema)
    assert result["properties"]["root"]["type"] == "object"
    child = result["properties"]["root"]["properties"]["child"]
    assert child["type"] == "object"
    assert child["properties"]
    assert sanitize_gemini_schema({"type": "object"})["properties"]


# GEM-06: unique synthesized tool ids for parallel calls without ids
def test_gemini_06_parallel_calls_without_ids_get_unique_ids(gemini):
    payload = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"functionCall": {"name": "get_weather", "args": {"city": "NYC"}}},
                        {"functionCall": {"name": "get_weather", "args": {"city": "Tokyo"}}},
                    ]
                },
                "finishReason": "STOP",
            }
        ]
    }
    response = gemini.parse_provider_response(payload, model="gemini-2.5-flash")
    ids = [b.id for b in response.output if isinstance(b, ToolUseBlock)]
    assert len(ids) == 2
    assert len(set(ids)) == 2
    assert response.finish_reason == "tool_calls"


def test_gemini_06_interactions_parallel_calls_without_ids_get_unique_ids(interactions):
    response = interactions.parse_provider_response(
        {
            "id": "int_1",
            "status": "completed",
            "steps": [
                {"type": "function_call", "name": "get_weather", "arguments": {"city": "NYC"}},
                {"type": "function_call", "name": "get_weather", "arguments": {"city": "Tokyo"}},
            ],
        },
        model="gemini-3.7-flash",
    )
    ids = [b.id for b in response.output if isinstance(b, ToolUseBlock)]
    assert len(ids) == 2
    assert len(set(ids)) == 2


def test_gemini_06_interactions_conversation_fallback_ids_are_unique(interactions):
    request = _request(
        "gemini-3.7-flash",
        messages=[
            Message(role="user", content=[TextBlock(text="two calls")]),
            Message(
                role="assistant",
                content=[
                    ToolUseBlock(id="", name="get_weather", input={"city": "NYC"}),
                    ToolUseBlock(id="", name="get_weather", input={"city": "Tokyo"}),
                ],
            ),
        ],
    )
    body = interactions.build_provider_request(request)
    ids = [step["id"] for step in body["input"] if step["type"] == "function_call"]
    assert len(ids) == 2
    assert len(set(ids)) == 2


# GEM-07: Interactions code execution tools
def test_gemini_07_interactions_maps_code_execution_tools(interactions):
    request = _request("gemini-4-neon")
    request.tools = [CodeExecutionTool(), CodeInterpreterTool()]
    body = interactions.build_provider_request(request)
    assert body["tools"] == [{"type": "code_execution"}]


# GEM-08: response format respects model_family_overrides
_WRAPPED_SCHEMA = {
    "name": "person",
    "schema": {
        "type": "object",
        "properties": {
            "tag": {"$ref": "#/$defs/Tag"},
            "role": {"oneOf": [{"const": "admin"}, {"const": "user"}]},
        },
        "$defs": {"Tag": {"type": "string"}},
        "additionalProperties": False,
    },
}


def test_gemini_08_apply_response_format_honors_family_overrides(gemini):
    request = _request(
        "gemini-pro-latest",
        response_format=ResponseFormat(type="json_schema", json_schema=_WRAPPED_SCHEMA),
    )
    context = BuildContext.from_request(
        request, model_family_overrides={"gemini-pro-latest": "3.1"}
    )
    config = gemini.build_provider_request(request, context)["generationConfig"]
    assert "responseSchema" not in config
    schema = config["responseFormat"]["text"]["schema"]
    assert schema["properties"]["tag"] == {"$ref": "#/$defs/Tag"}
    assert schema["properties"]["role"]["oneOf"]
    assert schema["additionalProperties"] is False


# GEM-09: thought signatures across generateContent and Interactions
def test_gemini_09_custom_tool_use_replays_real_signature(gemini):
    request = _request(
        "gemini-3-pro-preview",
        messages=[
            Message(role="user", content=[TextBlock(text="patch")]),
            Message(
                role="assistant",
                content=[
                    CustomToolUseBlock(
                        id="c1",
                        name="patch",
                        input="diff...",
                        extra={"thought_signature": "REAL_SIG_123"},
                    )
                ],
            ),
        ],
    )
    contents = gemini.build_provider_request(request)["contents"]
    part = contents[1]["parts"][0]
    assert part["thoughtSignature"] == "REAL_SIG_123"


def test_gemini_09_signature_only_thought_part_is_parsed_and_streamed():
    payload = {
        "candidates": [
            {
                "content": {"parts": [{"thought": True, "thoughtSignature": "sig_only"}]},
                "finishReason": "STOP",
            }
        ]
    }
    response = GeminiProviderSerializer().parse_provider_response(payload, model="gemini-3.8-flash")
    thought = next(b for b in response.output if isinstance(b, ThinkingBlock))
    assert thought.thinking == ""
    assert thought.signature == "sig_only"
    assert thought.signature_origin == "gemini"

    converter = GeminiStreamingTransformer(model="gemini-3.8-flash")
    converter.convert_chunk(payload)
    blocks = converter.get_accumulated_output()
    thought = next(b for b in blocks if isinstance(b, ThinkingBlock))
    assert thought.signature == "sig_only"
    assert thought.signature_origin == "gemini"


def test_gemini_09_signature_only_blocks_replay_to_generate_content(gemini):
    request = _request(
        "gemini-3-pro-preview",
        messages=[
            Message(role="user", content=[TextBlock(text="hi")]),
            Message(
                role="assistant",
                content=[
                    ThinkingBlock(thinking="", signature="sig_only", signature_origin="gemini"),
                    TextBlock(text="", signature="sig_text_only", signature_origin="gemini"),
                ],
            ),
        ],
    )
    parts = gemini.build_provider_request(request)["contents"][1]["parts"]
    assert parts == [
        {"thought": True, "text": "", "thoughtSignature": "sig_only"},
        {"text": "", "thoughtSignature": "sig_text_only"},
    ]


def test_gemini_09_interactions_function_call_own_signature_is_kept(interactions):
    parsed = interactions.parse_provider_response(
        {
            "id": "int_1",
            "status": "completed",
            "steps": [
                {
                    "type": "function_call",
                    "id": "fc1",
                    "name": "f",
                    "arguments": {},
                    "signature": "FC_OWN_SIG",
                }
            ],
        },
        model="gemini-3.7-flash",
    )
    tool = next(b for b in parsed.output if isinstance(b, ToolUseBlock))
    assert tool.extra["thought_signature"] == "FC_OWN_SIG"


def test_gemini_09_interactions_stream_function_call_signature_paths():
    conv = InteractionsStreamingTransformer(model="gemini-3.7-flash", request_id="req_1")
    conv.convert_chunk(
        {
            "type": "step.start",
            "index": 1,
            "step": {
                "type": "function_call",
                "id": "fc1",
                "name": "f",
                "arguments": {},
                "signature": "FC_OWN_SIG",
            },
        }
    )
    chunk = conv.convert_chunk({"type": "step.stop", "index": 1})
    tool_call = chunk["choices"][0]["delta"]["tool_calls"][0]
    assert tool_call["thought_signature"] == "FC_OWN_SIG"
    conv.finalize()
    tool = next(b for b in conv.get_accumulated_output() if isinstance(b, ToolUseBlock))
    assert tool.extra["thought_signature"] == "FC_OWN_SIG"

    conv = InteractionsStreamingTransformer(model="gemini-3.7-flash", request_id="req_2")
    conv.convert_chunk(
        {
            "type": "step.start",
            "index": 1,
            "step": {"type": "function_call", "id": "fc2", "name": "g", "arguments": {}},
        }
    )
    conv.convert_chunk(
        {
            "type": "step.delta",
            "index": 1,
            "delta": {"type": "thought_signature", "signature": "SIG_DELTA"},
        }
    )
    chunk = conv.convert_chunk({"type": "step.stop", "index": 1})
    assert chunk["choices"][0]["delta"]["tool_calls"][0]["thought_signature"] == "SIG_DELTA"


def test_gemini_09_gemini_20_strips_all_thought_signatures(gemini):
    request = _request(
        "gemini-2.0-flash",
        messages=[
            Message(role="user", content=[TextBlock(text="hi")]),
            Message(
                role="assistant",
                content=[
                    ThinkingBlock(thinking="plan", signature="SIG_T", signature_origin="gemini"),
                    TextBlock(text="hello", signature="SIG_X", signature_origin="gemini"),
                ],
            ),
            Message(
                role="assistant",
                content=[
                    ToolUseBlock(
                        id="c1",
                        name="f",
                        input={},
                        extra={"thought_signature": "SIG_FC"},
                    )
                ],
            ),
        ],
    )
    contents = gemini.build_provider_request(request)["contents"]
    for content in contents:
        for part in content["parts"]:
            assert "thoughtSignature" not in part


# GEM-10: Interactions streaming usage / continuation token / pending tool flush
def test_gemini_10_status_update_keeps_usage_and_continuation_token():
    conv = InteractionsStreamingTransformer(model="gemini-3.7-flash", request_id="req_1")
    conv.convert_chunk(
        {
            "type": "step.start",
            "index": 0,
            "step": {"type": "function_call", "id": "fc1", "name": "ping", "arguments": {}},
        }
    )
    chunk = conv.convert_chunk(
        {
            "event_type": "interaction.status_update",
            "status": "requires_continuation",
            "continuation_token": "tok_abc",
            "usage": {
                "total_input_tokens": 10,
                "total_output_tokens": 50,
                "total_tokens": 60,
            },
        }
    )
    assert chunk["continuation_token"] == "tok_abc"
    assert chunk["usage"]["prompt_tokens"] == 10
    assert chunk["usage"]["completion_tokens"] == 50
    assert chunk["usage"]["total_tokens"] == 60
    assert chunk["choices"][0]["delta"]["tool_calls"][0]["id"] == "fc1"
    tool = next(b for b in conv.get_accumulated_output() if isinstance(b, ToolUseBlock))
    assert tool.id == "fc1"
    usage = conv.get_usage()
    assert usage is not None
    assert usage.input_tokens == 10
    assert usage.output_tokens == 50


def test_gemini_10_requires_action_without_step_stop_flushes_tool_call():
    conv = InteractionsStreamingTransformer(model="gemini-3.7-flash", request_id="req_1")
    conv.convert_chunk(
        {
            "type": "step.start",
            "index": 0,
            "step": {"type": "function_call", "id": "fc1", "name": "ping", "arguments": {}},
        }
    )
    chunk = conv.convert_chunk(
        {"event_type": "interaction.status_update", "status": "requires_action"}
    )
    assert chunk["choices"][0]["finish_reason"] == "tool_calls"
    assert chunk["choices"][0]["delta"]["tool_calls"][0]["id"] == "fc1"
    blocks = conv.get_accumulated_output()
    assert any(isinstance(b, ToolUseBlock) and b.id == "fc1" for b in blocks)


def test_gemini_10_step_stop_usage_updates_billing():
    conv = InteractionsStreamingTransformer(model="gemini-3.7-flash", request_id="req_1")
    conv.convert_chunk(
        {
            "event_type": "step.stop",
            "index": 0,
            "usage": {
                "total_input_tokens": 7,
                "total_output_tokens": 3,
                "total_thought_tokens": 5,
                "total_tokens": 15,
            },
        }
    )
    usage = conv.get_usage()
    assert usage is not None
    assert usage.input_tokens == 7
    assert usage.output_tokens == 8


def test_gemini_10_nonstreaming_continuation_token_is_preserved(interactions):
    parsed = interactions.parse_provider_response(
        {
            "id": "int_1",
            "status": "requires_continuation",
            "continuation_token": "tok_abc",
            "steps": [{"type": "model_output", "content": [{"type": "text", "text": "x"}]}],
        },
        model="gemini-3.7-flash",
    )
    assert parsed.provider_info["continuationToken"] == "tok_abc"
    assert parsed.finish_reason == "length"


# GEM-11: Interactions signature gate uses family overrides and aliases
@pytest.mark.parametrize(
    ("model", "overrides"),
    [
        ("gemini-helium", {}),
        ("gemini-pro-latest", {"gemini-pro-latest": "3.1"}),
        ("gemini-2.5-flash", {"gemini-2.5-flash": "3.1"}),
    ],
)
def test_gemini_11_interactions_requires_signatures_for_aliases_and_overrides(
    interactions, model, overrides
):
    request = _request(
        model,
        messages=[
            Message(role="user", content=[TextBlock(text="run")]),
            Message(
                role="assistant",
                content=[ToolUseBlock(id="c1", name="f", input={})],
            ),
            Message(
                role="tool",
                content=[ToolResultBlock(tool_use_id="c1", name="f", content="done")],
            ),
        ],
    )
    context = BuildContext.from_request(request, model_family_overrides=overrides)
    body = interactions.build_provider_request(request, context)
    types = [step["type"] for step in body["input"]]
    assert "function_call" not in types
    assert types[-1] == "user_input"


# GEM-12: mid-conversation system message merges into the preceding user turn
def test_gemini_12_mid_conversation_system_merges_into_user_turn(gemini):
    request = _request(
        "gemini-3.8-flash",
        messages=[
            Message(role="user", content=[TextBlock(text="hi")]),
            Message(role="system", content=[TextBlock(text="be terse")]),
            Message(role="assistant", content=[TextBlock(text="ok")]),
        ],
    )
    contents = gemini.build_provider_request(request)["contents"]
    assert [content["role"] for content in contents] == ["user", "model"]
    texts = [part.get("text", "") for part in contents[0]["parts"]]
    assert texts[0] == "hi"
    assert "<system-prompt>" in texts[1]


# GEM-13: non-streaming parser keeps thinking before text before tools
def test_gemini_13_generate_content_parser_orders_thinking_text_tools(gemini):
    payload = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"thought": True, "text": "let me think", "thoughtSignature": "sig1"},
                        {"text": "final answer", "thoughtSignature": "sig2"},
                        {"functionCall": {"name": "f", "args": {}}},
                    ]
                },
                "finishReason": "STOP",
            }
        ]
    }
    response = gemini.parse_provider_response(payload, model="gemini-3.8-flash")
    kinds = [
        "thinking"
        if isinstance(block, ThinkingBlock)
        else "text"
        if isinstance(block, TextBlock)
        else "tool"
        for block in response.output
    ]
    assert kinds == ["thinking", "text", "tool"]


# GEM-14: ToolResultBlock.is_error reaches both Gemini dialects
def test_gemini_14_generate_content_marks_error_function_response(gemini):
    request = _request(
        "gemini-3.8-flash",
        messages=[
            Message(role="user", content=[TextBlock(text="run")]),
            Message(role="assistant", content=[ToolUseBlock(id="c1", name="bash", input={})]),
            Message(
                role="tool",
                content=[
                    ToolResultBlock(
                        tool_use_id="c1", name="bash", content="Permission denied", is_error=True
                    )
                ],
            ),
        ],
    )
    contents = gemini.build_provider_request(request)["contents"]
    function_response = contents[-1]["parts"][0]["functionResponse"]
    assert function_response["response"] == {"error": "Permission denied"}


def test_gemini_14_interactions_sets_function_result_is_error(interactions):
    request = _request(
        "gemini-3.7-flash",
        messages=[
            Message(role="user", content=[TextBlock(text="run")]),
            Message(
                role="assistant",
                content=[
                    ToolUseBlock(
                        id="c1",
                        name="bash",
                        input={},
                        extra={"thought_signature": "SIG"},
                    )
                ],
            ),
            Message(
                role="tool",
                content=[
                    ToolResultBlock(
                        tool_use_id="c1", name="bash", content="Permission denied", is_error=True
                    )
                ],
            ),
        ],
    )
    body = interactions.build_provider_request(request)
    result = next(step for step in body["input"] if step["type"] == "function_result")
    assert result["is_error"] is True


# GEM-15: allowed_tools auto with a whitelist becomes validated
def test_gemini_15_generate_content_auto_with_allowed_names_becomes_validated(gemini):
    request = _request("gemini-3.8-flash")
    request.tools = [
        FunctionTool(name="fn_a", parameters={"type": "object"}),
        FunctionTool(name="fn_b", parameters={"type": "object"}),
        HostedTool(name="google_search", type="google_search"),
    ]
    request.tool_choice = ToolChoiceAllowedTools(
        allowed_tools=AllowedToolsConfig(mode="auto", tools=[{"type": "function", "name": "fn_a"}])
    )
    tool_config = gemini.build_provider_request(request)["toolConfig"]
    assert tool_config["functionCallingConfig"] == {
        "mode": "VALIDATED",
        "allowedFunctionNames": ["fn_a"],
    }


def test_gemini_15_interactions_forces_validated_in_tool_circulation(interactions):
    request = _request("gemini-3.7-flash")
    request.tools = [
        FunctionTool(name="fn_a", parameters={"type": "object"}),
        HostedTool(name="google_search", type="google_search"),
    ]
    request.tool_choice = ToolChoiceAllowedTools(
        allowed_tools=AllowedToolsConfig(
            mode="auto",
            tools=[
                {"type": "function", "name": "fn_a"},
                {"type": "google_search", "name": "google_search"},
            ],
        )
    )
    body = interactions.build_provider_request(request)
    assert body["generation_config"]["tool_choice"] == {
        "allowed_tools": {
            "mode": "validated",
            "tools": ["fn_a", "google_search"],
        }
    }


# GEM-16: multiple mcp_server / file_search hosted tools are merged
def test_gemini_16_multiple_hosted_tools_merge_lists(gemini):
    request = _request("gemini-3.8-flash")
    request.tools = [
        HostedTool(
            name="mcp_server",
            type="mcp_server",
            params={"name": "s1", "url": "https://s1.example/mcp"},
        ),
        HostedTool(
            name="mcp_server",
            type="mcp_server",
            params={"name": "s2", "url": "https://s2.example/mcp"},
        ),
        HostedTool(
            name="file_search",
            type="file_search",
            params={"file_search_store_names": ["stores/a"]},
        ),
        HostedTool(
            name="file_search",
            type="file_search",
            params={"file_search_store_names": ["stores/b"]},
        ),
    ]
    entry = gemini.build_provider_request(request)["tools"][0]
    assert [server["name"] for server in entry["mcpServers"]] == ["s1", "s2"]
    assert entry["file_search"]["fileSearchStoreNames"] == ["stores/a", "stores/b"]


# GEM-17: Interactions response schema escape hatch, sampling gate, stream args
def test_gemini_17_interactions_response_schema_escape_hatch(interactions):
    request = _request("gemini-3.7-flash")
    request.params.gemini = GeminiSpecificParams(
        response_schema={"type": "object", "properties": {"a": {"type": "string"}}},
        response_mime_type="application/json",
    )
    body = interactions.build_provider_request(request)
    assert body["response_format"] == {
        "type": "text",
        "mime_type": "application/json",
        "schema": {"type": "object", "properties": {"a": {"type": "string"}}},
    }


def test_gemini_17_interactions_drops_sampling_for_ignoring_model(interactions, caplog):
    request = _request("gemini-4-neon", temperature=0.7, top_p=0.9)
    body = interactions.build_provider_request(request)
    config = body.get("generation_config") or {}
    assert "temperature" not in config
    assert "top_p" not in config


# GEM-19: Interactions thinking signature origin/empty handling and replay fallback
def test_gemini_19_interactions_skips_foreign_and_empty_thinking(interactions):
    request = _request(
        "gemini-3.7-flash",
        messages=[
            Message(role="user", content=[TextBlock(text="hi")]),
            Message(
                role="assistant",
                content=[
                    ThinkingBlock(
                        thinking="plan",
                        signature="ANTHROPIC_SIG",
                        signature_origin="anthropic",
                    ),
                    ThinkingBlock(
                        thinking="",
                        signature="ANTHROPIC_EMPTY",
                        signature_origin="anthropic",
                    ),
                ],
            ),
        ],
    )
    body = interactions.build_provider_request(request)
    thoughts = [step for step in body["input"] if step["type"] == "thought"]
    assert len(thoughts) == 1
    assert "signature" not in thoughts[0]
    assert thoughts[0]["summary"] == [{"type": "text", "text": "plan"}]


def test_gemini_19_unsigned_thinking_gets_replayed_tool_signature(interactions):
    request = _request(
        "gemini-3.7-flash",
        messages=[
            Message(role="user", content=[TextBlock(text="run")]),
            Message(
                role="assistant",
                content=[
                    ThinkingBlock(thinking="old thought"),
                    ToolUseBlock(
                        id="c1",
                        name="f",
                        input={},
                        extra={"thought_signature": "REPLAY_SIG"},
                    ),
                ],
            ),
        ],
    )
    body = interactions.build_provider_request(request)
    thoughts = [step for step in body["input"] if step["type"] == "thought"]
    assert len(thoughts) == 1
    assert thoughts[0]["signature"] == "REPLAY_SIG"
    assert thoughts[0]["summary"] == [{"type": "text", "text": "old thought"}]
    function_call = next(step for step in body["input"] if step["type"] == "function_call")
    assert function_call["signature"] == "REPLAY_SIG"
