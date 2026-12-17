"""API-parity regression tests for the Gemini Interactions provider dialect.

Every case here is transcribed from the current official documentation
(``aistudio.google.com/api-reference/interactions-api/create-interaction``,
``/docs/tool-combination``, ``/docs/streaming``, ``/docs/speech-generation``) and
the generated ``googleapis/go-genai`` Interactions model files.
"""

import pytest

from llm_proxy.models import (
    ConversationContext,
    GeminiSpecificParams,
    GenerationParams,
    InternalRequest,
    Message,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from llm_proxy.models.tools import FunctionTool, HostedTool, WebSearchTool
from llm_proxy.serialization.gemini.serializer import GeminiProviderSerializer
from llm_proxy.serialization.gemini_interactions.annotations import (
    content_annotations_to_openai,
)
from llm_proxy.serialization.gemini_interactions.code_execution import (
    format_code_execution_result,
)
from llm_proxy.serialization.gemini_interactions.serializer import (
    GeminiInteractionsProviderSerializer,
)
from llm_proxy.serialization.gemini_interactions.streaming_converter import (
    InteractionsStreamingTransformer,
)


@pytest.fixture
def serializer():
    return GeminiInteractionsProviderSerializer()


def make_request(
    *,
    tools=None,
    messages=None,
    extra=None,
    tool_choice=None,
    gemini: GeminiSpecificParams | None = None,
):
    request = InternalRequest(
        model="gemini-4-hydrogen",
        conversation=ConversationContext(
            messages=messages
            if messages is not None
            else [Message(role="user", content=[TextBlock(text="Hi")])]
        ),
        params=GenerationParams(gemini=gemini),
        tools=tools or [],
        tool_choice=tool_choice,
    )
    if extra:
        request.extra = extra
    return request


def make_transformer():
    return InteractionsStreamingTransformer(model="gemini-4-hydrogen", request_id="req_1")


# ── generation_config ────────────────────────────────────────────────


def test_media_resolution_is_dropped_not_sent(serializer, caplog):
    """``media_resolution`` is a per-Content field, never a GenerationConfig one."""
    request = make_request(
        gemini=GeminiSpecificParams(
            generation_config={"mediaResolution": "MEDIA_RESOLUTION_HIGH", "thinkingLevel": "HIGH"}
        )
    )
    body = serializer.build_provider_request(request)
    assert body["generation_config"] == {"thinking_level": "high"}
    assert "mediaResolution" in caplog.text


def test_structured_speech_config_alias_maps_to_speech_config(serializer):
    request = make_request(
        gemini=GeminiSpecificParams(
            generation_config={"structured_speech_config": [{"voice": "Kore"}]}
        )
    )
    body = serializer.build_provider_request(request)
    assert body["generation_config"]["speech_config"] == [{"voice": "Kore"}]


# ── extra whitelist / storage ────────────────────────────────────────


def test_stateful_extras_turn_store_on(serializer):
    body = serializer.build_provider_request(
        make_request(extra={"previous_interaction_id": "int_1"})
    )
    assert body["store"] is True
    assert body["previous_interaction_id"] == "int_1"


def test_explicit_store_false_with_stateful_extra_warns(serializer, caplog):
    body = serializer.build_provider_request(
        make_request(extra={"background": True, "store": False})
    )
    assert body["store"] is False
    assert "store=false disables background" in caplog.text


def test_continuation_and_webhook_extras_pass_through(serializer):
    body = serializer.build_provider_request(
        make_request(
            extra={
                "continuation_token": "tok_1",
                "webhook_config": {"uris": ["https://example.com/hook"]},
            }
        )
    )
    assert body["continuation_token"] == "tok_1"
    assert body["webhook_config"] == {"uris": ["https://example.com/hook"]}


# ── tools ────────────────────────────────────────────────────────────


def test_combined_tools_default_to_validated_tool_choice(serializer):
    request = make_request(
        tools=[
            FunctionTool(name="get_weather", parameters={"type": "object"}),
            WebSearchTool(name="web_search", type="web_search_20250305"),
        ]
    )
    body = serializer.build_provider_request(request)
    assert body["generation_config"]["tool_choice"] == "validated"


def test_explicit_auto_is_coerced_for_circulation(serializer):
    request = make_request(
        tools=[
            FunctionTool(name="get_weather", parameters={"type": "object"}),
            WebSearchTool(name="web_search", type="web_search_20250305"),
        ],
        tool_choice="auto",
    )
    body = serializer.build_provider_request(request)
    assert body["generation_config"]["tool_choice"] == "validated"


def test_explicit_none_is_preserved(serializer):
    request = make_request(
        tools=[
            FunctionTool(name="get_weather", parameters={"type": "object"}),
            WebSearchTool(name="web_search", type="web_search_20250305"),
        ],
        tool_choice="none",
    )
    body = serializer.build_provider_request(request)
    assert body["generation_config"]["tool_choice"] == "none"


def test_file_search_requires_store_names(serializer):
    body = serializer.build_provider_request(
        make_request(tools=[HostedTool(name="file_search", type="file_search")])
    )
    assert "tools" not in body

    body = serializer.build_provider_request(
        make_request(
            tools=[
                HostedTool(
                    name="file_search",
                    type="file_search",
                    params={"vector_store_ids": ["stores/abc"], "max_num_results": 5},
                )
            ]
        )
    )
    assert body["tools"] == [
        {"type": "file_search", "file_search_store_names": ["stores/abc"], "top_k": 5}
    ]


def test_computer_use_environment_is_normalized(serializer):
    body = serializer.build_provider_request(
        make_request(
            tools=[
                HostedTool(
                    name="computer_use",
                    type="computer_use",
                    params={"environment": "ENVIRONMENT_BROWSER"},
                )
            ]
        )
    )
    assert body["tools"] == [{"type": "computer_use", "environment": "browser"}]


def test_google_search_search_types_are_forwarded(serializer):
    body = serializer.build_provider_request(
        make_request(
            tools=[
                HostedTool(
                    name="google_search",
                    type="google_search",
                    params={"search_types": ["web_search", "image_search"]},
                )
            ]
        )
    )
    assert body["tools"] == [
        {"type": "google_search", "search_types": ["web_search", "image_search"]}
    ]


def test_interactions_mcp_server_flattens_native_transport(serializer):
    """A generateContent-shaped declaration is flattened for Interactions."""
    body = serializer.build_provider_request(
        make_request(
            tools=[
                HostedTool(
                    name="mcp_server",
                    type="mcp_server",
                    params={
                        "name": "docs",
                        "streamableHttpTransport": {
                            "url": "https://mcp.example.com/mcp",
                            "headers": {"X-Key": "1"},
                        },
                    },
                )
            ]
        )
    )
    assert body["tools"] == [
        {
            "type": "mcp_server",
            "name": "docs",
            "url": "https://mcp.example.com/mcp",
            "headers": {"X-Key": "1"},
        }
    ]


def test_legacy_mcp_server_renders_mcp_servers_array():
    """generateContent takes ``mcpServers`` (array), not ``mcp_server``."""
    request = InternalRequest(
        model="gemini-3-flash",
        conversation=ConversationContext(
            messages=[Message(role="user", content=[TextBlock(text="Hi")])]
        ),
        params=GenerationParams(),
        tools=[
            HostedTool(
                name="mcp_server",
                type="mcp_server",
                params={"name": "docs", "url": "https://mcp.example.com/mcp"},
            )
        ],
    )
    body = GeminiProviderSerializer().build_provider_request(request)
    assert body["tools"] == [
        {
            "mcpServers": [
                {
                    "name": "docs",
                    "streamableHttpTransport": {"url": "https://mcp.example.com/mcp"},
                }
            ]
        }
    ]


# ── conversation / stateless replay ──────────────────────────────────


def test_system_message_becomes_system_input_step(serializer):
    request = make_request(
        messages=[
            Message(role="system", content=[TextBlock(text="Be terse.")]),
            Message(role="user", content=[TextBlock(text="Hi")]),
        ]
    )
    body = serializer.build_provider_request(request)
    assert body["input"][0] == {
        "type": "system_input",
        "content": [{"type": "text", "text": "Be terse."}],
    }


def test_builtin_steps_replay_before_the_function_call(serializer):
    response = {
        "id": "int_1",
        "status": "completed",
        "steps": [
            {"type": "thought", "signature": "thought_sig"},
            {
                "type": "google_search_call",
                "id": "gs_1",
                "status": "done",
                "arguments": {"queries": ["northernmost city"]},
                "signature": "sig_a",
            },
            {
                "type": "google_search_result",
                "call_id": "gs_1",
                "status": "done",
                "result": [{"url": "https://example.com"}],
                "signature": "sig_b",
            },
            {
                "type": "function_call",
                "id": "call_1",
                "name": "get_weather",
                "arguments": {"city": "Utqiagvik"},
            },
        ],
    }
    parsed = serializer.parse_provider_response(response, model="gemini-4-hydrogen")
    tool_use = next(block for block in parsed.output if isinstance(block, ToolUseBlock))
    cached = tool_use.extra["gemini_tool_parts"]
    assert [step["type"] for step in cached] == [
        "google_search_call",
        "google_search_result",
    ]
    assert all("status" not in step for step in cached)

    request = make_request(
        messages=[
            Message(role="user", content=[TextBlock(text="Weather?")]),
            Message(role="assistant", content=[tool_use]),
            Message(
                role="tool",
                content=[ToolResultBlock(tool_use_id="call_1", name="get_weather", content="52F")],
            ),
        ]
    )
    body = serializer.build_provider_request(request)
    assert [step["type"] for step in body["input"]] == [
        "user_input",
        "google_search_call",
        "google_search_result",
        "function_call",
        "function_result",
    ]


# ── finish reasons ───────────────────────────────────────────────────


def test_requires_continuation_maps_to_length(serializer, caplog):
    parsed = serializer.parse_provider_response(
        {
            "id": "int_1",
            "status": "requires_continuation",
            "steps": [{"type": "model_output", "content": [{"type": "text", "text": "partial"}]}],
        },
        model="gemini-4-hydrogen",
    )
    assert parsed.finish_reason == "length"
    assert "requires_continuation" in caplog.text


def test_streaming_requires_continuation_maps_to_length(caplog):
    conv = make_transformer()
    chunk = conv.convert_chunk(
        {
            "type": "interaction.completed",
            "interaction": {"id": "int_1", "status": "requires_continuation"},
        }
    )
    assert chunk["choices"][0]["finish_reason"] == "length"
    assert "requires_continuation" in caplog.text


def test_incomplete_with_tool_calls_stays_length():
    """Streaming finish reason must not override a truncated turn with tool_calls."""
    conv = make_transformer()
    conv.convert_chunk(
        {
            "type": "step.start",
            "index": 0,
            "step": {"type": "function_call", "id": "call_1", "name": "f", "arguments": {}},
        }
    )
    chunk = conv.convert_chunk(
        {"type": "interaction.completed", "interaction": {"id": "int_1", "status": "incomplete"}}
    )
    assert chunk["choices"][0]["finish_reason"] == "length"


# ── streaming media / built-in capture ───────────────────────────────


def test_streaming_document_and_video_deltas_are_surfaced():
    conv = make_transformer()
    document = conv.convert_chunk(
        {
            "type": "step.delta",
            "index": 0,
            "delta": {"type": "document", "mime_type": "application/pdf", "data": "AAA"},
        }
    )
    assert document["choices"][0]["delta"]["content"] == "[Document: application/pdf]"
    video = conv.convert_chunk(
        {
            "type": "step.delta",
            "index": 1,
            "delta": {"type": "video", "mime_type": "video/mp4", "data": "BBB"},
        }
    )
    assert video["choices"][0]["delta"]["content"] == "[Video: video/mp4]"


def test_streaming_image_delta_with_uri_is_markdown():
    conv = make_transformer()
    chunk = conv.convert_chunk(
        {
            "type": "step.delta",
            "index": 0,
            "delta": {"type": "image", "uri": "https://example.com/i.png"},
        }
    )
    assert chunk["choices"][0]["delta"]["images"] == [
        {"type": "image_url", "image_url": {"url": "https://example.com/i.png"}}
    ]


def test_streaming_builtin_steps_are_captured_for_replay():
    conv = make_transformer()
    assert (
        conv.convert_chunk(
            {"type": "step.start", "index": 0, "step": {"type": "google_search_call"}}
        )
        is None
    )
    conv.convert_chunk(
        {
            "type": "step.delta",
            "index": 0,
            "delta": {
                "type": "google_search_call",
                "arguments": {"queries": ["q"]},
                "signature": "sig_a",
            },
        }
    )
    conv.convert_chunk({"type": "step.stop", "index": 0})
    conv.convert_chunk(
        {
            "type": "step.start",
            "index": 1,
            "step": {"type": "function_call", "id": "call_1", "name": "f", "arguments": {}},
        }
    )
    conv.convert_chunk({"type": "step.stop", "index": 1})
    conv.convert_chunk(
        {"type": "interaction.completed", "interaction": {"id": "int_1", "status": "completed"}}
    )

    blocks = conv.get_accumulated_output()
    tool_use = next(block for block in blocks if isinstance(block, ToolUseBlock))
    cached = tool_use.extra["gemini_tool_parts"]
    assert cached == [
        {
            "type": "google_search_call",
            "arguments": {"queries": ["q"]},
            "signature": "sig_a",
        }
    ]


def test_streaming_usage_records_thought_tokens():
    conv = make_transformer()
    conv.convert_chunk(
        {
            "type": "interaction.completed",
            "interaction": {
                "id": "int_1",
                "status": "completed",
                "usage": {
                    "total_input_tokens": 11,
                    "total_output_tokens": 90,
                    "total_thought_tokens": 245,
                    "total_cached_tokens": 0,
                    "total_tokens": 346,
                },
            },
        }
    )
    usage = conv.get_usage()
    assert usage is not None
    assert usage.reasoning_tokens == 245
    assert usage.cache_read_input_tokens is None


# ── annotations / code execution ─────────────────────────────────────


def test_file_and_place_citations_are_converted():
    converted = content_annotations_to_openai(
        [
            {
                "type": "file_citation",
                "file_name": "doc.pdf",
                "document_uri": "gs://bucket/doc.pdf",
                "page_number": 3,
                "start_index": 0,
                "end_index": 3,
            },
            {
                "type": "place_citation",
                "place_id": "places/abc",
                "name": "Cafe",
                "url": "https://maps.example.com/place",
            },
            {"type": "word_info", "text": "hello"},
        ],
        "abc",
    )
    assert converted is not None
    assert [item["type"] for item in converted] == ["file_citation", "place_citation"]
    assert converted[0]["filename"] == "doc.pdf"
    assert converted[0]["file_id"] == "gs://bucket/doc.pdf"
    assert converted[1]["place_id"] == "places/abc"


def test_code_execution_result_content_array_is_joined():
    assert (
        format_code_execution_result(
            [{"type": "text", "text": "4"}, {"type": "text", "text": "done"}]
        )
        == "4\ndone"
    )


def test_google_search_search_types_dict_form_is_normalized_for_interactions(serializer):
    body = serializer.build_provider_request(
        make_request(
            tools=[
                HostedTool(
                    name="google_search",
                    type="google_search",
                    params={"searchTypes": {"webSearch": {}, "imageSearch": {}}},
                )
            ]
        )
    )
    assert body["tools"] == [
        {"type": "google_search", "search_types": ["web_search", "image_search"]}
    ]


def test_chat_web_search_options_become_google_search(serializer):
    from llm_proxy.models.params import OpenAISpecificParams

    request = make_request()
    request.params = GenerationParams(
        openai=OpenAISpecificParams(web_search_options={"search_context_size": "low"})
    )
    body = serializer.build_provider_request(request)
    assert body["tools"] == [{"type": "google_search"}]
