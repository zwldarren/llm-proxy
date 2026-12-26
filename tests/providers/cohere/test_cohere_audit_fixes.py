"""Regression tests for the Cohere v2 audit findings."""

import json
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from llm_proxy.core.exceptions import ProviderError
from llm_proxy.models import (
    AnthropicSpecificParams,
    ConversationContext,
    CustomToolUseBlock,
    DocumentBlock,
    FunctionTool,
    GenerationParams,
    ImageBlock,
    InternalRequest,
    Message,
    OpenAISpecificParams,
    RefusalBlock,
    ResponseFormat,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from llm_proxy.models.types import DocumentSource, ImageSource
from llm_proxy.protocols.rerank.serializer import RerankProtocolSerializer
from llm_proxy.providers.cohere import CohereAdapter, CohereProviderSerializer
from llm_proxy.providers.cohere.streaming import CohereChunkConverter
from llm_proxy.serialization.context import BuildContext


def _context(serializer: CohereProviderSerializer, **overrides) -> BuildContext:
    return BuildContext(
        provider_name="cohere",
        provider_type="cohere",
        supported_content_blocks=serializer.supported_content_blocks,
        **overrides,
    )


def _build(request: InternalRequest, **context_overrides) -> dict:
    serializer = CohereProviderSerializer()
    return serializer.build_provider_request(request, _context(serializer, **context_overrides))


def _request(messages, **overrides) -> InternalRequest:
    request = InternalRequest(
        model="command-a-plus-05-2026",
        conversation=ConversationContext(messages=messages),
        **overrides,
    )
    request.metadata.protocol_name = "openai"
    return request


def _user(text="hi") -> Message:
    return Message(role="user", content=[TextBlock(text=text)])


class TestCohereEmptyAssistantContent:
    """COH-01: empty text blocks are omitted beside tool calls."""

    def test_empty_text_block_is_omitted_from_assistant_message(self):
        request = _request(
            [
                _user(),
                Message(
                    role="assistant",
                    content=[TextBlock(text=""), ToolUseBlock(id="c1", name="f", input={})],
                ),
            ]
        )

        messages = _build(request)["messages"]

        assert messages[1] == {
            "role": "assistant",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
            ],
        }


class TestCohereCustomToolReplay:
    """COH-02: CustomToolUseBlock history is replayed as a function call."""

    def test_custom_tool_use_block_is_preserved(self):
        request = _request(
            [
                _user("fix bug"),
                Message(
                    role="assistant",
                    content=[
                        CustomToolUseBlock(
                            id="call_patch_1", name="apply_patch", input="*** Begin Patch"
                        )
                    ],
                ),
                Message(
                    role="tool",
                    content=[ToolResultBlock(tool_use_id="call_patch_1", content="ok")],
                ),
            ]
        )

        assistant, tool = _build(request)["messages"][1:]

        assert assistant["role"] == "assistant"
        assert assistant["tool_calls"] == [
            {
                "id": "call_patch_1",
                "type": "function",
                "function": {
                    "name": "apply_patch",
                    "arguments": json.dumps({"content": "*** Begin Patch"}),
                },
            }
        ]
        assert tool == {"role": "tool", "tool_call_id": "call_patch_1", "content": "ok"}


class TestCohereSamplingFromProtocolParams:
    """COH-03: OpenAI logprobs and Anthropic top_k reach the Cohere body."""

    def test_logprobs_and_top_k_are_mapped(self):
        request = _request(
            [_user()],
            params=GenerationParams(
                openai=OpenAISpecificParams(logprobs=True),
                anthropic=AnthropicSpecificParams(top_k=40),
            ),
        )

        body = _build(request)

        assert body["logprobs"] is True
        assert body["k"] == 40


class TestCohereAssistantMedia:
    """COH-04: assistant messages never emit illegal image_url blocks."""

    def test_assistant_image_is_dropped_under_drop_policy(self):
        request = _request(
            [
                Message(
                    role="assistant",
                    content=[
                        TextBlock(text="Here is the chart:"),
                        ImageBlock(
                            source=ImageSource(type="base64", data="AAAA", media_type="image/png")
                        ),
                    ],
                )
            ]
        )

        content = _build(request)["messages"][0]["content"]

        assert content == "Here is the chart:"

    def test_assistant_image_degrades_to_text_under_degrade_policy(self):
        request = _request(
            [
                Message(
                    role="assistant",
                    content=[
                        TextBlock(text="Here is the chart:"),
                        ImageBlock(
                            source=ImageSource(type="base64", data="AAAA", media_type="image/png")
                        ),
                    ],
                )
            ]
        )

        content = _build(request, unsupported_block_policy="degrade")["messages"][0]["content"]

        assert content == [
            {"type": "text", "text": "Here is the chart:"},
            {"type": "text", "text": "[Image: image/png]"},
        ]


class TestCohereMixedMessageOrdering:
    """COH-05: tool results precede user text in a mixed message."""

    def test_mixed_user_message_orders_tool_before_text(self):
        request = _request(
            [
                Message(
                    role="assistant",
                    content=[ToolUseBlock(id="call_1", name="fn", input={})],
                ),
                Message(
                    role="user",
                    content=[
                        ToolResultBlock(tool_use_id="call_1", content="res"),
                        TextBlock(text="Summarize"),
                    ],
                ),
            ]
        )

        messages = _build(request)["messages"]

        assert [m["role"] for m in messages] == ["assistant", "tool", "user"]
        assert messages[1] == {"role": "tool", "tool_call_id": "call_1", "content": "res"}
        assert messages[2] == {"role": "user", "content": "Summarize"}

    def test_tool_images_flush_after_tools_before_user_text(self):
        request = _request(
            [
                Message(
                    role="assistant",
                    content=[
                        ToolUseBlock(id="c1", name="shot", input={}),
                        ToolUseBlock(id="c2", name="ping", input={}),
                    ],
                ),
                Message(
                    role="tool",
                    content=[
                        ToolResultBlock(
                            tool_use_id="c1",
                            content=[
                                TextBlock(text="captured"),
                                ImageBlock(
                                    source=ImageSource(
                                        type="base64", data="AAAA", media_type="image/png"
                                    )
                                ),
                            ],
                        )
                    ],
                ),
                Message(
                    role="user",
                    content=[
                        ToolResultBlock(tool_use_id="c2", content="pong"),
                        TextBlock(text="Summarize"),
                    ],
                ),
            ]
        )

        messages = _build(request)["messages"]

        assert [m["role"] for m in messages] == ["assistant", "tool", "tool", "user", "user"]
        assert messages[3]["content"][0]["text"] == "Tool output image(s):"
        assert messages[4]["content"] == "Summarize"


class TestCohereErrorFinish:
    """COH-06: finish_reason ERROR is surfaced as an upstream failure."""

    def test_stream_error_finish_raises_without_delta_error(self):
        converter = CohereChunkConverter(model="command-a-plus")

        with pytest.raises(ProviderError) as caught:
            converter.convert_chunk({"type": "message-end", "delta": {"finish_reason": "ERROR"}})

        assert caught.value.status_code == 500

    @pytest.mark.asyncio
    async def test_non_streaming_error_finish_raises(self, mock_response_cls):
        adapter = CohereAdapter(api_key="test-key")
        upstream = {
            "id": "e1",
            "finish_reason": "ERROR",
            "message": {"role": "assistant", "content": []},
        }
        client = MagicMock()
        client.post = AsyncMock(return_value=mock_response_cls(json_data=upstream))

        with (
            patch.object(adapter, "_get_client", return_value=client),
            pytest.raises(ProviderError) as caught,
        ):
            await adapter.chat_completion(_request([_user()]))

        assert caught.value.status_code == 500


class TestCohereLogprobs:
    """COH-07: logprobs are parsed on both response paths."""

    def test_non_streaming_logprobs_are_parsed(self):
        serializer = CohereProviderSerializer()
        response = {
            "id": "c1",
            "finish_reason": "COMPLETE",
            "message": {"role": "assistant", "content": [{"type": "text", "text": "Hi"}]},
            "logprobs": [{"token_ids": [1], "text": "Hi", "logprobs": [-0.1]}],
        }

        result = serializer.parse_provider_response(response)

        assert result.logprobs is not None
        assert result.logprobs.content[0].token == "Hi"
        assert result.logprobs.content[0].logprob == -0.1

    def test_streaming_content_delta_carries_logprobs(self):
        converter = CohereChunkConverter(model="command-a-plus")
        chunk = converter.convert_chunk(
            {
                "type": "content-delta",
                "index": 0,
                "delta": {"message": {"content": {"text": "Hi"}}},
                "logprobs": {"token_ids": [1], "text": "Hi", "logprobs": [-0.1]},
            }
        )

        assert chunk is not None
        assert chunk["choices"][0]["logprobs"] == {"content": [{"token": "Hi", "logprob": -0.1}]}


class TestCohereCitations:
    """COH-08: citations are normalized, filtered, and streamed."""

    def test_thinking_citation_is_not_attached_to_text(self):
        serializer = CohereProviderSerializer()
        response = {
            "id": "c1",
            "finish_reason": "COMPLETE",
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "According to doc 0 the answer is 42."},
                    {"type": "text", "text": "42"},
                ],
                "citations": [
                    {
                        "content_index": 0,
                        "start": 0,
                        "end": 18,
                        "text": "According to doc 0",
                        "type": "THINKING_CONTENT",
                    }
                ],
            },
        }

        output = serializer.parse_provider_response(response).output

        assert isinstance(output[0], ThinkingBlock)
        assert output[1].citations is None

    def test_text_citation_is_normalized(self):
        serializer = CohereProviderSerializer()
        response = {
            "id": "c1",
            "finish_reason": "COMPLETE",
            "message": {
                "role": "assistant",
                "content": [{"type": "text", "text": "yes indeed"}],
                "citations": [
                    {
                        "content_index": 0,
                        "start": 0,
                        "end": 3,
                        "text": "yes",
                        "type": "TEXT_CONTENT",
                        "sources": [
                            {
                                "type": "document",
                                "id": "doc:1",
                                "document": {"title": "Doc A", "snippet": "..."},
                            }
                        ],
                    }
                ],
            },
        }

        citation = serializer.parse_provider_response(response).output[0].citations[0]

        assert citation == {
            "type": "char_location",
            "cited_text": "yes",
            "document_index": 1,
            "document_title": "Doc A",
            "start_char_index": 0,
            "end_char_index": 3,
        }

    def test_streaming_citation_start_emits_normalized_citation(self):
        converter = CohereChunkConverter(model="command-a-plus")
        chunk = converter.convert_chunk(
            {
                "type": "citation-start",
                "index": 0,
                "delta": {
                    "message": {
                        "citations": {
                            "start": 0,
                            "end": 3,
                            "text": "yes",
                            "type": "TEXT_CONTENT",
                            "sources": [{"type": "document", "id": "0", "document": {}}],
                        }
                    }
                },
            }
        )

        assert chunk is not None
        assert chunk["choices"][0]["delta"]["citations"]["type"] == "char_location"

    def test_streaming_thinking_citation_is_dropped(self):
        converter = CohereChunkConverter(model="command-a-plus")
        chunk = converter.convert_chunk(
            {
                "type": "citation-start",
                "delta": {
                    "message": {
                        "citations": {
                            "content_index": 0,
                            "text": "why",
                            "type": "THINKING_CONTENT",
                        }
                    }
                },
            }
        )

        assert chunk is None


class TestCohereRerankUsage:
    """COH-09: rerank meta.billed_units-only responses still report total_tokens."""

    def test_billed_units_only_meta_echoes_total_tokens(self):
        serializer = CohereProviderSerializer()
        response = {
            "id": "r1",
            "results": [{"index": 0, "relevance_score": 0.9}],
            "meta": {
                "api_version": {"version": "2"},
                "billed_units": {"input_tokens": 192, "search_units": 1},
            },
        }

        result = serializer.parse_provider_rerank_response(response, model="rerank-v5.0-pro")
        formatted = RerankProtocolSerializer().format_response(result)

        assert result.provider_info["rerank_usage"] == {"total_tokens": 192, "search_units": 1}
        assert formatted["usage"] == {"total_tokens": 192, "search_units": 1}


class TestCohereConversationGaps:
    """COH-10: conversion, documents, empty thinking, and image-only tool output."""

    def test_refusal_and_document_blocks_are_extracted(self):
        request = _request(
            [
                Message(
                    role="user",
                    content=[
                        RefusalBlock(refusal="I cannot do that."),
                        DocumentBlock(
                            source=DocumentSource(
                                type="text", data="doc text", media_type="text/plain"
                            ),
                            title="readme.md",
                        ),
                    ],
                )
            ]
        )

        messages = _build(request)["messages"]

        assert messages == [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "I cannot do that."},
                    {"type": "text", "text": "doc text"},
                ],
            }
        ]

    def test_empty_thinking_is_skipped(self):
        request = _request(
            [
                Message(
                    role="assistant",
                    content=[
                        ThinkingBlock(thinking=""),
                        ToolUseBlock(id="t1", name="shot", input={}),
                    ],
                )
            ]
        )

        assistant = _build(request)["messages"][0]

        assert "content" not in assistant
        assert assistant["tool_calls"][0]["id"] == "t1"

    def test_image_only_tool_result_gets_non_empty_placeholder(self):
        request = _request(
            [
                Message(
                    role="assistant",
                    content=[ToolUseBlock(id="t1", name="shot", input={})],
                ),
                Message(
                    role="tool",
                    content=[
                        ToolResultBlock(
                            tool_use_id="t1",
                            content=[
                                ImageBlock(
                                    source=ImageSource(
                                        type="base64", data="AAAA", media_type="image/png"
                                    )
                                )
                            ],
                        )
                    ],
                ),
            ]
        )

        messages = _build(request)["messages"]

        assert [m["role"] for m in messages] == ["assistant", "tool", "user"]
        assert messages[1]["content"] == "[Image returned in follow-up user message]"
        assert messages[2]["content"][0]["text"] == "Tool output image(s):"


class TestCohereStreamConversionGaps:
    """COH-11: stream edge cases."""

    def test_non_dict_payload_is_ignored(self):
        converter = CohereChunkConverter(model="command-a-plus")

        assert converter.convert_chunk(None) is None  # type: ignore[arg-type]

    def test_tool_call_indices_are_normalized_from_zero(self):
        converter = CohereChunkConverter(model="command-a-plus")
        start = converter.convert_chunk(
            {
                "type": "tool-call-start",
                "index": 3,
                "delta": {
                    "message": {
                        "tool_calls": {
                            "id": "t1",
                            "type": "function",
                            "function": {"name": "f", "arguments": ""},
                        }
                    }
                },
            }
        )
        delta = converter.convert_chunk(
            {
                "type": "tool-call-delta",
                "index": 3,
                "delta": {"message": {"tool_calls": {"function": {"arguments": "{}"}}}},
            }
        )

        assert start is not None and delta is not None
        assert start["choices"][0]["delta"]["tool_calls"][0]["index"] == 0
        assert delta["choices"][0]["delta"]["tool_calls"][0]["index"] == 0

    def test_content_start_initial_text_is_forwarded(self):
        converter = CohereChunkConverter(model="command-a-plus")
        chunk = converter.convert_chunk(
            {
                "type": "content-start",
                "index": 0,
                "delta": {"message": {"content": {"type": "text", "text": "Hi"}}},
            }
        )

        assert chunk is not None
        assert chunk["choices"][0]["delta"]["content"] == "Hi"

    def test_tool_plan_after_thinking_is_newline_separated(self):
        converter = CohereChunkConverter(model="command-a-plus")
        converter.convert_chunk(
            {
                "type": "content-delta",
                "delta": {"message": {"content": {"thinking": "hmm"}}},
            }
        )
        plan1 = converter.convert_chunk(
            {"type": "tool-plan-delta", "delta": {"message": {"tool_plan": "plan"}}}
        )
        plan2 = converter.convert_chunk(
            {"type": "tool-plan-delta", "delta": {"message": {"tool_plan": " more"}}}
        )

        assert plan1 is not None and plan2 is not None
        assert plan1["choices"][0]["delta"]["reasoning_content"] == "\nplan"
        assert plan2["choices"][0]["delta"]["reasoning_content"] == " more"


class TestCohereRequestGaps:
    """COH-12: context overrides, empty schema, strict tools and uppercase choice."""

    def test_context_model_and_stream_override_request(self):
        serializer = CohereProviderSerializer()
        request = _request([_user()], stream=False)
        context = _context(serializer, model="mapped-real-model", stream=True)

        body = serializer.build_provider_request(request, context)

        assert body["model"] == "mapped-real-model"
        assert body["stream"] is True

    def test_empty_json_schema_omits_json_schema_key(self):
        request = _request(
            [_user()],
            params=GenerationParams(
                response_format=ResponseFormat(type="json_schema", json_schema=None)
            ),
        )

        body = _build(request)

        assert body["response_format"] == {"type": "json_object"}

    def test_uppercase_tool_choice_and_strict_tools(self):
        tool = FunctionTool(
            name="get_weather",
            parameters={"type": "object", "properties": {}},
            strict=True,
        )
        request = _request([_user()], tools=[tool], tool_choice="REQUIRED")

        body = _build(request)

        assert body["tool_choice"] == "REQUIRED"
        assert body["strict_tools"] is True

    def test_uppercase_none_tool_choice(self):
        tool = FunctionTool(name="get_weather", parameters={"type": "object"})
        request = _request([_user()], tools=[tool], tool_choice="NONE")

        assert _build(request)["tool_choice"] == "NONE"


class TestCohereStreamNonDictPayload:
    """COH-11 adapter side: non-object SSE payloads do not abort the stream."""

    @pytest.mark.asyncio
    async def test_adapter_skips_non_dict_sse_payload(self):
        adapter = CohereAdapter(api_key="test-key")
        lines = [
            b"data: null\n",
            b"\n",
            b'data: {"type":"message-start","id":"c1","delta":{}}\n',
            b"\n",
            b'data: {"type":"message-end","delta":{"finish_reason":"COMPLETE"}}\n',
            b"\n",
        ]
        response = MagicMock()
        response.status_code = 200
        response.headers = {}
        response.iter_lines = lambda: _aiter(lines)

        @asynccontextmanager
        async def fake_streaming_post(*_args, **_kwargs):
            yield response

        with (
            patch.object(adapter, "_get_client", return_value=MagicMock()),
            patch.object(adapter._transport, "streaming_post", fake_streaming_post),
        ):
            stream = await adapter.stream_chat_completion(_request([_user()]))
            chunks = [chunk async for chunk in stream]

        assert chunks[-1] == "[DONE]"
        assert any(isinstance(c, dict) for c in chunks)


async def _aiter(lines):
    for line in lines:
        yield line
