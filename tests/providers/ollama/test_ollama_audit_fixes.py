"""Regression tests for the Ollama audit findings."""

import re
from unittest.mock import patch

import orjson
import pytest

from llm_proxy.core.adapter import AdapterConfig
from llm_proxy.models import (
    ConversationContext,
    CustomToolUseBlock,
    GenerationParams,
    ImageBlock,
    InternalRequest,
    Message,
    ResponseFormat,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from llm_proxy.models.types import ImageSource
from llm_proxy.providers.ollama.adapter import OllamaAdapter
from llm_proxy.serialization.context import BuildContext
from llm_proxy.serialization.ollama.serializer import OllamaProviderSerializer
from llm_proxy.serialization.ollama.streaming import OllamaChunkConverter
from llm_proxy.serialization.ollama.tool_utils import normalize_tool_calls


def _chat_request(**overrides) -> InternalRequest:
    return InternalRequest(
        model="test",
        conversation=ConversationContext(
            messages=[Message(role="user", content=[TextBlock(text="hi")])]
        ),
        **overrides,
    )


class TestOllamaOptionsExtra:
    """OLL-01: extra options merge and survive every unknown-fields policy."""

    @pytest.mark.parametrize("policy", ["passthrough", "ignore", "error"])
    def test_extra_options_merge_with_sampling_params(self, policy):
        adapter = OllamaAdapter(
            config=AdapterConfig(
                provider_name="ollama",
                extra={"unknown_fields_policy": policy},
            )
        )
        request = _chat_request(
            params=GenerationParams(temperature=0.7, max_tokens=100),
            extra={"options": {"num_ctx": 8192, "tfs_z": 1.0}},
        )

        body = adapter._build_request_body(request)

        assert body["options"]["temperature"] == 0.7
        assert body["options"]["num_predict"] == 100
        assert body["options"]["num_ctx"] == 8192
        assert "tfs_z" not in body["options"]


class TestOllamaStreamingImages:
    """OLL-02: raw base64 images become canonical image_url parts."""

    def test_streamed_images_are_wrapped_as_image_url_parts(self):
        serializer = OllamaProviderSerializer()
        chunk = {
            "model": "llava",
            "created_at": "2025-10-26T17:15:24Z",
            "message": {
                "role": "assistant",
                "content": "",
                "images": ["iVBORw0KGgo="],
            },
            "done": False,
        }

        delta = serializer.convert_native_chunk(chunk)["choices"][0]["delta"]

        assert delta["images"] == [
            {
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="},
            }
        ]

    def test_data_uri_image_is_preserved(self):
        serializer = OllamaProviderSerializer()
        chunk = {
            "model": "llava",
            "message": {
                "role": "assistant",
                "content": "",
                "images": ["data:image/jpeg;base64,AAAA"],
            },
            "done": False,
        }

        delta = serializer.convert_native_chunk(chunk)["choices"][0]["delta"]

        assert delta["images"][0]["image_url"]["url"] == "data:image/jpeg;base64,AAAA"


class TestOllamaToolCallIds:
    """OLL-03: generated ids are protocol-safe and unique across chunks."""

    def test_missing_ids_are_safe_and_unique_across_stream_chunks(self):
        converter = OllamaChunkConverter(model="qwen3", request_id="req-1")
        created_at = "2025-07-07T20:22:19.184789Z"
        chunks = [
            {
                "model": "qwen3",
                "created_at": created_at,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": "get_weather", "arguments": {"city": "NYC"}}}
                    ],
                },
                "done": False,
            },
            {
                "model": "qwen3",
                "created_at": created_at,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": "get_weather", "arguments": {"city": "LA"}}}
                    ],
                },
                "done": False,
            },
        ]

        calls = [
            converter.convert_chunk(chunk)["choices"][0]["delta"]["tool_calls"][0]
            for chunk in chunks
        ]

        assert [call["index"] for call in calls] == [0, 1]
        assert calls[0]["id"] != calls[1]["id"]
        for call in calls:
            assert re.fullmatch(r"[a-zA-Z0-9_-]+", call["id"])


class TestOllamaThinkingReplay:
    """OLL-04: multiple assistant thinking blocks are joined, not overwritten."""

    def test_multiple_thinking_blocks_are_joined(self):
        serializer = OllamaProviderSerializer()
        conv = ConversationContext(
            messages=[
                Message(
                    role="assistant",
                    content=[
                        ThinkingBlock(thinking="Step 1: analyze."),
                        ThinkingBlock(thinking="Step 2: conclude."),
                        TextBlock(text="Answer"),
                    ],
                )
            ]
        )

        result = serializer._convert_conversation_to_ollama(conv)

        assert result[0]["thinking"] == "Step 1: analyze.\n\nStep 2: conclude."
        assert result[0]["content"] == "Answer"


class TestOllamaMixedMessageOrdering:
    """OLL-05: tool results precede user text and tool names match flattened calls."""

    def test_tool_result_precedes_user_text_and_name_is_flattened(self):
        serializer = OllamaProviderSerializer()
        conv = ConversationContext(
            messages=[
                Message(
                    role="assistant",
                    content=[ToolUseBlock(id="call_1", name="search", input={})],
                ),
                Message(
                    role="user",
                    content=[
                        ToolResultBlock(tool_use_id="call_1", content="result", name="search"),
                        TextBlock(text="Now summarize"),
                    ],
                ),
            ]
        )
        ctx = BuildContext(namespace_map={"web__search": ["web", "search"]})

        messages = serializer._convert_conversation_to_ollama(conv, ctx)

        assert [m["role"] for m in messages] == ["assistant", "tool", "user"]
        assert messages[0]["tool_calls"][0]["function"]["name"] == "web__search"
        assert messages[1]["tool_name"] == "web__search"
        assert messages[2]["content"] == "Now summarize"

    def test_user_tool_result_does_not_flush_pending_images_between_tools(self):
        serializer = OllamaProviderSerializer()
        conv = ConversationContext(
            messages=[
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
                    content=[ToolResultBlock(tool_use_id="c2", content="pong")],
                ),
            ]
        )

        messages = serializer._convert_conversation_to_ollama(conv)

        assert [m["role"] for m in messages] == ["assistant", "tool", "tool", "user"]
        assert messages[-1]["images"] == ["AAAA"]


class TestOllamaNullAndMalformedResponses:
    """OLL-06: null message and non-object tool arguments are handled."""

    def test_null_message_does_not_crash(self):
        serializer = OllamaProviderSerializer()

        result = serializer.parse_provider_response(
            {"model": "qwen3", "message": None, "done": True}
        )
        chunk = serializer.convert_native_chunk({"model": "qwen3", "message": None, "done": False})

        assert result.output == []
        assert chunk["choices"][0]["delta"] == {}

    def test_non_object_arguments_are_wrapped_as_raw(self):
        serializer = OllamaProviderSerializer()
        response = {
            "model": "qwen3",
            "done": True,
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "fn", "arguments": [1, 2, 3]}},
                    {"function": {"name": "bad", "arguments": "hello"}},
                ],
            },
        }

        result = serializer.parse_provider_response(response)
        calls = [block for block in result.output if isinstance(block, ToolUseBlock)]

        assert calls[0].input == {"_raw": [1, 2, 3]}
        assert calls[1].input == {"_raw": "hello"}

    def test_bool_index_is_ignored_and_empty_arguments_become_object(self):
        calls = normalize_tool_calls(
            [
                {
                    "index": True,
                    "function": {"name": "f", "arguments": ""},
                }
            ],
            include_index=True,
        )

        assert calls is not None
        assert calls[0]["index"] == 0
        assert calls[0]["function"]["arguments"] == "{}"


class TestOllamaEmptyDelta:
    """OLL-07: empty content must not pollute thinking/finish deltas."""

    def test_thinking_chunk_has_no_empty_content(self):
        serializer = OllamaProviderSerializer()
        chunk = {
            "model": "qwen3",
            "message": {"role": "assistant", "content": "", "thinking": "hmm"},
            "done": False,
        }

        delta = serializer.convert_native_chunk(chunk)["choices"][0]["delta"]

        assert "content" not in delta
        assert delta["reasoning_content"] == "hmm"

    def test_done_chunk_without_content_has_empty_delta(self):
        serializer = OllamaProviderSerializer()
        chunk = {
            "model": "qwen3",
            "message": {"content": ""},
            "done": True,
            "done_reason": "stop",
        }

        choice = serializer.convert_native_chunk(chunk)["choices"][0]

        assert choice["delta"] == {}
        assert choice["finish_reason"] == "stop"


class TestOllamaStreamRobustness:
    """OLL-08: error:null, non-object lines, and truncated streams."""

    @pytest.fixture
    def provider(self):
        return OllamaAdapter(base_url="http://localhost:11434", max_retries=1)

    @pytest.fixture
    def chat_request(self):
        return _chat_request(stream=True)

    def _patchers(self, provider, chunks, mock_response_cls, make_mock_client):
        response = mock_response_cls(status_code=200, stream_chunks=chunks)
        client = make_mock_client(response)
        return (
            patch.object(provider, "_get_client", return_value=client),
            patch.object(provider, "_download_images_in_conversation"),
        )

    @pytest.mark.asyncio
    async def test_null_error_and_non_object_lines_are_ignored(
        self, provider, chat_request, mock_response_cls, make_mock_client
    ):
        chunks = [
            orjson.dumps(
                {
                    "model": "test-model",
                    "message": {"role": "assistant", "content": "Hi"},
                    "error": None,
                    "done": False,
                }
            ),
            b"null",
            orjson.dumps(
                {
                    "model": "test-model",
                    "created_at": "2026-01-01T00:00:00Z",
                    "message": {"role": "assistant", "content": ""},
                    "done": True,
                    "done_reason": "stop",
                }
            ),
        ]
        p1, p2 = self._patchers(provider, chunks, mock_response_cls, make_mock_client)

        with p1, p2:
            stream = await provider.stream_chat_completion(chat_request)
            collected = [chunk async for chunk in stream]

        assert collected[-1] == "[DONE]"
        assert any(
            isinstance(chunk, dict) and chunk["choices"][0]["delta"].get("content") == "Hi"
            for chunk in collected
        )

    @pytest.mark.asyncio
    async def test_stream_cut_without_done_flushes_terminal_chunk(
        self, provider, chat_request, mock_response_cls, make_mock_client
    ):
        chunks = [
            orjson.dumps(
                {
                    "model": "test-model",
                    "message": {"role": "assistant", "content": "Partial"},
                    "done": False,
                }
            )
        ]
        p1, p2 = self._patchers(provider, chunks, mock_response_cls, make_mock_client)

        with p1, p2:
            stream = await provider.stream_chat_completion(chat_request)
            collected = [chunk async for chunk in stream]

        assert collected[-1] == "[DONE]"
        terminal = collected[-2]
        assert terminal["choices"][0]["finish_reason"] == "stop"
        assert terminal["choices"][0]["delta"] == {}


class TestOllamaRequestFormatting:
    """OLL-09: empty json_schema fallback, stream=false, mid developer wrapping."""

    def test_empty_json_schema_falls_back_to_json_format(self):
        provider = OllamaAdapter()
        request = _chat_request(
            params=GenerationParams(
                response_format=ResponseFormat(type="json_schema", json_schema=None)
            )
        )

        body = provider._build_request_body(request)

        assert body["format"] == "json"

    @pytest.mark.asyncio
    async def test_chat_completion_forces_stream_false(self, mock_response_cls, make_mock_client):
        provider = OllamaAdapter(base_url="http://localhost:11434")
        response = mock_response_cls(
            json_data={
                "model": "test",
                "message": {"role": "assistant", "content": "Hi"},
                "done": True,
            }
        )
        client = make_mock_client(response)
        request = _chat_request(stream=True)

        with (
            patch.object(provider, "_get_client", return_value=client),
            patch.object(provider, "_download_images_in_conversation"),
        ):
            await provider.chat_completion(request)

        assert client.post.call_args.kwargs["json"]["stream"] is False


class TestOllamaToolChoiceForced:
    """Sanity: custom tool blocks remain supported natively."""

    def test_custom_tool_use_block_is_encoded(self):
        serializer = OllamaProviderSerializer()
        conv = ConversationContext(
            messages=[
                Message(
                    role="assistant",
                    content=[CustomToolUseBlock(id="c1", name="apply_patch", input="***")],
                )
            ]
        )
        messages = serializer._convert_conversation_to_ollama(conv)
        assert messages[0]["tool_calls"][0]["function"]["arguments"] == {"content": "***"}
