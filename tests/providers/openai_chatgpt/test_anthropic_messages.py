"""Anthropic /v1/messages -> OpenAI ChatGPT OAuth conversion tests."""

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from llm_proxy.core.reasoning_credentials import split_credential, tag_credential
from llm_proxy.models import (
    ConversationContext,
    InternalRequest,
    Message,
    TextBlock,
    ThinkingBlock,
)
from llm_proxy.protocols.anthropic.serializer import AnthropicProtocolSerializer
from llm_proxy.protocols.anthropic.streaming import AnthropicStreamingTransformer
from llm_proxy.providers.openai_chatgpt import OpenAIChatGPTAdapter
from llm_proxy.serialization.openai.serializer import OpenAIResponsesProviderSerializer
from providers.helpers import MockStreamResponse


def _anthropic_request(
    *,
    stream: bool = False,
    messages: list[dict] | None = None,
) -> dict:
    return {
        "model": "gpt-6.3-astra",
        "max_tokens": 4096,
        "stream": stream,
        "system": [
            {
                "type": "text",
                "text": "You are helpful.",
                "cache_control": {"type": "ephemeral"},
            }
        ],
        "thinking": {"type": "enabled", "budget_tokens": 2000},
        "tools": [
            {
                "name": "bash",
                "description": "run cmd",
                "input_schema": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            }
        ],
        "tool_choice": {"type": "auto"},
        "metadata": {"user_id": "user_123_session_abc"},
        "messages": messages or [{"role": "user", "content": [{"type": "text", "text": "ls"}]}],
    }


def _parse_request(raw: dict) -> InternalRequest:
    request = AnthropicProtocolSerializer().parse_request(raw)
    request.metadata.protocol_name = "anthropic"
    return request


def _parse_sse(text: str) -> list[tuple[str, dict]]:
    frames: list[tuple[str, dict]] = []
    for block in text.strip().split("\n\n"):
        event_type = ""
        data = None
        for line in block.splitlines():
            if line.startswith("event: "):
                event_type = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
        if data is not None:
            frames.append((event_type, data))
    return frames


def test_anthropic_request_builds_valid_chatgpt_body():
    raw = _anthropic_request()
    raw["messages"] = [
        {"role": "user", "content": [{"type": "text", "text": "ls"}]},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "I will run ls",
                    "signature": tag_credential("openai-chatgpt", "OPENAI_BLOB"),
                },
                {"type": "tool_use", "id": "call_1", "name": "bash", "input": {"command": "ls"}},
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "README.md"}],
        },
    ]
    request = _parse_request(raw)
    adapter = OpenAIChatGPTAdapter(provider_name="chatgpt")

    outbound = adapter._build_outbound_body(request, request_type="chat")
    body = adapter._prepare_responses_body(
        outbound.json_body, model=request.model, internal_request=request
    )

    assert "_system_blocks" not in body
    assert "max_output_tokens" not in body
    assert body["stream"] is True
    assert body["store"] is False
    assert body["reasoning"] == {"effort": "low"}
    assert body["prompt_cache_key"] == "abc"
    assert body["tool_choice"] == "auto"
    assert body["tools"] == [
        {
            "type": "function",
            "name": "bash",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
            "description": "run cmd",
        }
    ]
    assert body["input"] == [
        {"type": "message", "role": "developer", "content": "You are helpful."},
        {"type": "message", "role": "user", "content": "ls"},
        {
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": "I will run ls"}],
            "encrypted_content": "OPENAI_BLOB",
        },
        {
            "type": "function_call",
            "call_id": "call_1",
            "name": "bash",
            "arguments": '{"command":"ls"}',
        },
        {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": "README.md",
        },
    ]


@pytest.mark.asyncio
async def test_anthropic_response_roundtrips_reasoning_signature_and_tool_call():
    upstream_response = {
        "id": "resp_123",
        "status": "completed",
        "model": "gpt-6.3-astra",
        "output": [
            {
                "id": "rs_1",
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "Plan it"}],
                "encrypted_content": "BLOB_123",
            },
            {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Working"}],
            },
            {
                "id": "fc_1",
                "type": "function_call",
                "call_id": "call_abc",
                "name": "bash",
                "arguments": '{"command":"ls"}',
            },
        ],
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
    }
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.headers = {}
    mock_response.json = MagicMock(return_value=upstream_response)
    mock_client = MagicMock()
    mock_client.post = AsyncMock(return_value=mock_response)

    adapter = OpenAIChatGPTAdapter(
        provider_name="chatgpt",
        http_client=mock_client,
        token_provider=lambda: "oauth_token",
    )
    request = _parse_request(_anthropic_request())
    response = await adapter.chat_completion(request)
    formatted = AnthropicProtocolSerializer().format_response(response)

    assert [block["type"] for block in formatted["content"]] == [
        "thinking",
        "text",
        "tool_use",
    ]
    thinking, text, tool_use = formatted["content"]
    assert thinking["thinking"] == "Plan it"
    assert split_credential(thinking["signature"]) == ("openai-chatgpt", "BLOB_123")
    assert text["text"] == "Working"
    assert tool_use == {
        "type": "tool_use",
        "id": "call_abc",
        "name": "bash",
        "input": {"command": "ls"},
    }
    assert formatted["stop_reason"] == "tool_use"
    assert formatted["usage"]["input_tokens"] == 10
    assert formatted["usage"]["output_tokens"] == 5

    next_raw = _anthropic_request(
        messages=[
            {"role": "user", "content": [{"type": "text", "text": "ls"}]},
            {"role": "assistant", "content": formatted["content"]},
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "call_abc", "content": "ok"}],
            },
        ]
    )
    next_request = _parse_request(next_raw)
    outbound = adapter._build_outbound_body(next_request, request_type="chat")
    next_body = adapter._prepare_responses_body(
        outbound.json_body, model=next_request.model, internal_request=next_request
    )
    reasoning = next(item for item in next_body["input"] if item.get("type") == "reasoning")
    assert reasoning == {
        "type": "reasoning",
        "summary": [{"type": "summary_text", "text": "Plan it"}],
        "encrypted_content": "BLOB_123",
    }
    assert "content" not in reasoning
    call = next(item for item in next_body["input"] if item.get("type") == "function_call")
    assert call["call_id"] == "call_abc"
    output = next(item for item in next_body["input"] if item.get("type") == "function_call_output")
    assert output["call_id"] == "call_abc"
    assert output["output"] == "ok"


@pytest.mark.asyncio
async def test_anthropic_streaming_bridges_reasoning_signature_and_tool_call():
    events = [
        (
            "response.created",
            {"type": "response.created", "response": {"id": "resp_1", "model": "gpt-6.3-astra"}},
        ),
        (
            "response.output_item.added",
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"id": "rs_1", "type": "reasoning", "summary": []},
            },
        ),
        (
            "response.reasoning_summary_text.delta",
            {
                "type": "response.reasoning_summary_text.delta",
                "output_index": 0,
                "item_id": "rs_1",
                "delta": "Plan",
            },
        ),
        (
            "response.output_item.done",
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "id": "rs_1",
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "Plan"}],
                    "encrypted_content": "ENC_BLOB",
                },
            },
        ),
        (
            "response.output_item.added",
            {
                "type": "response.output_item.added",
                "output_index": 1,
                "item": {
                    "id": "fc_1",
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "bash",
                    "arguments": "",
                },
            },
        ),
        (
            "response.function_call_arguments.delta",
            {
                "type": "response.function_call_arguments.delta",
                "output_index": 1,
                "item_id": "fc_1",
                "delta": '{"command":"ls"}',
            },
        ),
        (
            "response.function_call_arguments.done",
            {
                "type": "response.function_call_arguments.done",
                "output_index": 1,
                "item_id": "fc_1",
                "arguments": '{"command":"ls"}',
            },
        ),
        (
            "response.completed",
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_1",
                    "status": "completed",
                    "model": "gpt-6.3-astra",
                    "output": [
                        {
                            "id": "rs_1",
                            "type": "reasoning",
                            "summary": [{"type": "summary_text", "text": "Plan"}],
                            "encrypted_content": "ENC_BLOB",
                        },
                        {
                            "id": "fc_1",
                            "type": "function_call",
                            "call_id": "call_1",
                            "name": "bash",
                            "arguments": '{"command":"ls"}',
                        },
                    ],
                    "usage": {
                        "input_tokens": 10,
                        "output_tokens": 5,
                        "total_tokens": 15,
                    },
                },
            },
        ),
    ]
    lines: list[bytes] = []
    for event_type, payload in events:
        lines.append(f"event: {event_type}".encode())
        lines.append(f"data: {json.dumps(payload)}".encode())
    mock_response = MockStreamResponse(status_code=200, lines=lines)
    mock_client = MagicMock()
    mock_client.post = AsyncMock(return_value=mock_response)
    adapter = OpenAIChatGPTAdapter(
        provider_name="chatgpt",
        http_client=mock_client,
        token_provider=lambda: "oauth_token",
    )
    request = _parse_request(_anthropic_request(stream=True))

    chunks = [chunk async for chunk in await adapter.stream_chat_completion(request)]
    sent_body = mock_client.post.call_args.kwargs["json"]
    assert "_system_blocks" not in sent_body
    assert all(
        "content" not in item
        for item in sent_body["input"]
        if isinstance(item, dict) and item.get("type") == "reasoning"
    )

    transformer = AnthropicStreamingTransformer(
        model="gpt-6.3-astra",
        request_id="req_1",
        intercept_web_search=False,
    )
    emitted: list[str] = []
    for chunk in chunks:
        if chunk == "[DONE]":
            continue
        rendered = transformer.transform(chunk)
        if rendered:
            emitted.append(rendered)
    final = transformer.finalize()
    if final:
        emitted.append(final)
    frames = _parse_sse("".join(emitted))

    signature_deltas = [
        payload["delta"]["signature"]
        for event_type, payload in frames
        if event_type == "content_block_delta" and payload["delta"].get("type") == "signature_delta"
    ]
    assert [split_credential(value) for value in signature_deltas] == [
        ("openai-chatgpt", "ENC_BLOB")
    ]
    starts = [
        payload["content_block"]
        for event_type, payload in frames
        if event_type == "content_block_start"
    ]
    assert [block["type"] for block in starts] == ["thinking", "tool_use"]
    assert starts[1]["id"] == "call_1"
    assert starts[1]["name"] == "bash"
    stopping = [
        payload["delta"]["stop_reason"]
        for event_type, payload in frames
        if event_type == "message_delta"
    ]
    assert stopping == ["tool_use"]

    accumulated = transformer.get_accumulated_output()
    thinking = [block for block in accumulated if isinstance(block, ThinkingBlock)]
    assert len(thinking) == 1
    assert thinking[0].thinking == "Plan"
    assert thinking[0].encrypted_content == "ENC_BLOB"
    assert thinking[0].signature_origin == "openai-chatgpt"


def test_anthropic_streaming_emits_signature_only_reasoning_block():
    transformer = AnthropicStreamingTransformer(
        model="gpt-6.3-astra",
        request_id="req_1",
        intercept_web_search=False,
    )
    emitted = transformer.transform(
        {
            "id": "c1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-6.3-astra",
            "encrypted_content": "ENC_ONLY",
            "signature_origin": "openai-chatgpt",
        }
    )
    text = transformer.transform(
        {
            "id": "c1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-6.3-astra",
            "choices": [{"index": 0, "delta": {"content": "Hi"}, "finish_reason": None}],
        }
    )
    finish = transformer.transform(
        {
            "id": "c1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-6.3-astra",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1},
        }
    )
    final = transformer.finalize()
    frames = _parse_sse("".join(part for part in (emitted, text, finish, final) if part))

    starts = [
        payload["content_block"]
        for event_type, payload in frames
        if event_type == "content_block_start"
    ]
    assert starts == [
        {"type": "thinking", "thinking": "", "signature": ""},
        {"type": "text", "text": "", "citations": None},
    ]
    deltas = [
        payload["delta"] for event_type, payload in frames if event_type == "content_block_delta"
    ]
    assert deltas[0]["type"] == "signature_delta"
    assert split_credential(deltas[0]["signature"]) == ("openai-chatgpt", "ENC_ONLY")
    assert deltas[1] == {"type": "text_delta", "text": "Hi"}
    accumulated = transformer.get_accumulated_output()
    assert [type(block).__name__ for block in accumulated] == ["ThinkingBlock", "TextBlock"]
    assert isinstance(accumulated[0], ThinkingBlock)
    assert accumulated[0].thinking == ""
    assert accumulated[0].encrypted_content == "ENC_ONLY"
    assert accumulated[0].signature_origin == "openai-chatgpt"


def test_responses_provider_serializer_drops_anthropic_internal_and_maps_signature():
    serializer = OpenAIResponsesProviderSerializer()
    request = InternalRequest(
        model="gpt-6.3-astra",
        conversation=ConversationContext(
            messages=[
                Message(role="user", content=[TextBlock(text="hi")]),
                Message(
                    role="assistant",
                    content=[
                        ThinkingBlock(
                            thinking="plan",
                            signature="OPENAI_BLOB",
                            signature_origin="openai",
                        ),
                        ThinkingBlock(
                            thinking="foreign",
                            signature="ANTHROPIC_SIG",
                            signature_origin="anthropic",
                        ),
                    ],
                ),
            ]
        ),
        extra={"_system_blocks": [{"type": "text", "text": "sys"}]},
    )

    body = serializer.build_provider_request(request)

    assert "_system_blocks" not in body
    reasoning = [item for item in body["input"] if item.get("type") == "reasoning"]
    assert reasoning[0]["encrypted_content"] == "OPENAI_BLOB"
    assert "encrypted_content" not in reasoning[1]
