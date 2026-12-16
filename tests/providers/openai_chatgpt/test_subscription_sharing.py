"""Tests for ChatGPT subscription-sharing Responses body repairs."""

import copy

import orjson

from llm_proxy.providers.openai_chatgpt import OpenAIChatGPTAdapter
from llm_proxy.providers.openai_chatgpt.subscription_sharing import (
    repair_subscription_body,
)

_CIPHERTEXT = "gAAAAABrIhXe" + "A" * 64


def test_agent_message_plaintext_becomes_user_message():
    body = {
        "model": "gpt-6.3-astra",
        "input": [
            {
                "type": "agent_message",
                "id": "amsg_1",
                "author": "/root",
                "recipient": "/root/standards",
                "content": [
                    {
                        "type": "input_text",
                        "text": "Message Type: NEW_TASK\nTask name: /root/standards\n",
                    },
                    {"type": "encrypted_content", "encrypted_content": "Review the docs."},
                ],
                "internal_chat_message_metadata_passthrough": {"turn_id": "t1"},
            }
        ],
    }

    repaired = repair_subscription_body(body)

    assert repaired["input"] == [
        {
            "type": "message",
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": "Message Type: NEW_TASK\nTask name: /root/standards\n",
                },
                {"type": "input_text", "text": "Review the docs."},
            ],
        }
    ]
    assert "agent_message" not in orjson.dumps(repaired).decode("utf-8")


def test_agent_message_ciphertext_is_redacted():
    body = {
        "input": [
            {
                "type": "agent_message",
                "author": "/root",
                "recipient": "/root/spec",
                "content": [
                    {"type": "input_text", "text": "Message Type: NEW_TASK\n"},
                    {"type": "encrypted_content", "encrypted_content": _CIPHERTEXT},
                ],
            }
        ]
    }

    repaired = repair_subscription_body(body)

    item = repaired["input"][0]
    assert item["type"] == "message"
    assert item["role"] == "user"
    assert [part["type"] for part in item["content"]] == ["input_text", "input_text"]
    assert _CIPHERTEXT not in orjson.dumps(repaired).decode("utf-8")
    assert "encrypted inter-agent message omitted" in item["content"][1]["text"]


def test_message_content_is_sanitized():
    body = {
        "input": [
            {"type": "message", "role": "system", "content": "Be terse."},
            {
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "listen"},
                    {"type": "input_audio", "audio_data": "AAAA"},
                ],
            },
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "encrypted_content", "encrypted_content": "plain note"}],
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "previous reply"}],
            },
        ]
    }

    repaired = repair_subscription_body(body)

    assert repaired["input"][0] == {
        "type": "message",
        "role": "developer",
        "content": "Be terse.",
    }
    user_parts = repaired["input"][1]["content"]
    assert user_parts[0] == {"type": "input_text", "text": "listen"}
    assert user_parts[1]["type"] == "input_text"
    assert "input_audio omitted" in user_parts[1]["text"]
    assert repaired["input"][2]["content"] == [{"type": "input_text", "text": "plain note"}]
    assert repaired["input"][3]["content"] == [{"type": "output_text", "text": "previous reply"}]


def test_collaboration_message_schemas_are_decrypted_without_mutating_input():
    collaboration_tools = [
        {
            "type": "function",
            "name": "spawn_agent",
            "parameters": {
                "type": "object",
                "properties": {
                    "task_name": {"type": "string"},
                    "message": {
                        "type": "string",
                        "description": "Initial task.",
                        "encrypted": True,
                    },
                },
            },
        },
        {
            "type": "function",
            "name": "wait_agent",
            "parameters": {
                "type": "object",
                "properties": {"timeout_ms": {"type": "integer"}},
            },
        },
        {
            "type": "function",
            "name": "other_tool",
            "parameters": {
                "type": "object",
                "properties": {"message": {"type": "string", "encrypted": True}},
            },
        },
    ]
    body = {
        "input": [
            {
                "type": "additional_tools",
                "id": "at_1",
                "role": "developer",
                "tools": [
                    {
                        "type": "namespace",
                        "name": "collaboration",
                        "tools": collaboration_tools,
                    }
                ],
            }
        ],
        "tools": [
            {
                "type": "namespace",
                "name": "collaboration",
                "tools": [
                    {
                        "type": "function",
                        "name": "send_message",
                        "parameters": {
                            "type": "object",
                            "properties": {"message": {"type": "string", "encrypted": True}},
                        },
                    }
                ],
            }
        ],
    }
    original = copy.deepcopy(body)

    repaired = repair_subscription_body(body)

    assert body == original
    namespace = repaired["input"][0]["tools"][0]
    spawn = next(tool for tool in namespace["tools"] if tool["name"] == "spawn_agent")
    assert spawn["parameters"]["properties"]["message"] == {
        "type": "string",
        "description": "Initial task.",
    }
    other = next(tool for tool in namespace["tools"] if tool["name"] == "other_tool")
    assert other["parameters"]["properties"]["message"]["encrypted"] is True
    send = repaired["tools"][0]["tools"][0]
    assert "encrypted" not in send["parameters"]["properties"]["message"]


def test_configuration_update_preserves_reasoning_effort():
    body = {
        "input": [
            {"type": "configuration_update", "reasoning": {"effort": "high"}},
            {"type": "message", "role": "user", "content": "hi"},
        ],
        "reasoning": {"context": "all_turns"},
    }

    repaired = repair_subscription_body(body)

    assert repaired["input"] == [{"type": "message", "role": "user", "content": "hi"}]
    assert repaired["reasoning"] == {"context": "all_turns", "effort": "high"}

    existing = repair_subscription_body(
        {
            "input": [{"type": "configuration_update", "reasoning": {"effort": "high"}}],
            "reasoning": {"effort": "low"},
        }
    )
    assert existing["reasoning"] == {"effort": "low"}


def test_tool_search_items_and_hosted_tools_are_downgraded():
    body = {
        "tools": [
            {"type": "function", "name": "keep_me", "parameters": {"type": "object"}},
            {"type": "web_search"},
            {"type": "tool_search"},
            {"type": "image_generation"},
        ],
        "tool_choice": {"type": "image_generation"},
        "input": [
            {
                "type": "additional_tools",
                "role": "developer",
                "tools": [
                    {
                        "type": "namespace",
                        "name": "collaboration",
                        "tools": [
                            {
                                "type": "function",
                                "name": "spawn_agent",
                                "parameters": {
                                    "type": "object",
                                    "properties": {
                                        "message": {"type": "string", "encrypted": True}
                                    },
                                },
                            }
                        ],
                    },
                    {"type": "tool_search"},
                ],
            },
            {
                "type": "tool_search_call",
                "call_id": "ts_1",
                "execution": "sync",
                "arguments": {"query": "docs"},
            },
            {
                "type": "tool_search_output",
                "call_id": "ts_1",
                "status": "completed",
                "execution": "sync",
                "tools": [
                    {"type": "function", "name": "discovered", "parameters": {}},
                    {"type": "function", "name": "keep_me", "parameters": {}},
                    {"type": "image_generation"},
                ],
            },
        ],
    }

    repaired = repair_subscription_body(body)

    assert [tool["type"] for tool in repaired["tools"]] == ["function", "web_search"]
    assert repaired["tool_choice"] == "auto"
    additional = [item for item in repaired["input"] if item.get("type") == "additional_tools"]
    assert len(additional) == 2
    namespace = additional[0]["tools"][0]
    assert namespace["name"] == "collaboration"
    spawn = namespace["tools"][0]
    assert "encrypted" not in spawn["parameters"]["properties"]["message"]
    assert additional[1]["tools"] == [{"type": "function", "name": "discovered", "parameters": {}}]
    assert not any(
        item.get("type") in ("tool_search_call", "tool_search_output") for item in repaired["input"]
    )


def test_legacy_and_unsupported_input_items_are_mapped():
    body = {
        "input": [
            {
                "type": "local_shell_call",
                "id": "ls_1",
                "call_id": "call_ls_1",
                "action": {"type": "exec", "command": ["echo", "hi"]},
            },
            {"type": "local_shell_call_output", "call_id": "call_ls_1", "output": "hi\n"},
            {"type": "context_compaction", "encrypted_content": "ctx-blob"},
            {"type": "compaction_summary", "encrypted_content": "summary-blob"},
            {"type": "compaction", "encrypted_content": "compaction-blob"},
            {"type": "compaction_trigger"},
            {"type": "image_generation_call", "id": "img_1", "result": "xyz"},
            {"type": "unknown_future_item", "foo": "bar"},
        ]
    }

    repaired = repair_subscription_body(body)

    assert repaired["input"][0] == {
        "type": "function_call",
        "call_id": "call_ls_1",
        "name": "local_shell",
        "arguments": '{"type":"exec","command":["echo","hi"]}',
    }
    assert repaired["input"][1] == {
        "type": "function_call_output",
        "call_id": "call_ls_1",
        "output": "hi\n",
    }
    assert repaired["input"][2:] == [
        {"type": "compaction", "encrypted_content": "ctx-blob"},
        {"type": "compaction", "encrypted_content": "summary-blob"},
        {"type": "compaction", "encrypted_content": "compaction-blob"},
    ]


def test_tool_output_encrypted_and_media_parts_are_converted():
    body = {
        "input": [
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": [
                    {"type": "input_text", "text": "plain"},
                    {"type": "encrypted_content", "encrypted_content": _CIPHERTEXT},
                    {"type": "input_audio", "audio_data": "AAAA"},
                ],
            },
            {
                "type": "custom_tool_call_output",
                "call_id": "call_2",
                "output": [{"type": "encrypted_content", "encrypted_content": "decoded"}],
            },
        ]
    }

    repaired = repair_subscription_body(body)

    first = repaired["input"][0]["output"]
    assert first[0] == {"type": "input_text", "text": "plain"}
    assert "encrypted inter-agent message omitted" in first[1]["text"]
    assert "input_audio omitted" in first[2]["text"]
    assert repaired["input"][1]["output"] == [{"type": "input_text", "text": "decoded"}]


def test_unsupported_body_fields_tools_and_service_tier_are_filtered():
    body = {
        "model": "gpt-6.3-astra",
        "input": [{"role": "user", "content": "hi"}],
        "max_output_tokens": 100,
        "temperature": 0.5,
        "top_p": 0.9,
        "metadata": {"k": "v"},
        "user": "u1",
        "background": True,
        "background_options": {"mode": "x"},
        "conversation": "conv_1",
        "previous_response_id": "resp_1",
        "truncation": "auto",
        "prompt": {"id": "p"},
        "service_tier": "priority",
        "include": ["reasoning.encrypted_content", "output.encrypted_content"],
        "tools": [{"type": "function", "name": "ok", "parameters": {}}],
    }

    repaired = repair_subscription_body(body)

    for field in (
        "max_output_tokens",
        "temperature",
        "top_p",
        "metadata",
        "user",
        "background",
        "background_options",
        "conversation",
        "previous_response_id",
        "truncation",
        "prompt",
        "service_tier",
    ):
        assert field not in repaired
    assert repaired["include"] == ["reasoning.encrypted_content"]
    assert repaired["tools"] == [{"type": "function", "name": "ok", "parameters": {}}]

    only_default = repair_subscription_body({"model": "m", "service_tier": "default", "input": []})
    assert only_default["service_tier"] == "default"


def test_allowed_tools_choice_keeps_only_available_supported_references():
    body = {
        "tools": [
            {"type": "function", "name": "keep_me", "parameters": {}},
            {"type": "web_search"},
            {"type": "image_generation"},
        ],
        "tool_choice": {
            "type": "allowed_tools",
            "mode": "required",
            "tools": [
                {"type": "function", "name": "keep_me"},
                {"type": "function", "name": "missing"},
                {"type": "web_search"},
                {"type": "image_generation"},
            ],
        },
    }

    repaired = repair_subscription_body(body)

    assert repaired["tool_choice"] == {
        "type": "allowed_tools",
        "mode": "required",
        "tools": [
            {"type": "function", "name": "keep_me"},
            {"type": "web_search"},
        ],
    }
    assert repaired == repair_subscription_body(repaired)


def test_allowed_tools_choice_degrades_when_no_references_survive():
    repaired = repair_subscription_body(
        {
            "tools": [{"type": "image_generation"}],
            "tool_choice": {
                "type": "allowed_tools",
                "mode": "required",
                "tools": [{"type": "image_generation"}],
            },
        }
    )

    assert "tools" not in repaired
    assert repaired["tool_choice"] == "auto"


def test_required_choice_degrades_only_when_no_tools_remain():
    without_tools = repair_subscription_body(
        {"tools": [{"type": "image_generation"}], "tool_choice": "required"}
    )
    assert without_tools["tool_choice"] == "auto"

    with_additional_tools = repair_subscription_body(
        {
            "tools": [{"type": "image_generation"}],
            "tool_choice": "required",
            "input": [
                {
                    "type": "additional_tools",
                    "role": "developer",
                    "tools": [{"type": "function", "name": "discovered", "parameters": {}}],
                }
            ],
        }
    )
    assert with_additional_tools["tool_choice"] == "required"


def test_named_choice_must_reference_a_surviving_tool():
    repaired = repair_subscription_body(
        {
            "tools": [{"type": "function", "name": "keep_me", "parameters": {}}],
            "tool_choice": {"type": "function", "name": "missing"},
        }
    )

    assert repaired["tool_choice"] == "auto"


def test_adapter_hook_runs_repairs_and_is_idempotent():
    adapter = OpenAIChatGPTAdapter()
    body = {
        "model": "gpt-6.3-astra",
        "stream": False,
        "store": True,
        "max_output_tokens": 10,
        "text": {"type": "json_schema", "json_schema": {"name": "x"}},
        "input": [
            {
                "type": "additional_tools",
                "id": "at_1",
                "role": "developer",
                "tools": [
                    {
                        "type": "namespace",
                        "name": "collaboration",
                        "tools": [
                            {
                                "type": "function",
                                "name": "spawn_agent",
                                "parameters": {
                                    "type": "object",
                                    "properties": {
                                        "message": {"type": "string", "encrypted": True}
                                    },
                                },
                            }
                        ],
                    }
                ],
            },
            {
                "type": "agent_message",
                "id": "amsg_1",
                "author": "/root",
                "recipient": "/root/worker",
                "content": [
                    {"type": "input_text", "text": "header"},
                    {"type": "encrypted_content", "encrypted_content": _CIPHERTEXT},
                ],
            },
            {"id": "item_1", "type": "message", "role": "system", "content": "be brief"},
        ],
    }
    original = copy.deepcopy(body)

    repaired = adapter.native_body_hook(body)
    repaired_again = adapter.native_body_hook(repaired)

    assert body == original
    assert repaired == repaired_again
    assert repaired["stream"] is True
    assert repaired["store"] is False
    assert "max_output_tokens" not in repaired
    assert repaired["text"] == {"format": {"type": "json_schema", "json_schema": {"name": "x"}}}
    assert all("id" not in item for item in repaired["input"])
    assert repaired["input"][0]["tools"][0]["tools"][0]["parameters"]["properties"]["message"] == {
        "type": "string"
    }
    assert repaired["input"][1]["type"] == "message"
    assert repaired["input"][1]["role"] == "user"
    assert "gAAAAABrIhXe" not in orjson.dumps(repaired).decode("utf-8")
    assert repaired["input"][2]["role"] == "developer"


def test_reasoning_content_is_removed_for_openai_responses_schema():
    body = {
        "input": [
            {
                "type": "reasoning",
                "id": "rs_1",
                "summary": [{"type": "summary_text", "text": "plan"}],
                "content": [{"type": "reasoning_text", "text": "plan"}],
                "encrypted_content": "gAAAAABblob",
            },
            {
                "type": "reasoning",
                "summary": [],
                "content": [{"type": "reasoning_text", "text": "only content"}],
            },
            {"type": "reasoning", "encrypted_content": "blob"},
        ]
    }

    repaired = repair_subscription_body(body)

    first = repaired["input"][0]
    assert "content" not in first
    assert first["summary"] == [{"type": "summary_text", "text": "plan"}]
    assert first["encrypted_content"] == "gAAAAABblob"
    second = repaired["input"][1]
    assert "content" not in second
    assert second["summary"] == [{"type": "summary_text", "text": "only content"}]
    third = repaired["input"][2]
    assert "content" not in third
    assert third["summary"] == []


def test_pi_style_reasoning_survives_native_sanitize_then_adapter_hook():
    from llm_proxy.core.conversion import prepare_native_body
    from llm_proxy.models import ConversationContext, InternalRequest

    adapter = OpenAIChatGPTAdapter(provider_name="chatgpt")
    raw = {
        "model": "gpt-6.3-astra",
        "stream": True,
        "store": False,
        "input": [
            {"role": "user", "content": [{"type": "input_text", "text": "hi"}]},
            {
                "type": "reasoning",
                "id": "rs_02afedf2c8b2228f016b2221d8455487d0a086f6da7ce52d16",
                "summary": [{"type": "summary_text", "text": "Clearing recent subject ranges"}],
                "content": [],
                "encrypted_content": "gAAAAABblob",
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "ok"}],
            },
        ],
    }
    request = InternalRequest(
        model="gpt-6.3-astra",
        conversation=ConversationContext(messages=[]),
    )
    request._raw_protocol_data = raw
    request.metadata.protocol_name = "openresponses"

    native = prepare_native_body(adapter, request, stream=True)
    # sanitize_wire_body dual-carries reasoning plaintext into content; the
    # adapter's second hook invocation must remove it again for the OpenAI route.
    assert native["input"][1]["content"] == [
        {"type": "reasoning_text", "text": "Clearing recent subject ranges"}
    ]

    prepared = adapter._prepare_responses_body(
        native, model="gpt-6.3-astra", internal_request=request
    )

    reasoning = prepared["input"][1]
    assert "content" not in reasoning
    assert reasoning["summary"] == [
        {"type": "summary_text", "text": "Clearing recent subject ranges"}
    ]
    assert reasoning["encrypted_content"] == "gAAAAABblob"
    assert "id" not in reasoning
