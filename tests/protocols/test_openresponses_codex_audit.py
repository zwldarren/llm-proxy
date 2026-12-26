"""Regression tests for the OpenResponses/Codex audit findings (report 02)."""

import json
from unittest.mock import MagicMock

import pytest

from llm_proxy.core import reasoning_cache
from llm_proxy.core.processing.stages.previous_response import PreviousResponseResolutionStage
from llm_proxy.models import (
    AudioBlock,
    ConversationContext,
    ImageBlock,
    InternalRequest,
    InternalResponse,
    Message,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from llm_proxy.models.types import AudioSource, ImageSource
from llm_proxy.protocols.openresponses.handler import (
    clear_format_context,
    client_requested_store,
    ensure_input_item_ids,
    set_format_context,
)
from llm_proxy.protocols.openresponses.input_tokens import _estimate_input_tokens
from llm_proxy.protocols.openresponses.replay import replay_stored_response
from llm_proxy.protocols.openresponses.schemas import InputTokensRequest, ResponsesRequest
from llm_proxy.protocols.openresponses.serializer import (
    OpenResponsesProtocolSerializer,
    conversation_to_input_items,
)
from llm_proxy.protocols.openresponses.streaming import OpenResponsesStreamingTransformer
from llm_proxy.providers.components.error_translator import ErrorTranslator
from llm_proxy.providers.openai_chatgpt.adapter import OpenAIChatGPTAdapter
from llm_proxy.providers.openai_chatgpt.subscription_sharing import repair_subscription_body
from llm_proxy.serialization.anthropic.streaming_converter import AnthropicChunkConverter
from llm_proxy.serialization.context import BuildContext
from llm_proxy.serialization.format_context import FormatContext
from llm_proxy.serialization.openai.serializer import OpenAIResponsesProviderSerializer
from llm_proxy.serialization.openai.streaming_converter import OpenAIResponsesChunkConverter

SERIALIZER = OpenResponsesProtocolSerializer()
OPENAI_SERIALIZER = OpenAIResponsesProviderSerializer()


def _parse(raw: dict) -> InternalRequest:
    request = SERIALIZER.parse_request(raw)
    request.metadata.protocol_name = "openresponses"
    request._raw_protocol_data = raw
    return request


def _openai_ctx(**kwargs) -> BuildContext:
    return BuildContext(
        provider_name="openai",
        provider_type="openai",
        target_endpoint="responses",
        supported_content_blocks=OPENAI_SERIALIZER.supported_content_blocks,
        **kwargs,
    )


def _events(stream: str) -> list[dict]:
    return [json.loads(line[6:]) for line in stream.splitlines() if line.startswith("data: {")]


def _drive_chat(transformer, chunks: list[dict]) -> list[dict]:
    out = ""
    for chunk in chunks:
        out += transformer.transform(chunk) or ""
    out += transformer.finalize()
    return _events(out)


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


class TestChatGPTSubscriptionAudit:
    def test_oai01_string_input_normalized_and_idempotent(self):
        for value, expected in (("hi", "hi"), ("", "")):
            repaired = repair_subscription_body({"model": "g", "input": value})
            assert repaired["input"] == [{"type": "message", "role": "user", "content": expected}]
            assert repair_subscription_body(repaired) == repaired
        array = [{"type": "message", "role": "user", "content": "hi"}]
        assert repair_subscription_body({"model": "g", "input": array})["input"] == array

    def test_oai28_unsupported_fields_are_omitted(self):
        repaired = repair_subscription_body(
            {
                "model": "g",
                "input": "hi",
                "temperature": 0.5,
                "top_logprobs": 2,
                "prompt_cache_retention": "24h",
                "moderation": {},
                "multi_agent": {},
            }
        )
        for key in ("top_logprobs", "prompt_cache_retention", "moderation", "multi_agent"):
            assert key not in repaired

    def test_oai03_upstream_response_id_not_accepted(self):
        adapter = OpenAIChatGPTAdapter()
        assert (
            adapter.accepts_upstream_response_id(
                InternalRequest(model="g", conversation=ConversationContext())
            )
            is False
        )

    @pytest.mark.asyncio
    async def test_oai03_local_store_uses_client_intent(self):
        request = _parse({"model": "g", "input": "hi", "store": True})
        assert client_requested_store(request, {"store": False}) is True
        off = _parse({"model": "g", "input": "hi", "store": False})
        assert client_requested_store(off, {"store": True}) is False

        class Store:
            def __init__(self):
                self.stored = []

            async def store(self, key, rid, body):
                self.stored.append((key, rid, body))

        transformer = OpenResponsesStreamingTransformer(model="g", request_id="r")
        transformer.state.final_response_payload = {
            "id": "r",
            "store": False,
            "status": "completed",
            "output": [],
        }
        store = Store()
        event_context = MagicMock(api_key_name="k")
        await transformer.finalize_persistence(request, store, event_context)
        assert len(store.stored) == 1

    @pytest.mark.asyncio
    async def test_oai03_missing_history_raises_previous_response_not_found(self):
        adapter = OpenAIChatGPTAdapter()
        request = _parse({"model": "g", "previous_response_id": "resp_missing", "input": "next"})
        with pytest.raises(Exception) as exc_info:
            await PreviousResponseResolutionStage().process(
                MagicMock(adapter=adapter, unified_request=request),
                MagicMock(response_store=None),
            )
        assert getattr(exc_info.value, "code", None) == "previous_response_not_found"


class TestSchemaAndToolAudit:
    def test_oai02_json_schema_name_and_strict_semantics(self):
        for strict in (None, False, True):
            fmt = {
                "type": "json_schema",
                "name": "z",
                "schema": {"type": "object"},
            }
            if strict is not None:
                fmt["strict"] = strict
            raw = {"model": "g", "input": "ok", "text": {"format": fmt}}
            request = _parse(raw)
            body = OPENAI_SERIALIZER.build_provider_request(request, _openai_ctx())
            sent = body["text"]["format"]
            assert sent["schema"] == {"type": "object"}
            assert "schema_" not in sent
            if strict is None:
                assert "strict" not in sent
            else:
                assert sent["strict"] is strict

    def test_oai09_http_tool_controls_and_strict_preserved(self):
        raw = {
            "model": "g",
            "input": "hi",
            "tools": [
                {
                    "type": "function",
                    "name": "f",
                    "parameters": {"type": "object"},
                    "allowed_callers": ["programmatic"],
                    "defer_loading": True,
                    "output_schema": {"type": "string"},
                    "async": True,
                    "strict": False,
                }
            ],
        }
        body = OPENAI_SERIALIZER.build_provider_request(_parse(raw), _openai_ctx())
        tool = body["tools"][0]
        assert tool["allowed_callers"] == ["programmatic"]
        assert tool["defer_loading"] is True
        assert tool["async"] is True
        assert tool["output_schema"] == {"type": "string"}
        assert tool["strict"] is False

        omitted = _parse(
            {
                "model": "g",
                "input": "hi",
                "tools": [{"type": "function", "name": "f", "parameters": {"type": "object"}}],
            }
        )
        body_omitted = OPENAI_SERIALIZER.build_provider_request(omitted, _openai_ctx())
        assert "strict" not in body_omitted["tools"][0]

    def test_oai10_namespace_preserved_and_flattened_consistently(self):
        raw = {
            "model": "g",
            "input": [
                {
                    "type": "function_call",
                    "id": "fc_a",
                    "call_id": "call_a",
                    "name": "f",
                    "namespace": "crm",
                    "arguments": "{}",
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_a",
                    "output": "ok",
                },
            ],
            "tools": [
                {
                    "type": "namespace",
                    "name": "crm",
                    "tools": [{"type": "function", "name": "f", "parameters": {}}],
                }
            ],
        }
        raw_dump = ResponsesRequest.model_validate(raw).model_dump(exclude_none=True)
        assert raw_dump["input"][0]["namespace"] == "crm"
        request = _parse(raw)
        body = OPENAI_SERIALIZER.build_provider_request(
            request, _openai_ctx(namespace_map=request._namespace_map)
        )
        assert body["tools"][0]["name"] == "crm__f"
        assert body["input"][0]["name"] == "crm__f"

    def test_oai11_custom_output_and_stream_call_preserved(self):
        raw = {
            "model": "g",
            "input": [
                {"type": "custom_tool_call", "call_id": "c", "name": "patch", "input": "raw"},
                {"type": "custom_tool_call_output", "call_id": "c", "output": "ok"},
            ],
        }
        items = conversation_to_input_items(_parse(raw).conversation)
        assert [item["type"] for item in items] == [
            "custom_tool_call",
            "custom_tool_call_output",
        ]
        events = _drive_responses(
            [
                {
                    "type": "response.output_item.added",
                    "item": {
                        "id": "ctc_1",
                        "type": "custom_tool_call",
                        "call_id": "c",
                        "name": "patch",
                        "input": "",
                    },
                },
                {
                    "type": "response.custom_tool_call_input.delta",
                    "item_id": "ctc_1",
                    "delta": "abc",
                },
                {
                    "type": "response.custom_tool_call_input.done",
                    "item_id": "ctc_1",
                    "input": "abc",
                },
                {
                    "type": "response.output_item.done",
                    "item": {
                        "id": "ctc_1",
                        "type": "custom_tool_call",
                        "call_id": "c",
                        "name": "patch",
                        "input": "abc",
                    },
                },
                {"type": "response.completed", "response": {"status": "completed", "output": []}},
            ]
        )
        custom = events[-1]["response"]["output"][0]
        assert custom["type"] == "custom_tool_call"
        assert custom["call_id"] == "c"
        assert custom["input"] == "abc"

    def test_oai12_tool_search_dedicated_items_and_tool_definition(self):
        raw = {
            "model": "g",
            "input": [
                {
                    "type": "tool_search_call",
                    "id": "ts_a",
                    "call_id": "call_a",
                    "execution": "client",
                    "arguments": {"q": "f"},
                    "status": "completed",
                },
                {
                    "type": "tool_search_output",
                    "id": "tso_a",
                    "call_id": "call_a",
                    "execution": "client",
                    "status": "completed",
                    "tools": [],
                },
            ],
            "tools": [{"type": "tool_search", "execution": "client"}],
        }
        request = _parse(raw)
        body = OPENAI_SERIALIZER.build_provider_request(request, _openai_ctx())
        assert body["tools"] == [{"type": "tool_search", "execution": "client"}]
        assert body["input"][0]["type"] == "tool_search_call"
        assert body["input"][0]["id"] == "ts_a"
        assert body["input"][0]["call_id"] == "call_a"
        assert body["input"][0]["arguments"] == {"q": "f"}
        assert body["input"][1]["type"] == "tool_search_output"
        assert body["input"][1]["tools"] == []

        parsed = OPENAI_SERIALIZER.parse_provider_response(
            {"id": "r", "status": "completed", "output": body["input"]}, model="g"
        )
        out = SERIALIZER.format_response(parsed, FormatContext(store=True))["output"]
        assert out[0]["type"] == "tool_search_call"
        assert out[0]["id"] == "ts_a"
        assert out[0]["call_id"] == "call_a"
        assert out[0]["execution"] == "client"
        assert out[0]["arguments"] == {"q": "f"}
        assert out[1]["type"] == "tool_search_output"
        assert out[1]["tools"] == []

    def test_oai13_final_arguments_and_big_integers(self):
        converter = OpenAIResponsesChunkConverter(model="g", request_id="r")
        converter.convert_chunk(
            {
                "event_type": "response.output_item.added",
                "item": {
                    "id": "fc_a",
                    "type": "function_call",
                    "call_id": "call_a",
                    "name": "f",
                    "arguments": "",
                },
            }
        )
        chunk = converter.convert_chunk(
            {
                "event_type": "response.function_call_arguments.done",
                "item_id": "fc_a",
                "arguments": "{}",
            }
        )
        assert chunk["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"] == "{}"

        raw = '{"n": 18446744073709551617}'
        request = _parse(
            {
                "model": "g",
                "input": [
                    {
                        "type": "function_call",
                        "call_id": "call_a",
                        "name": "f",
                        "arguments": raw,
                    }
                ],
            }
        )
        body = OPENAI_SERIALIZER.build_provider_request(request, _openai_ctx())
        assert body["input"][0]["arguments"] == raw


class TestOrderingAndContextAudit:
    def test_oai08_previous_instructions_not_inherited(self):
        stored = {
            "id": "r1",
            "instructions": "old",
            "input": [{"type": "message", "role": "user", "content": "first"}],
            "output": [],
        }
        request = _parse({"model": "g", "input": "latest"})
        replay_stored_response(stored, request.conversation, None, request)
        body = OPENAI_SERIALIZER.build_provider_request(request, _openai_ctx())
        assert not any(
            item.get("role") == "system" for item in body["input"] if item["type"] == "message"
        )

    def test_oai14_order_and_block_order_preserved(self):
        stored = {
            "id": "r1",
            "input": [{"type": "message", "role": "user", "content": "first"}],
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "ok"}],
                }
            ],
        }
        request = _parse(
            {
                "model": "g",
                "input": [
                    {"type": "message", "role": "system", "content": "latest"},
                    {"type": "message", "role": "user", "content": "second"},
                ],
            }
        )
        replay_stored_response(stored, request.conversation, None, request)
        body = OPENAI_SERIALIZER.build_provider_request(request, _openai_ctx())
        assert [(item["type"], item.get("role")) for item in body["input"]] == [
            ("message", "user"),
            ("message", "assistant"),
            ("message", "system"),
            ("message", "user"),
        ]
        # function_call followed by assistant message keeps that order on materialize
        request = _parse(
            {
                "model": "g",
                "input": [
                    {"type": "function_call", "call_id": "c", "name": "f", "arguments": "{}"},
                    {
                        "type": "message",
                        "role": "assistant",
                        "phase": "commentary",
                        "content": "after",
                    },
                ],
            }
        )
        items = conversation_to_input_items(request.conversation)
        assert [item["type"] for item in items] == ["function_call", "message"]

    def test_oai15_empty_tool_output_survives(self):
        raw = {
            "model": "g",
            "input": [
                {"type": "message", "role": "user", "content": "one"},
                {"type": "function_call", "call_id": "c", "name": "f", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c", "output": ""},
                {"type": "message", "role": "assistant", "content": "ok"},
                {"type": "message", "role": "user", "content": "next"},
            ],
        }
        items = conversation_to_input_items(_parse(raw).conversation)
        assert any(
            item["type"] == "function_call_output"
            and item["call_id"] == "c"
            and item["output"] == ""
            for item in items
        )

    def test_oai16_phase_kept_separate_and_provider_to_client(self):
        request = _parse(
            {
                "model": "g",
                "input": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "phase": "commentary",
                        "content": "a",
                    },
                    {"type": "message", "role": "assistant", "content": "b"},
                ],
            }
        )
        assistant = [m for m in request.conversation.messages if m.role == "assistant"]
        assert len(assistant) == 2
        assert assistant[0].phase == "commentary"

        parsed = OPENAI_SERIALIZER.parse_provider_response(
            {
                "id": "r",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "phase": "commentary",
                        "content": [{"type": "output_text", "text": "foo"}],
                    },
                    {
                        "type": "function_call",
                        "call_id": "c",
                        "name": "f",
                        "arguments": "{}",
                    },
                ],
            },
            model="g",
        )
        out = SERIALIZER.format_response(parsed, FormatContext(store=True))["output"]
        assert out[0]["phase"] == "commentary"
        assert out[1]["type"] == "function_call"

    def test_oai17_reasoning_content_and_summary_stay_distinct(self):
        raw = {
            "model": "g",
            "input": [
                {
                    "type": "reasoning",
                    "id": "rs_a",
                    "content": [{"type": "reasoning_text", "text": "R"}],
                    "summary": [{"type": "summary_text", "text": "S"}],
                }
            ],
        }
        request = _parse(raw)
        stored = conversation_to_input_items(request.conversation)
        assert stored[0]["content"] == [{"type": "reasoning_text", "text": "R"}]
        assert stored[0]["summary"] == [{"type": "summary_text", "text": "S"}]
        body = OPENAI_SERIALIZER.build_provider_request(request, _openai_ctx())
        assert body["input"][0]["summary"] == [{"type": "summary_text", "text": "S"}]
        assert body["input"][0]["content"] == [{"type": "reasoning_text", "text": "R"}]


class TestStreamingAudit:
    def test_oai04_failed_and_incomplete_reason_preserved(self):
        failed = _drive_responses(
            [
                {"type": "response.output_text.delta", "delta": "partial"},
                {
                    "type": "response.failed",
                    "response": {
                        "status": "failed",
                        "error": {"code": "server_error", "message": "bad"},
                    },
                },
            ]
        )[-1]
        assert failed["type"] == "response.failed"
        assert failed["response"]["status"] == "failed"
        assert failed["response"]["error"]["code"] == "server_error"
        assert failed["response"]["error"]["message"] == "bad"

        incomplete = _drive_responses(
            [
                {
                    "type": "response.incomplete",
                    "response": {
                        "status": "incomplete",
                        "incomplete_details": {"reason": "content_filter"},
                        "output": [],
                    },
                }
            ]
        )[-1]
        assert incomplete["type"] == "response.incomplete"
        assert incomplete["response"]["incomplete_details"]["reason"] == "content_filter"

    def test_oai05_done_ciphertext_wins_over_added(self):
        reasoning = {
            "id": "rs_a",
            "type": "reasoning",
            "summary": [],
            "encrypted_content": "final",
        }
        out = _drive_responses(
            [
                {
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": dict(reasoning, encrypted_content="early"),
                },
                {
                    "type": "response.reasoning_summary_text.delta",
                    "item_id": "rs_a",
                    "delta": "sum",
                },
                {
                    "type": "response.output_item.done",
                    "output_index": 0,
                    "item": reasoning,
                },
                {
                    "type": "response.completed",
                    "response": {"status": "completed", "output": [reasoning]},
                },
            ]
        )[-1]
        assert out["response"]["output"][0]["encrypted_content"] == "final"

    def test_oai29_encrypted_only_and_empty_thinking_survive(self):
        reasoning = {
            "id": "rs_a",
            "type": "reasoning",
            "summary": [],
            "encrypted_content": "final",
        }
        out = _drive_responses(
            [
                {"type": "response.output_item.done", "output_index": 0, "item": reasoning},
                {
                    "type": "response.completed",
                    "response": {"status": "completed", "output": [reasoning]},
                },
            ]
        )[-1]
        assert out["response"]["output"][0]["encrypted_content"] == "final"
        assert out["response"]["output"][0]["summary"] == []

        # Anthropic empty thinking + signature only.
        converter = AnthropicChunkConverter(model="claude-x", request_id="req_1")
        transformer = OpenResponsesStreamingTransformer(model="claude-x")
        stream = ""
        for event in [
            {
                "type": "message_start",
                "message": {"id": "m1", "model": "claude-x", "usage": {"input_tokens": 5}},
            },
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "thinking", "thinking": ""},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "signature_delta", "signature": "sig"},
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
                "delta": {"type": "text_delta", "text": "hi"},
            },
            {"type": "content_block_stop", "index": 1},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {"output_tokens": 3},
            },
            {"type": "message_stop"},
        ]:
            chunk = converter.convert_chunk(event)
            if chunk is not None:
                stream += transformer.transform(chunk) or ""
        stream += transformer.finalize()
        final = _events(stream)[-1]["response"]["output"]
        assert final[0]["type"] == "reasoning"
        assert final[0]["encrypted_content"] == "sig"
        assert final[0]["summary"] == []

    def test_oai19_native_error_continues_sequence_and_id(self):
        transformer = OpenResponsesStreamingTransformer(model="g", request_id="local")
        transformer.observe_native_frame(
            'event: response.created\ndata: {"type":"response.created","sequence_number":0,'
            '"response":{"id":"resp_A","status":"in_progress"}}\n\n'
        )
        transformer.observe_native_frame(
            'event: response.output_text.delta\ndata: {"type":"response.output_text.delta",'
            '"sequence_number":5,"delta":"x"}\n\n'
        )
        events = _events("".join(transformer.error_frames(RuntimeError("x"))))
        assert [event["sequence_number"] for event in events] == [6, 7]
        assert events[1]["response"]["id"] == "resp_A"

    def test_oai20_21_22_wire_shapes(self):
        refusal = _drive_chat(
            OpenResponsesStreamingTransformer(model="g", request_id="r"),
            [
                {"choices": [{"index": 0, "delta": {"refusal": "no"}, "finish_reason": None}]},
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            ],
        )
        done = next(e for e in refusal if e["type"] == "response.output_item.done")
        assert done["item"]["content"] == [{"type": "refusal", "refusal": "no"}]

        reasoning = _drive_chat(
            OpenResponsesStreamingTransformer(model="g", request_id="r"),
            [
                {
                    "choices": [
                        {"index": 0, "delta": {"reasoning_content": "sum"}, "finish_reason": None}
                    ]
                },
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            ],
        )
        types = [event["type"] for event in reasoning]
        assert "response.reasoning_summary_text.done" in types
        assert "response.reasoning_summary_part.done" in types
        assert "response.content_part.done" not in types

        annotation = {
            "type": "file_citation",
            "file_id": "file-1",
            "filename": "x.txt",
            "index": 0,
        }
        ann = _drive_chat(
            OpenResponsesStreamingTransformer(model="g", request_id="r"),
            [
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"annotations": [annotation]},
                            "finish_reason": None,
                        }
                    ]
                },
                {"choices": [{"index": 0, "delta": {"content": "X"}, "finish_reason": None}]},
                {"choices": [{"index": 0, "delta": {"refusal": "no"}, "finish_reason": None}]},
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            ],
        )
        types = [event["type"] for event in ann]
        assert types.index("response.content_part.added") < types.index(
            "response.output_text.annotation.added"
        )
        assert ann[-1]["response"]["output"][0]["content"][0]["annotations"] == [annotation]

    def test_oai27_eof_without_terminal_fails(self):
        events = _drive_chat(
            OpenResponsesStreamingTransformer(model="g", request_id="r"),
            [{"choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": None}]}],
        )
        assert events[-1]["type"] == "response.failed"

    def test_oai30_web_search_continuation_sequence_and_snapshot(self):
        transformer = OpenResponsesStreamingTransformer(model="g", request_id="resp_1")

        def chunk(delta, finish=None):
            return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

        emitted = transformer.transform(chunk({"content": "before"})) or ""
        emitted += (
            transformer.transform(
                chunk(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "c",
                                "function": {"name": "web_search", "arguments": '{"query":"q"}'},
                            }
                        ]
                    }
                )
            )
            or ""
        )
        emitted += transformer.transform(chunk({}, "tool_calls")) or ""
        emitted += transformer.web_search_result_block(1, "c", [], query="q")
        continuation = OpenResponsesStreamingTransformer.continuation(
            "g",
            transformer.response_id,
            transformer.continuation_start_index(1, 3),
        )
        continuation.adopt_continuation_state(transformer)
        emitted += continuation.transform(chunk({"content": "after"})) or ""
        emitted += continuation.transform(chunk({}, "stop")) or ""
        emitted += continuation.finalize()
        events = _events(emitted)
        sequences = [event["sequence_number"] for event in events]
        assert sequences == sorted(sequences)
        assert len(sequences) == len(set(sequences))
        output = events[-1]["response"]["output"]
        assert [item["type"] for item in output] == [
            "message",
            "web_search_call",
            "message",
        ]
        assert output[0]["content"][0]["text"] == "before"
        assert output[2]["content"][0]["text"] == "after"


class TestRoundTripAndInputsAudit:
    def test_oai06_gemini_signature_origin_round_trip(self):
        conversation = ConversationContext(
            messages=[
                Message(
                    role="assistant",
                    content=[
                        ToolUseBlock(
                            id="call_t",
                            name="f",
                            input={},
                            extra={"thought_signature": "sig"},
                            thought_signature_origin="gemini",
                        )
                    ],
                ),
                Message(
                    role="tool",
                    content=[ToolResultBlock(tool_use_id="call_t", content="ok")],
                ),
            ]
        )
        items = conversation_to_input_items(conversation)
        assert items[0]["thought_signature"].startswith("llmp1.gemini.")
        response = SERIALIZER.format_response(
            InternalResponse(
                id="r",
                model="g",
                output=[
                    ToolUseBlock(
                        id="call_t",
                        name="f",
                        input={},
                        extra={"thought_signature": "sig"},
                        thought_signature_origin="gemini",
                    )
                ],
            ),
            FormatContext(store=True),
        )
        reparsed = SERIALIZER.parse_request(
            {
                "model": "gemini-3-pro-preview",
                "input": [response["output"][0]],
            }
        )
        block = reparsed.conversation.messages[0].content[0]
        assert block.thought_signature == "sig"
        assert block.thought_signature_origin == "gemini"

    def test_oai07_tenant_cache_isolation(self):
        reasoning_cache.clear()
        try:
            reasoning_cache.store("r1", "call_1", "secret", tenant="tenant-a")
            assert reasoning_cache.get("call_1", tenant="tenant-a") == "secret"
            assert reasoning_cache.get("call_1", tenant="tenant-b") is None
            assert reasoning_cache.get("call_1") is None
        finally:
            reasoning_cache.clear()

    def test_oai18_error_param_preserved(self):
        error = ErrorTranslator().parse_error_response(
            400,
            {
                "error": {
                    "type": "invalid_request_error",
                    "message": "bad",
                    "code": "subscription_sharing_unsupported_capability",
                    "param": "top_logprobs",
                }
            },
        )
        assert error.param == "top_logprobs"
        assert error.code == "subscription_sharing_unsupported_capability"
        converter = OpenAIResponsesChunkConverter(model="g", request_id="r")
        chunk = converter.convert_chunk(
            {
                "event_type": "error",
                "type": "error",
                "sequence_number": 1,
                "message": "bad",
                "param": "p",
                "code": "x",
            }
        )
        assert chunk["error"]["code"] == "x"
        assert chunk["error"]["param"] == "p"
        assert chunk["error"]["message"] == "bad"

    def test_oai23_public_responses_keeps_tool_audio(self):
        request = InternalRequest(
            model="g",
            conversation=ConversationContext(
                messages=[
                    Message(
                        role="assistant",
                        content=[ToolUseBlock(id="call_a", name="f", input={})],
                    ),
                    Message(
                        role="tool",
                        content=[
                            ToolResultBlock(
                                tool_use_id="call_a",
                                content=[
                                    TextBlock(text="hi"),
                                    ImageBlock(
                                        source=ImageSource(
                                            type="file_id", data="file-x", media_type=None
                                        ),
                                        detail="high",
                                    ),
                                    AudioBlock(
                                        source=AudioSource(
                                            type="file_id", data="file-b", media_type=None
                                        ),
                                        extra={
                                            "format": {"type": "audio/pcm", "sample_rate": 16000}
                                        },
                                    ),
                                ],
                            )
                        ],
                    ),
                ]
            ),
            tools=[],
        )
        body = OPENAI_SERIALIZER.build_provider_request(request, _openai_ctx())
        output = next(item for item in body["input"] if item["type"] == "function_call_output")[
            "output"
        ]
        assert output[-1] == {
            "type": "input_audio",
            "file_id": "file-b",
            "format": {"type": "audio/pcm", "sample_rate": 16000},
        }

    def test_oai24_input_item_ids_stable_for_cursor(self):
        items = ensure_input_item_ids(
            [
                {"type": "message", "role": "user", "content": "q"},
                {"type": "message", "role": "assistant", "content": "a"},
            ]
        )
        assert all(isinstance(item["id"], str) and item["id"] for item in items)
        assert ensure_input_item_ids(items) == items

    def test_oai25_structured_input_tokens_estimate(self):
        structured = _estimate_input_tokens(
            InputTokensRequest(
                model="g",
                input=[
                    {
                        "role": "user",
                        "content": [{"type": "input_text", "text": "hello world"}],
                    }
                ],
            )
        )
        plain = _estimate_input_tokens(InputTokensRequest(model="g", input="hello world"))
        assert structured == plain > 0
