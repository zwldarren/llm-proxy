"""The Command Code adapter: model-list dialect dispatch, session header, fallback.

Each model's ``supported_endpoints`` decides which wire serves it, narrowed by the
client protocol. The tests pin the per-model table the adapter would load from
``/models`` and assert URL, body shape, headers and tier for each path, plus the
session header Command Code requires and the System One decision models.
"""

import pytest

from llm_proxy.core.exceptions import ProviderError, ValidationError
from llm_proxy.models import (
    AnthropicSpecificParams,
    GenerationParams,
    InternalDecisionRequest,
    InternalSystemOneRequest,
    OpenAISpecificParams,
)
from llm_proxy.providers.command_code import catalog as catalog_module
from llm_proxy.providers.command_code.adapter import CommandCodeAdapter
from llm_proxy.providers.opencode.dialect import Dialect
from llm_proxy.providers.session_headers import (
    capture_session_headers,
    clear_session_headers,
)
from providers.helpers import (
    chat_request,
    make_request,
    raw_anthropic,
    raw_responses,
)

BASE = "https://api.commandcode.ai/provider/v1"
CHAT_URL = f"{BASE}/chat/completions"
RESPONSES_URL = f"{BASE}/responses"
ANTHROPIC_URL = f"{BASE}/messages"
SYSTEMONE_URL = f"{BASE}/systemone"

DIALECTS: dict[str, frozenset[Dialect]] = {
    "claude-opus-5-5": frozenset({Dialect.ANTHROPIC}),
    "gpt-6-astra": frozenset({Dialect.CHAT, Dialect.RESPONSES}),
    "deepseek/deepseek-v4-flash": frozenset({Dialect.CHAT, Dialect.RESPONSES, Dialect.ANTHROPIC}),
    "z-ai/glm-5.3-flash": frozenset({Dialect.CHAT, Dialect.ANTHROPIC}),
    "deepseek/deepseek-v4-flash-fast": frozenset({Dialect.CHAT}),
}

ANTHROPIC_UPSTREAM = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-opus-5-5",
    "content": [{"type": "text", "text": "hi"}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 5, "output_tokens": 2},
}

RESPONSES_UPSTREAM = {
    "id": "resp_1",
    "object": "response",
    "model": "gpt-6-astra",
    "status": "completed",
    "output": [
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "hi"}]}
    ],
    "usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
}

CHAT_UPSTREAM = {
    "id": "chatcmpl-1",
    "model": "gpt-6-astra",
    "choices": [{"message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
}


@pytest.fixture(autouse=True)
def _clean_process_state():
    clear_session_headers()
    catalog_module.reset_cache_for_tests()
    yield
    clear_session_headers()
    catalog_module.reset_cache_for_tests()


def make_adapter(mock_response_cls, mock_client, *, dialects=None, **config) -> CommandCodeAdapter:
    """Adapter with the /models dialect table pinned and no transport fetch."""
    adapter = CommandCodeAdapter(api_key="sk-test", **config)
    adapter._http_client = mock_client
    adapter._model_table = DIALECTS if dialects is None else dialects
    return adapter


def protocol_request(model: str, protocol_name: str):
    """A parsed chat request carrying the client's protocol name."""
    request = chat_request(model)
    request.metadata.protocol_name = protocol_name
    return request


def post_url(adapter: CommandCodeAdapter) -> str:
    return adapter._http_client.post.call_args.args[0]


def post_headers(adapter: CommandCodeAdapter) -> dict[str, str]:
    return adapter._http_client.post.call_args.kwargs["headers"]


def post_body(adapter: CommandCodeAdapter) -> dict:
    return adapter._http_client.post.call_args.kwargs["json"]


class TestDeclaration:
    def test_registered(self):
        from llm_proxy.core.adapter import get_adapter, list_providers

        assert "command-code" in list_providers()
        assert isinstance(get_adapter("command-code", api_key="k"), CommandCodeAdapter)

    def test_branding(self):
        from llm_proxy.core.adapter import list_provider_types

        info = next(i for i in list_provider_types() if i.type == "command-code")
        assert info.name_en == "Command Code"
        assert info.name_zh == "Command Code"
        assert info.icon_id == "commandcode"
        assert info.icon_variant == "mono"

    def test_default_base_url(self):
        assert CommandCodeAdapter(api_key="k")._base_url == BASE

    def test_native_protocols(self):
        assert CommandCodeAdapter(api_key="k").native_protocols == frozenset(
            {"anthropic", "openresponses"}
        )

    def test_kill_switch_disables_every_native_protocol(self):
        gated = CommandCodeAdapter(api_key="k", native_passthrough=False)
        assert gated.supports_native_request("anthropic") is False
        assert gated.supports_native_request("openresponses") is False
        assert gated.supports_native_streaming("openai") is False

    def test_flat_dialect_urls(self):
        adapter = CommandCodeAdapter(api_key="k")

        assert adapter._dialect_url(Dialect.CHAT, "m", stream=False) == CHAT_URL
        assert adapter._responses_url("m") == RESPONSES_URL
        assert adapter._anthropic_messages_url("m") == ANTHROPIC_URL
        assert adapter._dialect_url(Dialect.SYSTEMONE, "m", stream=False) == SYSTEMONE_URL
        assert adapter._models_url() == f"{BASE}/models"

    def test_endpoint_base_urls_override_wins(self):
        adapter = CommandCodeAdapter(
            api_key="k",
            endpoint_base_urls={"chat_completion": "https://override.example.com/chat"},
        )

        assert adapter._dialect_url(Dialect.CHAT, "m", stream=False) == (
            "https://override.example.com/chat"
        )


class TestDialectDispatch:
    async def test_openai_client_open_model_rides_chat(self, mock_response_cls, make_mock_client):
        adapter = make_adapter(
            mock_response_cls, make_mock_client(mock_response_cls(json_data=CHAT_UPSTREAM))
        )

        await adapter.chat_completion(chat_request("gpt-6-astra"))

        assert post_url(adapter) == CHAT_URL
        headers = post_headers(adapter)
        assert headers["Authorization"] == "Bearer sk-test"
        assert "anthropic-version" not in headers
        assert "CommandCode-Session-Id" in headers
        assert post_body(adapter)["model"] == "gpt-6-astra"

    async def test_openai_client_claude_model_is_translated_to_messages(
        self, mock_response_cls, make_mock_client
    ):
        adapter = make_adapter(
            mock_response_cls, make_mock_client(mock_response_cls(json_data=ANTHROPIC_UPSTREAM))
        )

        await adapter.chat_completion(chat_request("claude-opus-5-5"))

        assert post_url(adapter) == ANTHROPIC_URL
        headers = post_headers(adapter)
        assert headers["Authorization"] == "Bearer sk-test"
        assert headers["anthropic-version"] == "2023-06-01"
        assert "CommandCode-Session-Id" in headers
        body = post_body(adapter)
        assert body["model"] == "claude-opus-5-5"
        assert "messages" in body and "max_tokens" in body

    async def test_openresponses_client_gpt_model_rides_responses(
        self, mock_response_cls, make_mock_client
    ):
        adapter = make_adapter(
            mock_response_cls, make_mock_client(mock_response_cls(json_data=RESPONSES_UPSTREAM))
        )

        await adapter.chat_completion(protocol_request("gpt-6-astra", "openresponses"))

        assert post_url(adapter) == RESPONSES_URL
        assert "input" in post_body(adapter)

    async def test_openresponses_client_chat_only_model_is_translated_to_chat(
        self, mock_response_cls, make_mock_client
    ):
        adapter = make_adapter(
            mock_response_cls, make_mock_client(mock_response_cls(json_data=CHAT_UPSTREAM))
        )

        await adapter.chat_completion(
            protocol_request("deepseek/deepseek-v4-flash-fast", "openresponses")
        )

        assert post_url(adapter) == CHAT_URL
        assert "messages" in post_body(adapter)

    async def test_anthropic_client_open_model_is_translated_to_chat(
        self, mock_response_cls, make_mock_client
    ):
        adapter = make_adapter(
            mock_response_cls, make_mock_client(mock_response_cls(json_data=CHAT_UPSTREAM))
        )
        request = make_request(
            raw_anthropic(model="gpt-6-astra"), model="gpt-6-astra", protocol_name="anthropic"
        )

        await adapter.chat_completion(request)

        assert post_url(adapter) == CHAT_URL
        assert "messages" in post_body(adapter)


class TestNativePassthrough:
    async def test_anthropic_client_claude_model(self, mock_response_cls, make_mock_client):
        adapter = make_adapter(
            mock_response_cls, make_mock_client(mock_response_cls(json_data=ANTHROPIC_UPSTREAM))
        )
        raw = raw_anthropic(model="claude-opus-5-5")
        request = make_request(raw, model="claude-opus-5-5", protocol_name="anthropic")

        result = await adapter.chat_completion(request)

        assert post_url(adapter) == ANTHROPIC_URL
        body = post_body(adapter)
        assert body["messages"] == raw["messages"]
        assert body["max_tokens"] == raw["max_tokens"]
        headers = post_headers(adapter)
        assert headers["Authorization"] == "Bearer sk-test"
        assert headers["anthropic-version"] == "2023-06-01"
        assert "CommandCode-Session-Id" in headers
        assert str(request.response_tier) == "native_passthrough"
        assert result.output == []
        assert result.provider_info["_raw_response_body"]["id"] == "msg_1"

    async def test_anthropic_client_model_with_messages_support_is_native(
        self, mock_response_cls, make_mock_client
    ):
        adapter = make_adapter(
            mock_response_cls, make_mock_client(mock_response_cls(json_data=ANTHROPIC_UPSTREAM))
        )
        raw = raw_anthropic(model="deepseek/deepseek-v4-flash")
        request = make_request(raw, model="deepseek/deepseek-v4-flash", protocol_name="anthropic")

        await adapter.chat_completion(request)

        assert post_url(adapter) == ANTHROPIC_URL
        assert str(request.response_tier) == "native_passthrough"

    async def test_openresponses_client_gpt_model(self, mock_response_cls, make_mock_client):
        adapter = make_adapter(
            mock_response_cls, make_mock_client(mock_response_cls(json_data=RESPONSES_UPSTREAM))
        )
        raw = raw_responses(model="gpt-6-astra")
        request = make_request(raw, model="gpt-6-astra", protocol_name="openresponses")

        result = await adapter.chat_completion(request)

        assert post_url(adapter) == RESPONSES_URL
        assert post_body(adapter)["input"] == raw["input"]
        assert str(request.response_tier) == "native_passthrough"
        assert result.output == []
        assert result.provider_info["_raw_response_body"]["id"] == "resp_1"

    async def test_anthropic_client_gpt_model_is_not_native(
        self, mock_response_cls, make_mock_client
    ):
        adapter = make_adapter(
            mock_response_cls, make_mock_client(mock_response_cls(json_data=CHAT_UPSTREAM))
        )
        request = make_request(
            raw_anthropic(model="gpt-6-astra"), model="gpt-6-astra", protocol_name="anthropic"
        )

        await adapter.chat_completion(request)

        assert post_url(adapter) == CHAT_URL
        assert str(request.response_tier) != "native_passthrough"


class TestSessionHeader:
    """Every chat request carries a stable CommandCode-Session-Id."""

    async def test_header_is_present_on_every_dialect(self, mock_response_cls, make_mock_client):
        for model, upstream in (
            ("gpt-6-astra", CHAT_UPSTREAM),
            ("gpt-6-astra", RESPONSES_UPSTREAM),
            ("claude-opus-5-5", ANTHROPIC_UPSTREAM),
        ):
            protocol = (
                "anthropic"
                if model == "claude-opus-5-5"
                else "openresponses"
                if upstream is RESPONSES_UPSTREAM
                else "openai"
            )
            adapter = make_adapter(
                mock_response_cls, make_mock_client(mock_response_cls(json_data=upstream))
            )
            request = (
                make_request(raw_anthropic(model=model), model=model, protocol_name="anthropic")
                if protocol == "anthropic"
                else protocol_request(model, protocol)
            )

            await adapter.chat_completion(request)

            assert post_headers(adapter)["CommandCode-Session-Id"]

    async def test_session_is_stable_across_turns(self, mock_response_cls, make_mock_client):
        client = make_mock_client(mock_response_cls(json_data=CHAT_UPSTREAM))

        first_adapter = make_adapter(mock_response_cls, client)
        await first_adapter.chat_completion(chat_request("gpt-6-astra"))
        first = post_headers(first_adapter)["CommandCode-Session-Id"]

        second_adapter = make_adapter(mock_response_cls, client)
        await second_adapter.chat_completion(chat_request("gpt-6-astra"))
        second = post_headers(second_adapter)["CommandCode-Session-Id"]

        assert first == second

    async def test_different_conversations_get_different_sessions(
        self, mock_response_cls, make_mock_client
    ):
        client = make_mock_client(mock_response_cls(json_data=CHAT_UPSTREAM))
        first_request = chat_request("gpt-6-astra")
        second_request = chat_request("gpt-6-astra")
        second_request.conversation.messages[0].content[0].text = "a different conversation"

        first_adapter = make_adapter(mock_response_cls, client)
        await first_adapter.chat_completion(first_request)
        first = post_headers(first_adapter)["CommandCode-Session-Id"]

        second_adapter = make_adapter(mock_response_cls, client)
        await second_adapter.chat_completion(second_request)
        second = post_headers(second_adapter)["CommandCode-Session-Id"]

        assert first != second

    async def test_client_commandcode_session_header_is_used(
        self, mock_response_cls, make_mock_client
    ):
        capture_session_headers({"commandcode-session-id": "cc-conversation-1"})
        adapter = make_adapter(
            mock_response_cls, make_mock_client(mock_response_cls(json_data=CHAT_UPSTREAM))
        )

        await adapter.chat_completion(chat_request("gpt-6-astra"))

        assert post_headers(adapter)["CommandCode-Session-Id"] == "cc-conversation-1"

    async def test_agent_session_header_is_translated(self, mock_response_cls, make_mock_client):
        capture_session_headers({"x-claude-code-session-id": "claude-session-1"})
        adapter = make_adapter(
            mock_response_cls, make_mock_client(mock_response_cls(json_data=CHAT_UPSTREAM))
        )

        await adapter.chat_completion(chat_request("gpt-6-astra"))

        assert post_headers(adapter)["CommandCode-Session-Id"] == "claude-session-1"

    async def test_commandcode_session_header_wins_over_other_agent_headers(
        self, mock_response_cls, make_mock_client
    ):
        capture_session_headers(
            {
                "commandcode-session-id": "cc-conversation-1",
                "x-opencode-session": "opencode-session-1",
            }
        )
        adapter = make_adapter(
            mock_response_cls, make_mock_client(mock_response_cls(json_data=CHAT_UPSTREAM))
        )

        await adapter.chat_completion(chat_request("gpt-6-astra"))

        assert post_headers(adapter)["CommandCode-Session-Id"] == "cc-conversation-1"

    @pytest.mark.parametrize("invalid", ["null", "undefined", ""])
    async def test_unset_literal_session_header_is_replaced(
        self, mock_response_cls, make_mock_client, invalid
    ):
        capture_session_headers({"commandcode-session-id": invalid})
        adapter = make_adapter(
            mock_response_cls, make_mock_client(mock_response_cls(json_data=CHAT_UPSTREAM))
        )

        await adapter.chat_completion(chat_request("gpt-6-astra"))

        session_id = post_headers(adapter)["CommandCode-Session-Id"]
        assert session_id and session_id != invalid

    async def test_streaming_chat_request_carries_the_session_header(
        self, mock_response_cls, make_mock_client
    ):
        from providers.helpers import MockStreamResponse

        frame = (
            b'data: {"id":"chatcmpl-1","model":"gpt-6-astra",'
            b'"choices":[{"delta":{"content":"hi"},"finish_reason":null}]}\n\n'
        )
        done = b"data: [DONE]\n\n"
        client = make_mock_client(MockStreamResponse([frame, done]))
        adapter = make_adapter(mock_response_cls, client)

        chunks = [
            chunk
            async for chunk in await adapter.stream_chat_completion(chat_request("gpt-6-astra"))
        ]

        assert chunks
        assert post_headers(adapter)["CommandCode-Session-Id"]

    async def test_prompt_cache_key_is_used_as_the_session(
        self, mock_response_cls, make_mock_client
    ):
        adapter = make_adapter(
            mock_response_cls, make_mock_client(mock_response_cls(json_data=CHAT_UPSTREAM))
        )
        request = chat_request(
            "gpt-6-astra",
            params=GenerationParams(openai=OpenAISpecificParams(prompt_cache_key="cache-key-1")),
        )

        await adapter.chat_completion(request)

        assert post_headers(adapter)["CommandCode-Session-Id"] == "cache-key-1"

    async def test_anthropic_metadata_session_is_used(self, mock_response_cls, make_mock_client):
        adapter = make_adapter(
            mock_response_cls, make_mock_client(mock_response_cls(json_data=CHAT_UPSTREAM))
        )
        request = chat_request(
            "gpt-6-astra",
            params=GenerationParams(
                anthropic=AnthropicSpecificParams(
                    metadata={"user_id": "user_1_account_2_session_ses_metadata"}
                )
            ),
        )

        await adapter.chat_completion(request)

        assert post_headers(adapter)["CommandCode-Session-Id"] == "ses_metadata"

    async def test_custom_session_header_wins_over_the_resolver(
        self, mock_response_cls, make_mock_client
    ):
        capture_session_headers({"commandcode-session-id": "cc-client"})
        adapter = make_adapter(
            mock_response_cls,
            make_mock_client(mock_response_cls(json_data=CHAT_UPSTREAM)),
            custom_headers={"CommandCode-Session-Id": "pinned-by-operator"},
        )

        await adapter.chat_completion(chat_request("gpt-6-astra"))

        assert post_headers(adapter)["CommandCode-Session-Id"] == "pinned-by-operator"

    async def test_empty_custom_header_is_an_explicit_override(
        self, mock_response_cls, make_mock_client
    ):
        adapter = make_adapter(
            mock_response_cls,
            make_mock_client(mock_response_cls(json_data=CHAT_UPSTREAM)),
            custom_headers={"commandcode-session-id": ""},
        )

        await adapter.chat_completion(chat_request("gpt-6-astra"))

        headers = post_headers(adapter)
        assert headers.get("commandcode-session-id") == ""
        assert "CommandCode-Session-Id" not in headers


class TestSystemOneModels:
    async def test_chat_request_for_a_jev_model_is_rejected(
        self, mock_response_cls, make_mock_client
    ):
        adapter = make_adapter(mock_response_cls, make_mock_client())

        with pytest.raises(ValidationError, match="systemone"):
            await adapter.chat_completion(chat_request("typesafe/jev"))
        adapter._http_client.post.assert_not_awaited()

    async def test_systemone_request_reaches_the_endpoint(
        self, mock_response_cls, make_mock_client
    ):
        adapter = make_adapter(
            mock_response_cls,
            make_mock_client(
                mock_response_cls(
                    json_data={
                        "model": "typesafe/jev",
                        "answers": {"urgent": {"type": "noul", "noul": 0.9}},
                        "usage": {"input_tokens": 2, "output_tokens": 1},
                    }
                )
            ),
        )
        request = InternalSystemOneRequest(
            model="typesafe/jev",
            state="payments failing",
            questions={"urgent": {"type": "noul", "instructions": "urgent?"}},
        )

        await adapter.systemone(request)

        assert post_url(adapter) == SYSTEMONE_URL
        headers = post_headers(adapter)
        assert headers["Authorization"] == "Bearer sk-test"
        # Decision models need no session id, so none is minted for them.
        assert "CommandCode-Session-Id" not in headers
        assert post_body(adapter)["model"] == "typesafe/jev"

    async def test_decisions_request_is_bridged_onto_the_same_route(
        self, mock_response_cls, make_mock_client
    ):
        adapter = make_adapter(
            mock_response_cls,
            make_mock_client(
                mock_response_cls(
                    json_data={
                        "model": "typesafe/jev",
                        "answers": {"urgent": {"type": "noul", "noul": 0.9}},
                        "usage": {"input_tokens": 2, "output_tokens": 1},
                    }
                )
            ),
        )
        request = InternalDecisionRequest(
            model="typesafe/jev",
            input="payments failing",
            questions=[{"type": "predicate", "name": "urgent", "instructions": "urgent?"}],
        )

        result = await adapter.decisions(request)

        assert post_url(adapter) == SYSTEMONE_URL
        assert post_body(adapter)["questions"] == {
            "urgent": {"type": "noul", "instructions": "urgent?"}
        }
        assert result.answers == [{"type": "predicate", "probability": 0.9, "name": "urgent"}]


class TestDialectFallback:
    async def test_falls_back_to_messages_when_chat_is_rejected(
        self, mock_response_cls, make_mock_client
    ):
        rejection = mock_response_cls(
            status_code=400,
            text_data=(
                '{"error":{"type":"invalid_request_error",'
                '"message":"model is not supported on this endpoint"}}'
            ),
        )
        client = make_mock_client([rejection, mock_response_cls(json_data=ANTHROPIC_UPSTREAM)])
        adapter = make_adapter(mock_response_cls, client)

        result = await adapter.chat_completion(chat_request("gpt-6-astra"))

        urls = [call.args[0] for call in client.post.call_args_list]
        assert urls == [CHAT_URL, ANTHROPIC_URL]
        assert result.usage.input_tokens == 5

    async def test_exhausted_chain_skips_google_and_raises_the_first_error(
        self, mock_response_cls, make_mock_client
    ):
        def rejection(message: str):
            return mock_response_cls(
                status_code=400,
                text_data=(f'{{"error":{{"type":"invalid_request_error","message":"{message}"}}'),
            )

        client = make_mock_client(
            [
                rejection("model a is not supported on this endpoint"),
                rejection("model b is not supported on this endpoint"),
                rejection("model c is not supported on this endpoint"),
            ]
        )
        adapter = make_adapter(mock_response_cls, client)

        with pytest.raises(ProviderError) as exc_info:
            await adapter.chat_completion(chat_request("gpt-6-astra"))

        urls = [call.args[0] for call in client.post.call_args_list]
        assert urls == [CHAT_URL, ANTHROPIC_URL, RESPONSES_URL]
        assert "model a" in exc_info.value.message


class TestWireResolution:
    async def test_resolution_records_the_request_fact(self, mock_response_cls, make_mock_client):
        adapter = make_adapter(mock_response_cls, make_mock_client())
        request = protocol_request("gpt-6-astra", "openresponses")

        await adapter.resolve_provider_wire(request)

        assert request.provider_dialect == "responses"

    async def test_resolution_narrows_by_protocol(self, mock_response_cls, make_mock_client):
        adapter = make_adapter(mock_response_cls, make_mock_client())
        request = protocol_request("deepseek/deepseek-v4-flash", "anthropic")

        await adapter.resolve_provider_wire(request)

        assert request.provider_dialect == "anthropic"

    async def test_an_unknown_model_stays_unresolved(self, mock_response_cls, make_mock_client):
        adapter = make_adapter(mock_response_cls, make_mock_client())
        request = chat_request("unknown-model")

        await adapter.resolve_provider_wire(request)

        assert request.provider_dialect is None

    def test_an_unresolved_model_vetoes_native_streaming(self, mock_response_cls, make_mock_client):
        adapter = make_adapter(mock_response_cls, make_mock_client())
        request = chat_request("unknown-model")

        assert adapter.native_streaming_veto(request) is True

    def test_a_resolved_chat_model_keeps_the_chat_fast_path(
        self, mock_response_cls, make_mock_client
    ):
        adapter = make_adapter(mock_response_cls, make_mock_client())
        request = chat_request("gpt-6-astra")

        assert adapter.native_streaming_veto(request) is False

    async def test_the_recorded_fact_is_what_the_sync_reads_return(
        self, mock_response_cls, make_mock_client
    ):
        adapter = make_adapter(mock_response_cls, make_mock_client())
        request = protocol_request("deepseek/deepseek-v4-flash", "anthropic")

        await adapter.resolve_provider_wire(request)

        assert request.provider_dialect == "anthropic"
        assert adapter._dialect_for_request(request) is Dialect.ANTHROPIC


class TestModelsEndpoint:
    async def test_list_models_uses_the_provider_models_endpoint(
        self, mock_response_cls, make_mock_client
    ):
        adapter = CommandCodeAdapter(api_key="sk-test")
        client = make_mock_client(
            mock_response_cls(
                json_data={
                    "object": "list",
                    "data": [
                        {
                            "id": "gpt-6-astra",
                            "name": "GPT-6 Astra",
                            "context_length": 1050000,
                            "owned_by": "command-code",
                            "supported_endpoints": ["/chat/completions", "/responses"],
                        }
                    ],
                }
            )
        )
        adapter._http_client = client

        models = await adapter.list_models()

        assert [m.id for m in models] == ["gpt-6-astra"]
        assert models[0].name == "GPT-6 Astra"
        assert models[0].context_length == 1050000
        # The models.dev catalog is not consulted for this provider.
        assert client.request.await_count == 1
