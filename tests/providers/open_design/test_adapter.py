"""OpenDesign Router adapter: endpoint derivation and native passthrough."""

import pytest

from llm_proxy.providers.anthropic.client_headers import (
    capture_client_headers as capture_anthropic_headers,
)
from llm_proxy.providers.anthropic.client_headers import (
    clear_client_headers as clear_anthropic_headers,
)
from llm_proxy.providers.open_design import OpenDesignAdapter
from providers.helpers import make_request, raw_anthropic, raw_responses

BASE = "https://amr-link.open-design.ai/v1"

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
    "model": "gpt-6.3-astra",
    "status": "completed",
    "output": [
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "hi"}]}
    ],
    "usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
}


@pytest.fixture(autouse=True)
def _clean_headers():
    clear_anthropic_headers()
    yield
    clear_anthropic_headers()


class TestEndpoints:
    def test_all_three_protocols_hang_off_the_v1_base(self):
        adapter = OpenDesignAdapter(api_key="k")

        assert adapter._base_url == BASE
        assert adapter._anthropic_messages_url() == f"{BASE}/messages"
        assert adapter._responses_url() == f"{BASE}/responses"
        assert adapter._resolve_endpoint_url("chat_completion", adapter.CHAT_ENDPOINT) == (
            f"{BASE}/chat/completions"
        )
        assert adapter._models_url() == f"{BASE}/models"

    def test_relay_base_moves_every_endpoint(self):
        relay = "https://relay.example.com/v1"
        adapter = OpenDesignAdapter(api_key="k", base_url=relay)

        assert adapter._anthropic_messages_url() == f"{relay}/messages"
        assert adapter._responses_url() == f"{relay}/responses"
        assert adapter._resolve_endpoint_url("chat_completion", adapter.CHAT_ENDPOINT) == (
            f"{relay}/chat/completions"
        )


class TestNativePassthrough:
    async def test_anthropic_native_completion_uses_messages_route(
        self, mock_response_cls, make_mock_client
    ):
        adapter = OpenDesignAdapter(api_key="sk-test")
        client = make_mock_client(mock_response_cls(json_data=ANTHROPIC_UPSTREAM))
        raw = raw_anthropic(model="claude-opus-5-5")
        request = make_request(raw, model="claude-opus-5-5", protocol_name="anthropic")
        capture_anthropic_headers({"anthropic-version": "2023-06-01", "x-app": "claude-code"})
        adapter._http_client = client

        result = await adapter.chat_completion(request)

        call = client.post.call_args
        assert call.args[0] == f"{BASE}/messages"
        assert call.kwargs["headers"]["Authorization"] == "Bearer sk-test"
        assert call.kwargs["headers"]["x-app"] == "claude-code"
        assert call.kwargs["json"]["messages"] == raw["messages"]
        assert str(request.response_tier) == "native_passthrough"
        assert result.output == []

    async def test_openresponses_native_completion_uses_responses_route(
        self, mock_response_cls, make_mock_client
    ):
        adapter = OpenDesignAdapter(api_key="sk-test")
        client = make_mock_client(mock_response_cls(json_data=RESPONSES_UPSTREAM))
        raw = raw_responses(model="gpt-6.3-astra")
        request = make_request(raw, model="gpt-6.3-astra", protocol_name="openresponses")
        adapter._http_client = client

        result = await adapter.chat_completion(request)

        call = client.post.call_args
        assert call.args[0] == f"{BASE}/responses"
        assert call.kwargs["headers"]["Authorization"] == "Bearer sk-test"
        assert call.kwargs["json"]["input"] == raw["input"]
        assert str(request.response_tier) == "native_passthrough"
        assert result.output == []

    async def test_native_passthrough_can_be_disabled(self, mock_response_cls, make_mock_client):
        adapter = OpenDesignAdapter(api_key="sk-test", native_passthrough=False)

        assert adapter.supports_native_request("anthropic") is False
        assert adapter.supports_native_request("openresponses") is False
        assert adapter.supports_native_streaming("anthropic") is False
