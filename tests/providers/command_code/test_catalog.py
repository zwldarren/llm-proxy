"""Command Code model-list parsing, dialect selection and cache behavior."""

import asyncio

import pytest

import llm_proxy.providers.command_code.catalog as catalog
from llm_proxy.providers.command_code.catalog import dialect_for_model, parse_models
from llm_proxy.providers.opencode.dialect import Dialect

MODELS_URL = "https://api.commandcode.ai/provider/v1/models"


@pytest.fixture(autouse=True)
def _fresh_cache():
    catalog.reset_cache_for_tests()
    yield
    catalog.reset_cache_for_tests()


def _payload() -> dict:
    return {
        "object": "list",
        "data": [
            {
                "id": "claude-opus-5-5",
                "name": "Claude Opus 5.5",
                "supported_endpoints": ["/messages"],
            },
            {
                "id": "gpt-6-astra",
                "supported_endpoints": ["/chat/completions", "/responses"],
            },
            {
                "id": "deepseek/deepseek-v4-flash",
                "supported_endpoints": ["/chat/completions", "/responses", "/messages"],
            },
            {"id": "no-endpoints", "supported_endpoints": []},
            {"id": "unknown-only", "supported_endpoints": ["/embeddings"]},
            {"id": "missing-endpoints"},
        ],
    }


class TestParseModels:
    def test_supported_endpoints_become_dialect_sets(self):
        table = parse_models(_payload())

        assert table["claude-opus-5-5"] == frozenset({Dialect.ANTHROPIC})
        assert table["gpt-6-astra"] == frozenset({Dialect.CHAT, Dialect.RESPONSES})
        assert table["deepseek/deepseek-v4-flash"] == frozenset(
            {Dialect.CHAT, Dialect.RESPONSES, Dialect.ANTHROPIC}
        )
        # Entries without a usable endpoint list are not model rows.
        assert set(table) == {
            "claude-opus-5-5",
            "gpt-6-astra",
            "deepseek/deepseek-v4-flash",
        }

    @pytest.mark.parametrize(
        "payload",
        [[], {}, {"data": "nope"}, {"data": [{"id": "m", "supported_endpoints": []}]}],
        ids=("not-an-object", "no-data", "non-list-data", "no-usable-endpoint"),
    )
    def test_a_payload_without_usable_rows_raises(self, payload):
        with pytest.raises(ValueError):
            parse_models(payload)


class TestDialectForModel:
    def test_protocol_preference_wins_when_supported(self):
        table = parse_models(_payload())

        assert dialect_for_model(table, "gpt-6-astra", "openai") is Dialect.CHAT
        assert dialect_for_model(table, "gpt-6-astra", "openresponses") is Dialect.RESPONSES
        assert (
            dialect_for_model(table, "deepseek/deepseek-v4-flash", "anthropic") is Dialect.ANTHROPIC
        )

    def test_unserved_protocol_falls_back_to_the_most_universal_wire(self):
        table = parse_models(_payload())

        # Claude only speaks Messages: an OpenAI Chat client is translated onto it.
        assert dialect_for_model(table, "claude-opus-5-5", "openai") is Dialect.ANTHROPIC
        # Messages-capable open model reached by an Anthropic client stays native.
        assert dialect_for_model(table, "deepseek/deepseek-v4-flash", "openai") is Dialect.CHAT

    def test_chat_only_model_serves_a_responses_client_via_chat(self):
        table = {"chat-only": frozenset({Dialect.CHAT})}

        assert dialect_for_model(table, "chat-only", "openresponses") is Dialect.CHAT

    def test_unknown_model_is_unresolved(self):
        table = parse_models(_payload())

        assert dialect_for_model(table, "nope", "openai") is None
        assert dialect_for_model(table, None, "openai") is None
        assert dialect_for_model({}, "gpt-6-astra", "openai") is None

    def test_systemone_models_resolve_without_a_models_row(self):
        assert dialect_for_model({}, "typesafe/jev", "openai") is Dialect.SYSTEMONE
        assert dialect_for_model({}, "typesafe/jev-1.14.0", "anthropic") is Dialect.SYSTEMONE


class TestCache:
    async def test_load_fetches_once_and_caches(self, mock_response_cls, make_mock_client):
        client = make_mock_client(mock_response_cls(json_data=_payload()))

        first = await catalog.load_catalog(client, url=MODELS_URL)
        second = await catalog.load_catalog(client, url=MODELS_URL)

        assert first == second
        assert client.request.await_count == 1
        assert catalog.peek(MODELS_URL)["claude-opus-5-5"] == frozenset({Dialect.ANTHROPIC})

    async def test_fetch_failure_negatively_caches(self, mock_response_cls, make_mock_client):
        client = make_mock_client(mock_response_cls(status_code=500, text_data="boom"))

        assert await catalog.load_catalog(client, url=MODELS_URL) == {}
        assert await catalog.load_catalog(client, url=MODELS_URL) == {}
        assert client.request.await_count == 1

    async def test_single_flight_shares_one_fetch(self, mock_response_cls, make_mock_client):
        client = make_mock_client(mock_response_cls(json_data=_payload()))

        results = await asyncio.gather(
            catalog.load_catalog(client, url=MODELS_URL),
            catalog.load_catalog(client, url=MODELS_URL),
            catalog.load_catalog(client, url=MODELS_URL),
        )

        assert client.request.await_count == 1
        assert all(result == results[0] for result in results)

    def test_cold_and_stale_caches_are_empty(self):
        assert catalog.peek(MODELS_URL) == {}
        catalog._cache[MODELS_URL] = (
            catalog.time.monotonic() - catalog._POSITIVE_TTL_SECONDS - 1,
            {},
        )
        assert catalog.peek(MODELS_URL) == {}
