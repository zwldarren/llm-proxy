"""Error envelopes follow the client protocol — including base_url aliases.

Errors on the Anthropic Messages path (canonical or alias) must use the
Anthropic envelope so Claude Code parses them natively; every other API path
uses the OpenAI envelope.
"""

import pytest
from starlette.requests import Request

from llm_proxy.api.middleware.exceptions import protocol_for_request


def _make_request(path: str) -> Request:
    scope = {
        "type": "http",
        "method": "POST",
        "path": path,
        "query_string": b"",
        "headers": [],
        "scheme": "http",
        "server": ("testserver", 80),
    }
    return Request(scope)


@pytest.mark.parametrize(
    "path",
    [
        "/v1/messages",
        "/messages",
        "/v1/v1/messages",
        "/v1/messages/count_tokens",
        "/messages/count_tokens",
        "/v1/v1/messages/count_tokens",
    ],
)
def test_anthropic_paths_use_anthropic_envelope(path: str) -> None:
    assert protocol_for_request(_make_request(path)) == "anthropic"


@pytest.mark.parametrize(
    "path",
    [
        "/v1/chat/completions",
        "/chat/completions",
        "/v1/v1/chat/completions",
        "/v1/responses",
        "/responses",
    ],
)
def test_other_api_paths_use_openai_envelope(path: str) -> None:
    assert protocol_for_request(_make_request(path)) == "openai"


def test_systemone_and_rerank_paths_use_their_own_envelopes() -> None:
    from llm_proxy.core.request_facts import facts_for

    typesafe_request = _make_request("/v1/systemone")
    assert protocol_for_request(typesafe_request) == "typesafe"
    facts_for(typesafe_request).provider_type = "openrouter"
    assert protocol_for_request(typesafe_request) == "openrouter_systemone"
    assert protocol_for_request(_make_request("/v1/rerank")) == "cohere"
    assert protocol_for_request(_make_request("/v1/decisions")) == "openai"
    assert protocol_for_request(_make_request("/v1/decisions")) == "openai"


def test_error_builder_emits_protocol_envelopes() -> None:
    from llm_proxy.api.error_responses import ErrorResponseBuilder
    from llm_proxy.core.exceptions import ProviderError

    error = ProviderError(
        message="question has no counterpart",
        error_type="invalid_request_error",
        status_code=400,
        code="invalid_request_error",
    )
    assert ErrorResponseBuilder().from_provider_error(error, protocol="typesafe") == {
        "detail": "question has no counterpart"
    }
    assert ErrorResponseBuilder().from_provider_error(error, protocol="cohere") == {
        "message": "question has no counterpart"
    }
    assert ErrorResponseBuilder().from_provider_error(error, protocol="openrouter_systemone") == {
        "error": {"code": 400, "message": "question has no counterpart"}
    }
