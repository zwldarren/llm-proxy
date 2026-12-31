"""HTTP-level tests for Codex ``POST /v1/alpha/search`` and aliases."""

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from llm_proxy.api.dependencies import require_any_auth
from llm_proxy.api.middleware.api_key_auth import ApiKeyAuthMiddleware
from llm_proxy.api.middleware.model_restriction import ModelRestrictionMiddleware
from llm_proxy.api.routers.alpha_search import router as alpha_search_router
from llm_proxy.core.request_facts import facts_from_scope
from llm_proxy.web_search.alpha_search import ALPHA_SEARCH_PATHS
from llm_proxy.web_search.interceptor import WebSearchInterceptor
from llm_proxy.web_search.provider import (
    SearchResult,
    WebSearchProvider,
    WebSearchResponse,
    WebSearchToolConfig,
)


class _StubProvider(WebSearchProvider):
    name = "stub"

    async def search(
        self, query: str, config: WebSearchToolConfig | None = None, **kwargs: Any
    ) -> WebSearchResponse:
        return WebSearchResponse(
            results=[
                SearchResult(
                    url="https://example.com/result",
                    title="Example Result",
                    snippet=f"Matched {query}",
                )
            ],
            search_id="ws_stub",
        )

    async def close(self) -> None:
        return None


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    fake_config = MagicMock()
    fake_config.server_params.web_search = None
    fake_config_manager = MagicMock()
    fake_config_manager.get_config = AsyncMock(return_value=fake_config)
    app.state.config_manager = fake_config_manager
    app.dependency_overrides[require_any_auth] = lambda: None
    app.include_router(alpha_search_router)
    return TestClient(app)


@pytest.mark.parametrize("path", sorted(ALPHA_SEARCH_PATHS))
def test_alpha_search_all_aliases_return_codex_contract(client: TestClient, path: str) -> None:
    interceptor = WebSearchInterceptor(_StubProvider())
    with (
        patch(
            "llm_proxy.api.routers.alpha_search.ensure_web_search_interceptor",
            AsyncMock(return_value=interceptor),
        ),
        patch("llm_proxy.web_search.interceptor.record_web_search"),
    ):
        response = client.post(
            path,
            json={
                "id": "search-session",
                "model": "kimi-k3.2-flash",
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "find OpenAI news"}],
                    }
                ],
                "commands": {
                    "search_query": [{"q": "OpenAI news", "recency": 7, "domains": ["example.com"]}]
                },
                "settings": {
                    "user_location": {"type": "approximate", "country": "US"},
                    "search_context_size": "low",
                    "filters": {
                        "allowed_domains": ["example.com"],
                        "blocked_domains": ["spam.example"],
                    },
                    "allowed_callers": ["direct"],
                    "external_web_access": True,
                },
                "max_output_tokens": 2500,
            },
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["encrypted_output"] is None
    assert "Example Result" in body["output"]
    assert "https://example.com/result" in body["output"]
    assert body["results"][0]["type"] == "text_result"
    assert body["results"][0]["ref_id"] == "turn0search0"


def test_alpha_search_unconfigured_returns_200_with_output(client: TestClient) -> None:
    with patch(
        "llm_proxy.api.routers.alpha_search.ensure_web_search_interceptor",
        AsyncMock(return_value=None),
    ):
        response = client.post(
            "/v1/alpha/search",
            json={
                "id": "sess",
                "model": "kimi-k3.2-flash",
                "commands": {"search_query": [{"q": "hello"}]},
            },
        )

    assert response.status_code == 200
    assert "not enabled" in response.json()["output"].lower()


@pytest.mark.parametrize("path", sorted(ALPHA_SEARCH_PATHS))
def test_alpha_search_middleware_gates_cover_all_aliases(path: str) -> None:
    scope = {"type": "http", "method": "POST", "path": path}
    assert ApiKeyAuthMiddleware(app=MagicMock()).should_handle(scope) is True
    assert ModelRestrictionMiddleware(app=MagicMock()).should_handle(scope) is True


def test_alpha_search_model_restriction_rejects_disallowed_model() -> None:
    app = FastAPI()

    @app.post("/codex/v1/alpha/search")
    async def _echo():
        return {"output": "ok"}

    app.add_middleware(ModelRestrictionMiddleware)

    class _AllowlistMiddleware:
        def __init__(self, inner):
            self.inner = inner

        async def __call__(self, scope, receive, send):
            if scope["type"] == "http":
                facts = facts_from_scope(scope)
                facts.identity.api_key_name = "restricted-key"
                facts.identity.auth_method = "api_key"
                facts.allowed_models = ["allowed-model"]
            await self.inner(scope, receive, send)

    # Wrap outside ModelRestrictionMiddleware
    wrapped = _AllowlistMiddleware(app)
    with patch("llm_proxy.api.middleware.model_restriction.record_rejection"):
        client = TestClient(wrapped)
        res = client.post(
            "/codex/v1/alpha/search",
            json={"id": "s1", "model": "forbidden-model", "commands": {}},
        )
    assert res.status_code == 403
    assert res.json()["error"]["code"] == "model_not_allowed"
