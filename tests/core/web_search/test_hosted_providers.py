"""Tests for the Brave, Exa, and Firecrawl web search providers.

The per-provider table below carries only what is genuinely provider-specific —
the HTTP method, the endpoint under the base URL, and the success envelope. The
config class, the provider class, the default base URL and the numeric bounds
are read from ``WEB_SEARCH_PROVIDERS``, so a changed default or ceiling cannot
pass here while the admin catalog still advertises the old one.
"""

from collections.abc import Callable
from typing import Any, NamedTuple
from unittest.mock import MagicMock, patch

import httpx2
import pytest
from pydantic import BaseModel, ValidationError

from llm_proxy.api.schemas.server_config import (
    WebSearchProviderDetails,
    WebSearchProviderField,
)
from llm_proxy.config.types.web_search import WEB_SEARCH_PROVIDERS, WebSearchConfig
from llm_proxy.core.exceptions import WebSearchError
from llm_proxy.web_search import create_web_search_provider
from llm_proxy.web_search.provider import WebSearchProvider, WebSearchToolConfig


class _Case(NamedTuple):
    """How the shared provider tests reach one hosted provider's wire."""

    config_cls: type[BaseModel]
    provider_cls: type[WebSearchProvider]
    method: str
    endpoint: str
    envelope: Callable[[list[dict[str, Any]]], dict[str, Any]]


def _brave_envelope(results: list[dict[str, Any]]) -> dict[str, Any]:
    return {"web": {"results": results}}


def _exa_envelope(results: list[dict[str, Any]]) -> dict[str, Any]:
    return {"results": results}


def _firecrawl_envelope(results: list[dict[str, Any]]) -> dict[str, Any]:
    return {"success": True, "data": {"web": results}}


def _provider_class(name: str) -> type[WebSearchProvider]:
    definition = WEB_SEARCH_PROVIDERS[name]
    return type(definition.factory(definition.config_model(api_key="secret-key")))


_CASES: dict[str, _Case] = {
    name: _Case(
        config_cls=WEB_SEARCH_PROVIDERS[name].config_model,
        provider_cls=_provider_class(name),
        method=method,
        endpoint=endpoint,
        envelope=envelope,
    )
    for name, method, endpoint, envelope in (
        ("brave", "get", "/web/search", _brave_envelope),
        ("exa", "post", "/search", _exa_envelope),
        ("firecrawl", "post", "/search", _firecrawl_envelope),
    )
}


def _descriptor(name: str) -> dict[str, WebSearchProviderField]:
    """The admin catalog fields the model declares, keyed by field name."""
    details = WebSearchProviderDetails.from_definition(WEB_SEARCH_PROVIDERS[name])
    return {field.name: field for field in details.fields}


def _build(name: str, **overrides: Any) -> WebSearchProvider:
    return _CASES[name].provider_cls(_CASES[name].config_cls(api_key="secret-key", **overrides))


@pytest.fixture
def build_response(mock_response_cls):
    """Build the shared ``MockResponse`` double, optionally failing on ``.json()``."""

    def build(json_data: Any = None, *, json_error: Exception | None = None):
        response = mock_response_cls(json_data=json_data)
        if json_error is not None:
            response.json = MagicMock(side_effect=json_error)
        return response

    return build


@pytest.fixture
def execute(make_mock_client):
    """Run one provider search against a mocked ``AsyncSession``."""

    async def run(
        provider: WebSearchProvider,
        method: str,
        *,
        response=None,
        error: Exception | None = None,
        query: str = "test query",
        config: WebSearchToolConfig | None = None,
    ):
        client = make_mock_client()
        call = getattr(client, method)
        if error is not None:
            call.side_effect = error
        else:
            call.return_value = response

        with patch.object(provider, "_ensure_client") as ensure:
            ensure.return_value = client
            result = await provider.search(query, config)
        return result, client

    return run


@pytest.mark.parametrize("name", _CASES)
def test_factory_creates_hosted_provider(name):
    config = WebSearchConfig(
        enabled=True,
        provider=name,
        **{name: {"api_key": "secret-key"}},
    )

    provider = create_web_search_provider(config)

    case = _CASES[name]
    assert isinstance(config.provider_config, case.config_cls)
    assert isinstance(provider, case.provider_cls)
    assert provider.name == name


@pytest.mark.parametrize("name", _CASES)
def test_missing_api_key_is_not_configured(name):
    config = WebSearchConfig(
        enabled=True,
        provider=name,
        **{name: {"api_key": ""}},
    )

    assert config.is_configured is False
    assert create_web_search_provider(config) is None


@pytest.mark.parametrize("name", _CASES)
def test_blank_base_url_uses_hosted_default(name):
    hosted_default = _descriptor(name)["base_url"].default

    provider = _build(name, base_url="   ")

    assert provider._config.base_url == hosted_default
    assert provider._base_url == hosted_default


@pytest.mark.parametrize("name", _CASES)
def test_max_results_bounds(name):
    bounds = _descriptor(name)["max_results"]
    config_cls = _CASES[name].config_cls

    config_cls(api_key="secret-key", max_results=int(bounds.max))
    for invalid in (int(bounds.min) - 1, int(bounds.max) + 1):
        with pytest.raises(ValidationError):
            config_cls(api_key="secret-key", max_results=invalid)


async def test_brave_search_maps_results_and_request(build_response, execute):
    provider = _build("brave", max_results=2)
    payload = {
        "web": {
            "results": [
                {
                    "title": "Python",
                    "url": "https://docs.python.org/3/",
                    "description": "Python documentation",
                    "page_age": "2026-11-01T00:00:00Z",
                },
                {"title": "Ignored", "url": ""},
                {
                    "title": "Rust",
                    "url": "https://www.rust-lang.org/",
                    "description": "Rust language",
                },
            ]
        }
    }

    result, mock_client = await execute(provider, "get", response=build_response(payload))

    assert [item.url for item in result.results] == [
        "https://docs.python.org/3/",
        "https://www.rust-lang.org/",
    ]
    assert result.results[0].title == "Python"
    assert result.results[0].snippet == "Python documentation"
    assert result.results[0].page_age == "2026-11-01T00:00:00Z"
    assert result.results[0].source == "brave"
    assert result.usage == {"web_search_requests": 1}

    call = mock_client.get.call_args
    assert call.args[0] == _descriptor("brave")["base_url"].default + "/web/search"
    assert call.kwargs["params"] == {
        "q": "test query",
        "count": 2,
        "result_filter": "web",
        "text_decorations": False,
    }
    assert call.kwargs["headers"]["X-Subscription-Token"] == "secret-key"
    assert call.kwargs["timeout"] == _descriptor("brave")["timeout"].default


async def test_exa_search_maps_highlights_and_request(build_response, execute):
    provider = _build("exa", max_results=2)
    payload = {
        "results": [
            {
                "title": "Exa",
                "url": "https://exa.ai/",
                "highlights": ["First excerpt", "Second excerpt"],
                "publishedDate": "2026-10-01T12:00:00Z",
            },
            {
                "title": "Fallback",
                "url": "https://example.com/fallback",
                "summary": "Summary excerpt",
            },
        ]
    }

    result, mock_client = await execute(provider, "post", response=build_response(payload))

    assert [item.url for item in result.results] == [
        "https://exa.ai/",
        "https://example.com/fallback",
    ]
    assert result.results[0].snippet == "First excerpt\nSecond excerpt"
    assert result.results[0].page_age == "2026-10-01T12:00:00Z"
    assert result.results[1].snippet == "Summary excerpt"
    assert result.results[0].source == "exa"

    call = mock_client.post.call_args
    assert call.args[0] == _descriptor("exa")["base_url"].default + "/search"
    assert call.kwargs["json"] == {
        "query": "test query",
        "type": "auto",
        "numResults": 2,
        "contents": {"highlights": True},
    }
    assert call.kwargs["headers"]["x-api-key"] == "secret-key"


async def test_exa_full_content_prefers_page_text(build_response, execute):
    provider = _build("exa", include_content=True)
    payload = {
        "results": [
            {
                "title": "Page",
                "url": "https://example.com/page",
                "highlights": ["Highlight"],
                "text": "Full page text",
            }
        ]
    }

    result, mock_client = await execute(provider, "post", response=build_response(payload))

    assert result.results[0].snippet == "Full page text"
    assert mock_client.post.call_args.kwargs["json"]["contents"] == {
        "highlights": True,
        "text": True,
    }


async def test_firecrawl_search_maps_descriptions_without_scraping(build_response, execute):
    provider = _build("firecrawl", max_results=2)
    payload = {
        "success": True,
        "data": {
            "web": [
                {
                    "title": "Firecrawl",
                    "url": "https://firecrawl.dev/",
                    "description": "Search and scrape",
                    "markdown": "Unrequested body",
                }
            ]
        },
    }

    result, mock_client = await execute(provider, "post", response=build_response(payload))

    assert result.results[0].url == "https://firecrawl.dev/"
    assert result.results[0].snippet == "Search and scrape"
    assert result.results[0].page_age is None
    assert result.results[0].source == "firecrawl"

    call = mock_client.post.call_args
    assert call.args[0] == _descriptor("firecrawl")["base_url"].default + "/search"
    assert call.kwargs["json"] == {
        "query": "test query",
        "limit": 2,
        "sources": ["web"],
    }
    assert call.kwargs["headers"]["Authorization"] == "Bearer secret-key"


async def test_firecrawl_full_content_requests_and_prefers_markdown(build_response, execute):
    provider = _build("firecrawl", include_content=True)
    payload = {
        "success": True,
        "data": {
            "web": [
                {
                    "title": "Page",
                    "url": "https://example.com/page",
                    "description": "Description",
                    "markdown": "# Full page",
                }
            ]
        },
    }

    result, mock_client = await execute(provider, "post", response=build_response(payload))

    assert result.results[0].snippet == "# Full page"
    assert mock_client.post.call_args.kwargs["json"]["scrapeOptions"] == {
        "formats": [{"type": "markdown"}]
    }


@pytest.mark.parametrize("name", _CASES)
async def test_empty_results(name, build_response, execute):
    provider = _build(name)
    case = _CASES[name]

    result, _ = await execute(provider, case.method, response=build_response(case.envelope([])))

    assert result.results == []
    assert result.usage == {"web_search_requests": 1}


@pytest.mark.parametrize("name", _CASES)
async def test_domain_filtering_applies_to_all_hosted_providers(name, build_response, execute):
    provider = _build(name)
    case = _CASES[name]
    payload = case.envelope(
        [
            {
                "title": "Allowed",
                "url": "https://docs.python.org/3/",
                "description": "Allowed",
                "highlights": ["Allowed"],
            },
            {
                "title": "Blocked",
                "url": "https://spam.example/result",
                "description": "Blocked",
                "highlights": ["Blocked"],
            },
        ]
    )

    result, _ = await execute(
        provider,
        case.method,
        response=build_response(payload),
        config=WebSearchToolConfig(allowed_domains=["docs.python.org"]),
    )

    assert [item.url for item in result.results] == ["https://docs.python.org/3/"]


@pytest.mark.parametrize("name", _CASES)
async def test_empty_query_is_rejected(name):
    provider = _build(name)

    with pytest.raises(WebSearchError) as exc_info:
        await provider.search("   ")

    assert exc_info.value.code == "invalid_input"
    assert exc_info.value.provider_name == name


@pytest.mark.parametrize(
    ("name", "query"),
    [
        ("brave", "x" * 601),
        ("brave", "word " * 76),
        ("firecrawl", "x" * 501),
    ],
)
async def test_query_limits_are_rejected_before_upstream(name, query):
    provider = _build(name)

    with pytest.raises(WebSearchError) as exc_info:
        await provider.search(query)

    assert exc_info.value.code == "query_too_long"


@pytest.mark.parametrize(
    ("name", "status_code", "expected_code"),
    [
        ("brave", 401, "invalid_api_key"),
        ("brave", 422, "invalid_api_key"),
        ("brave", 429, "too_many_requests"),
        ("brave", 503, "unavailable"),
        ("exa", 401, "invalid_api_key"),
        ("exa", 429, "too_many_requests"),
        ("exa", 503, "unavailable"),
        ("firecrawl", 401, "invalid_api_key"),
        ("firecrawl", 429, "too_many_requests"),
        ("firecrawl", 503, "unavailable"),
    ],
)
async def test_http_errors_use_shared_search_codes(name, status_code, expected_code, execute):
    provider = _build(name)
    case = _CASES[name]
    response = MagicMock()
    response.status_code = status_code
    error = httpx2.HTTPStatusError("upstream error", request=MagicMock(), response=response)

    with pytest.raises(WebSearchError) as exc_info:
        await execute(provider, case.method, error=error)

    assert exc_info.value.code == expected_code
    assert exc_info.value.provider_name == name
    assert "secret-key" not in str(exc_info.value)


@pytest.mark.parametrize("name", _CASES)
async def test_timeout_maps_to_retryable_error(name, execute):
    provider = _build(name)

    with pytest.raises(WebSearchError) as exc_info:
        await execute(provider, _CASES[name].method, error=httpx2.TimeoutException("timeout"))

    assert exc_info.value.code == "too_many_requests"


@pytest.mark.parametrize("name", _CASES)
async def test_invalid_json_maps_to_unavailable(name, build_response, execute):
    provider = _build(name)

    with pytest.raises(WebSearchError) as exc_info:
        await execute(
            provider,
            _CASES[name].method,
            response=build_response(json_error=ValueError("not json")),
        )

    assert exc_info.value.code == "unavailable"


@pytest.mark.parametrize("name", _CASES)
async def test_invalid_response_shape_maps_to_unavailable(name, build_response, execute):
    provider = _build(name)

    with pytest.raises(WebSearchError) as exc_info:
        await execute(provider, _CASES[name].method, response=build_response([]))

    assert exc_info.value.code == "unavailable"


async def test_firecrawl_unsuccessful_response_maps_to_unavailable(build_response, execute):
    provider = _build("firecrawl")
    payload = {"success": False, "error": "search failed", "data": {"web": []}}

    with pytest.raises(WebSearchError) as exc_info:
        await execute(provider, "post", response=build_response(payload))

    assert exc_info.value.code == "unavailable"
