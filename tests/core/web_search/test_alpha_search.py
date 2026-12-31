"""Tests for Codex ``/v1/alpha/search`` engine (``web.run``)."""

import time
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from llm_proxy.core.context import RequestUserContext
from llm_proxy.core.exceptions import ValidationError, WebSearchError
from llm_proxy.web_search.alpha_search import (
    AlphaSearchRequest,
    AlphaSearchSessionCache,
    PageSnapshot,
    SearchCommands,
    SearchFilters,
    SearchQuery,
    SearchSettings,
    execute_alpha_search,
    fetch_page,
)
from llm_proxy.web_search.interceptor import WebSearchInterceptor
from llm_proxy.web_search.provider import (
    SearchResult,
    WebSearchProvider,
    WebSearchResponse,
    WebSearchToolConfig,
    is_url_allowed,
)


class _FakeSearchProvider(WebSearchProvider):
    name = "fake"

    def __init__(self, results: list[SearchResult] | None = None, exc: Exception | None = None):
        self.results = results or []
        self.exc = exc
        self.calls: list[tuple[str, WebSearchToolConfig | None]] = []

    async def search(
        self, query: str, config: WebSearchToolConfig | None = None, **kwargs: Any
    ) -> WebSearchResponse:
        self.calls.append((query, config))
        if self.exc is not None:
            raise self.exc
        return WebSearchResponse(results=self.results, search_id="ws_test")

    async def close(self) -> None:
        return None


def _user() -> RequestUserContext:
    return RequestUserContext(api_key_name="test-key", auth_method="api_key")


def _sample_page(url: str = "https://docs.python.org/3/") -> PageSnapshot:
    return PageSnapshot(
        url=url,
        title="Python Docs",
        lines=[
            "Welcome to Python 3 documentation.",
            "See Tutorial [link 1] for beginners.",
            "Install packages using pip install.",
            "Line four context.",
        ],
        links={1: ("Tutorial", "https://docs.python.org/3/tutorial/")},
        fetched_at=time.monotonic(),
    )


@pytest.mark.asyncio
async def test_search_query_formats_refs_results_and_logs() -> None:
    provider = _FakeSearchProvider(
        results=[
            SearchResult(
                url="https://platform.openai.com/docs",
                title="OpenAI Docs",
                snippet="API reference.",
                page_age="2026-12-01",
            ),
            SearchResult(
                url="https://blocked.example/page",
                title="Blocked",
                snippet="Should be dropped.",
            ),
            SearchResult(
                url="https://platform.openai.com/docs",
                title="Duplicate",
                snippet="Should be deduplicated.",
            ),
        ]
    )
    interceptor = WebSearchInterceptor(provider)
    cache = AlphaSearchSessionCache()
    request = AlphaSearchRequest(
        id="sess-1",
        model="kimi-k3.2-flash",
        commands=SearchCommands(
            search_query=[SearchQuery(q="openai responses", recency=7, domains=["openai.com"])]
        ),
        settings=SearchSettings(
            filters=SearchFilters(blocked_domains=["blocked.example"]),
            user_location={"type": "approximate", "country": "US", "city": "San Francisco"},
            search_context_size="high",
            external_web_access=True,
        ),
    )

    with patch("llm_proxy.web_search.interceptor.record_web_search") as mock_log:
        response = await execute_alpha_search(
            request,
            interceptor=interceptor,
            user=_user(),
            owner="test-key",
            cache=cache,
        )

    assert "turn0search0" in response.output
    assert "OpenAI Docs" in response.output
    assert "https://platform.openai.com/docs" in response.output
    assert "Blocked" not in response.output
    assert response.results == [
        {
            "type": "text_result",
            "ref_id": "turn0search0",
            "url": "https://platform.openai.com/docs",
            "title": "OpenAI Docs",
            "snippet": "API reference.",
            "pub_date": "2026-12-01",
        }
    ]
    assert cache.resolve_ref("test-key", "sess-1", "turn0search0") == (
        "https://platform.openai.com/docs"
    )
    assert len(provider.calls) == 1
    sent_query, sent_cfg = provider.calls[0]
    assert sent_query == "openai responses"
    assert sent_cfg is not None
    assert sent_cfg.recency == 7
    assert sent_cfg.allowed_domains == ["openai.com"]
    assert sent_cfg.blocked_domains == ["blocked.example"]
    assert sent_cfg.user_location == {"country": "US", "city": "San Francisco"}
    assert sent_cfg.search_context_size == "high"
    mock_log.assert_called_once()


@pytest.mark.asyncio
async def test_subdomain_domain_intersection_preserves_narrower_subdomain() -> None:
    provider = _FakeSearchProvider(
        results=[
            SearchResult(
                url="https://docs.openai.com/guide",
                title="Docs",
                snippet="Allowed subdomain.",
            ),
            SearchResult(
                url="https://api.openai.com/other",
                title="Other",
                snippet="Disallowed sibling.",
            ),
        ]
    )
    interceptor = WebSearchInterceptor(provider)
    request = AlphaSearchRequest(
        id="sess-sub",
        model="kimi-k3.2-flash",
        commands=SearchCommands(search_query=[SearchQuery(q="guide", domains=["docs.openai.com"])]),
        settings=SearchSettings(
            filters=SearchFilters(allowed_domains=["openai.com"]),
        ),
    )

    response = await execute_alpha_search(
        request, interceptor=interceptor, user=_user(), owner="test-key"
    )

    assert "https://docs.openai.com/guide" in response.output
    assert "api.openai.com" not in response.output
    assert provider.calls[0][1] is not None
    assert provider.calls[0][1].allowed_domains == ["docs.openai.com"]


@pytest.mark.asyncio
async def test_open_find_click_flow_uses_session_cache() -> None:
    provider = _FakeSearchProvider(
        results=[
            SearchResult(
                url="https://docs.python.org/3/",
                title="Python Docs",
                snippet="Docs home.",
            )
        ]
    )
    interceptor = WebSearchInterceptor(provider)
    cache = AlphaSearchSessionCache()
    fetched_urls: list[str] = []

    async def fake_fetcher(url: str) -> PageSnapshot:
        fetched_urls.append(url)
        if url.endswith("/tutorial/"):
            return PageSnapshot(
                url=url,
                title="Python Tutorial",
                lines=["Start learning Python."],
                links={},
                fetched_at=time.monotonic(),
            )
        return _sample_page(url)

    # 1. Search registers turn0search0
    await execute_alpha_search(
        AlphaSearchRequest(
            id="s1",
            model="kimi-k3.2-flash",
            commands=SearchCommands(search_query=[SearchQuery(q="python docs")]),
        ),
        interceptor=interceptor,
        user=_user(),
        owner="k1",
        cache=cache,
        page_fetcher=fake_fetcher,
    )

    # 2. Open by ref_id
    open_resp = await execute_alpha_search(
        AlphaSearchRequest(
            id="s1",
            model="kimi-k3.2-flash",
            commands={"open": [{"ref_id": "turn0search0", "lineno": 1}]},
        ),
        interceptor=interceptor,
        user=_user(),
        owner="k1",
        cache=cache,
        page_fetcher=fake_fetcher,
    )
    assert "L1: Welcome to Python 3 documentation." in open_resp.output
    assert "[link 1]" in open_resp.output

    # 3. Find reuses cached page without refetching
    find_resp = await execute_alpha_search(
        AlphaSearchRequest(
            id="s1",
            model="kimi-k3.2-flash",
            commands={"find": [{"ref_id": "turn0search0", "pattern": "pip install"}]},
        ),
        interceptor=interceptor,
        user=_user(),
        owner="k1",
        cache=cache,
        page_fetcher=fake_fetcher,
    )
    assert ">L3: Install packages using pip install." in find_resp.output
    assert fetched_urls == ["https://docs.python.org/3/"]

    # 4. Click follows numbered link 1
    click_resp = await execute_alpha_search(
        AlphaSearchRequest(
            id="s1",
            model="kimi-k3.2-flash",
            commands={"click": [{"ref_id": "turn0search0", "id": 1}]},
        ),
        interceptor=interceptor,
        user=_user(),
        owner="k1",
        cache=cache,
        page_fetcher=fake_fetcher,
    )
    assert "Python Tutorial" in click_resp.output
    assert "Start learning Python." in click_resp.output
    assert fetched_urls == [
        "https://docs.python.org/3/",
        "https://docs.python.org/3/tutorial/",
    ]


@pytest.mark.asyncio
async def test_cached_mode_refuses_live_calls_and_reuses_cache() -> None:
    provider = _FakeSearchProvider(
        results=[SearchResult(url="https://example.com", title="Example", snippet="Cached.")]
    )
    interceptor = WebSearchInterceptor(provider)
    cache = AlphaSearchSessionCache()

    # Miss in cached mode does not call provider
    miss = await execute_alpha_search(
        AlphaSearchRequest(
            id="s-cache",
            model="kimi-k3.2-flash",
            commands=SearchCommands(search_query=[SearchQuery(q="news")]),
            settings=SearchSettings(external_web_access=False),
        ),
        interceptor=interceptor,
        user=_user(),
        owner="k1",
        cache=cache,
    )
    assert "cached" in miss.output.lower()
    assert provider.calls == []

    # Live call populates cache
    await execute_alpha_search(
        AlphaSearchRequest(
            id="s-cache",
            model="kimi-k3.2-flash",
            commands=SearchCommands(search_query=[SearchQuery(q="news")]),
            settings=SearchSettings(external_web_access="live"),
        ),
        interceptor=interceptor,
        user=_user(),
        owner="k1",
        cache=cache,
    )
    assert len(provider.calls) == 1

    # String "cached" mode serves cached result without a second call
    hit = await execute_alpha_search(
        AlphaSearchRequest(
            id="s-cache",
            model="kimi-k3.2-flash",
            commands=SearchCommands(search_query=[SearchQuery(q="news")]),
            settings=SearchSettings(external_web_access="cached"),
        ),
        interceptor=interceptor,
        user=_user(),
        owner="k1",
        cache=cache,
    )
    assert "https://example.com" in hit.output
    assert len(provider.calls) == 1


@pytest.mark.asyncio
async def test_failures_and_disabled_state_return_explanatory_output() -> None:
    disabled = await execute_alpha_search(
        AlphaSearchRequest(
            id="s1",
            model="kimi-k3.2-flash",
            commands=SearchCommands(search_query=[SearchQuery(q="hi")]),
        ),
        interceptor=None,
        user=_user(),
        owner="k1",
    )
    assert "not enabled" in disabled.output.lower()

    failing = _FakeSearchProvider(
        exc=WebSearchError(
            message="upstream 429", error_code="too_many_requests", provider_name="fake"
        )
    )
    with patch("llm_proxy.web_search.interceptor.record_web_search"):
        err_resp = await execute_alpha_search(
            AlphaSearchRequest(
                id="s1",
                model="kimi-k3.2-flash",
                commands=SearchCommands(search_query=[SearchQuery(q="hi")]),
            ),
            interceptor=WebSearchInterceptor(failing),
            user=_user(),
            owner="k1",
        )
    assert "upstream 429" in err_resp.output


@pytest.mark.asyncio
async def test_unsupported_commands_and_truncation_budget() -> None:
    provider = _FakeSearchProvider(
        results=[
            SearchResult(
                url="https://example.com",
                title="Long",
                snippet="word " * 400,
            )
        ]
    )
    response = await execute_alpha_search(
        AlphaSearchRequest(
            id="s1",
            model="kimi-k3.2-flash",
            commands=SearchCommands(
                search_query=[SearchQuery(q="long")],
                weather=[{"location": "US, CA, SF"}],
            ),
            max_output_tokens=150,
        ),
        interceptor=WebSearchInterceptor(provider),
        user=_user(),
        owner="k1",
    )
    assert "output truncated" in response.output
    assert len(response.output) <= 700


@pytest.mark.asyncio
async def test_fetch_page_extracts_html_and_rejects_private_urls() -> None:
    mock_client = MagicMock()
    with pytest.raises(ValidationError):
        await fetch_page(mock_client, "http://127.0.0.1/secret")

    mock_resp = MagicMock()
    mock_resp.headers = {"content-type": "text/html; charset=utf-8"}
    mock_resp.raise_for_status = MagicMock()
    mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_resp.__aexit__ = AsyncMock(return_value=None)

    async def _chunks():
        yield (
            b"<html><head><title>Hello</title><style>body{}</style></head>"
            b"<body><h1>Heading</h1><p>Read <a href='/docs'>the docs</a>.</p>"
            b"<script>alert(1)</script></body></html>"
        )

    mock_resp.aiter_bytes = _chunks
    mock_client.get = AsyncMock(return_value=mock_resp)

    with patch("llm_proxy.web_search.alpha_search.validate_server_url"):
        page = await fetch_page(mock_client, "https://example.com/start")

    assert page.title == "Hello"
    assert "Heading" in page.lines
    assert "Read the docs [link 1]." in page.lines
    assert page.links == {1: ("the docs", "https://example.com/docs")}
    assert all("alert" not in line for line in page.lines)


def test_is_url_allowed_matches_subdomains() -> None:
    assert is_url_allowed("https://platform.openai.com/docs", {"openai.com"}, None) is True
    assert is_url_allowed("https://openai.com/", {"openai.com"}, None) is True
    assert is_url_allowed("https://notopenai.com/", {"openai.com"}, None) is False
    assert is_url_allowed("https://sub.blocked.com/x", None, {"blocked.com"}) is False


@pytest.mark.asyncio
async def test_searxng_and_brave_forward_recency() -> None:
    from llm_proxy.config.types.web_search import BraveConfig, SearXNGConfig
    from llm_proxy.web_search.brave import BraveSearchProvider
    from llm_proxy.web_search.searxng import SearXNGProvider

    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json = MagicMock(return_value={"results": [], "web": {"results": []}})
    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_resp)

    searxng = SearXNGProvider(SearXNGConfig(url="https://search.example.com"))
    with patch.object(searxng, "_ensure_client", AsyncMock(return_value=mock_client)):
        await searxng.search("q", WebSearchToolConfig(recency=7))
    assert mock_client.get.call_args.kwargs["params"]["time_range"] == "month"

    mock_client.get.reset_mock()
    brave = BraveSearchProvider(BraveConfig(api_key="test-key"))
    with patch.object(brave, "_ensure_client", AsyncMock(return_value=mock_client)):
        await brave.search("q", WebSearchToolConfig(recency=7))
    assert mock_client.get.call_args.kwargs["params"]["freshness"] == "pw"
