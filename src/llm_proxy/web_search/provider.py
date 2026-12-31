"""Abstract web search provider interface."""

import asyncio
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import httpx2

from llm_proxy.core.exceptions import WebSearchError
from llm_proxy.http.client import AsyncSession, HTTPClient
from llm_proxy.observability.logger import get_logger

logger = get_logger(__name__)


@dataclass
class SearchResult:
    url: str
    title: str
    snippet: str
    page_age: str | None = None
    source: str | None = None


@dataclass
class WebSearchResponse:
    results: list[SearchResult]
    search_id: str
    usage: dict[str, int] | None = None


@dataclass
class WebSearchToolConfig:
    """Tool-invocation configuration extracted from the request's web_search tool.

    ``search_context_size`` is ``low``/``medium``/``high`` and
    ``return_token_budget`` is ``default``/``unlimited``.
    """

    max_uses: int | None = None
    allowed_domains: list[str] | None = None
    blocked_domains: list[str] | None = None
    user_location: dict[str, str] | None = None
    search_context_size: str | None = None
    external_web_access: bool | None = None
    return_token_budget: str | None = None
    search_content_types: list[str] | None = None
    image_settings: dict[str, Any] | None = None
    #: Optional recency window in days (e.g. Codex ``search_query.recency``).
    recency: int | None = None


class WebSearchProvider(ABC):
    """Abstract base for web search providers"""

    #: Wire name recorded on search logs and diagnostics. Every concrete
    #: provider must override it: the ``unknown`` default would make a failed
    #: search unattributable in the admin logs.
    name: str = "unknown"

    @abstractmethod
    async def search(
        self,
        query: str,
        config: WebSearchToolConfig | None = None,
        **kwargs: Any,
    ) -> WebSearchResponse:
        """Execute a web search and return its results.

        Raises ``WebSearchError`` when the search fails.
        """

    @abstractmethod
    async def close(self) -> None:
        """Clean up resources (e.g., close HTTP client)."""


#: HTTP status a search provider's failure maps to, as the Anthropic wire's
#: ``web_search_tool_result_error`` codes. One table for every provider: the
#: codes are protocol vocabulary, not provider vocabulary, so a provider that
#: invents its own mapping drifts from the others and from the wire (ADR-0007).
_SEARCH_HTTP_ERROR_CODES: frozendict[int, str] = frozendict(
    {
        400: "invalid_input",
        # 413 is the same caller mistake on a wire that sizes the body itself.
        413: "invalid_input",
        # A 401 is a bad key, including the one on the reverse proxy in front of a
        # self-hosted instance: reporting it as ``unavailable`` hides the fix.
        401: "invalid_api_key",
        429: "too_many_requests",
    }
)


def search_http_error_code(status_code: int) -> str:
    """Wire error code for a failed provider HTTP status.

    408 and 504 stay ``unavailable``: they are timeouts to retry, not a rate
    limit to back off from.
    """
    return _SEARCH_HTTP_ERROR_CODES.get(status_code, "unavailable")


class HttpWebSearchProvider(WebSearchProvider):
    """Shared HTTP lifecycle and result postlude for HTTP-backed search providers.

    Subclasses own the provider-specific request and result mapping. The empty
    query guard, the search id, the completion log line and the usage count are
    the same for every provider, so they live here and cannot drift apart.
    """

    #: Human-readable name for log lines and error messages. Set alongside
    #: ``name`` so the wire spelling (``searxng``) never reaches a human.
    display_name: str = ""

    def __init__(self) -> None:
        self._http_client: HTTPClient | None = None
        self._client: AsyncSession | None = None
        self._client_lock = asyncio.Lock()

    async def _ensure_client(self) -> AsyncSession:
        """The pooled client, entered once under ``_client_lock``.

        Two concurrent searches on a fresh provider must not both build a
        client; the lock covers the ``__aenter__`` await, not just the check.
        """
        if self._client is not None:
            return self._client
        async with self._client_lock:
            if self._client is not None:
                return self._client
            self._http_client = HTTPClient()
            await self._http_client.__aenter__()
            self._client = self._http_client.client
            return self._client

    async def close(self) -> None:
        if self._http_client is not None:
            await self._http_client.__aexit__(None, None, None)
            self._http_client = None
            self._client = None

    @property
    def _log_name(self) -> str:
        return self.display_name or self.name

    def _require_query(self, query: str) -> None:
        """Reject a blank query before any upstream call.

        Raises ``WebSearchError`` with ``invalid_input``, the code the wire uses
        for a tool call the proxy could not act on.
        """
        if not query.strip():
            raise WebSearchError(
                message="Search query cannot be empty",
                error_code="invalid_input",
                provider_name=self.name,
            )

    def _finish_search(self, query: str, results: list[SearchResult]) -> WebSearchResponse:
        """Mint the search id, log the completion line, and build the response.

        Every provider reports one web search against the usage budget, so the
        count is set here rather than at each call site.
        """
        search_id = f"ws_{uuid.uuid4().hex[:24]}"
        logger.info(
            f"{self._log_name} search completed: query='{query}', "
            f"results={len(results)}, search_id={search_id}"
        )
        return WebSearchResponse(
            results=results,
            search_id=search_id,
            usage={"web_search_requests": 1},
        )

    def _translate_error(
        self,
        exc: Exception,
        query: str,
        *,
        timeout: float,
        map_http_error: Callable[[int], str] = search_http_error_code,
    ) -> WebSearchError:
        """``translate_web_search_error`` with this provider's own names."""
        return translate_web_search_error(
            exc,
            provider_name=self.name,
            display_name=self._log_name,
            query=query,
            timeout=timeout,
            map_http_error=map_http_error,
        )


def extract_domain(url: str) -> str:
    """Lowercase host of ``url`` without ``www.``; empty on a parse failure."""
    try:
        parsed = urlparse(url)
        domain = parsed.netloc or parsed.path
        if domain.startswith("www."):
            domain = domain[4:]
        return domain.lower()
    except Exception as e:
        logger.debug(f"Failed to extract domain from URL '{url}': {e}")
        return ""


def _normalize_domain(value: str) -> str:
    domain = value.strip().lower().rstrip(".")
    return domain[4:] if domain.startswith("www.") else domain


def domain_filters_from_config(
    config: WebSearchToolConfig | None,
) -> tuple[set[str] | None, set[str] | None]:
    """Normalize ``allowed_domains`` and ``blocked_domains`` from tool config."""
    if config is None:
        return None, None
    allowed = (
        {d for raw in config.allowed_domains if (d := _normalize_domain(raw))}
        if config.allowed_domains
        else None
    )
    blocked = (
        {d for raw in config.blocked_domains if (d := _normalize_domain(raw))}
        if config.blocked_domains
        else None
    )
    return allowed or None, blocked or None


def _domain_matches(domain: str, rules: set[str]) -> bool:
    return any(domain == rule or domain.endswith(f".{rule}") for rule in rules)


def is_url_allowed(
    url: str,
    allowed_domains: set[str] | None,
    blocked_domains: set[str] | None,
) -> bool:
    """Whether ``url`` passes optional ``allowed_domains`` / ``blocked_domains`` filters."""
    if not url or (not allowed_domains and not blocked_domains):
        return True
    domain = _normalize_domain(extract_domain(url))
    if not domain:
        return not allowed_domains
    if blocked_domains and _domain_matches(domain, blocked_domains):
        return False
    return not (allowed_domains and not _domain_matches(domain, allowed_domains))


def translate_web_search_error(
    exc: Exception,
    *,
    provider_name: str,
    display_name: str,
    query: str,
    timeout: float,
    map_http_error: Callable[[int], str],
) -> WebSearchError:
    """Map a search failure to a ``WebSearchError`` with provider context.

    Shared by provider implementations so HTTP status, timeout and unexpected
    failures log and shape errors consistently. ``map_http_error`` is the
    status-code to error-code mapping; every provider passes
    ``search_http_error_code`` so the codes cannot drift apart.
    """
    if isinstance(exc, httpx2.HTTPStatusError):
        status_code = exc.response.status_code if exc.response is not None else 500
        logger.error(
            f"{display_name} HTTP error: status={status_code}, query='{query}', error={exc}",
            exc_info=True,
        )
        return WebSearchError(
            message=f"{display_name} web search failed: {status_code}",
            error_code=map_http_error(status_code),
            provider_name=provider_name,
        )
    if isinstance(exc, httpx2.TimeoutException):
        logger.error(
            f"{display_name} timeout: query='{query}', timeout={timeout}s",
            exc_info=True,
        )
        return WebSearchError(
            message=f"{display_name} web search timed out after {timeout}s",
            error_code="too_many_requests",
            provider_name=provider_name,
        )
    logger.error(f"{display_name} unexpected error: query='{query}', error={exc}", exc_info=True)
    return WebSearchError(
        message=f"{display_name} web search failed: {exc}",
        error_code="unavailable",
        provider_name=provider_name,
    )


@dataclass
class WebSearchExecutionResult:
    """Result of executing a web search tool call: both blocks plus usage.

    ``error_message`` stays out of band from ``result_block`` because the
    Anthropic wire error object defines only ``error_code``, and clients echo
    that object back verbatim.
    """

    tool_use_block: Any  # ServerToolUseBlock - avoiding circular import
    result_block: Any  # WebSearchToolResultBlock
    web_search_count: int = 0
    error_message: str | None = None
