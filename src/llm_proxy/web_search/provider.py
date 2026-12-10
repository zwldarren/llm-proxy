"""Abstract web search provider interface."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx2

from llm_proxy.core.exceptions import WebSearchError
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


class WebSearchProvider(ABC):
    """Abstract base for web search providers (SearXNG, Ollama)."""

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
        pass

    @abstractmethod
    async def close(self) -> None:
        """Clean up resources (e.g., close HTTP client)."""
        pass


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
    provider's status-code to error-code mapping.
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
