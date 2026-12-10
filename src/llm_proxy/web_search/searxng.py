"""SearXNG web search provider implementation."""

import asyncio
import uuid
from typing import Any

from llm_proxy.config.types.web_search import SearXNGConfig
from llm_proxy.core.exceptions import WebSearchError
from llm_proxy.http.client import AsyncSession, HTTPClient
from llm_proxy.observability.logger import get_logger

from .provider import (
    SearchResult,
    WebSearchProvider,
    WebSearchResponse,
    WebSearchToolConfig,
    translate_web_search_error,
)

logger = get_logger(__name__)


class SearXNGProvider(WebSearchProvider):
    """SearXNG web search provider.

    An open-source metasearch engine aggregating several engines behind a JSON
    API: https://docs.searxng.org/dev/search_api.html
    """

    name = "searxng"

    def __init__(self, config: SearXNGConfig):
        self._config = config
        self._base_url = config.url.rstrip("/")
        self._http_client: HTTPClient | None = None
        self._client: AsyncSession | None = None
        self._client_lock = asyncio.Lock()

    async def _ensure_client(self) -> AsyncSession:
        """Ensure HTTP client is initialized (thread-safe)."""
        if self._client is not None:
            return self._client
        async with self._client_lock:
            if self._client is not None:
                return self._client
            self._http_client = HTTPClient()
            await self._http_client.__aenter__()
            self._client = self._http_client.client
            return self._client

    # Maximum query length (Anthropic limit)
    MAX_QUERY_LENGTH = 4000

    async def search(
        self,
        query: str,
        config: WebSearchToolConfig | None = None,
        **kwargs: Any,
    ) -> WebSearchResponse:
        """Execute a search via SearXNG's JSON API.

        Extra kwargs map to SearXNG parameters: ``engines``, ``lang``,
        ``safesearch`` (0=off, 1=moderate, 2=strict) and ``page``.
        """
        if len(query) > self.MAX_QUERY_LENGTH:
            raise WebSearchError(
                message=f"Query exceeds maximum length of {self.MAX_QUERY_LENGTH} characters",
                error_code="query_too_long",
                provider_name="searxng",
            )

        try:
            client = await self._ensure_client()

            params: dict[str, Any] = {
                "q": query,
                "format": "json",
            }

            if self._config.engines:
                params["engines"] = ",".join(self._config.engines)

            if "engines" in kwargs and kwargs["engines"]:
                params["engines"] = kwargs["engines"]

            if "lang" in kwargs:
                params["language"] = kwargs["lang"]

            if "safesearch" in kwargs:
                params["safesearch"] = kwargs["safesearch"]

            if "page" in kwargs:
                params["pageno"] = kwargs["page"]

            if config and config.user_location:
                location = config.user_location
                location_parts = []
                if location.get("city"):
                    location_parts.append(location["city"])
                if location.get("region"):
                    location_parts.append(location["region"])
                if location.get("country"):
                    location_parts.append(location["country"])
                if location_parts:
                    params["location"] = ", ".join(location_parts)
                # Set language based on timezone/locale
                if location.get("timezone"):
                    # Map common timezone patterns to language codes
                    tz = location["timezone"]
                    if tz.startswith("America/"):
                        params["language"] = "en"
                    elif tz.startswith("Europe/") or tz.startswith("Asia/"):
                        params["language"] = kwargs.get("lang", "en")

            headers = {}
            if self._config.api_key:
                headers["Authorization"] = f"Bearer {self._config.api_key}"
            if self._config.basic_auth_username and self._config.basic_auth_password:
                # Basic auth takes precedence over API key if both are set
                import base64

                credentials = base64.b64encode(
                    f"{self._config.basic_auth_username}:{self._config.basic_auth_password}".encode()
                ).decode()
                headers["Authorization"] = f"Basic {credentials}"

            response = await client.get(
                f"{self._base_url}/search",
                params=params,
                headers=headers if headers else None,
                timeout=self._config.timeout,
            )
            response.raise_for_status()

            data = response.json()

            results = []
            raw_results = data.get("results", [])

            allowed_domains: set[str] | None = None
            blocked_domains: set[str] | None = None
            if config:
                if config.allowed_domains:
                    allowed_domains = set(d.lower() for d in config.allowed_domains)
                if config.blocked_domains:
                    blocked_domains = set(d.lower() for d in config.blocked_domains)

            for item in raw_results:
                url = item.get("url", "")
                if url:
                    domain = self._extract_domain(url)
                    if blocked_domains and domain in blocked_domains:
                        continue
                    if allowed_domains and domain not in allowed_domains:
                        continue

                # SearXNG fields: title, url, content, engine, published_date.
                result = SearchResult(
                    url=url,
                    title=item.get("title", ""),
                    snippet=item.get("content", ""),
                    page_age=item.get("published_date"),
                    source=item.get("engine"),
                )
                results.append(result)

                if len(results) >= self._config.max_results:
                    break

            search_id = f"ws_{uuid.uuid4().hex[:24]}"

            logger.info(
                f"SearXNG search completed: query='{query}', "
                f"results={len(results)}, search_id={search_id}"
            )

            return WebSearchResponse(
                results=results,
                search_id=search_id,
                usage={"web_search_requests": 1},
            )

        except Exception as e:
            raise translate_web_search_error(
                e,
                provider_name="searxng",
                display_name="SearXNG",
                query=query,
                timeout=self._config.timeout,
                map_http_error=self._map_http_error,
            ) from e

    async def close(self) -> None:
        if self._http_client is not None:
            await self._http_client.__aexit__(None, None, None)
            self._http_client = None
            self._client = None

    def _map_http_error(self, status_code: int) -> str:
        if status_code == 429:
            return "too_many_requests"
        if status_code == 400:
            return "invalid_input"
        # SearXNG does not authenticate itself: a 401 comes from the reverse proxy
        # in front of it or from a wrong api_key/basic-auth credential, so it must
        # not be reported as "unavailable".
        if status_code == 401:
            return "invalid_api_key"
        if status_code >= 500:
            return "unavailable"
        return "unavailable"

    @staticmethod
    def _extract_domain(url: str) -> str:
        """Lowercase host of ``url`` without ``www.``; empty on a parse failure."""
        from urllib.parse import urlparse

        try:
            parsed = urlparse(url)
            domain = parsed.netloc or parsed.path
            if domain.startswith("www."):
                domain = domain[4:]
            return domain.lower()
        except Exception as e:
            logger.debug(f"Failed to extract domain from URL '{url}': {e}")
            return ""
