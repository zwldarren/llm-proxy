"""SearXNG web search provider implementation."""

import base64
import uuid
from typing import Any

from llm_proxy.config.types.web_search import SearXNGConfig
from llm_proxy.core.exceptions import WebSearchError
from llm_proxy.observability.logger import get_logger

from .provider import (
    HttpWebSearchProvider,
    SearchResult,
    WebSearchResponse,
    WebSearchToolConfig,
    domain_filters_from_config,
    is_url_allowed,
    search_http_error_code,
    translate_web_search_error,
)

logger = get_logger(__name__)


class SearXNGProvider(HttpWebSearchProvider):
    """SearXNG web search provider.

    An open-source metasearch engine aggregating several engines behind a JSON
    API: https://docs.searxng.org/dev/search_api.html
    """

    name = "searxng"

    #: SearXNG rejects longer queries; the provider enforces its own cap so the
    #: caller gets ``query_too_long`` instead of an opaque upstream 400.
    MAX_QUERY_LENGTH = 4000

    def __init__(self, config: SearXNGConfig):
        super().__init__()
        self._config = config
        self._base_url = config.url.rstrip("/")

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

            allowed_domains, blocked_domains = domain_filters_from_config(config)

            for item in raw_results:
                url = item.get("url", "")
                if not is_url_allowed(url, allowed_domains, blocked_domains):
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
                map_http_error=search_http_error_code,
            ) from e
