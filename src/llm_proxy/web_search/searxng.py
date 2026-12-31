"""SearXNG web search provider implementation."""

import base64
from typing import Any

from llm_proxy.config.types.web_search import SearXNGConfig
from llm_proxy.core.exceptions import WebSearchError

from .provider import (
    HttpWebSearchProvider,
    SearchResult,
    WebSearchResponse,
    WebSearchToolConfig,
    domain_filters_from_config,
    is_url_allowed,
)


class SearXNGProvider(HttpWebSearchProvider):
    """SearXNG web search provider.

    An open-source metasearch engine aggregating several engines behind a JSON
    API: https://docs.searxng.org/dev/search_api.html
    """

    name = "searxng"
    display_name = "SearXNG"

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

            if config and config.recency is not None and config.recency > 0:
                if config.recency <= 1:
                    params["time_range"] = "day"
                elif config.recency <= 31:
                    params["time_range"] = "month"
                else:
                    params["time_range"] = "year"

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
                if location.get("timezone"):
                    tz = location["timezone"]
                    if tz.startswith("America/"):
                        params["language"] = "en"
                    elif tz.startswith(("Europe/", "Asia/")):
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

            return self._finish_search(query, results)

        except Exception as e:
            raise self._translate_error(e, query, timeout=self._config.timeout) from e
