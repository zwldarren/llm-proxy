"""Firecrawl's v2 search API, ``POST /v2/search``.

``name`` is the ``WEB_SEARCH_PROVIDERS`` registry key, the stored config block
key under ``web_search``, and the ``source`` stamped on every result, so the
three cannot drift (``config/types/web_search.py``).
"""

from typing import Any

from llm_proxy.config.types.web_search import FirecrawlConfig
from llm_proxy.core.exceptions import WebSearchError

from .provider import (
    HttpWebSearchProvider,
    SearchResult,
    WebSearchResponse,
    WebSearchToolConfig,
    domain_filters_from_config,
    is_url_allowed,
)


class FirecrawlSearchProvider(HttpWebSearchProvider):
    """Firecrawl search over ``POST /v2/search``, optionally scraping markdown."""

    name = "firecrawl"
    display_name = "Firecrawl"
    MAX_QUERY_LENGTH = 500

    def __init__(self, config: FirecrawlConfig) -> None:
        super().__init__()
        self._config = config
        self._base_url = config.base_url.rstrip("/")

    async def search(
        self,
        query: str,
        config: WebSearchToolConfig | None = None,
        **kwargs: Any,
    ) -> WebSearchResponse:
        """Search Firecrawl; markdown is scraped only when ``include_content`` is on."""
        self._require_query(query)
        if len(query) > self.MAX_QUERY_LENGTH:
            raise WebSearchError(
                message=f"Query exceeds maximum length of {self.MAX_QUERY_LENGTH} characters",
                error_code="query_too_long",
                provider_name=self.name,
            )

        try:
            body: dict[str, Any] = {
                "query": query,
                "limit": self._config.max_results,
                "sources": ["web"],
            }
            if self._config.include_content:
                body["scrapeOptions"] = {"formats": [{"type": "markdown"}]}

            client = await self._ensure_client()
            response = await client.post(
                f"{self._base_url}/search",
                json=body,
                headers={
                    "Authorization": f"Bearer {self._config.api_key}",
                    "Content-Type": "application/json",
                },
                timeout=self._config.timeout,
            )
            response.raise_for_status()

            data = response.json()
            if not isinstance(data, dict):
                raise ValueError("Firecrawl returned a non-object response")
            if data.get("success") is False:
                raise ValueError("Firecrawl returned an unsuccessful response")
            payload = data.get("data")
            if not isinstance(payload, dict):
                raise ValueError("Firecrawl returned no search data")
            raw_results = payload.get("web", [])
            if not isinstance(raw_results, list):
                raise ValueError("Firecrawl returned invalid web results")

            allowed_domains, blocked_domains = domain_filters_from_config(config)
            results: list[SearchResult] = []
            for item in raw_results:
                if not isinstance(item, dict):
                    continue
                url = str(item.get("url") or "")
                if not url or not is_url_allowed(url, allowed_domains, blocked_domains):
                    continue

                description = item.get("description")
                markdown = item.get("markdown") if self._config.include_content else None
                results.append(
                    SearchResult(
                        url=url,
                        title=str(item.get("title") or ""),
                        snippet=str(markdown or description or ""),
                        source=self.name,
                    )
                )
                if len(results) >= self._config.max_results:
                    break

            return self._finish_search(query, results)
        except Exception as exc:
            raise self._translate_error(exc, query, timeout=self._config.timeout) from exc
