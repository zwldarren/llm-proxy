"""Brave's Web Search API, ``GET /res/v1/web/search``.

``name`` is the ``WEB_SEARCH_PROVIDERS`` registry key, the stored config block
key under ``web_search``, and the ``source`` stamped on every result, so the
three cannot drift (``config/types/web_search.py``).
"""

from typing import Any

from llm_proxy.config.types.web_search import BraveConfig
from llm_proxy.core.exceptions import WebSearchError

from .provider import (
    HttpWebSearchProvider,
    SearchResult,
    WebSearchResponse,
    WebSearchToolConfig,
    domain_filters_from_config,
    is_url_allowed,
    search_http_error_code,
)


def _brave_http_error_code(status_code: int) -> str:
    # Brave reports an invalid subscription token as 422 rather than 401.
    if status_code == 422:
        return "invalid_api_key"
    return search_http_error_code(status_code)


class BraveSearchProvider(HttpWebSearchProvider):
    """Brave web search over ``GET /res/v1/web/search``."""

    name = "brave"
    display_name = "Brave"
    MAX_QUERY_LENGTH = 600
    MAX_QUERY_WORDS = 75

    def __init__(self, config: BraveConfig) -> None:
        super().__init__()
        self._config = config
        self._base_url = config.base_url.rstrip("/")

    async def search(
        self,
        query: str,
        config: WebSearchToolConfig | None = None,
        **kwargs: Any,
    ) -> WebSearchResponse:
        """Search the Brave web index; Brave rejects a query over 600 characters or 75 words."""
        self._require_query(query)
        if len(query) > self.MAX_QUERY_LENGTH or len(query.split()) > self.MAX_QUERY_WORDS:
            raise WebSearchError(
                message="Query exceeds Brave's limit of 600 characters and 75 words",
                error_code="query_too_long",
                provider_name=self.name,
            )

        try:
            params: dict[str, Any] = {
                "q": query,
                "count": self._config.max_results,
                "result_filter": "web",
                "text_decorations": False,
            }
            if config and config.recency is not None and config.recency > 0:
                if config.recency <= 1:
                    params["freshness"] = "pd"
                elif config.recency <= 7:
                    params["freshness"] = "pw"
                elif config.recency <= 31:
                    params["freshness"] = "pm"
                else:
                    params["freshness"] = "py"

            client = await self._ensure_client()
            response = await client.get(
                f"{self._base_url}/web/search",
                params=params,
                headers={
                    "Accept": "application/json",
                    "X-Subscription-Token": self._config.api_key,
                },
                timeout=self._config.timeout,
            )
            response.raise_for_status()

            data = response.json()
            if not isinstance(data, dict):
                raise ValueError("Brave returned a non-object response")
            web = data.get("web", {})
            if not isinstance(web, dict):
                raise ValueError("Brave returned invalid web results")
            raw_results = web.get("results", [])
            if not isinstance(raw_results, list):
                raise ValueError("Brave returned invalid web results")

            allowed_domains, blocked_domains = domain_filters_from_config(config)
            results: list[SearchResult] = []
            for item in raw_results:
                if not isinstance(item, dict):
                    continue
                url = str(item.get("url") or "")
                if not url or not is_url_allowed(url, allowed_domains, blocked_domains):
                    continue
                page_age = item.get("page_age")
                results.append(
                    SearchResult(
                        url=url,
                        title=str(item.get("title") or ""),
                        snippet=str(item.get("description") or ""),
                        page_age=str(page_age) if page_age else None,
                        source=self.name,
                    )
                )
                if len(results) >= self._config.max_results:
                    break

            return self._finish_search(query, results)
        except Exception as exc:
            raise self._translate_error(
                exc, query, timeout=self._config.timeout, map_http_error=_brave_http_error_code
            ) from exc
