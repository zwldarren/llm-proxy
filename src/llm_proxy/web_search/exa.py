"""Exa's search API, ``POST /search``.

``name`` is the ``WEB_SEARCH_PROVIDERS`` registry key, the stored config block
key under ``web_search``, and the ``source`` stamped on every result, so the
three cannot drift (``config/types/web_search.py``).
"""

from typing import Any

from llm_proxy.config.types.web_search import ExaConfig

from .provider import (
    HttpWebSearchProvider,
    SearchResult,
    WebSearchResponse,
    WebSearchToolConfig,
    domain_filters_from_config,
    is_url_allowed,
)


class ExaSearchProvider(HttpWebSearchProvider):
    """Exa search over ``POST /search`` with query-relevant highlights."""

    name = "exa"
    display_name = "Exa"

    def __init__(self, config: ExaConfig) -> None:
        super().__init__()
        self._config = config
        self._base_url = config.base_url.rstrip("/")

    async def search(
        self,
        query: str,
        config: WebSearchToolConfig | None = None,
        **kwargs: Any,
    ) -> WebSearchResponse:
        """Search Exa; highlights are joined with newlines when no page text was asked for."""
        self._require_query(query)

        try:
            contents: dict[str, Any] = {"highlights": True}
            if self._config.include_content:
                contents["text"] = True

            client = await self._ensure_client()
            response = await client.post(
                f"{self._base_url}/search",
                json={
                    "query": query,
                    "type": "auto",
                    "numResults": self._config.max_results,
                    "contents": contents,
                },
                headers={
                    "Content-Type": "application/json",
                    "x-api-key": self._config.api_key,
                },
                timeout=self._config.timeout,
            )
            response.raise_for_status()

            data = response.json()
            if not isinstance(data, dict):
                raise ValueError("Exa returned a non-object response")
            raw_results = data.get("results", [])
            if not isinstance(raw_results, list):
                raise ValueError("Exa returned invalid search results")

            allowed_domains, blocked_domains = domain_filters_from_config(config)
            results: list[SearchResult] = []
            for item in raw_results:
                if not isinstance(item, dict):
                    continue
                url = str(item.get("url") or "")
                if not url or not is_url_allowed(url, allowed_domains, blocked_domains):
                    continue

                highlights = item.get("highlights")
                highlight_text = (
                    "\n".join(value for value in highlights if isinstance(value, str))
                    if isinstance(highlights, list)
                    else ""
                )
                text = item.get("text") if self._config.include_content else None
                summary = item.get("summary")
                snippet = str(text or highlight_text or summary or "")
                published = item.get("publishedDate")
                results.append(
                    SearchResult(
                        url=url,
                        title=str(item.get("title") or ""),
                        snippet=snippet,
                        page_age=str(published) if published else None,
                        source=self.name,
                    )
                )
                if len(results) >= self._config.max_results:
                    break

            return self._finish_search(query, results)
        except Exception as exc:
            raise self._translate_error(exc, query, timeout=self._config.timeout) from exc
