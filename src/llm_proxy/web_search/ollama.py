"""Ollama web search provider implementation."""

from typing import Any

from llm_proxy.config.types.web_search import OllamaConfig

from .provider import (
    HttpWebSearchProvider,
    SearchResult,
    WebSearchResponse,
    WebSearchToolConfig,
)


class OllamaProvider(HttpWebSearchProvider):
    """Ollama web search provider over its REST API.

    See: https://docs.ollama.com/capabilities/web-search

    Unlike SearXNG, the Ollama API supports neither domain filtering nor
    ``user_location``, so those tool-config fields are ignored.
    """

    name = "ollama"
    display_name = "Ollama"

    def __init__(self, config: OllamaConfig):
        super().__init__()
        self._config = config
        self._base_url = config.base_url.rstrip("/")
        self._max_results = min(config.max_results, 10)

    async def search(
        self,
        query: str,
        config: WebSearchToolConfig | None = None,
        **kwargs: Any,
    ) -> WebSearchResponse:
        """Execute a search via Ollama's web search API (kwargs are ignored)."""
        try:
            client = await self._ensure_client()

            body: dict[str, Any] = {"query": query}

            body["max_results"] = self._max_results

            headers = {
                "Authorization": f"Bearer {self._config.api_key}",
                "Content-Type": "application/json",
            }

            response = await client.post(
                f"{self._base_url}/api/web_search",
                json=body,
                headers=headers,
                timeout=self._config.timeout,
            )
            response.raise_for_status()

            data = response.json()
            raw_results = data.get("results", [])

            results = []
            for item in raw_results:
                result = SearchResult(
                    url=item.get("url", ""),
                    title=item.get("title", ""),
                    snippet=item.get("content", ""),
                    page_age=None,
                    source="ollama",
                )
                results.append(result)

                if len(results) >= self._max_results:
                    break

            return self._finish_search(query, results)

        except Exception as e:
            raise self._translate_error(e, query, timeout=self._config.timeout) from e
