"""Ollama web search provider implementation."""

import uuid
from typing import Any

from llm_proxy.config.types.web_search import OllamaConfig
from llm_proxy.observability.logger import get_logger

from .provider import (
    HttpWebSearchProvider,
    SearchResult,
    WebSearchResponse,
    WebSearchToolConfig,
    search_http_error_code,
    translate_web_search_error,
)

logger = get_logger(__name__)


class OllamaProvider(HttpWebSearchProvider):
    """Ollama web search provider over its REST API.

    See: https://docs.ollama.com/capabilities/web-search

    Unlike SearXNG, the Ollama API supports neither domain filtering nor
    ``user_location``, so those tool-config fields are ignored.
    """

    name = "ollama"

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

            search_id = f"ws_{uuid.uuid4().hex[:24]}"

            logger.info(
                f"Ollama search completed: query='{query}', "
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
                provider_name="ollama",
                display_name="Ollama",
                query=query,
                timeout=self._config.timeout,
                map_http_error=search_http_error_code,
            ) from e
