"""DeepSeek's standalone search API, ``POST /v1/tools/search``.

This is DeepSeek's own search endpoint, independent of its chat wire: the
``name`` here is what the hosted-tool dialect tables key on
(``serialization/hosted_tools.py``, ADR-0038).
"""

import uuid
from typing import Any

from llm_proxy.config.types.web_search import DeepSeekConfig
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


def _normalize_deepseek_root(base_url: str) -> str:
    """Strip any trailing ``/`` and ``/v1`` so ``/v1/tools/search`` appends cleanly."""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[: -len("/v1")]
    return root


class DeepSeekSearchProvider(HttpWebSearchProvider):
    """DeepSeek web search provider over ``POST /v1/tools/search``.

    See: https://api-docs.deepseek.com/
    """

    name = "deepseek"
    MAX_QUERY_LENGTH = 128

    def __init__(self, config: DeepSeekConfig) -> None:
        super().__init__()
        self._config = config
        self._base_url = _normalize_deepseek_root(config.base_url)
        self._max_results = max(1, min(config.max_results, 50))

    async def search(
        self,
        query: str,
        config: WebSearchToolConfig | None = None,
        **kwargs: Any,
    ) -> WebSearchResponse:
        """Execute a search via DeepSeek's standalone Search API."""
        stripped = query.strip()
        if not stripped:
            raise WebSearchError(
                message="Search query cannot be empty",
                error_code="invalid_input",
                provider_name=self.name,
            )
        if len(query) > self.MAX_QUERY_LENGTH:
            raise WebSearchError(
                message=f"Query exceeds maximum length of {self.MAX_QUERY_LENGTH} characters",
                error_code="query_too_long",
                provider_name=self.name,
            )

        try:
            client = await self._ensure_client()

            body: dict[str, Any] = {
                "query": query,
                "count": self._max_results,
                "need_content": self._config.need_content,
            }
            ori_question = kwargs.get("ori_question")
            if isinstance(ori_question, str) and ori_question.strip():
                body["ori_question"] = ori_question[: self.MAX_QUERY_LENGTH]
            localization = kwargs.get("localization")
            if isinstance(localization, str) and localization:
                body["localization"] = localization

            headers = {
                "Authorization": f"Bearer {self._config.api_key}",
                "Content-Type": "application/json",
            }

            response = await client.post(
                f"{self._base_url}/v1/tools/search",
                json=body,
                headers=headers,
                timeout=self._config.timeout,
            )
            response.raise_for_status()

            data = response.json()
            raw_results = data.get("results", [])
            allowed_domains, blocked_domains = domain_filters_from_config(config)

            results: list[SearchResult] = []
            for item in raw_results:
                if not isinstance(item, dict):
                    continue
                url = str(item.get("url") or "")
                if not is_url_allowed(url, allowed_domains, blocked_domains):
                    continue

                if self._config.need_content and item.get("content"):
                    snippet = str(item["content"])
                else:
                    snippet = str(item.get("summary") or item.get("snippet") or "")

                results.append(
                    SearchResult(
                        url=url,
                        title=str(item.get("title") or ""),
                        snippet=snippet,
                        page_age=item.get("date") or None,
                        source=self.name,
                    )
                )
                if len(results) >= self._max_results:
                    break

            search_id = f"ws_{uuid.uuid4().hex[:24]}"
            logger.info(
                f"DeepSeek search completed: query='{query}', "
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
                provider_name=self.name,
                display_name="DeepSeek",
                query=query,
                timeout=self._config.timeout,
                map_http_error=search_http_error_code,
            ) from e
