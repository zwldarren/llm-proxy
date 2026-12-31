"""Web search tool interceptor for request/response processing.

When web search is enabled, ``web_search`` tools are converted to a plain
function tool for every provider; the proxy intercepts the tool calls, executes
the searches itself, and injects the results in Anthropic-compatible format.
This replaces any native web search implementation the upstream offers.
"""

import base64
import hashlib
import secrets
import time
from typing import Any, cast

import orjson

from llm_proxy.core.context import RequestUserContext
from llm_proxy.core.utils import server_tool_id
from llm_proxy.models import (
    ContentBlock,
    InternalResponse,
    ServerToolUseBlock,
    ToolUseBlock,
)
from llm_proxy.models.content_blocks.anthropic_builtin import WebSearchToolResultBlock
from llm_proxy.models.tools import (
    FunctionTool,
    HostedTool,
    OpenAIWebSearchTool,
    WebSearchTool,
    is_web_search_tool_name,
    is_web_search_tool_type,
)
from llm_proxy.models.tools.openai_builtin import normalized_user_location
from llm_proxy.observability.log_intake import WebSearchLogEntry, record_web_search
from llm_proxy.observability.logger import get_logger
from llm_proxy.observability.types import WebSearchStatus

from .counter import SearchCounter
from .provider import (
    WebSearchExecutionResult,
    WebSearchProvider,
    WebSearchResponse,
    WebSearchToolConfig,
)

logger = get_logger(__name__)


class WebSearchInterceptor:
    """Detects web_search tool calls, executes them, and formats the results.

    Results become Anthropic-compatible ``web_search_tool_result`` blocks and
    feed the usage counters billing reads.
    """

    # JSON schema for web_search function tool
    WEB_SEARCH_FUNCTION_SCHEMA = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search query string",
            },
        },
        "required": ["query"],
    }

    def __init__(self, provider: WebSearchProvider):
        self._provider = provider

    def _counter_for(self, counter: SearchCounter | None) -> SearchCounter:
        """The attempt's counter, or a fresh one for a standalone search."""
        return counter if counter is not None else SearchCounter()

    def has_web_search_tool(self, tools: list[Any] | None) -> bool:
        """Check whether the tools list carries a web search tool.

        Accepts both the Anthropic and OpenAI dataclasses, plus raw dict
        passthrough definitions.
        """
        if not tools:
            return False

        for tool in tools:
            if isinstance(tool, (WebSearchTool, OpenAIWebSearchTool)):
                return True
            if isinstance(tool, HostedTool) and is_web_search_tool_type(tool.type):
                return True

            if isinstance(tool, dict):
                tool_type = tool.get("type", "")
                if is_web_search_tool_type(tool_type):
                    return True

        return False

    def convert_web_search_to_function(
        self, tool_config: WebSearchToolConfig | None = None
    ) -> FunctionTool:
        """Build the function tool that replaces the server tool upstream."""
        return FunctionTool(
            name="web_search",
            parameters=self.WEB_SEARCH_FUNCTION_SCHEMA,
            description=(
                "Search the web for current information. "
                "Use this tool when you need up-to-date information beyond your knowledge cutoff."
            ),
        )

    def extract_web_search_tool_config(self, tools: list[Any] | None) -> WebSearchToolConfig | None:
        """Extract configuration from the request's web_search definition, if any."""
        if not tools:
            return None

        for tool in tools:
            if isinstance(tool, (WebSearchTool, OpenAIWebSearchTool)):
                allowed_domains = tool.allowed_domains
                blocked_domains = tool.blocked_domains
                user_location = normalized_user_location(tool)
                return WebSearchToolConfig(
                    max_uses=tool.max_uses,
                    allowed_domains=allowed_domains,
                    blocked_domains=blocked_domains,
                    user_location=user_location,
                    search_context_size=getattr(tool, "search_context_size", None),
                    external_web_access=getattr(tool, "external_web_access", None),
                    return_token_budget=getattr(tool, "return_token_budget", None),
                    search_content_types=getattr(tool, "search_content_types", None),
                    image_settings=getattr(tool, "image_settings", None),
                )

            if isinstance(tool, HostedTool) and is_web_search_tool_type(tool.type):
                tool_dict = {"type": tool.type, **tool.params}
            elif hasattr(tool, "model_dump") and not isinstance(
                tool, (WebSearchTool, OpenAIWebSearchTool, dict)
            ):
                dumped = tool.model_dump(exclude_none=True)
                tool_dict = dumped if isinstance(dumped, dict) else None
            elif isinstance(tool, dict):
                tool_dict = tool
            else:
                tool_dict = None

            if isinstance(tool_dict, dict):
                tool_type = tool_dict.get("type", "")
                if is_web_search_tool_type(tool_type):
                    # Extract allowed/blocked domains from both top-level and filters wrapper
                    allowed_domains = tool_dict.get("allowed_domains")
                    blocked_domains = tool_dict.get("blocked_domains")
                    filters = tool_dict.get("filters")
                    if isinstance(filters, dict):
                        if allowed_domains is None:
                            allowed_domains = filters.get("allowed_domains")
                        if blocked_domains is None:
                            blocked_domains = filters.get("blocked_domains")
                        if blocked_domains is None:
                            blocked_domains = filters.get("excluded_domains")
                    return WebSearchToolConfig(
                        max_uses=tool_dict.get("max_uses"),
                        allowed_domains=allowed_domains,
                        blocked_domains=blocked_domains,
                        user_location=normalized_user_location(tool_dict),
                        search_context_size=tool_dict.get("search_context_size"),
                        external_web_access=tool_dict.get("external_web_access"),
                        return_token_budget=tool_dict.get("return_token_budget"),
                        search_content_types=tool_dict.get("search_content_types"),
                        image_settings=tool_dict.get("image_settings"),
                    )

        return None

    def filter_web_search_tools(self, tools: list[Any] | None) -> list[Any] | None:
        """Remove web_search tools so non-Anthropic providers never see the type.

        Returns ``None`` for an empty result, matching an absent tools list.
        """
        if not tools:
            return None

        filtered = []
        for tool in tools:
            if isinstance(tool, (WebSearchTool, OpenAIWebSearchTool)):
                continue
            if isinstance(tool, HostedTool) and is_web_search_tool_type(tool.type):
                continue
            if isinstance(tool, dict):
                tool_type = tool.get("type", "")
                if is_web_search_tool_type(tool_type):
                    continue
            filtered.append(tool)

        return filtered if filtered else None

    def is_web_search_server_tool_use(self, block: ContentBlock) -> bool:
        """True for a web_search call: a ``ServerToolUseBlock`` or a named ``ToolUseBlock``.

        Anthropic reports it as ``ServerToolUseBlock``, other providers as
        ``ToolUseBlock`` with name ``web_search``. The comparison normalizes case
        and underscores, so "WebSearch" and "WEB_SEARCH" match too.
        """
        if isinstance(block, ServerToolUseBlock):
            return is_web_search_tool_name(block.name)
        if isinstance(block, ToolUseBlock):
            return is_web_search_tool_name(block.name)
        return False

    def _error_status(self, error_message: str) -> tuple[WebSearchStatus, int]:
        if "rate" in error_message.lower() or "limit" in error_message.lower():
            return WebSearchStatus.RATE_LIMITED, 429
        return WebSearchStatus.ERROR, 500

    async def run_search(
        self,
        query: str,
        tool_config: WebSearchToolConfig | None = None,
        *,
        user: RequestUserContext | None = None,
    ) -> WebSearchResponse:
        """Execute a raw search and log it, raising on provider failure.

        Used by standalone search endpoints (e.g. ``/v1/alpha/search``) that
        format results themselves instead of building Anthropic tool blocks.
        """
        start_time = time.time()
        try:
            logger.info(f"Executing web search: query='{query}'")
            response = await self._provider.search(query, tool_config)
        except Exception as e:
            error_message = str(e) if str(e) else "Search failed"
            logger.error(f"Web search failed: query='{query}', error={e}", exc_info=True)
            status, status_code = self._error_status(error_message)
            self._log_search(
                query=query,
                status=status,
                start_time=start_time,
                result_count=0,
                error_message=error_message,
                status_code=status_code,
                max_uses=tool_config.max_uses if tool_config else None,
                user=user,
            )
            raise

        self._log_search(
            query=query,
            status=WebSearchStatus.SUCCESS,
            start_time=start_time,
            result_count=len(response.results),
            results=[{"url": r.url, "title": r.title} for r in response.results],
            status_code=200,
            max_uses=tool_config.max_uses if tool_config else None,
            user=user,
        )
        return response

    async def execute_search(
        self,
        tool_use: ServerToolUseBlock,
        tool_config: WebSearchToolConfig | None = None,
        request_id: str | None = None,
        counter: SearchCounter | None = None,
        user: RequestUserContext | None = None,
    ) -> WebSearchExecutionResult:
        """Execute one search and return its result block plus usage.

        ``counter`` carries the ``max_uses`` budget, so every search in one
        attempt must receive the same counter.
        """
        query = tool_use.input.get("query", "")
        start_time = time.time()

        if not query:
            self._log_search(
                query="",
                status=WebSearchStatus.ERROR,
                start_time=start_time,
                result_count=0,
                error_message="Missing 'query' parameter",
                status_code=400,
                user=user,
            )
            return WebSearchExecutionResult(
                tool_use_block=tool_use,
                result_block=self._create_error_result(
                    tool_use.id, "invalid_input", "Missing 'query' parameter"
                ),
                web_search_count=0,
                error_message="Missing 'query' parameter",
            )

        # Check max_uses against the attempt's budget before spending a search.
        counter = self._counter_for(counter)
        max_uses = tool_config.max_uses if tool_config else None
        if max_uses and counter.attempts >= max_uses:
            self._log_search(
                query=query,
                status=WebSearchStatus.MAX_USES_EXCEEDED,
                start_time=start_time,
                result_count=0,
                error_message=f"Maximum searches ({max_uses}) exceeded",
                status_code=429,
                max_uses=max_uses,
                current_use=counter.attempts + 1,
                user=user,
            )
            return WebSearchExecutionResult(
                tool_use_block=tool_use,
                result_block=self._create_error_result(
                    tool_use.id,
                    "max_uses_exceeded",
                    f"Maximum searches ({max_uses}) exceeded",
                ),
                web_search_count=0,
                error_message=f"Maximum searches ({max_uses}) exceeded",
            )
        counter.charge()

        try:
            logger.info(f"Executing web search: query='{query}'")
            response = await self._provider.search(query, tool_config)

            content_blocks = []
            results_for_log = []
            for idx, result in enumerate(response.results):
                result_item = {
                    "type": "web_search_result",
                    "url": result.url,
                    "title": result.title,
                    # Official Anthropic field name: clients echo this verbatim
                    # on later turns, so it must match the wire schema.
                    "encrypted_content": self._encode_content(result.snippet),
                    # Unique per result; multi-turn citations reference it.
                    "encoded_index": self._generate_encoded_index(result.url, idx),
                }
                if result.page_age:
                    result_item["page_age"] = result.page_age
                content_blocks.append(result_item)
                # Collect results for logging (without snippets for privacy)
                results_for_log.append({"url": result.url, "title": result.title})

            self._log_search(
                query=query,
                status=WebSearchStatus.SUCCESS,
                start_time=start_time,
                result_count=len(response.results),
                results=results_for_log,
                status_code=200,
                max_uses=tool_config.max_uses if tool_config else None,
                current_use=counter.attempts if max_uses else None,
                user=user,
            )

            # Successful search counts toward usage
            return WebSearchExecutionResult(
                tool_use_block=tool_use,
                result_block=WebSearchToolResultBlock(
                    tool_use_id=tool_use.id,
                    content=content_blocks,
                    is_error=False,
                ),
                web_search_count=1,
            )

        except Exception as e:
            # ``WebSearchError`` carries the Anthropic-compatible code on
            # ``.code`` (set by ``LLMProxyError.__init__``); reading
            # ``.error_code`` never matched, so a 401 rejection was reported as
            # an "unavailable" outage.
            error_code = getattr(e, "code", None) or "unavailable"
            error_message = str(e) if str(e) else "Search failed"
            logger.error(f"Web search failed: query='{query}', error={e}", exc_info=True)

            status, status_code = self._error_status(error_message)

            self._log_search(
                query=query,
                status=status,
                start_time=start_time,
                result_count=0,
                error_message=error_message,
                status_code=status_code,
                max_uses=tool_config.max_uses if tool_config else None,
                current_use=counter.attempts if max_uses else None,
                user=user,
            )

            return WebSearchExecutionResult(
                tool_use_block=tool_use,
                result_block=self._create_error_result(tool_use.id, error_code, error_message),
                web_search_count=0,
                error_message=error_message,
            )

    def _log_search(
        self,
        query: str,
        status: WebSearchStatus,
        start_time: float,
        result_count: int,
        status_code: int,
        results: list[dict[str, str]] | None = None,
        error_message: str | None = None,
        max_uses: int | None = None,
        current_use: int | None = None,
        user: RequestUserContext | None = None,
    ) -> None:
        """Log a web search operation if logging is configured."""
        try:
            # Identity arrives by argument, deliberately NOT from a request
            # ContextVar: the streaming continuation runs in the response task,
            # a different asyncio task than the pipeline that captured it.
            user_id = user.user_id if user else None
            user_identity = user.user_identity if user else None
            api_key_name = user.api_key_name if user else None
            auth_method = user.auth_method if user else None

            entry = WebSearchLogEntry(
                query=query,
                status=status,
                result_count=result_count,
                results=results or [],
                error_message=error_message,
                status_code=status_code,
                response_time_ms=int((time.time() - start_time) * 1000),
                provider=self._provider.name,
                max_uses=max_uses,
                current_use=current_use,
            )
            record_web_search(
                entry,
                user_id=user_id,
                user_identity=user_identity,
                api_key_name=api_key_name,
                auth_method=auth_method,
            )
        except Exception:
            logger.debug("Failed to log web search operation", exc_info=True)

    async def inject_results_into_response(
        self,
        response: InternalResponse,
        tool_config: WebSearchToolConfig | None = None,
        request_id: str | None = None,
        counter: SearchCounter | None = None,
        user: RequestUserContext | None = None,
    ) -> tuple[InternalResponse, list[tuple[ServerToolUseBlock, WebSearchExecutionResult]]]:
        """Execute the response's web_search calls and inject their result blocks.

        Returns the modified response and the ``(ServerToolUseBlock, result)``
        pairs callers use to build a continuation request (the non-streaming
        counterpart of the streaming continuation loop).
        """
        web_search_blocks = []
        other_blocks = []

        for block in response.output:
            if self.is_web_search_server_tool_use(block):
                web_search_blocks.append(block)
            else:
                other_blocks.append(block)

        if not web_search_blocks:
            return response, []

        output_blocks: list[ContentBlock] = []
        search_results: list[tuple[ServerToolUseBlock, WebSearchExecutionResult]] = []
        total_search_count = 0
        counter = self._counter_for(counter)

        for tool_use in web_search_blocks:
            if isinstance(tool_use, ToolUseBlock):
                tool_use = ServerToolUseBlock(
                    id=server_tool_id(tool_use.id),
                    name=tool_use.name,
                    input=tool_use.input,
                )
            assert isinstance(tool_use, ServerToolUseBlock)
            execution_result = await self.execute_search(
                tool_use, tool_config, request_id, counter=counter, user=user
            )
            search_results.append((tool_use, execution_result))
            output_blocks.append(execution_result.tool_use_block)
            output_blocks.append(execution_result.result_block)
            total_search_count += execution_result.web_search_count

        # Rebuild output: Anthropic expects text blocks before the
        # tool_use/tool_result pairs, and this interleaves each use with its result.
        response.output = other_blocks + output_blocks

        if total_search_count > 0:
            server_tool_use = response.provider_info.get("server_tool_use", {})
            current_count = server_tool_use.get("web_search_requests", 0)
            server_tool_use["web_search_requests"] = current_count + total_search_count
            response.provider_info["server_tool_use"] = server_tool_use

        return response, search_results

    def _create_error_result(
        self,
        tool_use_id: str,
        error_code: str,
        error_message: str,
    ) -> WebSearchToolResultBlock:
        """Build the Anthropic error result block for a failed search.

        ``error_code`` must be one of the wire's Anthropic-compatible codes.
        """
        error_content = orjson.dumps(
            {
                "type": "web_search_tool_result_error",
                "error_code": error_code,
            }
        ).decode()
        return WebSearchToolResultBlock(
            tool_use_id=tool_use_id,
            content=error_content,
            is_error=True,
        )

    def decode_search_results(self, result_block: WebSearchToolResultBlock) -> str:
        if isinstance(result_block.content, str):
            return result_block.content
        results = []
        items = result_block.content
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict):
                    item_dict = cast("dict[str, Any]", item)
                    # Accept the official ``encrypted_content`` and the legacy
                    # internal ``encoded_content`` spelling.
                    raw = item_dict.get("encrypted_content") or item_dict.get("encoded_content", "")
                    content = base64.b64decode(raw).decode("utf-8")
                    results.append(
                        {
                            "url": item_dict.get("url", ""),
                            "title": item_dict.get("title", ""),
                            "snippet": content,
                        }
                    )
        return orjson.dumps({"results": results}).decode()

    def _encode_content(self, content: str) -> str:
        """Base64-encode a snippet for the wire's ``encrypted_content`` field.

        Encoding, not encryption: Anthropic's own scheme is more elaborate.
        """
        return base64.b64encode(content.encode("utf-8")).decode("utf-8")

    def _generate_encoded_index(self, url: str, index: int) -> str:
        """Opaque per-result id that multi-turn citations reference.

        Encoding, not encryption; the random nonce keeps ids unique across
        repeated searches of the same URL.
        """
        nonce = secrets.token_hex(8)
        data = f"{url}:{index}:{nonce}"
        hashed = hashlib.sha256(data.encode()).digest()
        return base64.b64encode(hashed).decode("utf-8")

    async def close(self) -> None:
        await self._provider.close()
