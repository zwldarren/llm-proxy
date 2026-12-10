"""MCP server proxy that forwards requests to a backend."""

import asyncio
import time
from typing import Any

from pydantic import BaseModel
lazy from mcp.server import Server, ServerRequestContext
lazy from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
lazy from mcp.types import (
    CallToolRequestParams,
    CallToolResult,
    GetPromptRequestParams,
    GetPromptResult,
    ListPromptsResult,
    ListResourcesResult,
    ListToolsResult,
    PaginatedRequestParams,
    ReadResourceRequestParams,
    ReadResourceResult,
)

from llm_proxy.mcp.backend import BackendConnection
from llm_proxy.observability.log_intake import McpLogEntry, record_mcp_call
from llm_proxy.observability.logger import get_logger
from llm_proxy.observability.types import McpOperationType, McpResourceType

logger = get_logger(__name__)

# The SDK defaults (10 000 sessions, 30 min idle) let one key holder exhaust a
# worker's MCP slots with an initialize loop; these bound the footprint.
MCP_MAX_SESSIONS = 1000
MCP_SESSION_IDLE_TIMEOUT_SECONDS = 600.0

#: Largest result forwarded from an MCP server in one answer, summed over its
#: content blocks. A tool call is model-driven and can repeat, so an unbounded
#: result lets a loose or hostile server hand the worker hundreds of megabytes per
#: turn, memory the proxy holds and then re-sends upstream. The cut is marked in
#: the payload so the model can tell a complete answer from a truncated one.
MCP_MAX_RESULT_BYTES = 8 * 1024 * 1024

#: Fields carrying an MCP content block's payload. Only these are truncated: the
#: ``type``, ``uri`` and ``mimeType`` members must stay intact to remain parseable.
_MCP_CAPPABLE_FIELDS: frozenset[str] = frozenset({"text", "data", "blob"})
_TRUNCATION_MARK = "\n[llm-proxy: truncated at the MCP result size limit]"


def _cap_payload(value: Any, remaining: list[int]) -> tuple[Any, bool]:
    """Cut an MCP result's payload fields down to ``remaining`` bytes.

    Walks pydantic models and lists, truncating only payload fields and leaving
    ``type``/``uri``/``mimeType`` intact so the result stays a valid MCP value.
    Returns the value and whether anything was cut.
    """
    if isinstance(value, str):
        # The cap is a byte budget (``MCP_MAX_RESULT_BYTES``), so measure the
        # encoded form: a CJK text block is three bytes per character and would pass
        # a character check at three times the limit. ``errors="ignore"`` drops the
        # partial codepoint the slice can cut in half.
        encoded = value.encode("utf-8")
        if len(encoded) <= remaining[0]:
            remaining[0] -= len(encoded)
            return value, False
        cut = encoded[: max(0, remaining[0])].decode("utf-8", "ignore")
        remaining[0] = 0
        return cut + _TRUNCATION_MARK, True
    if isinstance(value, BaseModel):
        updates: dict[str, Any] = {}
        truncated = False
        for field in type(value).model_fields:
            current = getattr(value, field, None)
            if field in _MCP_CAPPABLE_FIELDS or isinstance(current, BaseModel | list):
                capped, cut = _cap_payload(current, remaining)
            else:
                continue
            if cut:
                updates[field] = capped
                truncated = True
        return (value.model_copy(update=updates) if truncated else value), truncated
    if isinstance(value, list):
        items: list[Any] = []
        truncated = False
        for item in value:
            capped, cut = _cap_payload(item, remaining)
            items.append(capped)
            truncated = truncated or cut
        return (items if truncated else value), truncated
    return value, False


class MCPServerProxy:
    """MCP server proxy forwarding requests to a backend connection."""

    def __init__(
        self,
        backend: BackendConnection,
        name: str,
    ):
        self._backend = backend
        self._name = name
        self._server = self._create_server()
        self._session_manager: StreamableHTTPSessionManager | None = None
        # The backend connection (stdio/HTTP transport + ClientSession) creates anyio
        # task groups whose cancel scopes are bound to the task that enters them, so
        # the connection lifecycle is owned by a dedicated background task: the scopes
        # never leak onto a request task (which would corrupt Starlette's
        # BaseHTTPMiddleware task group on exit), and connect and disconnect run in
        # the same task.
        self._backend_task: asyncio.Task[None] | None = None
        self._backend_stop: asyncio.Event = asyncio.Event()
        self._backend_ready: asyncio.Event = asyncio.Event()
        self._backend_error: BaseException | None = None

    def _create_server(self) -> Server[Any]:
        """Create the low-level MCP server with request handlers wired to the backend."""
        return Server(
            self._name,
            on_list_tools=self._handle_list_tools,
            on_call_tool=self._handle_call_tool,
            on_list_resources=self._handle_list_resources,
            on_read_resource=self._handle_read_resource,
            on_list_prompts=self._handle_list_prompts,
            on_get_prompt=self._handle_get_prompt,
        )

    async def _handle_list_tools(
        self,
        ctx: ServerRequestContext[Any, Any],
        params: PaginatedRequestParams | None,
    ) -> ListToolsResult:
        start_time = time.time()
        error_msg = None
        status_code = 200
        result_count = 0

        try:
            result = await self._backend.list_tools()
            result_count = len(result.tools)
            return result
        except Exception as e:
            status_code = 500
            error_msg = str(e)
            raise
        finally:
            self._log_operation(
                operation=McpOperationType.TOOL_LIST,
                resource_type=McpResourceType.TOOL,
                start_time=start_time,
                status_code=status_code,
                result_summary={"count": result_count},
                error_message=error_msg,
            )

    async def _handle_call_tool(
        self,
        ctx: ServerRequestContext[Any, Any],
        params: CallToolRequestParams,
    ) -> CallToolResult:
        name = params.name
        arguments = params.arguments or {}
        start_time = time.time()
        error_msg = None
        status_code = 200
        result_summary: dict = {}

        try:
            result = await self._backend.call_tool(name, arguments)
            result, truncated = _cap_payload(result, [MCP_MAX_RESULT_BYTES])
            # Summarize result (don't log full content)
            result_summary = {
                # pydantic exposes the field as ``is_error``; the camelCase wire
                # alias is not an attribute, so ``hasattr(result, "isError")`` was
                # always False and every call was logged as successful.
                "is_error": bool(getattr(result, "is_error", False)),
                "content_count": len(result.content) if result.content else 0,
            }
            if truncated:
                result_summary["truncated"] = True
            return result
        except Exception as e:
            status_code = 500
            error_msg = str(e)
            raise
        finally:
            self._log_operation(
                operation=McpOperationType.TOOL_CALL,
                resource_type=McpResourceType.TOOL,
                resource_name=name,
                arguments=arguments,
                start_time=start_time,
                status_code=status_code,
                result_summary=result_summary,
                error_message=error_msg,
            )

    async def _handle_list_resources(
        self,
        ctx: ServerRequestContext[Any, Any],
        params: PaginatedRequestParams | None,
    ) -> ListResourcesResult:
        start_time = time.time()
        error_msg = None
        status_code = 200
        result_count = 0

        try:
            result = await self._backend.list_resources()
            result_count = len(result.resources)
            return result
        except Exception as e:
            status_code = 500
            error_msg = str(e)
            raise
        finally:
            self._log_operation(
                operation=McpOperationType.RESOURCE_LIST,
                resource_type=McpResourceType.RESOURCE,
                start_time=start_time,
                status_code=status_code,
                result_summary={"count": result_count},
                error_message=error_msg,
            )

    async def _handle_read_resource(
        self,
        ctx: ServerRequestContext[Any, Any],
        params: ReadResourceRequestParams,
    ) -> ReadResourceResult:
        uri = str(params.uri)
        start_time = time.time()
        error_msg = None
        status_code = 200
        result_summary: dict = {}

        try:
            result = await self._backend.read_resource(uri)
            result, truncated = _cap_payload(result, [MCP_MAX_RESULT_BYTES])
            if truncated:
                result_summary["truncated"] = True
            return result
        except Exception as e:
            status_code = 500
            error_msg = str(e)
            raise
        finally:
            self._log_operation(
                operation=McpOperationType.RESOURCE_READ,
                resource_type=McpResourceType.RESOURCE,
                resource_name=uri,
                start_time=start_time,
                status_code=status_code,
                result_summary=result_summary,
                error_message=error_msg,
            )

    async def _handle_list_prompts(
        self,
        ctx: ServerRequestContext[Any, Any],
        params: PaginatedRequestParams | None,
    ) -> ListPromptsResult:
        start_time = time.time()
        error_msg = None
        status_code = 200
        result_count = 0

        try:
            result = await self._backend.list_prompts()
            result_count = len(result.prompts)
            return result
        except Exception as e:
            status_code = 500
            error_msg = str(e)
            raise
        finally:
            self._log_operation(
                operation=McpOperationType.PROMPT_LIST,
                resource_type=McpResourceType.PROMPT,
                start_time=start_time,
                status_code=status_code,
                result_summary={"count": result_count},
                error_message=error_msg,
            )

    async def _handle_get_prompt(
        self,
        ctx: ServerRequestContext[Any, Any],
        params: GetPromptRequestParams,
    ) -> GetPromptResult:
        name = params.name
        arguments = params.arguments or {}
        start_time = time.time()
        error_msg = None
        status_code = 200
        result_summary: dict = {}

        try:
            result = await self._backend.get_prompt(name, arguments)
            result, truncated = _cap_payload(result, [MCP_MAX_RESULT_BYTES])
            if truncated:
                result_summary["truncated"] = True
            return result
        except Exception as e:
            status_code = 500
            error_msg = str(e)
            raise
        finally:
            self._log_operation(
                operation=McpOperationType.PROMPT_GET,
                resource_type=McpResourceType.PROMPT,
                resource_name=name,
                arguments=arguments,
                start_time=start_time,
                status_code=status_code,
                result_summary=result_summary,
                error_message=error_msg,
            )

    def _log_operation(
        self,
        operation: McpOperationType,
        resource_type: McpResourceType,
        start_time: float,
        status_code: int,
        resource_name: str | None = None,
        arguments: dict | None = None,
        result_summary: dict | None = None,
        error_message: str | None = None,
    ) -> None:
        try:
            entry = McpLogEntry(
                server_name=self._name,
                operation=operation,
                resource_type=resource_type,
                resource_name=resource_name,
                arguments=arguments or {},
                result_summary=result_summary or {},
                error_message=error_message,
                status_code=status_code,
                response_time_ms=int((time.time() - start_time) * 1000),
            )
            record_mcp_call(entry)
        except Exception:
            logger.debug("Failed to log MCP operation", exc_info=True)

    async def start(self) -> None:
        """Start the proxy by connecting to the backend.

        The connection is established in a dedicated background task (see
        ``_run_backend``) so the anyio cancel scopes created by the transports and
        ``ClientSession`` are owned by it, not by the request task whose
        ``BaseHTTPMiddleware`` task group must still exit cleanly.
        """
        logger.debug(f"[{self._name}] Starting MCP proxy")
        # Fresh events so start() can be called again after stop().
        self._backend_stop = asyncio.Event()
        self._backend_ready = asyncio.Event()
        self._backend_error = None
        self._backend_task = asyncio.create_task(self._run_backend())
        await self._backend_ready.wait()
        if self._backend_error is not None:
            # connect() failed; the background task has already exited.
            await self._backend_task
            raise self._backend_error
        logger.debug(f"[{self._name}] MCP proxy started")

    async def _run_backend(self) -> None:
        """Own the backend connection lifecycle in a dedicated task.

        ``connect`` (entering the transport and ``ClientSession`` contexts) and
        ``disconnect`` (exiting them) both run here, in one task, as anyio
        requires; once connected the task idles until ``stop`` signals it.
        """
        try:
            await self._backend.connect()
        except Exception as exc:
            self._backend_error = exc
            self._backend_ready.set()
            return
        self._backend_ready.set()
        try:
            await self._backend_stop.wait()
        finally:
            try:
                await self._backend.disconnect()
            except Exception:
                logger.warning(f"[{self._name}] Error disconnecting backend", exc_info=True)

    async def stop(self) -> None:
        """Stop the proxy and disconnect from the backend.

        Signals the background task and waits, so the transport/``ClientSession``
        cancel scopes are exited by the task that entered them.
        """
        logger.info(f"[{self._name}] Stopping MCP proxy")
        self._backend_stop.set()
        if self._backend_task is not None:
            try:
                await self._backend_task
            except Exception:
                logger.warning(f"[{self._name}] Backend task ended with error", exc_info=True)
        logger.info(f"[{self._name}] MCP proxy stopped")

    def create_session_manager(self) -> StreamableHTTPSessionManager:
        """Create the streamable-HTTP session manager for this proxy."""
        self._session_manager = StreamableHTTPSessionManager(
            self._server,
            json_response=True,
            max_sessions=MCP_MAX_SESSIONS,
            session_idle_timeout=MCP_SESSION_IDLE_TIMEOUT_SECONDS,
        )
        return self._session_manager

    @property
    def server(self) -> Server:
        return self._server

    async def get_raw_capabilities(self) -> dict[str, list[dict[str, str | None]]]:
        tools: list[dict[str, str | None]] = []
        prompts: list[dict[str, str | None]] = []
        resources: list[dict[str, str | None]] = []

        try:
            result = await self._backend.list_tools()
            tools = [{"name": t.name, "description": t.description} for t in result.tools]
        except Exception:
            logger.warning(f"[{self._name}] Failed to list tools", exc_info=True)

        try:
            result = await self._backend.list_prompts()
            prompts = [{"name": p.name, "description": p.description} for p in result.prompts]
        except Exception:
            logger.warning(f"[{self._name}] Failed to list prompts", exc_info=True)

        try:
            result = await self._backend.list_resources()
            resources = [{"name": r.name, "description": r.description} for r in result.resources]
        except Exception:
            logger.warning(f"[{self._name}] Failed to list resources", exc_info=True)

        return {"tools": tools, "prompts": prompts, "resources": resources}
