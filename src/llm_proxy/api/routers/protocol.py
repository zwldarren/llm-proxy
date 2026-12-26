"""Dynamic protocol router factory.

Builds one router per registered protocol with concrete typed endpoints, so
OpenAPI documentation survives instead of a wildcard route.
"""

import asyncio
import secrets
import time
from collections.abc import Awaitable, Callable
from typing import Any

import orjson
from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from llm_proxy.api.context import (
    build_decisions_request_context,
    build_embeddings_request_context,
    build_images_request_context,
    build_request_context,
    build_rerank_request_context,
    build_speech_request_context,
    build_systemone_request_context,
    build_transcription_request_context,
    build_translation_request_context,
)
from llm_proxy.api.dependencies import get_request_identity, require_any_auth
from llm_proxy.api.fast_path import FastPathEntry
from llm_proxy.api.keepalive import (
    await_with_disconnect_monitor,
    await_with_keepalive,
    supports_keepalive,
)
from llm_proxy.api.utils import (
    add_info_endpoint,
    create_standard_router,
    create_traced_handler,
)
from llm_proxy.config.manager import resolve_keepalive_params
from llm_proxy.core.exceptions import ConfigurationError
from llm_proxy.core.request_facts import facts_for
from llm_proxy.core.request_type import RequestType
from llm_proxy.observability.logger import get_logger
from llm_proxy.protocols.base import ProtocolEndpoint
from llm_proxy.protocols.openresponses.store import ResponseStore
from llm_proxy.protocols.registry import get_protocols_info
from llm_proxy.services import runtime_services

logger = get_logger(__name__)

# Non-chat protocol context builders; add a protocol type here, not a flag + elif.
_NON_CHAT_CONTEXT_BUILDERS: frozendict[str, Any] = frozendict(
    {
        "embeddings": build_embeddings_request_context,
        "rerank": build_rerank_request_context,
        "image_generations": lambda r, fr: build_images_request_context(
            r, fr, request_type=RequestType.IMAGE_GENERATION
        ),
        "image_edits": lambda r, fr: build_images_request_context(
            r, fr, request_type=RequestType.IMAGE_EDIT
        ),
        "speech": build_speech_request_context,
        "systemone": build_systemone_request_context,
        "openai_decisions": build_decisions_request_context,
        "transcription": build_transcription_request_context,
        "translation": build_translation_request_context,
    }
)


def _create_endpoint_fn(
    endpoint: ProtocolEndpoint,
    middleware: list[Callable[[Any, Request], Awaitable[None]]],
) -> Callable[[Any, Request], Awaitable[Any]]:
    """Run one protocol request through its middleware and the UnifiedProcessor."""
    protocol_name = endpoint.name

    async def handle_protocol_request(request: Any, fastapi_request: Request) -> Any:
        # Multipart protocols parse the HTTP request themselves.
        if request is None:
            if endpoint.parse_http_request is not None:
                request = await endpoint.parse_http_request(fastapi_request)
            else:
                raise ConfigurationError(
                    f"Protocol '{protocol_name}' has no request_model and no "
                    "parse_http_request function"
                )

        # Stash the parsed model for early-failure logging (multipart protocols
        # bypass the stash in create_traced_handler).
        if request is not None and hasattr(request, "model_dump"):
            facts_for(fastapi_request).parsed_request_body = request

        for mw in middleware:
            await mw(request, fastapi_request)

        processor = runtime_services(fastapi_request).protocol_processor(protocol_name)
        if processor is None:
            raise ConfigurationError(
                f"{protocol_name}_processor not initialized. "
                "Ensure lifespan is properly configured."
            )

        builder = _NON_CHAT_CONTEXT_BUILDERS.get(protocol_name)
        if builder is not None:
            context = await builder(request, fastapi_request)
        else:
            context = await build_request_context(
                request, fastapi_request, protocol_name=protocol_name
            )

        # OpenResponses ``background`` mode: answer immediately with an
        # in_progress response, run the request as a task, then persist the result
        # so GET /v1/responses/{id} can retrieve it.
        if protocol_name == "openresponses" and getattr(request, "background", False):
            process_coro = processor.process(
                protocol_request=request, req=fastapi_request, context=context
            )
            return await _run_background_openresponses(
                request, fastapi_request, context, process_coro
            )

        # The proxy owns background mode (ADR-0067); ``background_options`` is
        # only valid alongside an upstream background job, so drop it here.
        if (
            protocol_name == "openresponses"
            and getattr(request, "background_options", None) is not None
        ):
            request.background_options = None

        process_coro = processor.process(
            protocol_request=request, req=fastapi_request, context=context
        )

        # CDN proxies (e.g. Cloudflare) abort requests that stay silent for
        # ~100s; slow non-streaming requests opt into whitespace heartbeats.
        keepalive = resolve_keepalive_params(
            runtime_services(fastapi_request).config_manager_or_none()
        )
        is_stream = bool(getattr(request, "stream", False))
        if keepalive.enabled and supports_keepalive(protocol_name, is_stream):
            return await await_with_keepalive(
                process_coro,
                grace_seconds=keepalive.grace_seconds,
                interval_seconds=keepalive.interval_seconds,
                request=fastapi_request,
            )

        # Otherwise poll for client disconnects so abandoned requests stop
        # generating and are logged as failures.
        return await await_with_disconnect_monitor(process_coro, fastapi_request)

    return handle_protocol_request


async def _run_background_openresponses(
    request: Any,
    fastapi_request: Request,
    context: Any,
    process_coro: Any,
) -> JSONResponse:
    """Run an OpenResponses request in the background and return immediately.

    The id is generated upfront and an ``in_progress`` placeholder is stored so
    ``GET /v1/responses/{id}`` is pollable right away; the final result overwrites it.
    """
    response_id = f"resp_{secrets.token_hex(12)}"
    model = getattr(request, "model", "") or ""
    created_at = int(time.time())

    # Background responses must be persisted for polling, so force the store flag
    # on; streaming has no consumer in background mode, so run non-streaming.
    if hasattr(request, "store"):
        request.store = True
    if hasattr(request, "stream"):
        request.stream = False
    # The proxy runs background mode itself, so the upstream call must be
    # synchronous: a forwarded ``background`` makes a native upstream answer
    # ``queued`` and the stored body never becomes terminal. Both fields go to
    # ``None`` so ``model_dump(exclude_none=True)`` omits them, and the
    # RequestExecutionStage must not persist a duplicate orphaned copy under the
    # inner response id (ADR-0067).
    if hasattr(request, "background"):
        request.background = None
    if hasattr(request, "background_options"):
        request.background_options = None
    if context is not None:
        context.skip_response_store = True

    redis_client = runtime_services(fastapi_request).redis_client()
    api_key_name = get_request_identity(fastapi_request).api_key_name
    store: ResponseStore | None = None
    if redis_client is not None and api_key_name:
        store = ResponseStore(redis_client=redis_client)

    if store is None:
        # Without response storage the placeholder would never resolve and the
        # client would poll a dangling id forever; fail fast instead of returning
        # a 200 that can never complete.
        process_coro.close()
        raise ConfigurationError(
            message="Background mode requires response storage. Redis must be enabled "
            "and the request must be authenticated with an API key.",
            code="redis_not_available",
            status_code=503,
        )

    in_progress_body = {
        "id": response_id,
        "object": "response",
        "created_at": created_at,
        "completed_at": None,
        "status": "in_progress",
        "model": model,
        "output": [],
        "store": True,
        "background": True,
    }

    # Persist the placeholder now so polling succeeds while the request runs.
    placeholder_stored = False
    if store is not None and api_key_name:
        try:
            await store.store(api_key_name, response_id, in_progress_body)
            placeholder_stored = True
        except Exception:  # noqa: BLE001 - storage failure must not fail the request
            logger.error(f"Failed to store in_progress response {response_id}", exc_info=True)

    async def _background_execute() -> None:
        try:
            response = await process_coro
            body = orjson.loads(response.body)
        except asyncio.CancelledError:
            # Cancelled by POST /v1/responses/{id}/cancel, which already wrote the
            # terminal ``cancelled`` body to Redis.
            return
        except Exception as exc:  # noqa: BLE001 - persist failures too
            logger.error(f"Background response {response_id} failed: {exc}")
            body = None
        # A provider 4xx/5xx leaves an error-handler body, not a response object;
        # storing it would make GET /v1/responses/{id} 500 on missing required
        # fields, so normalize it into a spec-shaped failed response.
        if not isinstance(body, dict) or body.get("object") != "response":
            error_payload: dict[str, Any] | None = None
            if isinstance(body, dict):
                raw_error = body.get("error")
                if isinstance(raw_error, dict):
                    error_payload = {
                        "code": raw_error.get("code") or "server_error",
                        "message": raw_error.get("message") or "Background request failed",
                        "type": raw_error.get("type") or "server_error",
                        "param": raw_error.get("param"),
                    }
            body = {
                "id": response_id,
                "object": "response",
                "created_at": created_at,
                "completed_at": int(time.time()),
                "status": "failed",
                "model": model,
                "output": [],
                "error": error_payload
                or {
                    "code": "server_error",
                    "message": "Background request failed",
                    "type": "server_error",
                    "param": None,
                },
            }
        body["id"] = response_id
        body["store"] = True
        body["background"] = True
        body["created_at"] = created_at
        if body.get("status") in ("queued", "in_progress"):
            body["status"] = "completed"
            body["completed_at"] = int(time.time())
        # Stored responses must carry the input so follow-up continuations replay
        # the conversation (the formatted body does not include it).
        input_items = await _background_input_items(request, store, api_key_name)
        if input_items is not None:
            body["input"] = input_items
        if store is not None and api_key_name:
            try:
                # Never overwrite a record the cancel endpoint marked cancelled, or
                # resurrect one the delete endpoint removed while the upstream call
                # was finishing.
                current = await store.retrieve(api_key_name, response_id)
                if (placeholder_stored and current is None) or (
                    isinstance(current, dict) and current.get("status") == "cancelled"
                ):
                    return
                await store.store(api_key_name, response_id, body)
            except Exception:  # noqa: BLE001 - storage failure must not crash the task
                logger.error(f"Failed to store background response {response_id}", exc_info=True)

    task = asyncio.create_task(_background_execute())
    # Keep a strong reference (the event loop holds only weak ones) and retrieve the
    # result so failures are logged instead of surfacing as "Task exception was
    # never retrieved".
    services = runtime_services(fastapi_request)
    background_tasks = services.background_tasks()
    background_tasks.add(task)
    task.add_done_callback(background_tasks.discard)
    if api_key_name:
        response_tasks = services.background_response_tasks()
        task_key = (api_key_name, response_id)
        response_tasks[task_key] = task
        task.add_done_callback(lambda _: response_tasks.pop(task_key, None))
    task.add_done_callback(_log_background_task_failure)

    return JSONResponse(status_code=200, content=in_progress_body)


async def _background_input_items(
    request: Any, store: Any, api_key_name: str | None
) -> list[dict[str, Any]] | None:
    """Materialize the input items to store with a background response.

    Mirrors the WebSocket transport: the previous response's input and output are
    prepended, so a ``previous_response_id`` follow-up replays the conversation.
    """
    try:
        raw_input = request.model_dump(exclude_none=True).get("input")
    except Exception:
        raw_input = getattr(request, "input", None)
    if raw_input is None:
        return None
    if isinstance(raw_input, str):
        raw_items: list[dict[str, Any]] = [
            {"type": "message", "role": "user", "content": raw_input}
        ]
    elif isinstance(raw_input, list):
        raw_items = list(raw_input)
    else:
        raw_items = [raw_input]

    from llm_proxy.protocols.openresponses.handler import ensure_input_item_ids

    prev_id = getattr(request, "previous_response_id", None)
    if prev_id and store is not None and api_key_name:
        try:
            prev = await store.retrieve(api_key_name, prev_id)
        except Exception:
            prev = None
        if prev is not None:
            prev_input = prev.get("input") or []
            if isinstance(prev_input, str):
                prev_input = [{"type": "message", "role": "user", "content": prev_input}]
            elif not isinstance(prev_input, list):
                prev_input = []
            return ensure_input_item_ids(
                [*(prev_input or []), *(prev.get("output") or []), *raw_items]
            )
    return ensure_input_item_ids(raw_items)


def _log_background_task_failure(task: asyncio.Task) -> None:
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        logger.error(f"Background OpenResponses task failed: {exc}", exc_info=exc)


def _with_trailing_slash_variants(paths: list[str]) -> list[str]:
    """Expand paths with their trailing-slash forms, preserving order.

    The SPA catch-all (``GET /{full_path:path}``) partial-matches ahead of
    Starlette's ``redirect_slashes``, so a POST to ``/v1/messages/`` would
    otherwise 405 instead of reaching the endpoint.
    """
    variants: list[str] = []
    for path in paths:
        variants.append(path)
        if not path.endswith("/"):
            variants.append(f"{path}/")
    return list(dict.fromkeys(variants))


def create_protocol_router(
    endpoint: ProtocolEndpoint,
    *,
    include_docs_endpoint: bool = False,
    fast_path_registry: dict[str, FastPathEntry] | None = None,
) -> APIRouter:
    """Create a FastAPI router for a protocol endpoint.

    Concrete typed endpoints keep OpenAPI documentation per protocol.
    ``fast_path_registry`` opts every JSON-body path into the exact-path fast
    path (see :mod:`llm_proxy.api.fast_path`).
    """
    paths = endpoint.paths
    path = paths[0] if paths else ""
    tags = endpoint.tags
    response_model = endpoint.response_model
    middleware = endpoint.middleware

    request_model = endpoint.request_model

    endpoint_fn = _create_endpoint_fn(endpoint, middleware)

    # Endpoints without a request_model (multipart uploads) parse the HTTP request
    # themselves, so only JSON-body paths join the exact-path fast path.
    if fast_path_registry is not None and request_model is not None:
        for fast_path in _with_trailing_slash_variants(paths):
            fast_path_registry[fast_path] = FastPathEntry(
                request_model=request_model, handler=endpoint_fn
            )

    # create_standard_router wraps the handler with create_traced_handler itself;
    # pre-wrapping would double-wrap request_model=None endpoints, whose outer
    # wrapper calls handler_func(None, request).
    router = create_standard_router(
        request_name=f"{endpoint.name}_endpoint",
        request_model=request_model,
        path=path,
        handler=endpoint_fn,
        response_model=response_model,
        tags=tags,
        dependencies=[Depends(require_any_auth)],
    )

    # Register the declared aliases and the trailing-slash forms on the same
    # handler, wrapped once like create_standard_router does, so clients whose
    # base_url omits or doubles /v1 (or ends in a slash) still reach the endpoint.
    for alias_path in _with_trailing_slash_variants(paths)[1:]:
        alias_handler = create_traced_handler(
            f"http_request:{endpoint.name}:alias", endpoint_fn, request_model
        )
        alias_kwargs: dict[str, Any] = {
            "path": alias_path,
            "name": f"{endpoint.name}_endpoint_alias_{alias_path.replace('/', '_')}",
        }
        if response_model is not None:
            alias_kwargs["response_model"] = response_model
        router.post(**alias_kwargs)(alias_handler)
        logger.debug(f"Added path alias '{alias_path}' to protocol '{endpoint.name}'")

    for (
        route_path,
        route_request_model,
        route_response_model,
        route_handler,
    ) in endpoint.additional_routes:
        # Additional routes run inside the same protocol middleware chain as the
        # main endpoint: the anthropic protocol captures client headers
        # (anthropic-beta, Claude Code fingerprint, ...) here, and count_tokens
        # forwards them upstream.
        async def middleware_route_handler(
            request: Any, fastapi_request: Request, _handler=route_handler
        ) -> Any:
            for mw in middleware:
                await mw(request, fastapi_request)
            return await _handler(request, fastapi_request)

        # Trailing-slash variants ride along so the SPA catch-all cannot shadow
        # them (see _with_trailing_slash_variants).
        for variant_path in _with_trailing_slash_variants([route_path]):
            route_trace_name = f"http_request:{endpoint.name}:{variant_path}"
            traced_route_handler = create_traced_handler(
                route_trace_name, middleware_route_handler, route_request_model
            )
            endpoint_kwargs: dict[str, Any] = {
                "path": variant_path,
                "name": f"{endpoint.name}_{variant_path.replace('/', '_')}",
            }
            if route_response_model is not None:
                endpoint_kwargs["response_model"] = route_response_model

            router.post(**endpoint_kwargs)(traced_route_handler)
            logger.debug(f"Added additional route '{variant_path}' to protocol '{endpoint.name}'")

    if include_docs_endpoint:
        _add_protocol_info_endpoint(router, endpoint)

    return router


def _add_protocol_info_endpoint(router: APIRouter, endpoint: ProtocolEndpoint) -> None:
    path = endpoint.paths[0] if endpoint.paths else ""

    info_data = {
        "name": endpoint.name,
        "path": path,
        "description": endpoint.description,
        "request_model": (endpoint.request_model.__name__ if endpoint.request_model else None),
    }

    add_info_endpoint(router, "/info/", endpoint.name, info_data, ["protocols"])


def create_protocol_list_router() -> APIRouter:
    """Create a router listing all registered protocols under ``/v1``."""

    async def list_all_protocols() -> dict[str, Any]:
        return {"protocols": get_protocols_info()}

    router = APIRouter(prefix="/v1", tags=["protocols"])
    router.get("/protocols")(list_all_protocols)

    return router


def create_all_protocol_routers(
    include_docs_endpoint: bool = False,
    fast_path_registry: dict[str, FastPathEntry] | None = None,
) -> list[APIRouter]:
    """Create one router per registered protocol."""
    from llm_proxy.protocols.registry import get_protocol

    routers = []

    for protocol_info in get_protocols_info():
        protocol_name = protocol_info["name"]
        endpoint = get_protocol(protocol_name)

        if endpoint is None:
            logger.warning(f"Could not get protocol endpoint for '{protocol_name}'")
            continue

        router = create_protocol_router(
            endpoint,
            include_docs_endpoint=include_docs_endpoint,
            fast_path_registry=fast_path_registry,
        )
        routers.append(router)

    logger.debug(f"Created {len(routers)} protocol routers")
    return routers


def import_registered_protocol_modules(
    base_module: str = "llm_proxy.protocols",
) -> None:
    """Import every protocol module so its ``@register_protocol`` runs."""
    import importlib
    import pkgutil

    try:
        package = importlib.import_module(base_module)
        package_path = package.__path__

        skip_paths = {"registry", "base_handler", "__pycache__", "base", "streaming"}

        for _, module_name, _ in pkgutil.iter_modules(package_path):
            if module_name in skip_paths:
                continue

            try:
                importlib.import_module(f"{base_module}.{module_name}")
            except ImportError as e:
                logger.warning(f"Failed to import protocol module '{module_name}': {e}")
            except Exception as e:
                logger.error(
                    f"Error importing protocol module '{module_name}': {e}",
                    exc_info=e,
                )

    except ImportError as e:
        logger.error(f"Failed to import base protocol module '{base_module}': {e}")


__all__ = [
    "create_protocol_router",
    "create_protocol_list_router",
    "create_all_protocol_routers",
    "import_registered_protocol_modules",
]
