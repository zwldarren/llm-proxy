from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel

from llm_proxy.core.request_facts import facts_for
from llm_proxy.observability.logger import get_logger

logger = get_logger(__name__)


def create_traced_handler(
    name: str,
    handler_func: Callable[[Any, Request], Awaitable[Any]],
    request_model: type[BaseModel] | None,
) -> Callable[..., Awaitable[Any]]:
    """Wrap a handler so the parsed request model is recorded on the request facts."""
    if request_model is None:

        async def traced_handler(
            fastapi_request: Request,
        ) -> Any:
            return await handler_func(None, fastapi_request)

        return traced_handler

    async def traced_handler(
        request: BaseModel,
        fastapi_request: Request,
    ) -> Any:
        # Stash the parsed model for early-failure logging (before
        # processor.process() runs). The dump itself is deferred to the failure path, so
        # the happy path pays for a single model_dump, inside UnifiedProcessor.process.
        facts_for(fastapi_request).parsed_request_body = request
        return await handler_func(request, fastapi_request)

    traced_handler.__annotations__["request"] = request_model
    return traced_handler


def create_standard_router(
    request_name: str,
    request_model: type[BaseModel] | None,
    path: str,
    handler: Callable[[Any, Request], Awaitable[Any]],
    response_model: type[BaseModel] | None = None,
    tags: list[str] | None = None,
    prefix: str = "",
    dependencies: list[Any] | None = None,
) -> APIRouter:
    """Build an APIRouter with a single POST endpoint wrapping ``handler``.

    ``request_model=None`` means the route takes no validated body.
    """
    if tags is None:
        tags = [request_name]

    router = APIRouter(prefix=prefix, tags=tags, dependencies=dependencies or [])  # ty: ignore[invalid-argument-type]
    trace_name = f"http_request:{request_name}"
    traced_handler = create_traced_handler(trace_name, handler, request_model)

    endpoint_kwargs: dict[str, Any] = {
        "path": path,
        "name": f"{request_name}_endpoint",
    }

    if response_model is not None:
        endpoint_kwargs["response_model"] = response_model

    router.post(**endpoint_kwargs)(traced_handler)

    logger.debug(
        f"Created router for '{request_name}' with path '{path}' "
        f"and request model '{request_model.__name__ if request_model else 'None'}'"
    )

    return router


def add_info_endpoint(
    router: APIRouter,
    prefix: str,
    info_name: str,
    info_data: dict[str, Any],
    info_tags: list[str] | None = None,
) -> None:
    """Add a GET endpoint returning ``info_data`` at ``{prefix}{info_name}``."""

    async def info() -> dict[str, Any]:
        return info_data

    router.get(
        f"{prefix}{info_name}",
        name=f"{info_name}_info",
        tags=info_tags,  # ty: ignore[invalid-argument-type]
    )(info)
