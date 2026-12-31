"""Codex standalone web search router (``POST /v1/alpha/search``)."""

from fastapi import APIRouter, Depends, Request

from llm_proxy.api.dependencies import (
    get_config_from_state,
    get_http_client,
    require_any_auth,
)
from llm_proxy.core.context import RequestUserContext
from llm_proxy.core.request_facts import get_request_identity
from llm_proxy.services import runtime_services
from llm_proxy.web_search.alpha_search import (
    ALPHA_SEARCH_PATHS,
    AlphaSearchRequest,
    AlphaSearchResponse,
    execute_alpha_search,
)
from llm_proxy.web_search.runtime import ensure_web_search_interceptor

router = APIRouter(tags=["web_search"], dependencies=[Depends(require_any_auth)])


async def alpha_search(body: AlphaSearchRequest, request: Request) -> AlphaSearchResponse:
    """Handle Codex ``web.run`` calls via the configured web search provider."""
    config = await get_config_from_state(request)
    interceptor = await ensure_web_search_interceptor(
        request.app,
        config.server_params.web_search,
    )
    services = runtime_services(request)
    http_client = (
        await get_http_client(request) if services.http_client_or_none() is not None else None
    )
    identity = get_request_identity(request)
    user = RequestUserContext(
        user_id=identity.user_id,
        user_identity=identity.user,
        api_key_name=identity.api_key_name,
        auth_method=identity.auth_method,
    )
    owner = identity.api_key_name or identity.user or "_anon"
    return await execute_alpha_search(
        body,
        interceptor=interceptor,
        user=user,
        owner=owner,
        http_client=http_client,
        cache=services.alpha_search_cache(),
    )


for _path in sorted(ALPHA_SEARCH_PATHS):
    router.post(_path, response_model=AlphaSearchResponse)(alpha_search)
