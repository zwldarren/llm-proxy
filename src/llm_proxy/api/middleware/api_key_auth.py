"""API key authentication middleware for the /v1/* client endpoints.

This module is the /v1/* *transport* of the API-key gate: it owns the path gate
(including the base_url-tolerant protocol alias paths), the CORS preflight
pass-through, and rendering the gate's rejection as a JSONResponse. The gate sequence
itself lives in :mod:`llm_proxy.api.gate` and is shared with the other protected
transports.
"""

from dataclasses import replace

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.responses import Response
from starlette.types import Scope

from llm_proxy.api import gate
from llm_proxy.api.gate import GatePolicy, KeyExtraction
from llm_proxy.api.middleware.asgi_utils import (
    BodyReader,
    CoreASGIMiddleware,
)
from llm_proxy.api.models_endpoint import MODEL_LIST_PATHS, models_endpoint_is_public
from llm_proxy.api.session_cookies import SESSION_API_KEY_COOKIE, csrf_rejection, validate_csrf
from llm_proxy.protocols.registry import protocol_name_for_path
from llm_proxy.services import runtime_services
from llm_proxy.web_search.alpha_search import ALPHA_SEARCH_PATHS

#: The /v1/* transport's gate policy: every check on, strict key extraction.
V1_GATE_POLICY = GatePolicy(
    extraction=KeyExtraction.STRICT,
    allow_session_cookie=True,
)

#: Methods whose /v1/* requests cannot create a billable usage record: a model list, a
#: stored response, a file or a batch listing is the client's own record, not spend.
_READ_ONLY_METHODS = frozenset({"GET", "HEAD"})

#: The policy for those reads: identical except that the budget step is off. A budget caps
#: spending, so a request that cannot spend must not be rejected by it; rejecting the model
#: list stranded every client of an over-budget key with no way to discover what it may call.
V1_READ_GATE_POLICY = replace(V1_GATE_POLICY, budget=False)


async def _dispatch(request: Request, body: BodyReader) -> Response | None:
    """API key authentication for /v1/* endpoints (and their alias paths).

    /servers/* MCP requests are authenticated by MCPProxyMiddleware before they reach
    the main FastAPI middleware stack.
    """
    path = request.scope["path"]
    # Registered protocol paths include the base_url-tolerant aliases
    # (``/chat/completions``, ``/messages``, ``/v1/v1/...``); they must be authenticated
    # like their ``/v1/`` canonical path.
    if (
        not path.startswith(("/v1/", "/servers/"))
        and path not in ALPHA_SEARCH_PATHS
        and protocol_name_for_path(path) is None
    ):
        return None

    # CORS preflight: browsers do not send Authorization on OPTIONS, so the request must
    # reach the CORS middleware (innermost) without auth. MCPProxyMiddleware already passes
    # OPTIONS through for /servers/*.
    if request.method == "OPTIONS":
        return None

    # Required, not optional: this gate used to return early when the config manager was
    # missing, which silently handed the auth decision to whatever dependency the route
    # happened to declare.
    config_manager = runtime_services(request).config_manager()

    # The model list is public unless the operator turns authentication back on. It is
    # the first call most clients make, and some clients assume model discovery needs no
    # key; public access also returns every configured model instead of one key's subset.
    if path in MODEL_LIST_PATHS and models_endpoint_is_public(request.method, config_manager):
        return None

    # JWT is only for the /api/* admin panel: /v1/* and /servers/* always require API key
    # authentication, even when a valid JWT is present. The browser's session-key cookie
    # is ambient, so unsafe calls must also present the double-submit CSRF token; explicit
    # headers are never cross-site and skip this check.
    cookie_key = request.cookies.get(SESSION_API_KEY_COOKIE)
    if (
        cookie_key
        and not request.headers.get("Authorization")
        and not request.headers.get("x-api-key")
        and not validate_csrf(request)
    ):
        return csrf_rejection()

    # A read cannot create spend, so the budget step is off for it; verification, rate
    # limit and lockout still run.
    policy = V1_READ_GATE_POLICY if request.method in _READ_ONLY_METHODS else V1_GATE_POLICY

    rejection = await gate.gate_request(request, policy)
    if rejection is not None:
        return JSONResponse(
            status_code=rejection.status_code,
            content=rejection.body,
            headers=rejection.headers or None,
        )

    return None


class ApiKeyAuthMiddleware(CoreASGIMiddleware):
    def should_handle(self, scope: Scope) -> bool:
        # CORS preflight carries no Authorization and must reach the CORS middleware; the
        # path gate mirrors the dispatch-time early return.
        if scope.get("method") == "OPTIONS":
            return False
        path = scope.get("path", "")
        return (
            path.startswith(("/v1/", "/servers/"))
            or path in ALPHA_SEARCH_PATHS
            or protocol_name_for_path(path) is not None
        )

    async def dispatch(self, request: Request, body: BodyReader) -> Response | None:
        return await _dispatch(request, body)
