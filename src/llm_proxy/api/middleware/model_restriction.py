"""Model restriction middleware.

Enforces per-API-key model restrictions on client API endpoints (/v1/*, /servers/*, and
the base_url-tolerant alias paths such as /chat/completions).
"""

import orjson
from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.types import Scope

from llm_proxy.api.middleware.asgi_utils import (
    BodyReader,
    CoreASGIMiddleware,
)
from llm_proxy.core.request_facts import facts_for, get_request_identity
from llm_proxy.observability.log_intake import record_rejection
from llm_proxy.observability.logger import get_logger
from llm_proxy.observability.types import EventType, ResourceType
from llm_proxy.protocols.registry import protocol_name_for_path
from llm_proxy.web_search.alpha_search import ALPHA_SEARCH_PATHS

logger = get_logger(__name__)


def get_model_from_request_body(body: bytes | None) -> str | None:
    if not body:
        return None
    try:
        data = orjson.loads(body)
        return data.get("model") or data.get("model_id")
    except orjson.JSONDecodeError, AttributeError:
        return None


def check_model_restriction(
    api_key_name: str,
    allowed_models: list[str] | None,
    requested_model: str | None,
) -> tuple[bool, str | None]:
    """Whether the requested model is allowed for the API key.

    ``None`` means unrestricted; an empty list means deny-all (e.g. the key/user
    constraint intersection left nothing).
    """
    if allowed_models is None:
        return True, None

    if not requested_model:
        return True, None

    if requested_model in allowed_models:
        return True, None

    if not allowed_models:
        return False, (
            f"API key '{api_key_name}' is not authorized to access any model "
            "(empty allowlist after applying user-level restrictions)."
        )

    return False, (
        f"API key '{api_key_name}' is not authorized to access model '{requested_model}'. "
        f"Allowed models: {', '.join(allowed_models)}"
    )


def check_and_record_model_restriction(
    request: Request,
    *,
    api_key_name: str,
    allowed_models: list[str],
    requested_model: str | None,
    resource_fallback: str,
) -> str | None:
    """Check the allowlist and record the rejection row when the model is denied.

    Returns the operator-facing message on a miss and ``None`` when the model is allowed.
    The HTTP transport renders the miss as a 403 body and the WebSocket transport as an
    error frame, but the decision and the audit row are the same on both, so they live here.
    ``resource_fallback`` names the row's ``resource_id`` when no model was sent.
    """
    allowed, error_message = check_model_restriction(api_key_name, allowed_models, requested_model)
    if allowed:
        return None
    message = error_message or "Model not allowed for this API key"
    record_rejection(
        request,
        status_code=403,
        error_message=message,
        error_type="forbidden",
        event_type=EventType.AUTHORIZATION,
        resource_type=ResourceType.MODEL,
        resource_id=requested_model or resource_fallback,
    )
    return message


async def _dispatch(request: Request, body: BodyReader) -> JSONResponse | None:
    """Reject a request whose model the verified API key may not use.

    Applies to both regular API keys and session API keys (``sk-ui-``).
    """
    # JWT is only for the /api/* admin panel, never for /v1/*.
    identity = get_request_identity(request)
    if identity.auth_method == "jwt":
        return None

    path = request.scope["path"]
    # Alias paths (``/chat/completions``, ``/messages``, ``/v1/v1/...``) carry
    # no ``/v1/`` prefix but are API endpoints and must be restricted too.
    is_api_path = (
        path.startswith("/v1/")
        or path in ALPHA_SEARCH_PATHS
        or protocol_name_for_path(path) is not None
    )
    if not is_api_path and not path.startswith("/servers/"):
        return None

    # /servers/* uses JSON-RPC (no "model" field) and reading the body would starve the
    # mounted MCP proxy ASGI app.
    if path.startswith("/servers/"):
        return None

    allowed_models: list[str] | None = facts_for(request).allowed_models

    # None means unrestricted; an empty list means deny-all and must still be enforced.
    if allowed_models is None:
        return None

    api_key_name: str = get_request_identity(request).api_key_name or "unknown"

    # Handle both JSON and multipart/form-data. The body is always buffered first so the
    # downstream handler still sees it.
    try:
        raw_body = await body.read()
    except Exception:
        raw_body = b""

    if "multipart/form-data" in request.headers.get("content-type", "").lower():
        try:
            form = await request.form()
            model_field = form.get("model")
            # form.get() returns UploadFile | str | None for multipart; only the string
            # value can name a model.
            requested_model = model_field if isinstance(model_field, str) else None
        except Exception:
            requested_model = None
    else:
        requested_model = get_model_from_request_body(raw_body)
    # An authorization miss, not an authentication failure: this key has already been
    # verified, so a disallowed model must not consume the client IP's auth-failure budget
    # (one misconfigured allowlist would lock out the whole address) nor pay the auth delay.
    # Short-circuited here means no endpoint row is written later, so the rejection itself is
    # the only record the operator will see.
    rejection_message = check_and_record_model_restriction(
        request,
        api_key_name=api_key_name,
        allowed_models=allowed_models,
        requested_model=requested_model,
        resource_fallback=api_key_name,
    )
    if rejection_message is not None:
        return JSONResponse(
            status_code=403,
            content={
                "error": {
                    "message": rejection_message,
                    "type": "forbidden",
                    "code": "model_not_allowed",
                }
            },
        )

    return None


class ModelRestrictionMiddleware(CoreASGIMiddleware):
    """Pure-ASGI per-key model restriction enforcement."""

    def should_handle(self, scope: Scope) -> bool:
        path = scope.get("path", "")
        if path.startswith("/servers/"):
            return False
        return (
            path.startswith("/v1/")
            or path in ALPHA_SEARCH_PATHS
            or protocol_name_for_path(path) is not None
        )

    async def dispatch(self, request: Request, body: BodyReader) -> JSONResponse | None:
        return await _dispatch(request, body)
