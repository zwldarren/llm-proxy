"""OpenResponses spec error-code mapping.

Shared by the HTTP error middleware and the streaming ``response.failed`` event
builder so both transports emit the same spec code for the same error. The spec
enum is a superset of the OpenAI Chat error types, and mapping to the most
specific code keeps HTTP bodies, streaming ``error`` events and the WebSocket
envelope consistent.
"""

# OpenAI-style error types → OpenResponses spec error codes.
_ERROR_TYPE_TO_SPEC_CODE: frozendict[str, str] = frozendict(
    {
        "invalid_request_error": "invalid_request",
        "authentication_error": "authentication_failed",
        "permission_error": "permission_denied",
        "not_found_error": "not_found",
        "rate_limit_error": "too_many_requests",
        "api_error": "server_error",
        "provider_error": "server_error",
        "model_error": "model_error",
        "server_error": "server_error",
        "context_length_exceeded": "context_length_exceeded",
        "content_filter": "content_filter",
    }
)

# Path prefixes served by the OpenResponses protocol (canonical path plus the
# tolerated aliases registered in ``protocols/openresponses/handler.py``).
OPENRESPONSES_PATH_PREFIXES: tuple[str, ...] = (
    "/v1/responses",
    "/responses",
    "/v1/v1/responses",
)


def is_openresponses_path(path: str) -> bool:
    """Whether a request path belongs to the OpenResponses protocol."""
    return path.startswith(OPENRESPONSES_PATH_PREFIXES)


def openresponses_error_code(error_type: str | None) -> str:
    """Map an error type to the spec code; unknown types pass through unchanged.

    They may already be spec codes raised directly
    (``previous_response_not_found``), which must not be collapsed. Empty/None
    defaults to ``server_error``.
    """
    if not error_type:
        return "server_error"
    return _ERROR_TYPE_TO_SPEC_CODE.get(error_type, error_type)


def client_error_message(exc: Exception, *, fallback: str = "Internal server error") -> str:
    """Return client-safe error text for a 4xx, generic text for a 5xx.

    Server-side failures can embed upstream URLs, credentials or stack details,
    so the streaming and WebSocket paths share one redaction policy.
    """
    status = getattr(exc, "status_code", None) or 500
    if status >= 500:
        return fallback
    return str(exc) or fallback


__all__ = [
    "OPENRESPONSES_PATH_PREFIXES",
    "client_error_message",
    "is_openresponses_path",
    "openresponses_error_code",
]
