from enum import Enum
from typing import Any

import httpx2

from llm_proxy.core.exceptions import ProviderError
from llm_proxy.models.conversation import RoleName

UNSUPPORTED_ROLE_PATTERNS = [
    "developer is not one of",
    "'developer' is not one of",
    "role must be one of",
    "role 'developer' is not allowed",
]

#: Upstream rejections of ``role: "system"`` (ChatGPT/Codex backends say
#: "System messages are not allowed"; newer OpenAI chat models ask for
#: ``developer`` instead). Kept separate from the developer patterns so the
#: retry can transform in the right direction.
UNSUPPORTED_SYSTEM_ROLE_PATTERNS = [
    "system messages are not allowed",
    "system message is not allowed",
    "system messages are not supported",
    "system message is not supported",
    "role 'system' is not allowed",
    "system is not one of",
    "'system' is not one of",
    "does not support 'system'",
    "does not support system messages",
    "system role is not supported",
]

CONTEXT_LENGTH_FINISH_REASONS = frozenset(
    {
        "model_context_window_exceeded",
        "context_length",
        "context_length_exceeded",
        "max_context_length_exceeded",
    }
)

RETRYABLE_STREAM_FINISH_REASONS = frozenset(
    {
        "network_error",
        "error",
        "timeout",
        "timeout_error",
        "rate_limit_error",
        "server_error",
        "api_error",
    }
)

# Status codes that fall back to the *next* provider: client (4xx) or server
# (5xx) errors a different provider may satisfy. They are intentionally not
# retried on the *same* provider; the one same-provider retry is the
# developer->system role transform, detected separately via ROLE_ERROR below and
# preserved even for these codes.
RETRYABLE_STATUS_CODES = frozenset(
    {
        401,
        402,
        403,
        404,
        408,
        422,
        429,
        502,
        503,
        504,
    }
)

# Status codes that justify retrying the *same* provider: transient or
# self-healing errors. Client errors (400/401/403/404/422) are excluded because a
# retry cannot fix a bad key or a malformed request, so those go straight to
# fallback.
SAME_PROVIDER_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})

#: Statuses that reject the request rather than report provider ill health.
#: The proxy itself can manufacture one (a credential the target cannot accept),
#: and counting it would open the circuit against an innocent provider.
BREAKER_EXEMPT_STATUS_CODES = frozenset({400, 404, 409, 413, 422})

#: Key-level statuses: the credential, its quota or its rate limit is the
#: problem, so another key of the same provider may succeed. Kept separate from
#: provider-wide failures (5xx, transport) which no key rotation can fix.
KEY_LEVEL_STATUS_CODES = frozenset({401, 402, 403, 429})


def is_key_level_status(status_code: int | None) -> bool:
    """Whether *status_code* is attributable to the selected upstream key."""
    return status_code in KEY_LEVEL_STATUS_CODES


def counts_toward_circuit_breaker(status_code: int | None = None) -> bool:
    """Whether a failed provider attempt should count against its circuit.

    Centralized here beside the retry classifications so every failure path uses
    the same exemption rule instead of maintaining a private status list.
    """
    return status_code not in BREAKER_EXEMPT_STATUS_CODES


# Transport-level transients, retryable on the same provider at any status.
SAME_PROVIDER_RETRYABLE_ERROR_TYPES = frozenset(
    {"rate_limit_error", "timeout_error", "network_error"}
)


class ErrorCategory(Enum):
    """Classification of error types for retry decisions."""

    RETRYABLE = "retryable"
    NON_RETRYABLE = "non_retryable"
    ROLE_ERROR = "role_error"
    CONTEXT_LENGTH_ERROR = "context_length_error"
    UNKNOWN = "unknown"


def _error_strings(error: Exception) -> list[str]:
    texts = [str(error).lower()]
    if isinstance(error, ProviderError):
        if error.original_error:
            texts.append(str(error.original_error).lower())
        texts.append(error.message.lower())
    return texts


def _matches_any(texts: list[str], patterns: list[str]) -> bool:
    lowered = [pattern.lower() for pattern in patterns]
    return any(pattern in text for text in texts for pattern in lowered)


def role_error_direction(error: Exception | None) -> RoleName | None:
    """Which role the upstream rejected, deciding the retry transform direction."""
    if error is None:
        return None
    texts = _error_strings(error)
    if _matches_any(texts, UNSUPPORTED_SYSTEM_ROLE_PATTERNS):
        return "system"
    if _matches_any(texts, UNSUPPORTED_ROLE_PATTERNS):
        return "developer"
    return None


def _is_unsupported_role_error(error: Exception | None) -> bool:
    """Whether the error reports an unsupported role (e.g. ``developer`` or ``system``)."""
    return role_error_direction(error) is not None


def is_context_length_finish_reason(finish_reason: str | None) -> bool:
    if not finish_reason:
        return False
    return finish_reason.lower() in CONTEXT_LENGTH_FINISH_REASONS


def classify_error(
    error: Exception | None = None,
    status_code: int | None = None,
) -> ErrorCategory:
    """Classify an error and/or status code for the retry decision."""
    if isinstance(error, ProviderError) and error.error_type == "context_length_error":
        return ErrorCategory.CONTEXT_LENGTH_ERROR

    if _is_unsupported_role_error(error):
        return ErrorCategory.ROLE_ERROR

    if status_code is not None:
        if status_code in RETRYABLE_STATUS_CODES:
            return ErrorCategory.RETRYABLE
        if status_code == 400:
            return ErrorCategory.NON_RETRYABLE
        if 500 <= status_code < 600:
            return ErrorCategory.RETRYABLE
        if 400 <= status_code < 500:
            return ErrorCategory.NON_RETRYABLE

    if error is not None:
        if isinstance(error, httpx2.TimeoutException):
            return ErrorCategory.RETRYABLE
        if isinstance(error, httpx2.NetworkError):
            return ErrorCategory.RETRYABLE
        if isinstance(error, httpx2.HTTPStatusError) and error.response is not None:
            return classify_error(status_code=error.response.status_code)
        if isinstance(error, ProviderError):
            if error.error_type == "rate_limit_error":
                return ErrorCategory.RETRYABLE
            if error.error_type == "timeout_error":
                return ErrorCategory.RETRYABLE

    return ErrorCategory.UNKNOWN


def is_same_provider_retryable(
    error: Exception | None = None,
    status_code: int | None = None,
) -> bool:
    """Whether the *same* provider should be retried after this error.

    True for transient transport errors (rate-limit / timeout / network) and
    self-healing server errors (408, 429, 5xx); false for client errors, which
    retrying cannot fix. Single source of truth for RetryPolicy's decision.
    """
    if isinstance(error, ProviderError):
        if error.error_type in SAME_PROVIDER_RETRYABLE_ERROR_TYPES:
            return True
        if error.status_code is not None:
            return error.status_code in SAME_PROVIDER_RETRYABLE_STATUS_CODES
    if status_code is not None:
        return status_code in SAME_PROVIDER_RETRYABLE_STATUS_CODES
    return isinstance(error, httpx2.TimeoutException | httpx2.NetworkError)


def is_retryable_stream_finish_reason(finish_reason: Any) -> bool:
    if not isinstance(finish_reason, str):
        return False
    return finish_reason.lower() in RETRYABLE_STREAM_FINISH_REASONS


def error_type_from_stream_finish_reason(finish_reason: str) -> str:
    reason = finish_reason.lower()
    if "network" in reason:
        return "network_error"
    if "timeout" in reason:
        return "timeout_error"
    if "rate" in reason:
        return "rate_limit_error"
    return "api_error"
