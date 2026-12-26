"""MiniMax's in-body error channel.

MiniMax's Chat Completions endpoint answers **HTTP 200** and carries the failure in
``base_resp`` (``{"status_code": N, "status_msg": "..."}``, 0 meaning success);
its Messages and Responses endpoints answer with a real HTTP status instead.
Unmapped, a rate limit or an exhausted balance reaches the client as a successful,
empty answer. The code table is the one MiniMax publishes
(platform.minimax.io/docs/api-reference/errorcode).
"""

from typing import Any

from llm_proxy.core.exceptions import ProviderError

#: MiniMax error code → (HTTP status, OpenAI-style error type).
_MINIMAX_ERROR_CODES: dict[int, tuple[int, str]] = {
    1000: (500, "api_error"),  # unknown error
    1001: (504, "api_error"),  # request timeout
    1002: (429, "rate_limit_error"),  # rate limit
    1004: (401, "authentication_error"),  # not authorized / token mismatch
    1008: (402, "insufficient_quota"),  # insufficient balance
    1013: (500, "api_error"),  # internal server error (legacy)
    1024: (500, "api_error"),  # internal error
    1026: (400, "invalid_request_error"),  # input sensitive
    1027: (400, "invalid_request_error"),  # output sensitive
    1033: (500, "api_error"),  # system error
    1039: (400, "invalid_request_error"),  # token limit
    1040: (400, "invalid_request_error"),  # input audio sensitive
    1041: (429, "rate_limit_error"),  # connection limit
    1042: (400, "invalid_request_error"),  # invisible character ratio limit
    1043: (400, "invalid_request_error"),  # ASR similarity check failed
    1044: (400, "invalid_request_error"),  # clone prompt similarity check failed
    1045: (429, "rate_limit_error"),  # task concurrency rate limit
    1046: (400, "invalid_request_error"),  # prompt rejected by identity policy
    2013: (400, "invalid_request_error"),  # invalid params
    2014: (400, "invalid_request_error"),  # empty input
    2022: (404, "not_found_error"),  # model does not exist
    2037: (400, "invalid_request_error"),  # voice duration too short/long
    2038: (403, "permission_error"),  # voice clone user forbidden
    2039: (409, "conflict_error"),  # voice clone voice id duplicate
    2042: (403, "permission_error"),  # no access to voice_id
    2043: (400, "invalid_request_error"),  # model does not support voice_id
    2045: (429, "rate_limit_error"),  # rate growth limit
    2046: (429, "rate_limit_error"),  # token growth limit
    2047: (429, "rate_limit_error"),  # connection growth limit
    2048: (400, "invalid_request_error"),  # prompt audio too long
    2049: (401, "authentication_error"),  # invalid API key
    2051: (400, "invalid_request_error"),  # audio quality check failed
    2052: (403, "permission_error"),  # insufficient voice slot
    2053: (402, "insufficient_quota"),  # insufficient credit
    2054: (404, "not_found_error"),  # voice id does not exist
    2056: (429, "rate_limit_error"),  # usage limit exceeded
    2057: (401, "authentication_error"),  # not an M Plan token
    2061: (403, "permission_error"),  # token plan does not support model
    2062: (429, "rate_limit_error"),  # M Plan rate limit / no plan
    2064: (503, "api_error"),  # server cluster under high load
    2066: (504, "api_error"),  # request timed out while processing
    2067: (402, "insufficient_quota"),  # usage limit reached, auto-consume off
    2068: (403, "permission_error"),  # plan tier does not support model
    2069: (404, "not_found_error"),  # model no longer available
    20132: (400, "invalid_request_error"),  # invalid samples or voice_id
    2160: (503, "api_error"),  # speech recognition service unavailable
}

#: Fallback for a code MiniMax has not published (or has added since).
_UNKNOWN_ERROR = (502, "api_error")


def _classify_unknown_error(status_code: int, message: str) -> tuple[int, str]:
    """Conservative fallback for an unpublished code, using its message text.

    A deterministic 4xx-looking failure must not become a retryable 502.
    """
    lowered = message.lower()
    if any(word in lowered for word in ("rate limit", "too many", "concurrency")):
        return 429, "rate_limit_error"
    if "timeout" in lowered or "timed out" in lowered:
        return 504, "api_error"
    if any(word in lowered for word in ("not exist", "not found", "no longer")):
        return 404, "not_found_error"
    if any(word in lowered for word in ("not support", "forbidden", "no access", "permission")):
        return 403, "permission_error"
    if any(word in lowered for word in ("balance", "credit", "quota")):
        return 402, "insufficient_quota"
    if any(word in lowered for word in ("invalid api key", "not authorized")):
        return 401, "authentication_error"
    if any(
        word in lowered
        for word in (
            "invalid",
            "sensitive",
            "empty",
            "too long",
            "too short",
            "rejected",
            "duplicate",
            "limit",
        )
    ):
        return 400, "invalid_request_error"
    if any(word in lowered for word in ("server", "temporarily unavailable", "internal")):
        return status_code if 500 <= status_code < 600 else 503, "api_error"
    return _UNKNOWN_ERROR


def base_resp_error(body: dict[str, Any]) -> ProviderError | None:
    """Build the error a body carries in ``base_resp``, or None when it is fine.

    A body without ``base_resp`` (every other upstream, and MiniMax's own
    Messages/Responses wires) is not an error.
    """
    base_resp = body.get("base_resp")
    if not isinstance(base_resp, dict):
        return None
    status_code = base_resp.get("status_code")
    if not isinstance(status_code, int) or isinstance(status_code, bool) or status_code == 0:
        return None

    message = base_resp.get("status_msg") or f"MiniMax error {status_code}"
    mapped = _MINIMAX_ERROR_CODES.get(status_code)
    http_status, error_type = (
        mapped if mapped is not None else _classify_unknown_error(status_code, message)
    )
    return ProviderError(
        message=f"MiniMax error {status_code}: {message}",
        error_type=error_type,
        code=str(status_code),
        status_code=http_status,
        provider_name="minimax",
        original_error=base_resp,
    )


__all__ = ["base_resp_error"]
