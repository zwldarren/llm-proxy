"""The one builder for the client-visible ``usage`` object.

The streaming snapshot, the non-streaming formatter and ``/responses/compact`` all call
it, so both transports carry the same counters for the same ``InternalResponse``.

The shape is the OpenAI ``ResponseUsage``, with ``input_tokens_details`` carrying both
cache counters: the spec's ``InputTokensDetails`` names only ``cached_tokens`` and sets
no ``additionalProperties: false``, so the extra key is a permitted superset."""

from collections.abc import Mapping
from typing import Any


def build_usage_payload(
    *,
    input_tokens: int = 0,
    output_tokens: int = 0,
    total_tokens: int | None = None,
    cached_tokens: int = 0,
    cache_write_tokens: int = 0,
    cache_write_long_tokens: int = 0,
    reasoning_tokens: int = 0,
    input_details: Mapping[str, Any] | None = None,
    output_details: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the ``usage`` object every OpenResponses body emits.

    ``input_tokens`` includes the cache counters and ``total_tokens`` is computed when the
    provider reported none. Provider details merge over the defaults, skipping ``None``."""
    details_in: dict[str, Any] = {
        "cached_tokens": cached_tokens,
        "cache_write_tokens": cache_write_tokens,
    }
    if cache_write_long_tokens:
        details_in["cache_write_tokens_details"] = {"ttl_12h_tokens": cache_write_long_tokens}
    for key, value in (input_details or {}).items():
        if value is not None:
            details_in[key] = value

    details_out: dict[str, Any] = {"reasoning_tokens": reasoning_tokens}
    for key, value in (output_details or {}).items():
        if value is not None:
            details_out[key] = value

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": (
            total_tokens if total_tokens is not None else input_tokens + output_tokens
        ),
        "input_tokens_details": details_in,
        "output_tokens_details": details_out,
    }


__all__ = ["build_usage_payload"]
