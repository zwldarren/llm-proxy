"""Single choke point for scrubbing content out of stored request logs.

``logging.log_input_output`` is the master switch for body logging. The log store
calls :func:`scrub_log_metadata` for every row it builds, so no writer can bypass
it, whether the content is a body or a ``log_metadata`` value. A body kept off the
row carries a marker that says why: ``_bodies_disabled`` (switch off) or
``_sampled_out`` (lost the ``sampling_rate`` draw, or not captured).

Masked headers, the scalar ``error_message`` / ``error_stack_trace`` columns and
the per-attempt failure reasons in ``fallback_attempts`` / ``retry_attempts`` stay:
they are diagnostic metadata rather than content (the fallback reason is the only
record of what went wrong). The upstream payload in
``log_metadata["error_details"]`` is scrubbed.
"""

from typing import Any

#: Stored in place of a body when the master switch is off, distinct from the
#: sampling sentinel. Callers always copy it (``dict(...)``), so the shared constant
#: can never be mutated.
BODIES_DISABLED_MARKER: frozendict[str, Any] = frozendict({"_bodies_disabled": True})

#: Stored in place of a body that lost the ``sampling_rate`` draw.
SAMPLED_OUT_MARKER: frozendict[str, Any] = frozendict({"_sampled_out": True})

#: ``log_metadata`` keys whose values carry user or upstream content; stripped
#: whenever body logging is off: MCP tool arguments and results, web-search queries
#: and results. Metadata that is not content (server name, operation, counts,
#: statuses, hashes) is left alone.
CONTENT_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "mcp_arguments",
        "mcp_result_summary",
        "web_search_query",
        "web_search_results",
    }
)

#: Keys inside ``log_metadata["error_details"]`` that carry the upstream
#: response payload or its message. Classification fields (error type, status
#: code, url, method, …) are kept so the row stays diagnosable.
_ERROR_DETAILS_CONTENT_KEYS: frozenset[str] = frozenset(
    {
        "response_body",
        "original_error",
        # ``HTTPException.detail`` is a free-form message and can echo the
        # offending input; treat it as content like the upstream body.
        "detail",
    }
)


def body_marker(*, bodies_enabled: bool) -> dict[str, Any]:
    """The marker stored in place of an unavailable body.

    A fresh dict each call, so callers can never mutate a shared constant.
    """
    return dict(SAMPLED_OUT_MARKER if bodies_enabled else BODIES_DISABLED_MARKER)


def scrub_log_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    """Strip content-bearing values from ``log_metadata``.

    Returns a dict with content values replaced; the input (often the live
    ``EventContext.metadata``) is never mutated, and a row with nothing to scrub is
    returned unchanged. Fallback/retry attempt entries are not scrubbed: their
    ``error_message`` is the diagnostic reason a provider failed, not a body.
    """
    if not metadata:
        return {}

    content_keys = CONTENT_METADATA_KEYS.intersection(metadata)
    error_details = metadata.get("error_details")
    error_detail_keys = (
        _ERROR_DETAILS_CONTENT_KEYS.intersection(error_details)
        if isinstance(error_details, dict)
        else frozenset()
    )
    if not content_keys and not error_detail_keys:
        return metadata

    scrubbed = dict(metadata)

    for key in content_keys:
        scrubbed[key] = dict(BODIES_DISABLED_MARKER)

    if error_detail_keys and isinstance(error_details, dict):
        scrubbed["error_details"] = {
            **error_details,
            **{key: dict(BODIES_DISABLED_MARKER) for key in error_detail_keys},
        }

    return scrubbed


__all__ = [
    "BODIES_DISABLED_MARKER",
    "CONTENT_METADATA_KEYS",
    "SAMPLED_OUT_MARKER",
    "body_marker",
    "scrub_log_metadata",
]
