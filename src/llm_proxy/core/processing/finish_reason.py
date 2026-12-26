"""Terminal finish-reason capture for the request log.

The client's last frame is not the upstream's reason for ending the turn. Each
tier reports it in its own vocabulary: converted tiers read the transformer,
native tiers read the wire frame, and non-streaming responses read the response
or raw body. ``native_finish_reason`` is recorded when the upstream reports a
second, provider-specific reason alongside the normalized one.
"""

import re
from typing import Any

from llm_proxy.observability.event_context import EventContext
from llm_proxy.streaming.sse_parse import iter_sse_data_events


def record_response_finish_reason(
    event_context: EventContext,
    response: Any,
    protocol_name: str | None = None,
) -> None:
    """Record the terminal reason of a non-streaming response.

    Reads the parsed response first, then the verbatim upstream body the
    passthrough tiers keep in ``provider_info``.
    """
    finish_reason = getattr(response, "finish_reason", None)
    provider_info = getattr(response, "provider_info", None) or {}
    native = provider_info.get("native_finish_reasons")
    if isinstance(native, list):
        # Per-choice reasons (``n`` > 1); the first choice is the turn's.
        native = native[0] if native else None
    if native is None:
        native = provider_info.get("native_finish_reason")
    body = provider_info.get("_raw_response_body")
    if isinstance(body, dict):
        wire_reason, wire_native = _raw_body_finish_reason(body, protocol_name)
        finish_reason = finish_reason or wire_reason
        native = native or wire_native
    event_context.record_finish_reason(
        _string_or_none(finish_reason),
        native=_string_or_none(native),
    )


def _raw_body_finish_reason(
    body: dict[str, Any], protocol_name: str | None
) -> tuple[str | None, str | None]:
    """The (normalized, native) terminal reason inside a verbatim body."""
    if protocol_name == "openai":
        choices = body.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices else None
        if not isinstance(choice, dict):
            return None, None
        native = choice.get("native_finish_reason")
        return (
            _string_or_none(choice.get("finish_reason")),
            _string_or_none(native),
        )

    if protocol_name == "anthropic":
        return _string_or_none(body.get("stop_reason")), None

    if protocol_name == "openresponses":
        native = None
        details = body.get("incomplete_details")
        if isinstance(details, dict):
            native = details.get("reason")
        if not isinstance(native, str) or not native:
            error = body.get("error")
            native = error.get("code") if isinstance(error, dict) else None
        return _string_or_none(body.get("status")), _string_or_none(native)

    return None, None


def _string_or_none(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def record_native_frame_finish_reason(
    event_context: EventContext,
    protocol_name: str | None,
    chunk: Any,
) -> None:
    """Record a terminal reason observed on a native passthrough frame.

    Guards before parsing so the verbatim fast path pays substring checks rather
    than a JSON parse per frame: chat deltas carry a null ``finish_reason`` on
    every chunk, and a Responses delta carries a status the same way.
    """
    if not isinstance(chunk, str):
        return

    if protocol_name == "openai":
        if not _carries_value(chunk, "finish_reason"):
            return
        for _event_type, parsed in iter_sse_data_events(chunk):
            if not isinstance(parsed, dict):
                continue
            for choice in parsed.get("choices") or ():
                if not isinstance(choice, dict):
                    continue
                native = choice.get("native_finish_reason")
                event_context.record_finish_reason(
                    _string_or_none(choice.get("finish_reason")),
                    native=_string_or_none(native),
                )
        return

    if protocol_name == "anthropic":
        if not _carries_value(chunk, "stop_reason"):
            return
        for _event_type, parsed in iter_sse_data_events(chunk):
            if not isinstance(parsed, dict):
                continue
            delta = parsed.get("delta")
            reason = delta.get("stop_reason") if isinstance(delta, dict) else None
            event_context.record_finish_reason(
                _string_or_none(reason) or _string_or_none(parsed.get("stop_reason"))
            )
        return

    if protocol_name == "openresponses":
        # Terminal events only: every Responses event carries a ``status``.
        if not _is_terminal_responses_event(chunk):
            return
        for _event_type, parsed in iter_sse_data_events(chunk):
            if not isinstance(parsed, dict):
                continue
            snapshot = parsed.get("response")
            if not isinstance(snapshot, dict):
                snapshot = parsed
            status = _string_or_none(snapshot.get("status"))
            if status is None:
                continue
            details = snapshot.get("incomplete_details")
            native = details.get("reason") if isinstance(details, dict) else None
            if not isinstance(native, str) or not native:
                error = snapshot.get("error")
                native = error.get("code") if isinstance(error, dict) else None
            event_context.record_finish_reason(status, native=_string_or_none(native))


def _carries_value(chunk: str, key: str) -> bool:
    """Whether a frame sets ``key`` to something other than null.

    A batched frame can carry both a null increment and a non-null terminal
    value (or ``n > 1`` choices); count the non-null occurrences instead of
    rejecting the whole frame when a null spelling appears.
    """
    if f'"{key}"' not in chunk:
        return False
    total = chunk.count(f'"{key}"')
    nulls = len(re.findall(rf'"{re.escape(key)}"\s*:\s*null\b', chunk))
    return total > nulls


def _is_terminal_responses_event(chunk: str) -> bool:
    """Whether a native Responses frame is the terminal snapshot."""
    return (
        "response.completed" in chunk
        or "response.incomplete" in chunk
        or "response.failed" in chunk
    )


__all__ = [
    "record_native_frame_finish_reason",
    "record_response_finish_reason",
]
