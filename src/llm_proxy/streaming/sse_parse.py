"""Spec-tolerant SSE parsing for raw-upstream stream consumers.

The SSE spec makes ``data:{...}`` and ``data: {...}`` equivalent (the value is
everything after the first colon with at most one leading space stripped), and
upstreams disagree about the space: Kimi Code's Anthropic Messages endpoint
sends ``event:message_delta`` / ``data:{...}``. Every parser that consumes **raw
upstream** frames must use these helpers; consumers of the proxy's own
re-encoded SSE (always spaced) are exempt.
"""

from collections.abc import Iterator
from typing import Any

import orjson
from orjson import JSONDecodeError


def split_sse_field(line: str) -> tuple[str, str]:
    """Split one SSE line into ``(field, value)``; one leading space is stripped."""
    field, _, value = line.partition(":")
    if value.startswith(" "):
        value = value[1:]
    return field, value


def parse_sse_data_line(line: str) -> str | None:
    """Payload of an SSE ``data:`` line, stripped; ``None`` for other lines or empty payloads."""
    field, value = split_sse_field(line)
    if field != "data":
        return None
    return value.strip() or None


def strip_sse_data_prefix(line: str) -> str:
    """Payload of a ``data:`` line, or the line unchanged when it is not one."""
    return parse_sse_data_line(line) or line


def contains_sse_event(chunk: str, event_name: str) -> bool:
    """Substring pre-filter: does the frame carry ``event_name`` (either spelling)?

    Cheaper than :func:`iter_sse_data_events` on hot paths; that function owns
    full event/data pairing.
    """
    return f"event: {event_name}" in chunk or f"event:{event_name}" in chunk


def iter_sse_data_events(chunk: str) -> Iterator[tuple[str | None, Any]]:
    """Yield ``(event_type, payload)`` for each SSE data line in a frame.

    A malformed data line keeps the pending event type for the next data line;
    a successfully consumed data line resets it.
    """
    event_type: str | None = None
    for line in chunk.split("\n"):
        line = line.strip()
        if not line:
            continue
        field, value = split_sse_field(line)
        if field == "event":
            event_type = value or None
        elif field == "data":
            try:
                yield event_type, orjson.loads(value)
            except JSONDecodeError:
                continue
            event_type = None


__all__ = [
    "contains_sse_event",
    "iter_sse_data_events",
    "parse_sse_data_line",
    "split_sse_field",
    "strip_sse_data_prefix",
]
