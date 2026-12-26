"""Spec-tolerant SSE parsing for raw-upstream stream consumers.

The SSE spec makes ``data:{...}`` and ``data: {...}`` equivalent (the value is
everything after the first colon with at most one leading space stripped), and
upstreams disagree about the space: Kimi Code's Anthropic Messages endpoint
sends ``event:message_delta`` / ``data:{...}``. It also joins consecutive
``data:`` lines of one event block with ``\\n`` and resets the event name at the
blank line terminating the block. Every parser that consumes **raw upstream**
frames must use these helpers; consumers of the proxy's own re-encoded SSE
(always spaced) are exempt.
"""

from collections.abc import AsyncIterator, Iterator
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


class SseBlockParser:
    """Incrementally assemble SSE lines into event blocks per WHATWG SSE.

    Consecutive ``data:`` lines join with ``\\n`` and dispatch on the blank line
    that ends the block (or EOF). Tolerant of upstreams that omit the blank line
    between events: a new ``event:`` line, a ``data:`` line after an already
    complete JSON payload, or a ``[DONE]`` marker dispatches the pending block.
    """

    def __init__(self) -> None:
        self._event_type: str | None = None
        self._data_lines: list[str] = []
        self._ready: list[tuple[str | None, str]] = []

    def _dispatch(self) -> None:
        if self._data_lines:
            self._ready.append((self._event_type, "\n".join(self._data_lines)))
        self._event_type = None
        self._data_lines = []

    def _pending_is_ready(self) -> bool:
        if not self._data_lines:
            return False
        if len(self._data_lines) == 1 and self._data_lines[0].strip() == "[DONE]":
            return True
        try:
            orjson.loads("\n".join(self._data_lines))
        except JSONDecodeError:
            return False
        return True

    def _feed_line(self, raw_line: str) -> None:
        line = raw_line.rstrip("\r\n")
        if not line.strip():
            self._dispatch()
            return
        if line.lstrip().startswith(":"):
            return
        field, value = split_sse_field(line)
        if field == "event":
            self._dispatch()
            self._event_type = value or None
        elif field == "data":
            if self._pending_is_ready():
                self._dispatch()
            self._data_lines.append(value)

    def feed(self, chunk: str) -> list[tuple[str | None, str]]:
        """Feed one chunk of one or more lines; return any completed event blocks."""
        lines = chunk.splitlines()
        if not lines:
            lines = [""]
        for line in lines:
            self._feed_line(line)
        ready = self._ready
        self._ready = []
        return ready

    def flush(self) -> list[tuple[str | None, str]]:
        """Dispatch the unterminated trailing block, if any."""
        self._dispatch()
        ready = self._ready
        self._ready = []
        return ready


def iter_sse_data_payloads(chunk: str) -> Iterator[tuple[str | None, str]]:
    """Yield ``(event_type, raw data payload)`` for each SSE block in *chunk*."""
    parser = SseBlockParser()
    for event_type, payload in parser.feed(chunk):
        yield event_type, payload
    for event_type, payload in parser.flush():
        yield event_type, payload


async def iter_sse_blocks(
    lines: AsyncIterator[str],
) -> AsyncIterator[tuple[str | None, str]]:
    """Yield complete ``(event_type, raw data payload)`` blocks from an SSE line stream."""
    parser = SseBlockParser()
    async for line in lines:
        for event_block in parser.feed(line):
            yield event_block
    for event_block in parser.flush():
        yield event_block


def iter_sse_data_events(chunk: str) -> Iterator[tuple[str | None, Any]]:
    """Yield ``(event_type, payload)`` for each JSON SSE data block in a frame."""
    for event_type, raw in iter_sse_data_payloads(chunk):
        try:
            payload = orjson.loads(raw)
        except JSONDecodeError:
            continue
        yield event_type, payload


__all__ = [
    "SseBlockParser",
    "contains_sse_event",
    "iter_sse_blocks",
    "iter_sse_data_events",
    "iter_sse_data_payloads",
    "parse_sse_data_line",
    "split_sse_field",
    "strip_sse_data_prefix",
]
