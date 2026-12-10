"""Read limits shared by the two outbound HTTP backends.

Both backends buffer upstream responses, so both apply the same caps: a
buffered body (``HTTP_MAX_RESPONSE_BYTES``) and one streamed line. Duplicating
the numbers would let the two drift, and the httpx2 backend is a fallback, not a
different policy. The line cap bounds the bytes an SSE parser holds while it
waits for a newline. The decoded-body rule lives here for the same reason: both
backends rebuild a response from the same decoded bytes.
"""

import re
from typing import Final

import httpx2

from llm_proxy.config.settings import get_settings
from llm_proxy.http.errors import UpstreamResponseTooLarge

#: Longest single line a streamed upstream response may carry. One SSE event or
#: NDJSON record bigger than this is a broken upstream, not a payload; the cap
#: sits above the largest real event (an inline image chunk).
MAX_STREAM_LINE_BYTES: Final = 8 * 1024 * 1024

#: Line terminators accepted in a stream (CRLF is matched before CR/LF).
_LINE_BREAK_RE: Final = re.compile(rb"\r\n|\r|\n")

#: Headers that describe how a body was framed on the wire rather than what it
#: contains; a body read has already had ``Content-Encoding`` applied.
_WIRE_ENCODING_HEADERS: Final = frozenset(
    {"content-encoding", "content-length", "transfer-encoding"}
)


def max_response_bytes() -> int:
    """Largest upstream body the proxy will buffer (HTTP_MAX_RESPONSE_BYTES)."""
    return get_settings().http.max_response_bytes


async def read_capped(response, limit: int, url: str) -> bytes:
    """Read a body, refusing to buffer more than ``limit`` bytes.

    ``response`` is anything exposing ``aiter_bytes()``: either backend's
    response, or the raw httpx2 one.
    """
    total = 0
    chunks: list[bytes] = []
    async for chunk in response.aiter_bytes():
        total += len(chunk)
        if total > limit:
            raise UpstreamResponseTooLarge(
                f"Upstream response from '{url}' is larger than the {limit}-byte "
                "limit (HTTP_MAX_RESPONSE_BYTES)"
            )
        chunks.append(chunk)
    return b"".join(chunks)


def split_lines(buffer: bytes) -> tuple[list[bytes], bytes]:
    """Split complete lines off ``buffer`` on CR, LF or CRLF.

    Returns the lines and the unterminated tail, so the caller can length-check
    the tail before it grows. A CR at the very end is kept: its LF may arrive in
    the next chunk.
    """
    lines: list[bytes] = []
    start = 0
    length = len(buffer)
    for match in _LINE_BREAK_RE.finditer(buffer):
        if match.end() == length and match.group() == b"\r":
            # A trailing CR may be the first half of a CRLF crossing chunks.
            break
        lines.append(buffer[start : match.start()])
        start = match.end()
    return lines, buffer[start:]


def flush_lines(pending: bytes) -> list[bytes]:
    """The last line of a stream: strip a terminating CR, keep an empty line."""
    if not pending:
        return []
    if pending.endswith(b"\r"):
        pending = pending[:-1]
    return [pending]


def decoded_body_headers(headers) -> httpx2.Headers:
    """Return the response headers that still describe a decoded body.

    Both backends read through a decompressing API, so a rebuilt response is
    plain: keeping ``content-encoding`` would make httpx2 decode a second time
    and fail with ``zlib.error -3``, and a stale ``content-length`` /
    ``transfer-encoding`` would describe framing that no longer exists. The
    result is an ``httpx2.Headers`` so lookups stay case-insensitive, which an
    aiohttp mapping loses when copied.
    """
    return httpx2.Headers(
        [
            (name, value)
            for name, value in headers.items()
            if name.lower() not in _WIRE_ENCODING_HEADERS
        ]
    )


def check_line_length(line: bytes, url: str) -> None:
    """Reject a stream line that would have to be buffered beyond the cap."""
    if len(line) > MAX_STREAM_LINE_BYTES:
        raise UpstreamResponseTooLarge(
            f"Upstream stream from '{url}' has a line longer than {MAX_STREAM_LINE_BYTES} bytes"
        )


__all__ = [
    "MAX_STREAM_LINE_BYTES",
    "check_line_length",
    "decoded_body_headers",
    "flush_lines",
    "max_response_bytes",
    "read_capped",
    "split_lines",
]
