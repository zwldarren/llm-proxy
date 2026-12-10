"""HTTP-level streaming: client-disconnect detection, SSE response headers and
``StreamingResponse`` construction. Event formatting lives in
``streaming/sse_builder.py``.
"""

import asyncio
import contextlib
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import cast

from fastapi import Request
from fastapi.responses import StreamingResponse
from starlette.types import Receive

# How long the legacy timed poll waits on the receive channel before concluding
# the client is still connected. Only used when a request exposes no ASGI
# receive channel (functional/unit tests); production paths use
# :class:`ClientDisconnectWatcher`, which never blocks the response pump.
_DISCONNECT_RECEIVE_WAIT_SECONDS = 0.5


async def check_client_disconnected(req: Request) -> bool:
    """Timed poll for ``http.disconnect``; blocks up to the receive timeout.

    ``Request.is_disconnected()`` only sees messages that arrive without an
    await checkpoint, so it misses the disconnect. Prefer
    :class:`ClientDisconnectWatcher` on any path that runs while a response body
    is being produced.
    """
    receive = getattr(req, "_receive", None)
    if receive is None:
        return False
    try:
        message = await asyncio.wait_for(receive(), timeout=_DISCONNECT_RECEIVE_WAIT_SECONDS)
    except TimeoutError:
        # No message in time — the connection is still open.
        return False
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001 - a failed receive check must not kill the request
        return False
    return isinstance(message, dict) and message.get("type") == "http.disconnect"


class ClientDisconnectWatcher:
    """Observe ``http.disconnect`` without ever blocking the response pump.

    ``receive()`` only wakes on new client data or a disconnect, so polling it
    with ``asyncio.wait_for`` burns the full timeout on every healthy stream. One
    background task awaits the channel once and records the verdict in an
    :class:`asyncio.Event` callers read synchronously. Inert without an ASGI
    receive channel (functional middleware tests build requests by hand).
    """

    def __init__(self, req: Request) -> None:
        self._req = req
        self._receive = getattr(req, "_receive", None)
        self._disconnected = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    @property
    def disconnected(self) -> bool:
        return self._disconnected.is_set()

    def start(self) -> None:
        """Start the watcher task. Idempotent; no-op without a receive channel."""
        receive = self._receive
        if receive is None or self._task is not None:
            return
        self._task = asyncio.ensure_future(self._watch(receive))

    async def _watch(self, receive: Receive) -> None:
        while True:
            try:
                message = await receive()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - a failed watch must not kill the request
                return
            if isinstance(message, dict) and message.get("type") == "http.disconnect":
                self._disconnected.set()
                return

    async def wait(self) -> None:
        """Block until the client disconnects (cancellable)."""
        if self._receive is None:
            while not await check_client_disconnected(self._req):
                await asyncio.sleep(_DISCONNECT_RECEIVE_WAIT_SECONDS)
            return
        self.start()
        await self._disconnected.wait()

    async def poll(self) -> bool:
        """Report disconnect status after yielding one scheduling turn.

        The single ``sleep(0)`` lets the watcher see a disconnect that was
        already pending before the first chunk is emitted, and costs a tick
        rather than the full receive timeout.
        """
        if self._receive is None:
            return await check_client_disconnected(self._req)
        self.start()
        if not self._disconnected.is_set():
            await asyncio.sleep(0)
        return self._disconnected.is_set()

    async def aclose(self) -> None:
        """Cancel the watcher task. Safe to call more than once."""
        task, self._task = self._task, None
        if task is None:
            return
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


@dataclass
class StreamingResponseConfig:
    """HTTP response settings for a stream (not the SSE event format)."""

    media_type: str = "text/event-stream"
    cache_control: str = "no-cache"
    connection: str = "keep-alive"
    allow_origin: str = "*"


class StreamingHandler:
    """Builds ``StreamingResponse`` objects with the standard SSE headers."""

    def __init__(self, config: StreamingResponseConfig | None = None):
        self.config = config or StreamingResponseConfig()

    def get_headers(self) -> dict[str, str]:
        """Standard SSE headers; ``no-cache``/``keep-alive`` stop proxies buffering."""
        return {
            "Cache-Control": self.config.cache_control,
            "Connection": self.config.connection,
            "Access-Control-Allow-Origin": self.config.allow_origin,
        }

    def create_response(
        self,
        generator: AsyncIterator[str] | Callable[[], AsyncIterator[str]],
    ) -> StreamingResponse:
        if callable(generator):  # noqa: SIM108
            content = cast(Callable[[], AsyncIterator[str]], generator)()
        else:
            content = generator
        return StreamingResponse(
            content,
            media_type=self.config.media_type,
            headers=self.get_headers(),
        )


__all__ = [
    "StreamingHandler",
    "StreamingResponseConfig",
    "check_client_disconnected",
]
