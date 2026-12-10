"""Keepalive (heartbeat) wrapper for slow non-streaming JSON responses.

CDN proxies such as Cloudflare abort requests whose origin produces no bytes for
~100 seconds (error 524), and slow reasoning models can exceed that budget. Within
``grace_seconds`` the response is awaited and returned untouched; after that a
``200`` ``application/json`` response is started and single-space bytes are emitted
every ``interval_seconds`` until the body arrives (a leading run of spaces is
insignificant whitespace per RFC 8259, so parsers accept the body unchanged). The
status is therefore committed to 200 early, and the inner response's headers cannot
be propagated. In both phases a gone client cancels the provider request.
"""

import asyncio
from collections.abc import AsyncIterator, Awaitable
from contextlib import suppress
from dataclasses import dataclass

import orjson
from fastapi import Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from llm_proxy.core.request_facts import facts_for
from llm_proxy.observability.logger import get_logger

logger = get_logger(__name__)

# A single space: insignificant whitespace before the JSON value (RFC 8259).
_HEARTBEAT_BYTE = b" "

# How often the disconnect monitor polls the client connection while a request is in
# flight. Uvicorn does not cancel handler tasks on client exit, so polling is what
# turns "client gave up" into "stop generating + log it".
_DISCONNECT_POLL_INTERVAL = 1.0

# 499 response returned to an already-disconnected client. It terminates the ASGI
# cycle cleanly through the middleware chain (X-Request-Id, audit finalization, ...).
_DISCONNECT_RESPONSE_PAYLOAD: dict = {
    "error": {
        "message": "Client disconnected before the response completed",
        "type": "client_disconnected",
        "code": "client_disconnected",
    }
}


# Protocols whose success payload is binary (e.g. synthesized audio) must
# never enter heartbeat mode — stray bytes would corrupt the payload.
_BINARY_PROTOCOLS: frozenset[str] = frozenset({"speech"})


def supports_keepalive(protocol_name: str, is_stream: bool) -> bool:
    return not is_stream and protocol_name not in _BINARY_PROTOCOLS


@dataclass(frozen=True)
class _Waiting:
    """Neither completion nor disconnect happened yet; call again."""


@dataclass(frozen=True)
class _Disconnected:
    """Client went away; the task was cancelled and the pipeline logged it."""


@dataclass(frozen=True)
class _GraceExpired:
    """The keepalive grace deadline passed without completion or disconnect."""


async def wait_for_either(
    task: asyncio.Task[Response],
    request: Request,
    *,
    poll_interval: float = _DISCONNECT_POLL_INTERVAL,
) -> Response | _Waiting | _Disconnected:
    """Run ONE wait cycle: race the pipeline task against a disconnect check.

    Returns the task's response when it completes in this cycle, ``_Waiting`` when
    neither happened (call again), or ``_Disconnected`` when the client went away
    (the task was cancelled and the pipeline logged the abandonment).
    """
    # The disconnect check races the wait deadline and is cancelled rather than
    # allowed to stretch the cycle. Deferred import: streaming.handler would cycle
    # through the API layer at module import time.
    from llm_proxy.streaming.handler import check_client_disconnected

    checks = asyncio.ensure_future(check_client_disconnected(request))
    try:
        done, _ = await asyncio.wait(
            {task, checks}, timeout=poll_interval, return_when=asyncio.FIRST_COMPLETED
        )
    finally:
        if not checks.done():
            checks.cancel()
            with suppress(asyncio.CancelledError):
                await checks

    if task in done:
        return task.result()
    if checks in done and checks.result():
        facts_for(request).client_disconnected = True
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        return _Disconnected()
    if task.done():
        # Completed between the wait and this check.
        return task.result()
    return _Waiting()


def _error_body() -> bytes:
    return orjson.dumps(
        {
            "error": {
                "message": "Internal server error",
                "type": "api_error",
                "code": "internal_error",
            }
        }
    )


def _extract_body(response: Response) -> bytes:
    body = getattr(response, "body", None)
    if isinstance(body, (bytes, bytearray)):
        return bytes(body)
    raise TypeError(
        f"Expected a fully-rendered response, got {type(response).__name__}; "
        "heartbeat mode only supports non-streaming JSON responses"
    )


async def _poll_until_done(
    task: asyncio.Task[Response],
    request: Request,
    *,
    poll_interval: float,
    deadline: float | None = None,
) -> Response | _Disconnected | _GraceExpired:
    """Await ``task`` while polling the client connection for disconnects.

    Returns the task's response when it completes, ``_Disconnected`` when the client
    went away, or ``_GraceExpired`` when ``deadline`` elapsed without either.
    """
    loop = asyncio.get_running_loop()
    while True:
        if deadline is not None:
            remaining = deadline - loop.time()
            if remaining <= 0:
                return _GraceExpired()
            interval = min(remaining, poll_interval)
        else:
            interval = poll_interval
        outcome = await wait_for_either(task, request, poll_interval=interval)
        if isinstance(outcome, _Waiting):
            continue
        return outcome


async def _disconnect_monitor(
    request: Request,
    task: asyncio.Task[Response],
    stop_event: asyncio.Event,
) -> None:
    """Wait for a client disconnect during heartbeat mode.

    Runs as its own task because uvicorn's middleware stops pulling the response
    generator once the client is gone, so the generator can never observe the
    disconnect itself. On detection the in-flight pipeline task is cancelled with the
    abandonment flagged, so the pipeline records a failure instead of a clean success.
    """
    from llm_proxy.streaming.handler import ClientDisconnectWatcher

    watcher = ClientDisconnectWatcher(request)
    try:
        await watcher.wait()
        facts_for(request).client_disconnected = True
        stop_event.set()
        if not task.done():
            task.cancel()
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001 - a failed poll must not kill the request
        logger.debug("Keepalive disconnect monitor failed", exc_info=True)
    finally:
        with suppress(Exception):
            await watcher.aclose()


async def _heartbeat_body(
    task: asyncio.Task[Response],
    interval_seconds: float,
    request: Request | None = None,
) -> AsyncIterator[bytes]:
    """Yield heartbeat whitespace until the processing task completes, then its body.

    When ``request`` is given, a monitor task watches the client connection while
    heartbeating: a gone client cancels the in-flight provider request (recorded as a
    499 by the pipeline) and ends the stream.
    """
    try:
        if request is not None:
            stop_event = asyncio.Event()
            monitor = asyncio.ensure_future(_disconnect_monitor(request, task, stop_event))
            try:
                while True:
                    if task.done():
                        break
                    if stop_event.is_set():
                        # Client went away: the monitor cancelled the task and the
                        # pipeline logged the abandonment. End the stream.
                        return
                    with suppress(TimeoutError):
                        await asyncio.wait_for(stop_event.wait(), timeout=interval_seconds)
                    if task.done():
                        break
                    if stop_event.is_set():
                        return
                    yield _HEARTBEAT_BYTE
            finally:
                stop_event.set()
                monitor.cancel()
                with suppress(asyncio.CancelledError):
                    await monitor
        else:
            while True:
                done, _ = await asyncio.wait({task}, timeout=interval_seconds)
                if done:
                    break
                yield _HEARTBEAT_BYTE

        yield _extract_body(task.result())
    except asyncio.CancelledError:
        # Client disconnected while we were heartbeating: stop the upstream request so
        # we do not keep paying for an abandoned generation. Flag the abandonment so
        # the pipeline records it (the cancellation may come from the middleware's own
        # disconnect handling rather than our monitor).
        if request is not None:
            facts_for(request).client_disconnected = True
        if not task.done():
            task.cancel()
        raise
    except Exception as exc:
        # Status 200 is already committed; deliver a sanitized error body.
        logger.error(f"Request processing failed after keepalive switch: {exc}", exc_info=exc)
        yield _error_body()


async def await_with_keepalive(
    coro: Awaitable[Response],
    *,
    grace_seconds: float,
    interval_seconds: float,
    request: Request | None = None,
) -> Response:
    """Await a response-producing coroutine, switching to heartbeat mode if slow.

    Returns the original response when it completes within ``grace_seconds``,
    otherwise a ``StreamingResponse`` that heartbeats until completion. With a
    ``request``, a client disconnect cancels the processing task and returns a
    terminal 499 response.
    """
    task = asyncio.ensure_future(coro)

    if request is not None:
        # Watch for completion and client disconnects during the grace period.
        deadline = asyncio.get_running_loop().time() + grace_seconds
        try:
            outcome = await _poll_until_done(
                task, request, poll_interval=_DISCONNECT_POLL_INTERVAL, deadline=deadline
            )
        except BaseException:
            # Real error or caller cancellation: do not leave the provider request
            # running unattended.
            if not task.done():
                task.cancel()
            raise
        if isinstance(outcome, _Disconnected):
            # Client disconnected: terminal response; the pipeline logged it.
            return JSONResponse(status_code=499, content=_DISCONNECT_RESPONSE_PAYLOAD)
        if not isinstance(outcome, _GraceExpired):
            # A fully-rendered Response, or anything else the processing coroutine
            # produced (FastAPI renders bare dicts).
            return outcome
        # ``_GraceExpired`` — fall through to heartbeat mode below.
    else:
        try:
            return await asyncio.wait_for(asyncio.shield(task), timeout=grace_seconds)
        except TimeoutError:
            pass
        except BaseException:
            # Real error or caller cancellation: do not leave the provider request
            # running unattended.
            if not task.done():
                task.cancel()
            raise

    # The shielded task keeps running; hand it to the heartbeat stream.
    logger.debug(
        f"Non-streaming request exceeded {grace_seconds}s grace period; "
        "switching to keepalive heartbeat mode"
    )
    return StreamingResponse(
        _heartbeat_body(task, interval_seconds, request=request),
        status_code=200,
        media_type="application/json",
    )


async def await_with_disconnect_monitor(
    coro: Awaitable[Response],
    request: Request,
    *,
    poll_interval: float = _DISCONNECT_POLL_INTERVAL,
) -> Response:
    """Await the pipeline, cancelling it when the client goes away.

    Applies to every request that does not use the keepalive wrapper (streaming,
    disabled keepalive, binary protocols): an abandoned generation costs money and
    serves nobody, so a disconnect cancels the provider request and returns a terminal
    499. The failure itself is logged by the pipeline's cancellation handler.
    """
    task = asyncio.ensure_future(coro)

    try:
        outcome = await _poll_until_done(task, request, poll_interval=poll_interval)
    except BaseException:
        # Real error or caller cancellation: do not leave the provider request
        # running unattended.
        if not task.done():
            task.cancel()
        raise

    if isinstance(outcome, _Disconnected):
        # Client is gone: nobody will read this response. A terminal response lets the
        # ASGI cycle unwind cleanly.
        return JSONResponse(
            status_code=499,
            content=_DISCONNECT_RESPONSE_PAYLOAD,
        )
    if isinstance(outcome, _GraceExpired):
        # Unreachable: no deadline was passed, so the grace sentinel can never be
        # returned here. Raised so the type checker can narrow to ``Response``.
        raise AssertionError("grace-expired sentinel without a deadline")
    return outcome


__all__ = [
    "await_with_disconnect_monitor",
    "await_with_keepalive",
    "supports_keepalive",
]
