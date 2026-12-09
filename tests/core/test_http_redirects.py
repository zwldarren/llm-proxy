"""Redirect credential policy, exercised against both outbound backends.

A provider endpoint can answer any request with a 302. The proxy validates the
target (SSRF) first, but the second half of the rule is that the provider's API
key must not travel to an origin that never had it. Both backends must apply
the same rule: httpx2 has a built-in redirect follow and aiohttp is driven hop
by hop by ``aiohttp_backend``.
"""

import socket
from collections.abc import AsyncIterator

import pytest
from aiohttp import web

from llm_proxy.http.aiohttp_backend import AiohttpSession
from llm_proxy.http.client import _HttpxSession
from llm_proxy.http.redirects import redirect_request_headers

_HEADERS = {"Authorization": "Bearer secret", "X-Api-Key": "secret", "X-Keep": "kept"}


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


async def _echo_headers(request: web.Request) -> web.Response:
    """Return the credential headers the redirect target received."""
    return web.json_response(
        {
            "authorization": request.headers.get("Authorization"),
            "x_api_key": request.headers.get("X-Api-Key"),
            "x_keep": request.headers.get("X-Keep"),
        }
    )


async def _serve(app: web.Application) -> AsyncIterator[str]:
    runner = web.AppRunner(app)
    await runner.setup()
    port = _free_port()
    await web.TCPSite(runner, "127.0.0.1", port).start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        await runner.cleanup()


@pytest.fixture
async def origin() -> AsyncIterator[str]:
    """An origin that redirects, both to itself and to a URL given in ``url``."""

    async def same(request: web.Request) -> web.Response:
        raise web.HTTPFound(location="/echo")

    async def external(request: web.Request) -> web.Response:
        raise web.HTTPFound(location=request.query["url"])

    app = web.Application()
    app.router.add_get("/echo", _echo_headers)
    app.router.add_get("/same", same)
    app.router.add_get("/external", external)
    async for base_url in _serve(app):
        yield base_url


@pytest.fixture
async def other_origin() -> AsyncIterator[str]:
    """A second origin, so a redirect can actually leave the first one."""
    app = web.Application()
    app.router.add_get("/echo", _echo_headers)
    async for base_url in _serve(app):
        yield base_url


@pytest.fixture(params=["httpx2", "aiohttp"])
async def session(request, monkeypatch):
    """One session per backend; the redirect target is validated by tests elsewhere."""
    if request.param == "httpx2":

        def allow_sync(*_args, **_kwargs) -> None:
            return None

        monkeypatch.setattr("llm_proxy.http.client.validate_server_url", allow_sync)
        client = _HttpxSession(timeout=(5.0, 10.0))
    else:

        async def allow_async(*_args, **_kwargs) -> None:
            return None

        monkeypatch.setattr("llm_proxy.http.aiohttp_backend._validate_redirect", allow_async)
        client = AiohttpSession(timeout=(5.0, 10.0))
    try:
        yield client
    finally:
        await client.close()


def test_same_origin_and_https_upgrade_keep_credentials() -> None:
    headers = {"Authorization": "Bearer secret", "X-Api-Key": "secret", "X-Keep": "kept"}
    kept = redirect_request_headers(
        headers, "http://api.example.com/v1", "http://api.example.com/v2"
    )
    assert kept == headers

    upgrade = redirect_request_headers(
        headers, "http://api.example.com/v1", "https://api.example.com/v1"
    )
    assert upgrade == headers

    stripped = redirect_request_headers(
        headers, "http://api.example.com/v1", "http://cdn.example.net/v1"
    )
    assert stripped == {"X-Keep": "kept"}


async def test_same_origin_redirect_keeps_credentials(origin: str, session) -> None:
    """A same-origin hop still reaches the provider with its key attached."""
    response = await session.get(f"{origin}/same", headers=_HEADERS)

    assert response.json() == {
        "authorization": "Bearer secret",
        "x_api_key": "secret",
        "x_keep": "kept",
    }


async def test_cross_origin_redirect_drops_credentials(
    origin: str, other_origin: str, session
) -> None:
    """Credentials must not follow a redirect to another host (or port)."""
    response = await session.get(
        f"{origin}/external",
        params={"url": f"{other_origin}/echo"},
        headers=_HEADERS,
    )

    assert response.json() == {"authorization": None, "x_api_key": None, "x_keep": "kept"}
