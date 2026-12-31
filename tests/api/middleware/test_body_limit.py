"""Tests for the request body size limit middleware."""

from fastapi import FastAPI
from fastapi.testclient import TestClient
from middleware_helpers import config_manager_with

from llm_proxy.api.middleware.body_limit import BodySizeLimitMiddleware
from llm_proxy.config.types import SecurityParams
from llm_proxy.services import runtime_services


def _build_app(max_bytes: int) -> FastAPI:
    """Build an app whose config manager serves the given body size limit."""
    app = FastAPI()
    runtime_services(app).install_config_manager(
        config_manager_with(security=SecurityParams(max_request_body_size_bytes=max_bytes))
    )
    app.add_middleware(BodySizeLimitMiddleware)

    @app.post("/echo")
    async def echo():
        return {"ok": True}

    return app


def test_body_size_limit_blocks_large_content_length():
    """Requests with Content-Length over the limit are rejected with 413."""
    client = TestClient(_build_app(1024))
    response = client.post("/echo", content=b"x" * 2048, headers={"Content-Length": "2048"})
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "body_size_exceeded"


def test_body_size_limit_allows_small_content_length():
    """Requests within the limit are allowed through."""
    client = TestClient(_build_app(1024 * 1024))
    response = client.post("/echo", content=b"x" * 100)
    assert response.status_code == 200


def test_body_size_limit_allows_exact_limit():
    """Requests with Content-Length equal to the limit are allowed through."""
    client = TestClient(_build_app(1024))
    response = client.post("/echo", content=b"x" * 1024)
    assert response.status_code == 200


def test_body_size_limit_rejects_negative_content_length():
    """Negative Content-Length is invalid and rejected."""
    client = TestClient(_build_app(1024))
    response = client.post("/echo", headers={"Content-Length": "-1"})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_content_length"


def test_body_size_limit_allows_chunked_within_limit():
    """Chunked bodies are measured while they stream, not rejected outright."""
    client = TestClient(_build_app(1024))
    response = client.post("/echo", content=iter([b"x" * 100]))
    assert response.status_code == 200


def test_body_size_limit_rejects_oversized_chunked():
    """A chunked body that crosses the cap is rejected while it streams."""
    client = TestClient(_build_app(1024))
    response = client.post("/echo", content=iter([b"x" * 1024, b"y" * 1024]))
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "body_size_exceeded"
