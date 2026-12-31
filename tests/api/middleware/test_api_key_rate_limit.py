"""Tests for the per-key rate limit enforced by the /v1/* and /servers/* middlewares."""

from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from middleware_helpers import config_manager_with_security

from llm_proxy.api.gate import VerifiedKeyAuth
from llm_proxy.api.middleware.api_key_auth import ApiKeyAuthMiddleware
from llm_proxy.api.middleware.rate_limiting import get_rate_limiter
from llm_proxy.services import runtime_services


class TestPerKeyRateLimit:
    """Keys with rate_limit_rpm set are capped; others pass through."""

    @pytest.fixture(autouse=True)
    def _reset_rate_limiter(self):
        """Isolate tests from the global limiter's in-memory windows."""
        limiter = get_rate_limiter()
        limiter._use_redis = False
        limiter._memory_windows.clear()
        yield
        limiter._memory_windows.clear()

    @pytest.fixture
    def app(self):
        app = FastAPI()
        runtime_services(app).install_config_manager(
            config_manager_with_security(models_endpoint_auth_required=True)
        )

        app.add_middleware(ApiKeyAuthMiddleware)

        @app.get("/v1/models")
        async def models():
            return {"data": []}

        return app

    def _patchers(self, auth_info: VerifiedKeyAuth):
        return (
            patch(
                "llm_proxy.api.gate.verify_api_key",
                new=AsyncMock(return_value=auth_info),
            ),
            patch(
                "llm_proxy.api.gate.is_key_budget_exceeded",
                new=AsyncMock(return_value=False),
            ),
            patch(
                "llm_proxy.api.gate._update_key_last_used",
                new=AsyncMock(),
            ),
        )

    @pytest.mark.asyncio
    async def test_under_limit_passes(self, app, make_auth_info):
        p1, p2, p3 = self._patchers(make_auth_info(rate_limit_rpm=60))
        with p1, p2, p3:
            transport = ASGITransport(app=app, raise_app_exceptions=False)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                for _ in range(3):
                    response = await client.get(
                        "/v1/models", headers={"Authorization": "Bearer sk-test"}
                    )
                    assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_over_limit_returns_429(self, app, make_auth_info):
        p1, p2, p3 = self._patchers(make_auth_info(rate_limit_rpm=2))
        with p1, p2, p3:
            transport = ASGITransport(app=app, raise_app_exceptions=False)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                headers = {"Authorization": "Bearer sk-test"}
                assert (await client.get("/v1/models", headers=headers)).status_code == 200
                assert (await client.get("/v1/models", headers=headers)).status_code == 200
                response = await client.get("/v1/models", headers=headers)

        assert response.status_code == 429
        body = response.json()
        assert body["error"]["code"] == "rate_limit_exceeded"
        assert body["error"]["type"] == "rate_limit_error"
        assert "Retry-After" in response.headers

    @pytest.mark.asyncio
    async def test_account_limit_applies_without_a_key_limit(self, app, make_auth_info):
        """A member-wide cap throttles a key that has no per-key limit."""
        p1, p2, p3 = self._patchers(make_auth_info(rate_limit_rpm=None, user_rate_limit_rpm=2))
        with p1, p2, p3:
            transport = ASGITransport(app=app, raise_app_exceptions=False)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                headers = {"Authorization": "Bearer sk-test"}
                assert (await client.get("/v1/models", headers=headers)).status_code == 200
                assert (await client.get("/v1/models", headers=headers)).status_code == 200
                response = await client.get("/v1/models", headers=headers)

        assert response.status_code == 429
        assert response.json()["error"]["code"] == "rate_limit_exceeded"
        assert "Retry-After" in response.headers

    @pytest.mark.asyncio
    async def test_account_limit_counts_across_keys(self, app, make_auth_info):
        """Two different keys owned by one member share the account window."""
        first = make_auth_info(principal_id="key-a", user_id=7, user_rate_limit_rpm=1)
        second = make_auth_info(principal_id="key-b", user_id=7, user_rate_limit_rpm=1)
        transport = ASGITransport(app=app, raise_app_exceptions=False)
        statuses = []
        for auth, token in ((first, "sk-a"), (second, "sk-b")):
            p1, p2, p3 = self._patchers(auth)
            with p1, p2, p3:
                async with AsyncClient(transport=transport, base_url="http://test") as client:
                    response = await client.get(
                        "/v1/models", headers={"Authorization": f"Bearer {token}"}
                    )
            statuses.append(response.status_code)

        assert statuses == [200, 429]

    @pytest.mark.asyncio
    async def test_rejection_row_is_attributed_to_the_key(self, app, make_auth_info):
        """A capped key's rejection row must carry its api_key_name.

        The identity is stamped before the quota checks precisely so this
        holds; otherwise the row lands with a null api_key_name and a capped
        key still looks unlogged in the Logs UI.
        """
        captured: list = []

        class _CapturingService:
            def __init__(self, config):
                pass

            def create_log_background(self, data):
                captured.append(data)

        p1, p2, p3 = self._patchers(make_auth_info(rate_limit_rpm=1))
        with (
            p1,
            p2,
            p3,
            patch("llm_proxy.observability.store.RequestLogService", _CapturingService),
        ):
            transport = ASGITransport(app=app, raise_app_exceptions=False)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                headers = {"Authorization": "Bearer sk-test"}
                assert (await client.get("/v1/models", headers=headers)).status_code == 200
                assert (await client.get("/v1/models", headers=headers)).status_code == 429

        assert captured, "the 429 must leave a rejection row"
        row = captured[-1]
        assert row.api_key_name == "test-key"
        assert row.user_id == 1
        assert row.auth_method == "api_key"
        assert row.request_body == {}
        assert row.response_body == {}

    @pytest.mark.asyncio
    async def test_no_limit_means_unlimited(self, app, make_auth_info):
        p1, p2, p3 = self._patchers(make_auth_info(rate_limit_rpm=None))
        with p1, p2, p3:
            transport = ASGITransport(app=app, raise_app_exceptions=False)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                for _ in range(10):
                    response = await client.get(
                        "/v1/models", headers={"Authorization": "Bearer sk-test"}
                    )
                    assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_session_key_carries_no_rate_limit(self, app, make_auth_info):
        """Session keys (sk-ui-) never carry a rate-limit configuration."""
        info = make_auth_info(principal_id="session:abc-123", is_session=True)
        p1, p2, p3 = self._patchers(info)
        with p1, p2, p3:
            transport = ASGITransport(app=app, raise_app_exceptions=False)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                for _ in range(5):
                    response = await client.get(
                        "/v1/models", headers={"Authorization": "Bearer sk-ui-test"}
                    )
                    assert response.status_code == 200


class TestMCPMiddlewareRateLimit:
    """MCP requests (/servers/*) are capped by the same per-key rpm."""

    @pytest.fixture(autouse=True)
    def _reset_rate_limiter(self):
        """Isolate tests from the global limiter's in-memory windows."""
        limiter = get_rate_limiter()
        limiter._use_redis = False
        limiter._memory_windows.clear()
        yield
        limiter._memory_windows.clear()

    @pytest.mark.asyncio
    async def test_over_limit_returns_429(self, run_mcp_middleware, make_auth_info):
        """A capped key is throttled on /servers/* once its window fills."""
        run = run_mcp_middleware
        status, _, _ = await run(make_auth_info(rate_limit_rpm=2))
        assert status == 200
        status, _, _ = await run(make_auth_info(rate_limit_rpm=2))
        assert status == 200
        status, body, headers = await run(make_auth_info(rate_limit_rpm=2))

        assert status == 429
        assert body["error"]["code"] == "rate_limit_exceeded"
        assert any(h[0].lower() == b"retry-after" for h in headers)

    @pytest.mark.asyncio
    async def test_within_limit_passes(self, run_mcp_middleware, make_auth_info):
        status, _, _ = await run_mcp_middleware(make_auth_info(rate_limit_rpm=60))
        assert status == 200

    @pytest.mark.asyncio
    async def test_session_key_not_capped(self, run_mcp_middleware, make_auth_info):
        status, _, _ = await run_mcp_middleware(
            make_auth_info(principal_id="session:abc-123", is_session=True)
        )
        assert status == 200
