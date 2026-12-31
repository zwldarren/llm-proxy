"""Tests for public-by-default GET /v1/models and its opt-in authentication setting."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from middleware_helpers import build_auth_info, config_manager_with_security

from llm_proxy.api.dependencies import require_models_endpoint_auth
from llm_proxy.api.middleware.api_key_auth import ApiKeyAuthMiddleware
from llm_proxy.api.middleware.exceptions import register_exception_handlers
from llm_proxy.services import runtime_services


def _unlocked_manager() -> MagicMock:
    manager = MagicMock()
    manager.is_locked_out.return_value = False
    return manager


def _app(require_auth: bool) -> FastAPI:
    app = FastAPI()
    runtime_services(app).install_config_manager(
        config_manager_with_security(models_endpoint_auth_required=require_auth)
    )
    app.add_middleware(ApiKeyAuthMiddleware)

    @app.get("/v1/models")
    async def list_models():
        return {"data": [{"id": "gpt-4o"}]}

    @app.post("/v1/chat/completions")
    async def chat():
        return {"ok": True}

    return app


class TestPublicModelListDefault:
    def test_get_models_without_key(self):
        response = TestClient(_app(False)).get("/v1/models")
        assert response.status_code == 200
        assert response.json() == {"data": [{"id": "gpt-4o"}]}

    def test_get_models_with_invalid_key_stays_public(self):
        response = TestClient(_app(False)).get(
            "/v1/models", headers={"Authorization": "Bearer sk-bogus"}
        )
        assert response.status_code == 200

    def test_trailing_slash_is_public(self):
        response = TestClient(_app(False)).get("/v1/models/", follow_redirects=False)
        assert response.status_code == 307

    def test_head_models_is_not_rejected_as_private(self):
        """The public policy covers HEAD too; the route itself only serves GET,
        so the answer is 405 rather than an authentication rejection."""
        response = TestClient(_app(False)).head("/v1/models")
        assert response.status_code == 405

    def test_other_v1_route_still_requires_key(self):
        with (
            patch(
                "llm_proxy.api.gate.get_api_key_lockout_manager",
                return_value=_unlocked_manager(),
            ),
            patch("llm_proxy.api.gate.apply_auth_failure_delay", new=AsyncMock()),
            patch("llm_proxy.api.gate.record_failed_auth"),
        ):
            response = TestClient(_app(False)).post("/v1/chat/completions", json={})
        assert response.status_code == 401


class TestModelsEndpointAuthSetting:
    def test_get_models_requires_key_when_enabled(self):
        with (
            patch(
                "llm_proxy.api.gate.get_api_key_lockout_manager",
                return_value=_unlocked_manager(),
            ),
            patch("llm_proxy.api.gate.apply_auth_failure_delay", new=AsyncMock()),
            patch("llm_proxy.api.gate.record_failed_auth"),
        ):
            response = TestClient(_app(True)).get("/v1/models")
        assert response.status_code == 401

    def test_get_models_accepts_valid_key_when_enabled(self):
        auth_info = build_auth_info()
        with (
            patch("llm_proxy.api.gate.verify_api_key", new=AsyncMock(return_value=auth_info)),
            patch(
                "llm_proxy.api.gate.get_api_key_lockout_manager",
                return_value=_unlocked_manager(),
            ),
            patch("llm_proxy.api.gate.claim_last_used_update", return_value=False),
        ):
            response = TestClient(_app(True)).get(
                "/v1/models", headers={"Authorization": "Bearer sk-test"}
            )
        assert response.status_code == 200

    @pytest.mark.parametrize(("required", "expected"), [(False, 200), (True, 401)])
    def test_route_dependency_honours_setting(self, required: bool, expected: int):
        app = FastAPI()
        register_exception_handlers(app)
        runtime_services(app).install_config_manager(
            config_manager_with_security(models_endpoint_auth_required=required)
        )

        @app.get("/v1/models", dependencies=[Depends(require_models_endpoint_auth)])
        async def list_models():
            return {"data": []}

        assert TestClient(app).get("/v1/models").status_code == expected

    def test_route_dependency_fails_closed_without_config_manager(self):
        app = FastAPI()
        register_exception_handlers(app)

        @app.get("/v1/models", dependencies=[Depends(require_models_endpoint_auth)])
        async def list_models():
            return {"data": []}

        response = TestClient(app).get("/v1/models")
        assert response.status_code == 500
        assert response.json()["error"]["code"] == "internal_error"
