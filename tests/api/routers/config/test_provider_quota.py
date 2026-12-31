"""Tests for the admin provider quota, balance and Codex companion endpoints."""

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from quota_helpers import (
    FakeHttpClient,
    FakeResponse,
    FakeServerConfigRepository,
    make_jwt,
)

# Populate the adapter registry, mirroring the app's startup import.
import llm_proxy.providers  # noqa: F401
from llm_proxy.api.dependencies import get_async_session, require_admin_role
from llm_proxy.api.middleware.exceptions import register_exception_handlers
from llm_proxy.api.routers.config.config import router as config_router
from llm_proxy.core.exceptions import AuthenticationFailedError
from llm_proxy.core.provider_keys import ProviderKeyRuntime
from llm_proxy.providers.openai_chatgpt.oauth import get_pending_oauth_store
from llm_proxy.providers.quota.cache import ProviderQuotaCache
from llm_proxy.providers.quota.codex_companion import (
    CODEX_AUTHORIZE_URL,
    CODEX_CLIENT_ID,
    CODEX_TOKEN_URL,
    CompanionCredentials,
    companion_config_key,
)
from llm_proxy.providers.quota.openai_quota import CHATGPT_APPS_URL, CHATGPT_USAGE_URL
from llm_proxy.security.encryption import init_encryption
from llm_proxy.services import runtime_services


@dataclass
class _FakeKeyRow:
    id: int
    label: str | None
    api_key: str
    weight: float = 1.0
    enabled: bool = True


@dataclass
class _FakeProviderRecord:
    id: int = 1
    name: str = "provider"
    type: str = "opencode-go"
    api_key: str = "sk-provider-123456"
    base_url: str | None = None
    api_keys: list = field(default_factory=list)


@dataclass
class _FakeOAuthCredential:
    client_id: str = "oaiapp_siwc_1"
    scope: str = "openid profile email offline_access chatgpt.tokens.use.direct"
    access_token: str = "siwc_native_access_token_secret"


def _fake_oauth_repo(credential: _FakeOAuthCredential | None) -> type:
    class _Repo:
        def __init__(self, _session: Any = None) -> None:
            pass

        async def get_by_provider_name(
            self, _name: str, *, decrypt: bool = True
        ) -> _FakeOAuthCredential | None:
            return credential

    return _Repo


@pytest.fixture
def quota_cache():
    return ProviderQuotaCache()


@pytest.fixture(autouse=True)
def _clean_quota_state():
    get_pending_oauth_store().clear()
    FakeServerConfigRepository.store = {}
    yield
    get_pending_oauth_store().clear()
    FakeServerConfigRepository.store = {}


@pytest.fixture
def app(quota_cache, monkeypatch):
    async def _no_estimate(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(
        "llm_proxy.api.routers.config.provider_quota.estimate_provider_quota",
        _no_estimate,
    )
    app = FastAPI()
    register_exception_handlers(app)
    app.dependency_overrides[require_admin_role] = lambda: None
    services = runtime_services(app)
    services.install_provider_keys(ProviderKeyRuntime())
    services.install_provider_quota_cache(quota_cache)
    app.include_router(config_router)
    return app


@pytest.fixture
def session():
    mock_session = AsyncMock()
    mock_session.commit = AsyncMock()
    return mock_session


@pytest.fixture
def client(app, session):
    app.dependency_overrides[get_async_session] = lambda: session
    with TestClient(app, raise_server_exceptions=False) as tc:
        yield tc


def _patch_provider(monkeypatch, provider: _FakeProviderRecord | None) -> MagicMock:
    repo = MagicMock()
    repo.get_provider = AsyncMock(return_value=provider)
    monkeypatch.setattr(
        "llm_proxy.api.routers.config.provider_quota.get_config_repository",
        lambda _session: repo,
    )
    # The greedy ``/{name:path}`` route resolves through its own module attribute.
    monkeypatch.setattr(
        "llm_proxy.api.routers.config.providers.get_config_repository",
        lambda _session: repo,
    )
    return repo


def _use_http_client(app, http_client: FakeHttpClient) -> None:
    runtime_services(app).install_http_client(SimpleNamespace(client=http_client))  # type: ignore[arg-type]


def _store_companion(
    provider_id: int,
    *,
    access_token: str,
    refresh_token: str | None = "rt_plain",
    expires_at: datetime | None = None,
    account_id: str | None = "acct_1",
    account_email: str | None = "op@example.com",
) -> None:
    """Seed a stored companion row through the encrypted persistence path."""
    import asyncio
    from unittest.mock import patch

    from llm_proxy.providers.quota import codex_companion

    with patch.object(codex_companion, "ServerConfigRepository", FakeServerConfigRepository):
        asyncio.run(
            codex_companion.save_companion_credentials(
                AsyncMock(),
                provider_id,
                CompanionCredentials(
                    access_token=access_token,
                    refresh_token=refresh_token,
                    expires_at=expires_at or datetime.now(UTC) + timedelta(hours=1),
                    account_id=account_id,
                    account_email=account_email,
                ),
            )
        )


_FakeResponse = FakeResponse
_FakeHttpClient = FakeHttpClient
_FakeServerConfigRepository = FakeServerConfigRepository
_fake_jwt = make_jwt


class TestQuotaRouting:
    def test_quota_route_is_matched_before_the_greedy_catch_all(
        self, app, client, session, monkeypatch
    ):
        provider = _FakeProviderRecord(name="go", type="opencode-go")
        _patch_provider(monkeypatch, provider)
        http_client = _FakeHttpClient(
            {
                "https://opencode.ai/inference/go/v1/usage": _FakeResponse(
                    200, {"usage": {"rolling": {"percent": 25}}}
                )
            }
        )
        _use_http_client(app, http_client)
        res = client.get("/api/config/providers/go/quota")
        assert res.status_code == 200, res.text
        body = res.json()
        # A ProviderDetails body from the catch-all would carry none of these.
        assert body["provider_name"] == "go"
        assert body["status"] == "ok"
        assert body["kind"] == "subscription"
        assert body["windows"][0]["id"] == "five_hour"

    def test_quota_response_attaches_usage_estimate(self, app, client, session, monkeypatch):
        from llm_proxy.models.provider_quota import (
            ProviderQuotaEstimate,
            ProviderQuotaEstimateUsage,
        )

        provider = _FakeProviderRecord(name="go", type="opencode-go")
        _patch_provider(monkeypatch, provider)
        http_client = _FakeHttpClient(
            {
                "https://opencode.ai/inference/go/v1/usage": _FakeResponse(
                    200, {"usage": {"rolling": {"percent": 25}}}
                )
            }
        )
        _use_http_client(app, http_client)

        empty = ProviderQuotaEstimateUsage()
        estimate = ProviderQuotaEstimate(
            generated_at=datetime.now(UTC),
            usage_24h=empty,
            usage_7d=ProviderQuotaEstimateUsage(
                requests=4,
                input_tokens=100,
                output_tokens=50,
                total_tokens=150,
                equivalent_api_cost_usd=1.5,
            ),
            usage_30d=ProviderQuotaEstimateUsage(),
            burn_rate_usd_per_day=0.2,
        )

        async def _fake_estimate(provider_name, quota, *, session, config_manager=None, now=None):
            assert provider_name == "go"
            assert config_manager is None
            return estimate

        monkeypatch.setattr(
            "llm_proxy.api.routers.config.provider_quota.estimate_provider_quota",
            _fake_estimate,
        )
        res = client.get("/api/config/providers/go/quota")
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["estimate"]["usage_7d"]["equivalent_api_cost_usd"] == 1.5
        assert body["estimate"]["burn_rate_usd_per_day"] == 0.2

    def test_unknown_provider_returns_404(self, app, client, monkeypatch):
        _patch_provider(monkeypatch, None)
        _use_http_client(app, _FakeHttpClient({}))
        res = client.get("/api/config/providers/missing/quota")
        assert res.status_code == 404

    def test_non_admin_is_blocked(self, app, client, monkeypatch):
        provider = _FakeProviderRecord(name="go", type="opencode-go")
        _patch_provider(monkeypatch, provider)

        async def _non_admin():
            raise AuthenticationFailedError(
                message="Admin role required", code="forbidden", status_code=403
            )

        app.dependency_overrides[require_admin_role] = _non_admin
        res = client.get("/api/config/providers/go/quota")
        assert res.status_code == 403

    def test_unsupported_provider_type_returns_structured_result(self, app, client, monkeypatch):
        provider = _FakeProviderRecord(name="chat", type="openai")
        _patch_provider(monkeypatch, provider)
        http_client = _FakeHttpClient({})
        _use_http_client(app, http_client)
        res = client.get("/api/config/providers/chat/quota")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "unavailable"
        assert body["code"] == "unsupported_provider"
        assert body["supported"] is False
        assert body["kind"] == "none"
        assert http_client.calls == []

    def test_opencode_go_403_reports_no_subscription_without_500(self, app, client, monkeypatch):
        provider = _FakeProviderRecord(name="go", type="opencode-go")
        _patch_provider(monkeypatch, provider)
        _use_http_client(
            app,
            _FakeHttpClient({"https://opencode.ai/inference/go/v1/usage": _FakeResponse(403)}),
        )
        res = client.get("/api/config/providers/go/quota")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "unavailable"
        assert body["code"] == "no_subscription"
        assert body["supported"] is False

    def test_enabled_key_ring_is_used_and_disabled_keys_are_skipped(self, app, client, monkeypatch):
        provider = _FakeProviderRecord(
            name="go",
            type="opencode-go",
            api_key="sk-mirrored-ignored",
            api_keys=[
                _FakeKeyRow(id=1, label="primary", api_key="sk-primary-1111", enabled=True),
                _FakeKeyRow(id=2, label="off", api_key="sk-disabled-2222", enabled=False),
            ],
        )
        _patch_provider(monkeypatch, provider)
        http_client = _FakeHttpClient(
            {
                "https://opencode.ai/inference/go/v1/usage": _FakeResponse(
                    200, {"usage": {"rolling": {"percent": 5}}}
                )
            }
        )
        _use_http_client(app, http_client)
        res = client.get("/api/config/providers/go/quota")
        assert res.status_code == 200
        assert http_client.calls[0]["headers"]["Authorization"] == "Bearer sk-primary-1111"

    def test_second_get_is_cached_and_refresh_post_bypasses_ttl(self, app, client, monkeypatch):
        provider = _FakeProviderRecord(name="ds", type="deepseek")
        _patch_provider(monkeypatch, provider)
        payload = {
            "is_available": True,
            "balance_infos": [{"currency": "USD", "total_balance": "10.00"}],
        }
        http_client = _FakeHttpClient(
            {
                "https://api.deepseek.com/user/balance": [
                    _FakeResponse(200, payload),
                    _FakeResponse(
                        200,
                        {
                            "is_available": True,
                            "balance_infos": [{"currency": "USD", "total_balance": "6.00"}],
                        },
                    ),
                ]
            }
        )
        _use_http_client(app, http_client)

        first = client.get("/api/config/providers/ds/quota")
        assert first.status_code == 200
        assert first.json()["cached"] is False
        assert first.json()["balances"][0]["amount"] == 10.0

        second = client.get("/api/config/providers/ds/quota")
        assert second.json()["cached"] is True
        assert len(http_client.calls) == 1

        refreshed = client.post("/api/config/providers/ds/quota/refresh")
        assert refreshed.status_code == 200
        assert refreshed.json()["cached"] is False
        assert refreshed.json()["balances"][0]["amount"] == 6.0
        assert len(http_client.calls) == 2

    def test_force_query_param_bypasses_ttl(self, app, client, monkeypatch):
        provider = _FakeProviderRecord(name="ds", type="deepseek")
        _patch_provider(monkeypatch, provider)
        http_client = _FakeHttpClient(
            {
                "https://api.deepseek.com/user/balance": [
                    _FakeResponse(
                        200,
                        {
                            "is_available": True,
                            "balance_infos": [{"currency": "USD", "total_balance": "1.00"}],
                        },
                    ),
                    _FakeResponse(
                        200,
                        {
                            "is_available": True,
                            "balance_infos": [{"currency": "USD", "total_balance": "2.00"}],
                        },
                    ),
                ]
            }
        )
        _use_http_client(app, http_client)
        client.get("/api/config/providers/ds/quota")
        forced = client.get("/api/config/providers/ds/quota?force=true")
        assert forced.json()["cached"] is False
        assert forced.json()["balances"][0]["amount"] == 2.0


class TestProviderTypesQuotaFlag:
    def test_provider_types_advertise_supports_quota(self, client):
        res = client.get("/api/config/providers/provider-types")
        assert res.status_code == 200
        types = {entry["type"]: entry for entry in res.json()}
        for supported in (
            "command-code",
            "kimi-code",
            "opencode-go",
            "openai-chatgpt",
            "deepseek",
            "openrouter",
            "ollama-cloud",
        ):
            assert types[supported]["supports_quota"] is True, supported
        assert types["openai"]["supports_quota"] is False
        assert types["anthropic"]["supports_quota"] is False


class TestOpenAIChatGptQuota:
    def _provider(self) -> _FakeProviderRecord:
        return _FakeProviderRecord(
            id=5, name="chatgpt", type="openai-chatgpt", api_key="", base_url=None
        )

    def test_without_companion_returns_web_only_and_never_calls_chatgpt(
        self, app, client, monkeypatch
    ):
        provider = self._provider()
        _patch_provider(monkeypatch, provider)
        monkeypatch.setattr(
            "llm_proxy.providers.quota.service.ProviderOAuthCredentialRepository",
            _fake_oauth_repo(_FakeOAuthCredential()),
        )
        monkeypatch.setattr(
            "llm_proxy.providers.quota.codex_companion.ServerConfigRepository",
            _FakeServerConfigRepository,
        )
        http_client = _FakeHttpClient({})
        _use_http_client(app, http_client)

        res = client.get("/api/config/providers/chatgpt/quota")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "web_only"
        assert body["code"] == "companion_required"
        assert body["supported"] is False
        assert body["kind"] == "none"
        assert body["companion_linked"] is False
        assert body["management_url"] == "https://chatgpt.com/settings/usage"
        assert body["message"] == (
            "OpenAI does not expose quota APIs to Sign in with ChatGPT tokens. "
            "View usage on ChatGPT, or connect a Codex login on the same ChatGPT "
            "account to read plan limits here."
        )
        assert http_client.calls == []

    def test_without_siwc_credential_returns_not_configured(self, app, client, monkeypatch):
        provider = self._provider()
        _patch_provider(monkeypatch, provider)
        monkeypatch.setattr(
            "llm_proxy.providers.quota.service.ProviderOAuthCredentialRepository",
            _fake_oauth_repo(None),
        )
        monkeypatch.setattr(
            "llm_proxy.providers.quota.codex_companion.ServerConfigRepository",
            _FakeServerConfigRepository,
        )
        _use_http_client(app, _FakeHttpClient({}))

        res = client.get("/api/config/providers/chatgpt/quota")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "not_configured"
        assert body["code"] == "oauth_not_connected"
        assert body["supported"] is False

    def test_companion_flow_and_quota_read(self, app, client, monkeypatch):
        init_encryption("0123456789abcdef0123456789abcdef")
        try:
            provider = self._provider()
            _patch_provider(monkeypatch, provider)
            monkeypatch.setattr(
                "llm_proxy.providers.quota.service.ProviderOAuthCredentialRepository",
                _fake_oauth_repo(_FakeOAuthCredential()),
            )
            monkeypatch.setattr(
                "llm_proxy.providers.quota.codex_companion.ServerConfigRepository",
                _FakeServerConfigRepository,
            )

            access_token = _fake_jwt(
                {
                    "https://api.openai.com/auth": {"chatgpt_account_id": "acct_1"},
                    "email": "op@example.com",
                }
            )
            http_client = _FakeHttpClient(
                {
                    CODEX_TOKEN_URL: _FakeResponse(
                        200,
                        {
                            "access_token": access_token,
                            "refresh_token": "rt_secret_value",
                            "id_token": _fake_jwt({"email": "op@example.com"}),
                            "expires_in": 3600,
                        },
                    ),
                    CHATGPT_APPS_URL: _FakeResponse(200, {"items": [{"id": "oaiapp_siwc_1"}]}),
                    CHATGPT_USAGE_URL: _FakeResponse(
                        200,
                        {
                            "plan_type": "plus",
                            "rate_limit": {
                                "allowed": True,
                                "limit_reached": False,
                                "primary_window": {
                                    "used_percent": 12,
                                    "limit_window_seconds": 18000,
                                    "reset_at": 1760000000,
                                },
                                "secondary_window": {
                                    "used_percent": 40,
                                    "limit_window_seconds": 604800,
                                    "reset_at": 1760500000,
                                },
                            },
                            "credits": {
                                "has_credits": True,
                                "balance": "3.50",
                                "unlimited": False,
                            },
                        },
                    ),
                }
            )
            _use_http_client(app, http_client)

            # 1) Start the companion login.
            start = client.post(
                "/api/config/providers/chatgpt/quota/companion/start",
                json={"redirect_uri": "http://127.0.0.1:1455/auth/callback"},
            )
            assert start.status_code == 200, start.text
            start_body = start.json()
            parsed_url = urlparse(start_body["authorization_url"])
            assert (
                f"{parsed_url.scheme}://{parsed_url.netloc}{parsed_url.path}" == CODEX_AUTHORIZE_URL
            )
            query = parse_qs(parsed_url.query)
            assert query["client_id"] == [CODEX_CLIENT_ID]
            assert "resource" not in query
            assert query["code_challenge_method"] == ["S256"]
            assert query["code_challenge"][0]
            assert query["state"] == [start_body["state"]]
            assert query["redirect_uri"] == ["http://127.0.0.1:1455/auth/callback"]
            assert start_body["expires_in"] == 600
            assert start_body["redirect_uri"] == "http://127.0.0.1:1455/auth/callback"

            # 2) Complete the login from a pasted callback URL.
            callback = (
                f"http://127.0.0.1:1455/auth/callback?code=code_1&state={start_body['state']}"
            )
            complete = client.post(
                "/api/config/providers/chatgpt/quota/companion/complete",
                json={"callback_url": callback},
            )
            assert complete.status_code == 200, complete.text
            status_body = complete.json()
            assert status_body["connected"] is True
            assert status_body["account_email"] == "op@example.com"
            assert status_body["has_refresh_token"] is True
            assert "rt_secret_value" not in complete.text
            assert access_token not in complete.text

            token_call = http_client.calls[0]
            assert token_call["url"] == CODEX_TOKEN_URL
            assert token_call["method"] == "POST"
            form = parse_qs(token_call["content"].decode())
            assert "resource" not in form
            assert form["code"] == ["code_1"]
            assert form["client_id"] == [CODEX_CLIENT_ID]
            assert form["redirect_uri"] == ["http://127.0.0.1:1455/auth/callback"]

            # Tokens are encrypted at rest; the plaintext never lands in the row.
            stored = _FakeServerConfigRepository.store[companion_config_key(provider.id)]
            assert stored.value["access_token"].startswith("enc:")
            assert stored.value["refresh_token"].startswith("enc:")
            assert access_token not in json.dumps(stored.value)
            assert "rt_secret_value" not in json.dumps(stored.value)

            # 3) Read quota through the linked companion login.
            quota = client.get("/api/config/providers/chatgpt/quota")
            assert quota.status_code == 200, quota.text
            body = quota.json()
            assert body["status"] == "ok"
            assert body["supported"] is True
            assert body["kind"] == "mixed"
            assert body["plan_name"] == "Plus"
            assert body["available"] is True
            assert body["companion_linked"] is True
            assert body["management_url"] == "https://chatgpt.com/settings/usage"
            assert [w["id"] for w in body["windows"]] == ["five_hour", "weekly"]
            assert body["windows"][0]["used_percent"] == 12.0
            assert body["windows"][0]["remaining_percent"] == 88.0
            assert body["windows"][0]["resets_at"] == "2025-10-09T08:53:20+00:00"
            assert body["balances"][0]["id"] == "credits"
            assert body["balances"][0]["amount"] == 3.5
            assert body["balances"][0]["currency"] == "credits"

            chatgpt_calls = [
                c for c in http_client.calls if c["url"].startswith("https://chatgpt.com")
            ]
            assert [c["url"] for c in chatgpt_calls] == [CHATGPT_APPS_URL, CHATGPT_USAGE_URL]
            for call in chatgpt_calls:
                headers = call["headers"]
                assert headers["ChatGPT-Account-Id"] == "acct_1"
                assert headers["Authorization"] == f"Bearer {access_token}"
                assert headers["originator"] == "codex_cli_rs"
                # The SIWC native token must never reach chatgpt.com.
                assert "siwc_native_access_token_secret" not in json.dumps(headers)

            # A second read is served from the cache without new upstream calls.
            calls_before = len(http_client.calls)
            cached = client.get("/api/config/providers/chatgpt/quota")
            assert cached.json()["cached"] is True
            assert len(http_client.calls) == calls_before
        finally:
            init_encryption(None)

    @pytest.mark.parametrize(
        "apps_payload",
        [
            {"items": [{"id": "some_other_app"}]},
            {"items": [{"id": "oaiapp_siwc_1"}, {"id": "oaiapp_siwc_1"}]},
            {"items": [{"id": "oaiapp_siwc_1"}], "has_more": True},
        ],
    )
    def test_companion_mismatch_cases(self, app, client, monkeypatch, apps_payload):
        provider = self._provider()
        _patch_provider(monkeypatch, provider)
        monkeypatch.setattr(
            "llm_proxy.providers.quota.service.ProviderOAuthCredentialRepository",
            _fake_oauth_repo(_FakeOAuthCredential()),
        )
        monkeypatch.setattr(
            "llm_proxy.providers.quota.codex_companion.ServerConfigRepository",
            _FakeServerConfigRepository,
        )
        _store_companion(provider.id, access_token="companion_access_token")
        http_client = _FakeHttpClient({CHATGPT_APPS_URL: _FakeResponse(200, apps_payload)})
        _use_http_client(app, http_client)

        res = client.get("/api/config/providers/chatgpt/quota")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "unavailable"
        assert body["code"] == "companion_mismatch"
        assert body["supported"] is False
        assert body["companion_linked"] is True
        # Usage must not be requested once the registration check failed.
        assert not any(c["url"] == CHATGPT_USAGE_URL for c in http_client.calls)

    @pytest.mark.parametrize("auth_status", [401, 403])
    def test_companion_401_refreshes_once_and_retries(self, app, client, monkeypatch, auth_status):
        init_encryption("0123456789abcdef0123456789abcdef")
        try:
            provider = self._provider()
            _patch_provider(monkeypatch, provider)
            monkeypatch.setattr(
                "llm_proxy.providers.quota.service.ProviderOAuthCredentialRepository",
                _fake_oauth_repo(_FakeOAuthCredential()),
            )
            monkeypatch.setattr(
                "llm_proxy.providers.quota.codex_companion.ServerConfigRepository",
                _FakeServerConfigRepository,
            )
            _store_companion(
                provider.id,
                access_token="stale_companion_token",
                refresh_token="rt_plain",
                expires_at=datetime.now(UTC) + timedelta(hours=1),
            )
            new_token = _fake_jwt({"https://api.openai.com/auth": {"chatgpt_account_id": "acct_1"}})
            http_client = _FakeHttpClient(
                {
                    CHATGPT_APPS_URL: [
                        _FakeResponse(auth_status),
                        _FakeResponse(200, {"items": [{"id": "oaiapp_siwc_1"}]}),
                    ],
                    CHATGPT_USAGE_URL: _FakeResponse(
                        200,
                        {
                            "plan_type": "pro",
                            "rate_limit": {
                                "primary_window": {
                                    "used_percent": 55,
                                    "limit_window_seconds": 604800,
                                    "reset_at": 1760500000,
                                }
                            },
                        },
                    ),
                    CODEX_TOKEN_URL: _FakeResponse(
                        200,
                        {
                            "access_token": new_token,
                            "refresh_token": "rt_rotated",
                            "expires_in": 3600,
                        },
                    ),
                }
            )
            _use_http_client(app, http_client)

            res = client.get("/api/config/providers/chatgpt/quota")
            assert res.status_code == 200, res.text
            body = res.json()
            assert body["status"] == "ok"
            assert body["plan_name"] == "Pro"
            assert body["windows"][0]["id"] == "weekly"
            assert body["windows"][0]["used_percent"] == 55.0

            apps_calls = [c for c in http_client.calls if c["url"] == CHATGPT_APPS_URL]
            assert len(apps_calls) == 2
            assert apps_calls[0]["headers"]["Authorization"] == "Bearer stale_companion_token"
            assert apps_calls[1]["headers"]["Authorization"] == f"Bearer {new_token}"
            token_calls = [c for c in http_client.calls if c["url"] == CODEX_TOKEN_URL]
            assert len(token_calls) == 1
            form = parse_qs(token_calls[0]["content"].decode())
            assert form["grant_type"] == ["refresh_token"]
            assert "resource" not in form
        finally:
            init_encryption(None)

    def test_companion_status_and_delete_and_cache_invalidation(
        self, app, client, quota_cache, monkeypatch
    ):
        init_encryption("0123456789abcdef0123456789abcdef")
        try:
            provider = self._provider()
            _patch_provider(monkeypatch, provider)
            monkeypatch.setattr(
                "llm_proxy.providers.quota.codex_companion.ServerConfigRepository",
                _FakeServerConfigRepository,
            )
            _store_companion(provider.id, access_token="companion_access_token")

            status = client.get("/api/config/providers/chatgpt/quota/companion/status")
            assert status.status_code == 200
            assert status.json()["connected"] is True
            assert status.json()["account_email"] == "op@example.com"
            assert "companion_access_token" not in status.text

            quota_cache.store(
                "chatgpt",
                "fp",
                quota_cache.get_last_good("chatgpt", "fp") or _dummy_result(),
                ttl=60,
            )
            removed = client.delete("/api/config/providers/chatgpt/quota/companion")
            assert removed.status_code == 200
            assert "message" in removed.json()
            assert companion_config_key(provider.id) not in _FakeServerConfigRepository.store
            assert not quota_cache._entries

            none_left = client.get("/api/config/providers/chatgpt/quota/companion/status")
            assert none_left.json()["connected"] is False
        finally:
            init_encryption(None)

    def test_companion_routes_reject_other_provider_types(self, app, client, monkeypatch):
        provider = _FakeProviderRecord(id=2, name="other", type="deepseek")
        _patch_provider(monkeypatch, provider)
        res = client.post("/api/config/providers/other/quota/companion/start", json={})
        assert res.status_code == 400
        assert res.json()["error"]["code"] == "quota_unsupported_provider_type"

        status = client.get("/api/config/providers/other/quota/companion/status")
        assert status.status_code == 400

        removed = client.delete("/api/config/providers/other/quota/companion")
        assert removed.status_code == 400

    def test_companion_complete_rejects_bad_or_replayed_state(self, app, client, monkeypatch):
        provider = self._provider()
        _patch_provider(monkeypatch, provider)
        monkeypatch.setattr(
            "llm_proxy.providers.quota.codex_companion.ServerConfigRepository",
            _FakeServerConfigRepository,
        )
        _use_http_client(app, _FakeHttpClient({}))
        res = client.post(
            "/api/config/providers/chatgpt/quota/companion/complete",
            json={"callback_url": "http://localhost:1455/auth/callback?code=c&state=unknown"},
        )
        assert res.status_code == 400
        assert res.json()["error"]["code"] == "oauth_invalid_state"

    def test_companion_start_rejects_non_loopback_redirect(self, app, client, monkeypatch):
        provider = self._provider()
        _patch_provider(monkeypatch, provider)
        res = client.post(
            "/api/config/providers/chatgpt/quota/companion/start",
            json={"redirect_uri": "https://evil.example.com/auth/callback"},
        )
        assert res.status_code == 400
        assert res.json()["error"]["code"] == "invalid_redirect_uri"


def _dummy_result():
    from llm_proxy.models.provider_quota import ProviderQuotaRead

    return ProviderQuotaRead(
        provider_name="chatgpt",
        provider_type="openai-chatgpt",
        status="ok",
        supported=True,
        fetched_at=datetime.now(UTC),
    )
