"""Offline unit tests for provider quota fetchers, cache, service and companion OAuth."""

import time
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch
from urllib.parse import parse_qs, urlparse

import httpx2
import pytest
from quota_helpers import (
    FakeHttpClient,
    FakeResponse,
    FakeServerConfigRepository,
    make_jwt,
)

from llm_proxy.core.exceptions import ValidationError
from llm_proxy.models.provider_quota import ProviderQuotaRead
from llm_proxy.providers.openai_chatgpt.oauth import get_pending_oauth_store
from llm_proxy.providers.quota import QuotaSubject, get_provider_quota
from llm_proxy.providers.quota.cache import (
    FAILURE_TTL_SECONDS,
    SUCCESS_TTL_SECONDS,
    ProviderQuotaCache,
    ttl_for,
)
from llm_proxy.providers.quota.codex_companion import (
    CODEX_AUTHORIZE_URL,
    CODEX_CLIENT_ID,
    CODEX_TOKEN_URL,
    CompanionAuthError,
    CompanionCredentials,
    build_codex_authorization_url,
    companion_config_key,
    companion_status,
    exchange_codex_authorization_code,
    extract_account_email,
    extract_account_id,
    get_companion_access_token,
    load_companion_credentials,
    save_companion_credentials,
    start_codex_companion_flow,
    validate_codex_redirect_uri,
)
from llm_proxy.providers.quota.fetchers import (
    command_code_origin,
    deepseek_balance_url,
    fetch_command_code,
    fetch_deepseek,
    fetch_kimi_code,
    fetch_ollama_cloud,
    fetch_opencode_go,
    fetch_openrouter,
    kimi_code_usage_url,
    ollama_balance_url,
    opencode_usage_url,
)
from llm_proxy.providers.quota.openai_quota import (
    chatgpt_headers,
    format_plan_name,
    parse_chatgpt_usage,
)
from llm_proxy.providers.quota.util import (
    clamp_percent,
    humanize_seconds,
    normalize_reset_time,
    remaining_percent,
)
from llm_proxy.security.encryption import init_encryption

_make_jwt = make_jwt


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


def _subject(
    provider_type: str,
    *,
    name: str = "p",
    base_url: str | None = None,
    api_keys: tuple[str, ...] = ("sk-test-123456",),
    provider_id: int = 1,
) -> QuotaSubject:
    return QuotaSubject(
        name=name,
        provider_type=provider_type,
        base_url=base_url,
        provider_id=provider_id,
        api_keys=api_keys,
    )


class TestUtil:
    def test_normalize_epoch_seconds_and_milliseconds(self):
        assert normalize_reset_time(1760000000) == "2025-10-09T08:53:20+00:00"
        assert normalize_reset_time(1760000000000) == "2025-10-09T08:53:20+00:00"
        assert normalize_reset_time("1760000000000") == "2025-10-09T08:53:20+00:00"

    def test_normalize_iso_strings_to_utc(self):
        assert normalize_reset_time("2026-11-21T15:00:00.000Z") == "2026-11-21T15:00:00+00:00"
        assert normalize_reset_time("2026-11-21T23:00:00+08:00") == "2026-11-21T15:00:00+00:00"
        assert normalize_reset_time("2026-11-21T15:00:00") == "2026-11-21T15:00:00+00:00"

    def test_normalize_rejects_junk(self):
        assert normalize_reset_time(None) is None
        assert normalize_reset_time(True) is None
        assert normalize_reset_time("not-a-date") is None

    def test_clamp_and_remaining(self):
        assert clamp_percent(None) is None
        assert clamp_percent(-5) == 0.0
        assert clamp_percent(120) == 100.0
        assert clamp_percent(33.333) == 33.33
        assert remaining_percent(30.0) == 70.0
        assert remaining_percent(None) is None

    def test_humanize_seconds(self):
        assert humanize_seconds(3600) == "1h"
        assert humanize_seconds(86400 * 2) == "2d"
        assert humanize_seconds(900) == "15m"
        assert humanize_seconds(0) == "Window"


class TestOpencodeGo:
    def test_usage_url_derivation(self):
        assert opencode_usage_url(None) == "https://opencode.ai/inference/go/v1/usage"
        assert (
            opencode_usage_url("https://opencode.ai/inference/go")
            == "https://opencode.ai/inference/go/v1/usage"
        )
        assert (
            opencode_usage_url("https://opencode.ai/zen/go/v1")
            == "https://opencode.ai/zen/go/v1/usage"
        )

    @pytest.mark.asyncio
    async def test_success_maps_windows(self):
        payload = {
            "usage": {
                "rolling": {
                    "status": "ok",
                    "percent": 30,
                    "resetsAt": "2026-11-21T15:00:00.000Z",
                },
                "weekly": {
                    "status": "rate-limited",
                    "percent": 100,
                    "resetsAt": "2026-11-23T00:00:00.000Z",
                },
                "monthly": {
                    "status": "ok",
                    "percent": 50,
                    "resetsAt": "2026-12-01T00:00:00.000Z",
                },
            }
        }
        client = FakeHttpClient(
            {"https://opencode.ai/inference/go/v1/usage": FakeResponse(200, payload)}
        )
        result = await fetch_opencode_go(
            _subject("opencode-go", api_keys=("sk-go-1",)), http_client=client
        )
        assert result.status == "ok"
        assert result.supported is True
        assert result.kind == "subscription"
        assert result.management_url == "https://opencode.ai"
        assert [w.id for w in result.windows] == ["five_hour", "weekly", "monthly"]
        five = result.windows[0]
        assert five.label == "5h"
        assert five.used_percent == 30.0
        assert five.remaining_percent == 70.0
        assert five.resets_at == "2026-11-21T15:00:00+00:00"
        assert five.window_seconds == 18000
        assert five.status == "ok"
        weekly = result.windows[1]
        assert weekly.status == "rate-limited"
        assert weekly.used_percent == 100.0
        assert weekly.remaining_percent == 0.0
        assert weekly.window_seconds == 604800
        assert result.windows[2].window_seconds is None
        assert result.windows[2].label == "Monthly"

    @pytest.mark.asyncio
    async def test_403_means_no_subscription(self):
        client = FakeHttpClient({"https://opencode.ai/inference/go/v1/usage": FakeResponse(403)})
        result = await fetch_opencode_go(
            _subject("opencode-go", api_keys=("sk-go-1",)), http_client=client
        )
        assert result.status == "unavailable"
        assert result.code == "no_subscription"
        assert result.supported is False

    @pytest.mark.asyncio
    async def test_401_retries_next_key_then_fails(self):
        client = FakeHttpClient(
            {
                "https://opencode.ai/inference/go/v1/usage": [
                    FakeResponse(401),
                    FakeResponse(401),
                ]
            }
        )
        result = await fetch_opencode_go(
            _subject("opencode-go", api_keys=("sk-go-1", "sk-go-2")),
            http_client=client,
        )
        assert result.code == "upstream_auth_failed"
        assert len([c for c in client.calls if c["url"].endswith("/usage")]) == 2

    @pytest.mark.asyncio
    async def test_second_key_succeeds_after_401(self):
        client = FakeHttpClient(
            {
                "https://opencode.ai/inference/go/v1/usage": [
                    FakeResponse(401),
                    FakeResponse(200, {"usage": {"rolling": {"percent": 10}}}),
                ]
            }
        )
        result = await fetch_opencode_go(
            _subject("opencode-go", api_keys=("sk-go-1", "sk-go-2")),
            http_client=client,
        )
        assert result.status == "ok"
        assert result.windows[0].used_percent == 10.0

    @pytest.mark.asyncio
    async def test_timeout_becomes_structured_error(self):
        client = FakeHttpClient(
            {"https://opencode.ai/inference/go/v1/usage": httpx2.ReadTimeout("timeout")}
        )
        result = await fetch_opencode_go(
            _subject("opencode-go", api_keys=("sk-go-1",)), http_client=client
        )
        assert result.status == "error"
        assert result.code == "upstream_timeout"
        assert "sk-go-1" not in (result.message or "")

    @pytest.mark.asyncio
    async def test_malformed_payload_is_upstream_error(self):
        client = FakeHttpClient(
            {"https://opencode.ai/inference/go/v1/usage": FakeResponse(200, {"nope": True})}
        )
        result = await fetch_opencode_go(
            _subject("opencode-go", api_keys=("sk-go-1",)), http_client=client
        )
        assert result.status == "error"
        assert result.code == "upstream_error"


class TestCommandCode:
    def test_origin_derivation(self):
        assert command_code_origin(None) == "https://api.commandcode.ai"
        assert (
            command_code_origin("https://api.commandcode.ai/provider/v1")
            == "https://api.commandcode.ai"
        )
        assert (
            command_code_origin("https://relay.example.com/custom/root")
            == "https://relay.example.com"
        )

    @pytest.mark.asyncio
    async def test_credits_subscriptions_and_windows(self):
        credits_payload = {
            "credits": {
                "monthlyCredits": 7.5,
                "purchasedCredits": 2.0,
                "freeCredits": 0.0,
                "monthlyCreditsGranted": 10.0,
            },
            "windowLimits": {
                "fiveHour": {"used": 1.2, "cap": 5.0, "resetAt": 1760000000000},
                "weekly": {
                    "used": 3.0,
                    "cap": 15.0,
                    "resetAt": "2026-11-23T00:00:00.000Z",
                },
            },
        }
        subs_payload = {
            "success": True,
            "data": {
                "planId": "individual-go-v1",
                "status": "active",
                "currentPeriodEnd": "2026-12-01T00:00:00.000Z",
            },
        }
        client = FakeHttpClient(
            {
                "https://api.commandcode.ai/alpha/billing/credits": FakeResponse(
                    200, credits_payload
                ),
                "https://api.commandcode.ai/alpha/billing/subscriptions": FakeResponse(
                    200, subs_payload
                ),
            }
        )
        result = await fetch_command_code(
            _subject("command-code", api_keys=("sk-cc-1",)), http_client=client
        )
        assert result.status == "ok"
        assert result.supported is True
        assert result.kind == "mixed"
        assert result.plan_name == "Go"
        assert result.management_url == "https://commandcode.ai"
        balances = {b.id: b for b in result.balances}
        assert balances["monthly_credits"].amount == 7.5
        assert balances["monthly_credits"].limit == 10.0
        assert balances["extra_credits"].amount == 2.0
        assert "free_credits" not in balances
        windows = {w.id: w for w in result.windows}
        assert [w.id for w in result.windows] == ["five_hour", "weekly", "monthly"]
        assert windows["five_hour"].used_percent == 24.0
        assert windows["five_hour"].remaining_percent == 76.0
        assert windows["five_hour"].resets_at == "2025-10-09T08:53:20+00:00"
        assert windows["weekly"].used_percent == 20.0
        assert windows["monthly"].used_percent == 25.0
        assert windows["monthly"].resets_at == "2026-12-01T00:00:00+00:00"

    @pytest.mark.asyncio
    async def test_subscriptions_failure_still_returns_credits_as_partial(self):
        credits_payload = {
            "credits": {
                "monthlyCredits": 5.0,
                "purchasedCredits": 0.0,
                "monthlyCreditsGranted": 10.0,
            }
        }
        client = FakeHttpClient(
            {
                "https://api.commandcode.ai/alpha/billing/credits": FakeResponse(
                    200, credits_payload
                ),
                "https://api.commandcode.ai/alpha/billing/subscriptions": FakeResponse(503),
            }
        )
        result = await fetch_command_code(
            _subject("command-code", api_keys=("sk-cc-1",)), http_client=client
        )
        assert result.status == "partial"
        assert result.supported is True
        assert result.code == "partial_subscription_info"
        assert result.plan_name is None
        balances = {b.id: b for b in result.balances}
        assert balances["extra_credits"].amount == 0.0
        windows = {w.id: w for w in result.windows}
        assert "monthly" in windows
        assert windows["monthly"].used_percent == 50.0
        assert windows["monthly"].resets_at is None

    @pytest.mark.asyncio
    async def test_credits_failure_returns_error(self):
        client = FakeHttpClient(
            {
                "https://api.commandcode.ai/alpha/billing/credits": FakeResponse(401),
                "https://api.commandcode.ai/alpha/billing/subscriptions": FakeResponse(401),
            }
        )
        result = await fetch_command_code(
            _subject("command-code", api_keys=("sk-cc-1",)), http_client=client
        )
        assert result.status == "error"
        assert result.code == "upstream_auth_failed"
        assert result.supported is False

    @pytest.mark.asyncio
    async def test_pay_as_you_go_without_windows(self):
        credits_payload = {"credits": {"purchasedCredits": 4.25}}
        client = FakeHttpClient(
            {
                "https://api.commandcode.ai/alpha/billing/credits": FakeResponse(
                    200, credits_payload
                ),
                "https://api.commandcode.ai/alpha/billing/subscriptions": FakeResponse(
                    200, {"success": True, "data": None}
                ),
            }
        )
        result = await fetch_command_code(
            _subject("command-code", api_keys=("sk-cc-1",)), http_client=client
        )
        assert result.status == "ok"
        assert result.supported is True
        assert result.windows == []
        assert [b.id for b in result.balances] == ["extra_credits"]
        assert result.plan_name is None

    @pytest.mark.asyncio
    async def test_window_limits_may_live_inside_credits(self):
        credits_payload = {
            "credits": {
                "monthlyCredits": 0.0,
                "windowLimits": {"fiveHour": {"used": 2.0, "cap": 2.0}},
            }
        }
        client = FakeHttpClient(
            {
                "https://api.commandcode.ai/alpha/billing/credits": FakeResponse(
                    200, credits_payload
                ),
                "https://api.commandcode.ai/alpha/billing/subscriptions": FakeResponse(
                    200, {"success": True, "data": None}
                ),
            }
        )
        result = await fetch_command_code(
            _subject("command-code", api_keys=("sk-cc-1",)), http_client=client
        )
        assert result.status == "ok"
        assert [w.id for w in result.windows] == ["five_hour"]
        assert result.windows[0].used_percent == 100.0


class TestDeepSeek:
    def test_balance_url_derivation(self):
        assert deepseek_balance_url(None) == "https://api.deepseek.com/user/balance"
        assert (
            deepseek_balance_url("https://api.deepseek.com/v1")
            == "https://api.deepseek.com/user/balance"
        )
        assert (
            deepseek_balance_url("https://api.deepseek.com/v1/")
            == "https://api.deepseek.com/user/balance"
        )
        assert (
            deepseek_balance_url("https://proxy.example.com/deepseek/v1")
            == "https://proxy.example.com/deepseek/user/balance"
        )
        assert (
            deepseek_balance_url("https://proxy.example.com/deepseek")
            == "https://proxy.example.com/deepseek/user/balance"
        )

    @pytest.mark.asyncio
    async def test_balance_parsing_multiple_currencies(self):
        payload = {
            "is_available": True,
            "balance_infos": [
                {
                    "currency": "CNY",
                    "total_balance": "110.00",
                    "granted_balance": "10.00",
                    "topped_up_balance": "100.00",
                },
                {"currency": "USD", "total_balance": 5.5},
            ],
        }
        url = "https://api.deepseek.com/user/balance"
        client = FakeHttpClient({url: FakeResponse(200, payload)})
        result = await fetch_deepseek(
            _subject("deepseek", api_keys=("sk-ds-1",)), http_client=client
        )
        assert result.status == "ok"
        assert result.supported is True
        assert result.kind == "balance"
        assert result.available is True
        assert result.management_url == "https://platform.deepseek.com/usage"
        cny = result.balances[0]
        assert cny.id == "balance"
        assert cny.amount == 110.0
        assert cny.currency == "CNY"
        assert cny.granted == 10.0
        assert cny.topped_up == 100.0
        usd = result.balances[1]
        assert usd.currency == "USD"
        assert usd.amount == 5.5
        assert usd.granted is None

    @pytest.mark.asyncio
    async def test_unavailable_account_keeps_balances(self):
        payload = {
            "is_available": False,
            "balance_infos": [{"currency": "USD", "total_balance": "0.00"}],
        }
        url = "https://api.deepseek.com/user/balance"
        client = FakeHttpClient({url: FakeResponse(200, payload)})
        result = await fetch_deepseek(
            _subject("deepseek", api_keys=("sk-ds-1",)), http_client=client
        )
        assert result.status == "ok"
        assert result.available is False
        assert result.balances[0].amount == 0.0
        assert result.message is not None


class TestOpenRouter:
    def _base(self) -> str:
        return "https://openrouter.ai/api/v1"

    @pytest.mark.asyncio
    async def test_credits_and_key_limit(self):
        credits = {"data": {"total_credits": 50.0, "total_usage": 12.5}}
        key = {
            "data": {
                "limit": 20.0,
                "limit_remaining": 7.5,
                "usage": 12.5,
                "limit_reset": "monthly",
            }
        }
        client = FakeHttpClient(
            {
                f"{self._base()}/credits": FakeResponse(200, credits),
                f"{self._base()}/key": FakeResponse(200, key),
            }
        )
        result = await fetch_openrouter(
            _subject("openrouter", api_keys=("sk-or-1",)), http_client=client
        )
        assert result.status == "ok"
        assert result.supported is True
        assert result.kind == "mixed"
        assert result.management_url == "https://openrouter.ai/settings/credits"
        balances = {b.id: b for b in result.balances}
        assert balances["balance"].amount == 37.5
        assert balances["balance"].limit == 50.0
        assert balances["balance"].used == 12.5
        assert balances["key_limit"].amount == 7.5
        assert balances["key_limit"].limit == 20.0
        assert balances["key_limit"].used == 12.5
        assert balances["key_limit"].reset_interval == "monthly"
        assert result.windows[0].id == "key_limit"
        assert result.windows[0].used_percent == 62.5
        assert result.windows[0].remaining_percent == 37.5
        assert result.windows[0].reset_interval == "monthly"

    @pytest.mark.asyncio
    async def test_negative_balance_is_not_clamped(self):
        credits = {"data": {"total_credits": 10.0, "total_usage": 13.25}}
        key = {"data": {"limit": None}}
        client = FakeHttpClient(
            {
                f"{self._base()}/credits": FakeResponse(200, credits),
                f"{self._base()}/key": FakeResponse(200, key),
            }
        )
        result = await fetch_openrouter(
            _subject("openrouter", api_keys=("sk-or-1",)), http_client=client
        )
        assert result.status == "ok"
        assert result.balances[0].id == "balance"
        assert result.balances[0].amount == -3.25

    @pytest.mark.asyncio
    async def test_credits_403_with_key_limit_is_partial(self):
        key = {"data": {"limit": 10.0, "limit_remaining": 4.0, "usage": 6.0}}
        client = FakeHttpClient(
            {
                f"{self._base()}/credits": FakeResponse(403),
                f"{self._base()}/key": FakeResponse(200, key),
            }
        )
        result = await fetch_openrouter(
            _subject("openrouter", api_keys=("sk-or-1",)), http_client=client
        )
        assert result.status == "partial"
        assert result.supported is True
        assert result.code == "credits_requires_management_key"
        assert result.message == (
            "Account balance requires an OpenRouter management key or admin key; "
            "showing this API key's limit and spend."
        )
        assert [b.id for b in result.balances] == ["key_limit"]
        assert result.windows[0].used_percent == 60.0

    @pytest.mark.asyncio
    async def test_credits_403_without_key_limit_never_shows_usage_as_balance(self):
        key = {"data": {"limit": None, "usage": 42.0}}
        client = FakeHttpClient(
            {
                f"{self._base()}/credits": FakeResponse(403),
                f"{self._base()}/key": FakeResponse(200, key),
            }
        )
        result = await fetch_openrouter(
            _subject("openrouter", api_keys=("sk-or-1",)), http_client=client
        )
        assert result.status == "unavailable"
        assert result.code == "credits_requires_management_key"
        assert result.supported is False
        assert result.balances == []
        assert result.windows == []

    @pytest.mark.asyncio
    async def test_credits_403_with_key_timeout_is_a_transport_error(self):
        client = FakeHttpClient(
            {
                f"{self._base()}/credits": FakeResponse(403),
                f"{self._base()}/key": httpx2.ReadTimeout("timeout"),
            }
        )
        result = await fetch_openrouter(
            _subject("openrouter", api_keys=("sk-or-1",)), http_client=client
        )
        assert result.status == "error"
        assert result.code == "upstream_timeout"

    @pytest.mark.asyncio
    async def test_key_401_wins_over_credits_403(self):
        client = FakeHttpClient(
            {
                f"{self._base()}/credits": FakeResponse(403),
                f"{self._base()}/key": FakeResponse(401),
            }
        )
        result = await fetch_openrouter(
            _subject("openrouter", api_keys=("sk-or-1",)), http_client=client
        )
        assert result.status == "error"
        assert result.code == "upstream_auth_failed"

    @pytest.mark.asyncio
    async def test_effective_budget_is_used_when_limit_absent(self):
        credits = {"data": {"total_credits": 5.0, "total_usage": 5.0}}
        key = {
            "data": {
                "limit": None,
                "effective_budget": {
                    "limit_usd": 10.0,
                    "remaining_usd": 8.0,
                    "resets_at": "2026-12-01T00:00:00.000Z",
                    "reset_interval": "monthly",
                },
            }
        }
        client = FakeHttpClient(
            {
                f"{self._base()}/credits": FakeResponse(200, credits),
                f"{self._base()}/key": FakeResponse(200, key),
            }
        )
        result = await fetch_openrouter(
            _subject("openrouter", api_keys=("sk-or-1",)), http_client=client
        )
        assert result.status == "ok"
        balances = {b.id: b for b in result.balances}
        assert balances["key_limit"].amount == 8.0
        assert balances["key_limit"].limit == 10.0
        window = result.windows[0]
        assert window.used_percent == 20.0
        assert window.resets_at == "2026-12-01T00:00:00+00:00"
        assert window.reset_interval == "monthly"


class TestOllamaCloud:
    def test_balance_url_derivation(self):
        assert ollama_balance_url(None) == "https://ollama.com/api/balance"
        assert ollama_balance_url("https://ollama.com/") == "https://ollama.com/api/balance"
        assert ollama_balance_url("https://ollama.com/api") == "https://ollama.com/api/balance"
        assert ollama_balance_url("https://ollama.com/v1") == "https://ollama.com/api/balance"
        assert (
            ollama_balance_url("https://proxy.example.com/ollama")
            == "https://proxy.example.com/ollama/api/balance"
        )

    @pytest.mark.asyncio
    async def test_new_plan_returns_included_and_purchased_credits(self):
        payload = {
            "included": {
                "balance_usd": 72.5,
                "allowance_usd": 100,
                "period": {
                    "from": "2026-09-15T09:30:00Z",
                    "until": "2026-10-15T09:30:00Z",
                },
            },
            "purchased": {"balance_usd": 25},
        }
        client = FakeHttpClient({"https://ollama.com/api/balance": FakeResponse(200, payload)})
        result = await fetch_ollama_cloud(
            _subject("ollama-cloud", api_keys=("sk-ollama-1",)), http_client=client
        )
        assert result.status == "ok"
        assert result.supported is True
        assert result.kind == "mixed"
        assert result.management_url == "https://ollama.com/settings"
        balances = {b.id: b for b in result.balances}
        assert balances["monthly_credits"].amount == 72.5
        assert balances["monthly_credits"].limit == 100.0
        assert balances["monthly_credits"].used == 27.5
        assert balances["purchased_credits"].amount == 25.0
        windows = {w.id: w for w in result.windows}
        assert [w.id for w in result.windows] == ["monthly"]
        assert windows["monthly"].used_percent == 27.5
        assert windows["monthly"].remaining_percent == 72.5
        assert windows["monthly"].resets_at == "2026-10-15T09:30:00+00:00"

    @pytest.mark.asyncio
    async def test_legacy_plan_returns_session_and_weekly_windows(self):
        payload = {
            "included": {
                "session": {
                    "remaining_percent": 75,
                    "resets_at": "2026-10-01T07:00:00Z",
                },
                "weekly": {
                    "remaining_percent": 40,
                    "resets_at": "2026-10-05T00:00:00Z",
                },
            },
            "purchased": {"balance_usd": 25},
        }
        client = FakeHttpClient({"https://ollama.com/api/balance": FakeResponse(200, payload)})
        result = await fetch_ollama_cloud(
            _subject("ollama-cloud", api_keys=("sk-ollama-1",)), http_client=client
        )
        assert result.status == "ok"
        assert result.supported is True
        assert [w.id for w in result.windows] == ["session", "weekly"]
        session = result.windows[0]
        assert session.used_percent == 25.0
        assert session.remaining_percent == 75.0
        assert session.window_seconds == 18000
        assert session.resets_at == "2026-10-01T07:00:00+00:00"
        weekly = result.windows[1]
        assert weekly.used_percent == 60.0
        assert weekly.remaining_percent == 40.0
        assert weekly.window_seconds == 604800
        assert [b.id for b in result.balances] == ["purchased_credits"]
        assert result.balances[0].amount == 25.0

    @pytest.mark.asyncio
    async def test_401_becomes_auth_failure(self):
        client = FakeHttpClient({"https://ollama.com/api/balance": FakeResponse(401)})
        result = await fetch_ollama_cloud(
            _subject("ollama-cloud", api_keys=("sk-ollama-1",)), http_client=client
        )
        assert result.status == "error"
        assert result.code == "upstream_auth_failed"
        assert result.supported is False

    @pytest.mark.asyncio
    async def test_unexpected_payload_is_upstream_error(self):
        client = FakeHttpClient(
            {"https://ollama.com/api/balance": FakeResponse(200, {"included": {}})}
        )
        result = await fetch_ollama_cloud(
            _subject("ollama-cloud", api_keys=("sk-ollama-1",)), http_client=client
        )
        assert result.status == "error"
        assert result.code == "upstream_error"


class TestKimiCode:
    def test_usage_url_derivation(self):
        assert kimi_code_usage_url(None) == "https://api.kimi.com/coding/v1/usages"
        assert (
            kimi_code_usage_url("https://api.kimi.com/coding/v1/")
            == "https://api.kimi.com/coding/v1/usages"
        )
        assert (
            kimi_code_usage_url("https://api.kimi.com/coding")
            == "https://api.kimi.com/coding/v1/usages"
        )
        assert (
            kimi_code_usage_url("https://api.kimi.ai/coding/v1")
            == "https://api.kimi.ai/coding/v1/usages"
        )
        assert (
            kimi_code_usage_url("https://relay.example.com/v1")
            == "https://relay.example.com/v1/usages"
        )

    @pytest.mark.asyncio
    async def test_ratio_payload_maps_windows_and_ignores_non_windows(self):
        payload = {
            "usages": {
                "limit_5h": {
                    "used_ratio": 0.578,
                    "reset_time": "2026-11-21T15:00:00Z",
                },
                "limit_month_total": {
                    "used_ratio": 0.1,
                    "reset_time": "2026-12-01T00:00:00Z",
                },
                "limit_month_code": {"used_ratio": 0.9, "reset_time": "2026-12-01T00:00:00Z"},
            },
            "totalQuota": {"limit": "100", "remaining": "99"},
        }
        url = "https://api.kimi.com/coding/v1/usages"
        client = FakeHttpClient({url: FakeResponse(200, payload)})
        result = await fetch_kimi_code(
            _subject("kimi-code", api_keys=("sk-kimi-1",)), http_client=client
        )
        assert result.status == "ok"
        assert result.supported is True
        assert result.kind == "subscription"
        assert result.management_url == "https://www.kimi.com/coding"
        assert [w.id for w in result.windows] == ["five_hour", "monthly"]
        five = result.windows[0]
        assert five.used_percent == 57.8
        assert five.remaining_percent == 42.2
        assert five.resets_at == "2026-11-21T15:00:00+00:00"
        assert five.window_seconds == 18000
        monthly = result.windows[1]
        assert monthly.used_percent == 10.0
        assert monthly.window_seconds == 2592000
        headers = client.calls[0]["headers"]
        assert headers["Authorization"] == "Bearer sk-kimi-1"
        assert headers["x-api-key"] == "sk-kimi-1"

    @pytest.mark.asyncio
    async def test_zero_ratio_uses_active_counted_five_hour_limit(self):
        payload = {
            "usages": {
                "limit_5h": {"used_ratio": 0, "reset_time": "2099-01-01T00:00:00Z"},
                "limit_7d": {"used_ratio": 0.25, "reset_time": "2099-01-03T00:00:00Z"},
            },
            "limits": [
                {
                    "window": {"duration": 300, "timeUnit": "TIME_UNIT_MINUTE"},
                    "detail": {
                        "limit": "100",
                        "remaining": "73",
                        "resetTime": "2099-01-01T00:00:00.000000Z",
                    },
                }
            ],
        }
        client = FakeHttpClient(
            {
                "https://api.kimi.com/coding/v1/usages": FakeResponse(200, payload),
            }
        )
        result = await fetch_kimi_code(
            _subject("kimi-code", api_keys=("sk-kimi-1",)), http_client=client
        )
        assert result.status == "ok"
        five, weekly = result.windows
        assert five.used_percent == 27.0
        assert five.remaining_percent == 73.0
        assert five.resets_at == "2099-01-01T00:00:00+00:00"
        assert weekly.used_percent == 25.0

    @pytest.mark.asyncio
    async def test_zero_ratio_ignores_stale_counted_five_hour_limit(self):
        payload = {
            "usages": {"limit_5h": {"used_ratio": 0, "reset_time": "2099-01-01T00:00:00Z"}},
            "limits": [
                {
                    "window": {"duration": 300, "timeUnit": "TIME_UNIT_MINUTE"},
                    "detail": {
                        "limit": "100",
                        "remaining": "73",
                        "resetTime": "2020-01-01T00:00:00Z",
                    },
                }
            ],
        }
        client = FakeHttpClient(
            {"https://api.kimi.com/coding/v1/usages": FakeResponse(200, payload)}
        )
        result = await fetch_kimi_code(
            _subject("kimi-code", api_keys=("sk-kimi-1",)), http_client=client
        )
        assert result.status == "ok"
        assert result.windows[0].used_percent == 0.0

    @pytest.mark.asyncio
    async def test_legacy_payload_maps_usage_and_limits(self):
        payload = {
            "usage": {
                "limit": "100",
                "used": "43",
                "remaining": "57",
                "resetTime": "2099-01-03T00:00:00.000000Z",
            },
            "limits": [
                {
                    "window": {"duration": 300, "timeUnit": "TIME_UNIT_MINUTE"},
                    "detail": {
                        "limit": "100",
                        "remaining": "73",
                        "resetTime": "2099-01-01T00:00:00.000000Z",
                    },
                }
            ],
            "totalQuota": {"limit": "100", "remaining": "57"},
        }
        client = FakeHttpClient(
            {"https://api.kimi.com/coding/v1/usages": FakeResponse(200, payload)}
        )
        result = await fetch_kimi_code(
            _subject("kimi-code", api_keys=("sk-kimi-1",)), http_client=client
        )
        assert result.status == "ok"
        assert [w.id for w in result.windows] == ["five_hour", "weekly"]
        five, weekly = result.windows
        assert five.used_percent == 27.0
        assert five.window_seconds == 18000
        assert weekly.used_percent == 43.0
        assert weekly.window_seconds is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "window",
        [
            {"duration": 300, "timeUnit": "MINUTE"},
            {"duration": 300, "timeUnit": "minute"},
            {"duration": 5, "timeUnit": "TIME_UNIT_HOUR"},
            {"duration": 18000, "timeUnit": "TIME_UNIT_SECOND"},
        ],
    )
    async def test_five_hour_window_accepts_time_unit_variants(self, window):
        payload = {
            "usage": {"limit": "100", "remaining": "100"},
            "limits": [
                {
                    "window": window,
                    "detail": {
                        "limit": "100",
                        "remaining": "40",
                        "resetTime": "2099-01-01T00:00:00Z",
                    },
                }
            ],
        }
        client = FakeHttpClient(
            {"https://api.kimi.com/coding/v1/usages": FakeResponse(200, payload)}
        )
        result = await fetch_kimi_code(
            _subject("kimi-code", api_keys=("sk-kimi-1",)), http_client=client
        )
        assert result.status == "ok"
        five = next(w for w in result.windows if w.id == "five_hour")
        assert five.used_percent == 60.0

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "window",
        [
            {"duration": 300},
            {"duration": 300, "timeUnit": "TIME_UNIT_WEEK"},
            {"duration": 1e308, "timeUnit": "TIME_UNIT_DAY"},
        ],
    )
    async def test_five_hour_window_rejects_unknown_or_unbounded_units(self, window):
        payload = {
            "usages": {"limit_5h": {"used_ratio": 0, "reset_time": "2099-01-01T00:00:00Z"}},
            "limits": [
                {
                    "window": window,
                    "detail": {
                        "limit": "100",
                        "remaining": "40",
                        "resetTime": "2099-01-01T00:00:00Z",
                    },
                }
            ],
        }
        client = FakeHttpClient(
            {"https://api.kimi.com/coding/v1/usages": FakeResponse(200, payload)}
        )
        result = await fetch_kimi_code(
            _subject("kimi-code", api_keys=("sk-kimi-1",)), http_client=client
        )
        assert result.status == "ok"
        assert result.windows[0].used_percent == 0.0

    @pytest.mark.asyncio
    async def test_total_quota_alone_does_not_count_as_a_window(self):
        payload = {
            "usages": {"limit_month_code": {"used_ratio": 0.5}},
            "totalQuota": {"limit": "100", "remaining": "99"},
        }
        client = FakeHttpClient(
            {"https://api.kimi.com/coding/v1/usages": FakeResponse(200, payload)}
        )
        result = await fetch_kimi_code(
            _subject("kimi-code", api_keys=("sk-kimi-1",)), http_client=client
        )
        assert result.status == "error"
        assert result.code == "upstream_error"

    @pytest.mark.asyncio
    async def test_401_becomes_auth_failure(self):
        client = FakeHttpClient({"https://api.kimi.com/coding/v1/usages": FakeResponse(401)})
        result = await fetch_kimi_code(
            _subject("kimi-code", api_keys=("sk-kimi-1",)), http_client=client
        )
        assert result.status == "error"
        assert result.code == "upstream_auth_failed"
        assert result.supported is False

    @pytest.mark.asyncio
    async def test_unexpected_payload_is_upstream_error(self):
        client = FakeHttpClient(
            {"https://api.kimi.com/coding/v1/usages": FakeResponse(200, {"nope": True})}
        )
        result = await fetch_kimi_code(
            _subject("kimi-code", api_keys=("sk-kimi-1",)), http_client=client
        )
        assert result.status == "error"
        assert result.code == "upstream_error"


class TestCacheAndService:
    @pytest.mark.asyncio
    async def test_second_read_is_served_from_cache(self, quota_cache):
        payload = {"usage": {"rolling": {"percent": 20}}}
        client = FakeHttpClient(
            {"https://opencode.ai/inference/go/v1/usage": FakeResponse(200, payload)}
        )
        subject = _subject("opencode-go")
        first = await get_provider_quota(
            subject, session=AsyncMock(), http_client=client, cache=quota_cache
        )
        assert first.cached is False
        assert first.status == "ok"
        second = await get_provider_quota(
            subject, session=AsyncMock(), http_client=client, cache=quota_cache
        )
        assert second.cached is True
        assert second.fetched_at == first.fetched_at
        assert len(client.calls) == 1

    @pytest.mark.asyncio
    async def test_force_bypasses_ttl_cache(self, quota_cache):
        payload = {"usage": {"rolling": {"percent": 20}}}
        client = FakeHttpClient(
            {
                "https://opencode.ai/inference/go/v1/usage": [
                    FakeResponse(200, payload),
                    FakeResponse(200, {"usage": {"rolling": {"percent": 40}}}),
                ]
            }
        )
        subject = _subject("opencode-go")
        await get_provider_quota(
            subject, session=AsyncMock(), http_client=client, cache=quota_cache
        )
        forced = await get_provider_quota(
            subject, session=AsyncMock(), http_client=client, cache=quota_cache, force=True
        )
        assert forced.cached is False
        assert forced.windows[0].used_percent == 40.0
        assert len(client.calls) == 2

    @pytest.mark.asyncio
    async def test_changing_api_key_bypasses_cached_entry(self, quota_cache):
        payload = {"usage": {"rolling": {"percent": 20}}}
        client = FakeHttpClient(
            {
                "https://opencode.ai/inference/go/v1/usage": [
                    FakeResponse(200, payload),
                    FakeResponse(200, {"usage": {"rolling": {"percent": 90}}}),
                ]
            }
        )
        await get_provider_quota(
            _subject("opencode-go", api_keys=("sk-old-123456",)),
            session=AsyncMock(),
            http_client=client,
            cache=quota_cache,
        )
        fresh = await get_provider_quota(
            _subject("opencode-go", api_keys=("sk-new-654321",)),
            session=AsyncMock(),
            http_client=client,
            cache=quota_cache,
        )
        assert fresh.cached is False
        assert fresh.windows[0].used_percent == 90.0

    @pytest.mark.asyncio
    async def test_ttl_expires_and_failure_ttl_is_shorter(self, quota_cache):
        payload = {"usage": {"rolling": {"percent": 20}}}
        client = FakeHttpClient(
            {
                "https://opencode.ai/inference/go/v1/usage": [
                    FakeResponse(200, payload),
                    FakeResponse(200, {"usage": {"rolling": {"percent": 55}}}),
                ]
            }
        )
        subject = _subject("opencode-go")
        await get_provider_quota(
            subject, session=AsyncMock(), http_client=client, cache=quota_cache
        )
        fingerprint = next(iter(quota_cache._entries))[1]
        # Not yet expired at 59s, expired right after the 60s success TTL.
        base = time.time()
        assert quota_cache.get(subject.name, fingerprint, now=base + 59) is not None
        assert quota_cache.get(subject.name, fingerprint, now=base + 61) is None
        assert SUCCESS_TTL_SECONDS == 60.0
        assert FAILURE_TTL_SECONDS == 15.0

    def test_ttl_for_selects_short_ttl_for_failures(self):
        success = ProviderQuotaRead(
            provider_name="p",
            provider_type="deepseek",
            supported=True,
            status="ok",
            fetched_at=datetime.now(UTC),
        )
        failure = ProviderQuotaRead(
            provider_name="p",
            provider_type="deepseek",
            code="upstream_error",
            status="error",
            fetched_at=datetime.now(UTC),
        )
        assert ttl_for(success) == SUCCESS_TTL_SECONDS
        assert ttl_for(failure) == FAILURE_TTL_SECONDS

    @pytest.mark.asyncio
    async def test_transient_failure_returns_stale_last_good(self, quota_cache):
        url = "https://api.deepseek.com/user/balance"
        client = FakeHttpClient(
            {
                url: [
                    FakeResponse(
                        200,
                        {
                            "is_available": True,
                            "balance_infos": [{"currency": "USD", "total_balance": "9.00"}],
                        },
                    ),
                    FakeResponse(503),
                ]
            }
        )
        subject = _subject("deepseek")
        first = await get_provider_quota(
            subject, session=AsyncMock(), http_client=client, cache=quota_cache
        )
        stale = await get_provider_quota(
            subject, session=AsyncMock(), http_client=client, cache=quota_cache, force=True
        )
        assert stale.stale is True
        assert stale.cached is True
        assert stale.status == "partial"
        assert stale.code == "stale_cache"
        assert stale.supported is True
        assert stale.fetched_at == first.fetched_at
        assert stale.message is not None
        assert stale.balances[0].amount == 9.0

    @pytest.mark.asyncio
    async def test_401_never_returns_stale_data(self, quota_cache):
        url = "https://api.deepseek.com/user/balance"
        client = FakeHttpClient(
            {
                url: [
                    FakeResponse(
                        200,
                        {
                            "is_available": True,
                            "balance_infos": [{"currency": "USD", "total_balance": "9.00"}],
                        },
                    ),
                    FakeResponse(401),
                ]
            }
        )
        subject = _subject("deepseek")
        await get_provider_quota(
            subject, session=AsyncMock(), http_client=client, cache=quota_cache
        )
        refreshed = await get_provider_quota(
            subject, session=AsyncMock(), http_client=client, cache=quota_cache, force=True
        )
        assert refreshed.status == "error"
        assert refreshed.code == "upstream_auth_failed"
        assert refreshed.stale is False
        assert refreshed.balances == []

    @pytest.mark.asyncio
    async def test_unsupported_provider_type_is_structured(self):
        result = await get_provider_quota(
            _subject("openai", api_keys=("sk-1",)),
            session=AsyncMock(),
            http_client=FakeHttpClient({}),
        )
        assert result.status == "unavailable"
        assert result.code == "unsupported_provider"
        assert result.supported is False
        assert result.kind == "none"

    @pytest.mark.asyncio
    async def test_missing_api_key_is_not_configured(self):
        result = await get_provider_quota(
            _subject("deepseek", api_keys=()),
            session=AsyncMock(),
            http_client=FakeHttpClient({}),
        )
        assert result.status == "not_configured"
        assert result.code == "api_key_missing"

    @pytest.mark.asyncio
    async def test_invalidate_drops_cache(self, quota_cache):
        payload = {"usage": {"rolling": {"percent": 20}}}
        client = FakeHttpClient(
            {
                "https://opencode.ai/inference/go/v1/usage": [
                    FakeResponse(200, payload),
                    FakeResponse(200, {"usage": {"rolling": {"percent": 60}}}),
                ]
            }
        )
        subject = _subject("opencode-go")
        await get_provider_quota(
            subject, session=AsyncMock(), http_client=client, cache=quota_cache
        )
        quota_cache.invalidate(subject.name)
        after = await get_provider_quota(
            subject, session=AsyncMock(), http_client=client, cache=quota_cache
        )
        assert after.cached is False
        assert after.windows[0].used_percent == 60.0


class TestChatGptUsageParsing:
    def test_plan_and_windows_and_credits(self):
        payload = {
            "plan_type": "plus",
            "rate_limit": {
                "allowed": True,
                "limit_reached": False,
                "primary_window": {
                    "used_percent": 25,
                    "limit_window_seconds": 18000,
                    "reset_at": 1760000000,
                },
                "secondary_window": {
                    "used_percent": 60,
                    "limit_window_seconds": 604800,
                    "reset_at": 1760500000,
                },
            },
            "credits": {"has_credits": True, "balance": "12.50", "unlimited": False},
        }
        parsed = parse_chatgpt_usage(payload)
        assert parsed.plan_name == "Plus"
        assert parsed.available is True
        assert [w.id for w in parsed.windows] == ["five_hour", "weekly"]
        assert parsed.windows[0].used_percent == 25.0
        assert parsed.windows[0].remaining_percent == 75.0
        assert parsed.windows[0].resets_at == "2025-10-09T08:53:20+00:00"
        assert parsed.windows[0].window_seconds == 18000
        assert parsed.windows[1].label == "Weekly"
        assert parsed.balances[0].id == "credits"
        assert parsed.balances[0].amount == 12.5
        assert parsed.balances[0].currency == "credits"

    def test_reset_after_seconds_fallback_and_slot_identity(self):
        now = datetime(2026, 12, 30, 12, 0, tzinfo=UTC)
        parsed = parse_chatgpt_usage(
            {
                "rate_limit": {
                    "primary_window": {
                        "used_percent": 20,
                        "reset_after_seconds": 3600,
                    },
                    "secondary_window": {
                        "used_percent": 40,
                        "limit_window_seconds": 604800,
                        "reset_after_seconds": 86400,
                    },
                }
            },
            now=now,
        )
        assert [w.id for w in parsed.windows] == ["five_hour", "weekly"]
        assert parsed.windows[0].resets_at == "2026-12-30T13:00:00+00:00"
        assert parsed.windows[1].resets_at == "2026-12-31T12:00:00+00:00"

        # Missing durations on both slots must not collapse both windows onto one id.
        both_missing = parse_chatgpt_usage(
            {
                "rate_limit": {
                    "primary_window": {"used_percent": 10},
                    "secondary_window": {"used_percent": 30},
                }
            },
            now=now,
        )
        assert len(both_missing.windows) == 2

    def test_plan_name_extra_tokens(self):
        assert format_plan_name("prolite") == "Pro 5x"
        assert format_plan_name("self_serve_business") == "Self Serve Business"

    def test_pro_plan_weekly_only_and_monthly_and_other(self):
        payload = {
            "plan_type": "pro",
            "rate_limit": {
                "limit_reached": True,
                "primary_window": {
                    "used_percent": 10,
                    "limit_window_seconds": 2592000,
                    "reset_at": 1760000000,
                },
                "secondary_window": {
                    "used_percent": 10,
                    "limit_window_seconds": 43200,
                    "reset_at": 1760000000,
                },
            },
        }
        parsed = parse_chatgpt_usage(payload)
        assert parsed.available is False
        assert [w.id for w in parsed.windows] == ["monthly", "window_43200"]
        assert parsed.windows[0].label == "Monthly"
        assert parsed.windows[1].label == "12h"

    def test_unlimited_credits_are_skipped(self):
        parsed = parse_chatgpt_usage(
            {
                "rate_limit": {
                    "primary_window": {
                        "used_percent": 5,
                        "limit_window_seconds": 18000,
                        "reset_at": 1760000000,
                    }
                },
                "credits": {"has_credits": True, "balance": "9", "unlimited": True},
            }
        )
        assert parsed.balances == []
        assert parsed.plan_name is None

    def test_headers_include_account_id_only_when_present(self):
        headers = chatgpt_headers("tok", "acct_1")
        assert headers["ChatGPT-Account-Id"] == "acct_1"
        assert headers["originator"] == "codex_cli_rs"
        assert "Authorization" in headers
        assert "ChatGPT-Account-Id" not in chatgpt_headers("tok", None)


class TestCodexCompanion:
    def test_redirect_uri_validation(self):
        assert validate_codex_redirect_uri(None) == "http://localhost:1455/auth/callback"
        assert (
            validate_codex_redirect_uri("http://127.0.0.1:1457/auth/callback")
            == "http://127.0.0.1:1457/auth/callback"
        )
        for bad in (
            "https://evil.example.com/auth/callback",
            "http://evil.example.com/auth/callback",
            "http://127.0.0.1:9999/auth/callback",
            "http://localhost:1455/other",
            "http://localhost:1455/auth/callback?x=1",
        ):
            with pytest.raises(ValidationError):
                validate_codex_redirect_uri(bad)

    def test_authorization_url_has_no_resource_and_pkce(self):
        url = build_codex_authorization_url(
            state="st",
            code_challenge="ch",
            redirect_uri="http://localhost:1455/auth/callback",
        )
        parsed = urlparse(url)
        assert f"{parsed.scheme}://{parsed.netloc}{parsed.path}" == CODEX_AUTHORIZE_URL
        query = parse_qs(parsed.query)
        assert "resource" not in query
        assert query["client_id"] == [CODEX_CLIENT_ID]
        assert query["response_type"] == ["code"]
        assert query["code_challenge_method"] == ["S256"]
        assert query["code_challenge"] == ["ch"]
        assert query["state"] == ["st"]
        assert query["id_token_add_organizations"] == ["true"]
        assert query["codex_cli_simplified_flow"] == ["true"]
        assert query["originator"] == ["llm-proxy"]
        assert query["redirect_uri"] == ["http://localhost:1455/auth/callback"]
        for scope in (
            "openid",
            "offline_access",
            "api.connectors.read",
            "api.connectors.invoke",
        ):
            assert scope in query["scope"][0].split()

    def test_extract_account_id_and_email(self):
        token = _make_jwt(
            {
                "https://api.openai.com/auth": {"chatgpt_account_id": "acct_42"},
                "email": "op@example.com",
            }
        )
        assert extract_account_id(token) == "acct_42"
        assert extract_account_id(None, token) == "acct_42"
        assert extract_account_id("not-a-jwt") is None
        assert extract_account_email(token) == "op@example.com"

    @pytest.mark.asyncio
    async def test_start_flow_stores_pending_transaction(self):
        tx, url = await start_codex_companion_flow(
            provider_name="chatgpt",
            redirect_uri="http://localhost:1455/auth/callback",
        )
        assert tx.client_id == CODEX_CLIENT_ID
        query = parse_qs(urlparse(url).query)
        assert query["state"] == [tx.state]
        assert "resource" not in query
        assert query["code_challenge_method"] == ["S256"]
        popped = await get_pending_oauth_store().pop(tx.state)
        assert popped is not None
        assert popped.code_verifier

    @pytest.mark.asyncio
    async def test_exchange_posts_form_without_resource(self):
        client = FakeHttpClient(
            {
                CODEX_TOKEN_URL: FakeResponse(
                    200,
                    {
                        "access_token": "at_1",
                        "refresh_token": "rt_1",
                        "expires_in": 3600,
                    },
                )
            }
        )
        payload = await exchange_codex_authorization_code(
            code="code_1",
            code_verifier="ver_1",
            redirect_uri="http://localhost:1455/auth/callback",
            http_client=client,
        )
        assert payload.access_token == "at_1"
        assert payload.expires_in == 3600
        call = client.calls[0]
        assert call["url"] == CODEX_TOKEN_URL
        assert call["method"] == "POST"
        assert call["headers"]["Content-Type"] == "application/x-www-form-urlencoded"
        body = parse_qs(call["content"].decode())
        assert "resource" not in body
        assert body["grant_type"] == ["authorization_code"]
        assert body["client_id"] == [CODEX_CLIENT_ID]
        assert body["code_verifier"] == ["ver_1"]

    @pytest.mark.asyncio
    async def test_exchange_error_does_not_leak_body(self):
        client = FakeHttpClient({CODEX_TOKEN_URL: FakeResponse(400, {"secret": "x"})})
        with pytest.raises(ValidationError) as exc_info:
            await exchange_codex_authorization_code(
                code="c",
                code_verifier="v",
                redirect_uri="http://localhost:1455/auth/callback",
                http_client=client,
            )
        assert "HTTP 400" in str(exc_info.value)


class TestCompanionPersistence:
    @pytest.fixture(autouse=True)
    def _encrypted(self):
        init_encryption("0123456789abcdef0123456789abcdef")
        yield
        init_encryption(None)

    @pytest.mark.asyncio
    async def test_tokens_are_encrypted_at_rest_and_decrypted_on_read(self):
        session = AsyncMock()
        with patch(
            "llm_proxy.providers.quota.codex_companion.ServerConfigRepository",
            FakeServerConfigRepository,
        ):
            await save_companion_credentials(
                session,
                7,
                CompanionCredentials(
                    access_token="plain_access",
                    refresh_token="plain_refresh",
                    expires_at=datetime.now(UTC) + timedelta(hours=1),
                    account_id="acct_7",
                    account_email="op@example.com",
                ),
            )
            raw = FakeServerConfigRepository.store[companion_config_key(7)].value
            assert raw["access_token"].startswith("enc:")
            assert raw["refresh_token"].startswith("enc:")
            assert "plain_access" not in str(raw)
            assert "plain_refresh" not in str(raw)

            creds = await load_companion_credentials(session, 7)
            assert creds is not None
            assert creds.access_token == "plain_access"
            assert creds.refresh_token == "plain_refresh"
            assert creds.account_id == "acct_7"
            assert creds.account_email == "op@example.com"

            status = await companion_status(session, 7)
            assert status.connected is True
            assert status.account_email == "op@example.com"
            assert status.has_refresh_token is True
            assert "plain_access" not in status.model_dump_json()

    @pytest.mark.asyncio
    async def test_status_without_login(self):
        with patch(
            "llm_proxy.providers.quota.codex_companion.ServerConfigRepository",
            FakeServerConfigRepository,
        ):
            status = await companion_status(AsyncMock(), 9)
        assert status.connected is False
        assert status.has_refresh_token is False

    @pytest.mark.asyncio
    async def test_expired_token_is_refreshed_and_rotated(self):
        session = AsyncMock()
        client = FakeHttpClient(
            {
                CODEX_TOKEN_URL: FakeResponse(
                    200,
                    {
                        "access_token": _make_jwt(
                            {"https://api.openai.com/auth": {"chatgpt_account_id": "acct_9"}}
                        ),
                        "refresh_token": "rt_rotated",
                        "expires_in": 3600,
                    },
                )
            }
        )
        with patch(
            "llm_proxy.providers.quota.codex_companion.ServerConfigRepository",
            FakeServerConfigRepository,
        ):
            await save_companion_credentials(
                session,
                9,
                CompanionCredentials(
                    access_token="expired_at",
                    refresh_token="rt_old",
                    expires_at=datetime.now(UTC) - timedelta(minutes=5),
                    account_id=None,
                    account_email=None,
                ),
            )
            token, account_id = await get_companion_access_token(session, 9, http_client=client)
            assert token.startswith("eyJ")
            assert account_id == "acct_9"
            assert len(client.calls) == 1
            body = parse_qs(client.calls[0]["content"].decode())
            assert "resource" not in body
            assert body["grant_type"] == ["refresh_token"]
            assert body["refresh_token"] == ["rt_old"]
            assert session.commit.await_count == 1

            stored = FakeServerConfigRepository.store[companion_config_key(9)].value
            assert stored["refresh_token"].startswith("enc:")
            creds = await load_companion_credentials(session, 9)
            assert creds.refresh_token == "rt_rotated"

    @pytest.mark.asyncio
    async def test_fresh_token_is_returned_without_refresh(self):
        session = AsyncMock()
        with patch(
            "llm_proxy.providers.quota.codex_companion.ServerConfigRepository",
            FakeServerConfigRepository,
        ):
            await save_companion_credentials(
                session,
                11,
                CompanionCredentials(
                    access_token="fresh_at",
                    refresh_token="rt_1",
                    expires_at=datetime.now(UTC) + timedelta(hours=1),
                    account_id="acct_11",
                    account_email=None,
                ),
            )
            token, account_id = await get_companion_access_token(
                session, 11, http_client=FakeHttpClient({})
            )
        assert token == "fresh_at"
        assert account_id == "acct_11"

    @pytest.mark.asyncio
    async def test_refresh_failure_raises_companion_auth_error(self):
        session = AsyncMock()
        client = FakeHttpClient({CODEX_TOKEN_URL: FakeResponse(400)})
        with patch(
            "llm_proxy.providers.quota.codex_companion.ServerConfigRepository",
            FakeServerConfigRepository,
        ):
            await save_companion_credentials(
                session,
                13,
                CompanionCredentials(
                    access_token="old_at",
                    refresh_token="rt_bad",
                    expires_at=datetime.now(UTC) - timedelta(hours=1),
                    account_id=None,
                    account_email=None,
                ),
            )
            with pytest.raises(CompanionAuthError):
                await get_companion_access_token(session, 13, http_client=client)
