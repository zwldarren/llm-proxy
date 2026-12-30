"""OpenAI ChatGPT plan-quota fetcher (Codex companion login).

Sign in with ChatGPT (``chatgpt.tokens.use.direct``) tokens are rejected by
``chatgpt.com/backend-api/wham/usage``, so plan limits are read with the optional
Codex companion login after ``/chatpass/apps`` proves it sees the same app
registration as the SIWC login.
"""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from llm_proxy.models.provider_quota import (
    ProviderBalanceItem,
    ProviderQuotaRead,
    ProviderQuotaWindow,
)
from llm_proxy.providers.quota.codex_companion import (
    CODEX_USAGE_ORIGINATOR,
    CODEX_USER_AGENT,
    CompanionAuthError,
    get_companion_access_token,
)
from llm_proxy.providers.quota.results import (
    QuotaSubject,
    http_error_result,
    quota_result,
    transport_error_result,
)
from llm_proxy.providers.quota.util import (
    clamp_percent,
    coerce_float,
    fetch_json,
    humanize_seconds,
    normalize_reset_time,
    remaining_percent,
    window_sort_key,
)

CHATGPT_USAGE_URL = "https://chatgpt.com/backend-api/wham/usage"
CHATGPT_APPS_URL = "https://chatgpt.com/backend-api/wham/usage/chatpass/apps"

_PLAN_NAMES: frozendict[str, str] = frozendict(
    {
        "plus": "Plus",
        "pro": "Pro",
        "prolite": "Pro 5x",
        "team": "Team",
        "free": "Free",
        "go": "Go",
        "business": "Business",
    }
)
#: ``credits.balance`` on ``/wham/usage`` counts OpenAI credits (points), not dollars.
CREDITS_CURRENCY = "credits"
_SIX_HOURS_SECONDS = 6 * 3600
_SIX_DAYS_SECONDS = 6 * 86400
_TWENTY_EIGHT_DAYS_SECONDS = 28 * 86400

_COMPANION_REJECTED_MESSAGE = (
    "ChatGPT rejected the Codex companion login. Reconnect the Codex companion login."
)


@dataclass(slots=True)
class ChatGptUsage:
    """Parsed ``/wham/usage`` payload."""

    windows: list[ProviderQuotaWindow]
    balances: list[ProviderBalanceItem]
    plan_name: str | None
    available: bool | None


@dataclass(slots=True)
class _Attempt:
    result: ProviderQuotaRead
    auth_expired: bool = False


def chatgpt_headers(access_token: str, account_id: str | None) -> dict[str, str]:
    """Headers for the ChatGPT backend, identifying as the Codex CLI client."""
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Accept": "application/json",
        "originator": CODEX_USAGE_ORIGINATOR,
        "User-Agent": CODEX_USER_AGENT,
    }
    if account_id:
        headers["ChatGPT-Account-Id"] = account_id
    return headers


def format_plan_name(raw: str) -> str:
    """Present an upstream ``plan_type`` token: ``"plus"`` -> ``"Plus"``."""
    text = raw.strip()
    if not text:
        return raw
    return _PLAN_NAMES.get(text.lower(), text.replace("_", " ").title())


def _window_identity(seconds: int | None, slot: str) -> tuple[str, str]:
    """Map a window duration onto its stable id and fallback label."""
    if seconds is None:
        # Slot fallback keeps a missing duration from collapsing both slots to id "window".
        return ("five_hour", "5h") if slot == "primary" else ("weekly", "Weekly")
    if seconds <= _SIX_HOURS_SECONDS:
        return "five_hour", "5h"
    if seconds >= _TWENTY_EIGHT_DAYS_SECONDS:
        return "monthly", "Monthly"
    if seconds >= _SIX_DAYS_SECONDS:
        return "weekly", "Weekly"
    return f"window_{seconds}", humanize_seconds(seconds)


def _parse_window(raw: Any, *, now: datetime, slot: str) -> ProviderQuotaWindow | None:
    if not isinstance(raw, dict):
        return None
    used = clamp_percent(coerce_float(raw.get("used_percent")))
    raw_seconds = coerce_float(raw.get("limit_window_seconds"))
    seconds = int(raw_seconds) if raw_seconds is not None and raw_seconds > 0 else None
    window_id, label = _window_identity(seconds, slot)
    resets_at = normalize_reset_time(raw.get("reset_at"))
    if resets_at is None:
        after_seconds = coerce_float(raw.get("reset_after_seconds"))
        if after_seconds is not None and after_seconds >= 0:
            resets_at = (now + timedelta(seconds=after_seconds)).isoformat()
    return ProviderQuotaWindow(
        id=window_id,
        label=label,
        used_percent=used,
        remaining_percent=remaining_percent(used),
        resets_at=resets_at,
        window_seconds=seconds,
    )


def parse_chatgpt_usage(payload: dict[str, Any], *, now: datetime | None = None) -> ChatGptUsage:
    """Map a ``/wham/usage`` payload onto quota windows and credits."""
    current = now or datetime.now(UTC)
    if current.tzinfo is None:
        current = current.replace(tzinfo=UTC)
    windows: dict[str, ProviderQuotaWindow] = {}
    available: bool | None = None
    rate_limit = payload.get("rate_limit")
    if isinstance(rate_limit, dict):
        for slot_key, slot in (("primary_window", "primary"), ("secondary_window", "secondary")):
            window = _parse_window(rate_limit.get(slot_key), now=current, slot=slot)
            if window is not None and window.id not in windows:
                windows[window.id] = window
        limit_reached = rate_limit.get("limit_reached")
        if isinstance(limit_reached, bool):
            available = not limit_reached

    balances: list[ProviderBalanceItem] = []
    credits = payload.get("credits")
    if isinstance(credits, dict) and credits.get("has_credits") and not credits.get("unlimited"):
        balance = coerce_float(credits.get("balance"))
        if balance is not None:
            balances.append(
                ProviderBalanceItem(
                    id="credits",
                    label="Credits",
                    amount=balance,
                    currency=CREDITS_CURRENCY,
                )
            )

    raw_plan = payload.get("plan_type")
    plan_name = format_plan_name(raw_plan) if isinstance(raw_plan, str) else None
    ordered = sorted(windows.values(), key=lambda window: window_sort_key(window.id))
    return ChatGptUsage(
        windows=ordered,
        balances=balances,
        plan_name=plan_name,
        available=available,
    )


def _apps_mismatch_result(
    subject: QuotaSubject, payload: dict[str, Any], siwc_client_id: str
) -> ProviderQuotaRead | None:
    """Verify the companion login sees exactly one matching app registration."""
    items = payload.get("items")
    if not isinstance(items, list):
        return quota_result(
            subject,
            status="error",
            code="upstream_error",
            message="ChatGPT returned an unexpected app list payload.",
            companion_linked=True,
        )
    if payload.get("has_more") or payload.get("next_cursor"):
        return quota_result(
            subject,
            status="unavailable",
            code="companion_mismatch",
            message=(
                "The ChatGPT app list was paginated, so the Codex companion login could not "
                "be verified against this Sign in with ChatGPT account."
            ),
            companion_linked=True,
        )
    matches = [
        item for item in items if isinstance(item, dict) and item.get("id") == siwc_client_id
    ]
    if len(matches) != 1:
        return quota_result(
            subject,
            status="unavailable",
            code="companion_mismatch",
            message=(
                "The Codex companion login and the Sign in with ChatGPT login are not the "
                "same app registration. They must sign in to the same ChatGPT account and "
                "workspace."
            ),
            companion_linked=True,
        )
    return None


async def _attempt_chatgpt_usage(
    subject: QuotaSubject,
    *,
    http_client: Any,
    access_token: str,
    account_id: str | None,
    siwc_client_id: str,
) -> _Attempt:
    headers = chatgpt_headers(access_token, account_id)

    apps = await fetch_json(http_client, CHATGPT_APPS_URL, headers=headers, timeout=15.0)
    if apps.error is not None:
        return _Attempt(transport_error_result(subject, apps, companion_linked=True))
    if apps.status in {401, 403}:
        return _Attempt(
            quota_result(
                subject,
                status="error",
                code="companion_auth_failed",
                message=_COMPANION_REJECTED_MESSAGE,
                companion_linked=True,
            ),
            auth_expired=True,
        )
    if apps.status != 200 or not isinstance(apps.payload, dict):
        return _Attempt(http_error_result(subject, apps.status, companion_linked=True))

    mismatch = _apps_mismatch_result(subject, apps.payload, siwc_client_id)
    if mismatch is not None:
        return _Attempt(mismatch)

    usage = await fetch_json(http_client, CHATGPT_USAGE_URL, headers=headers, timeout=15.0)
    if usage.error is not None:
        return _Attempt(transport_error_result(subject, usage, companion_linked=True))
    if usage.status in {401, 403}:
        return _Attempt(
            quota_result(
                subject,
                status="error",
                code="companion_auth_failed",
                message=_COMPANION_REJECTED_MESSAGE,
                companion_linked=True,
            ),
            auth_expired=True,
        )
    if usage.status != 200 or not isinstance(usage.payload, dict):
        return _Attempt(http_error_result(subject, usage.status, companion_linked=True))

    parsed = parse_chatgpt_usage(usage.payload)
    if not parsed.windows and not parsed.balances:
        return _Attempt(
            quota_result(
                subject,
                status="unavailable",
                code="no_windows",
                message="ChatGPT did not report any plan quota windows for this account.",
                plan_name=parsed.plan_name,
                available=parsed.available,
                companion_linked=True,
            )
        )
    if not parsed.windows:
        return _Attempt(
            quota_result(
                subject,
                status="partial",
                supported=True,
                code="no_windows",
                message="ChatGPT reported credits but no rate-limit windows.",
                plan_name=parsed.plan_name,
                available=parsed.available,
                balances=parsed.balances,
                companion_linked=True,
            )
        )
    return _Attempt(
        quota_result(
            subject,
            status="ok",
            supported=True,
            plan_name=parsed.plan_name,
            available=parsed.available,
            windows=parsed.windows,
            balances=parsed.balances,
            companion_linked=True,
        )
    )


async def fetch_openai_chatgpt(
    subject: QuotaSubject,
    *,
    session: AsyncSession,
    http_client: Any,
    siwc_client_id: str,
) -> ProviderQuotaRead:
    """Read ChatGPT plan usage through the linked Codex companion login."""
    failed_token: str | None = None
    for attempt_index in range(2):
        # Second iteration forces one refresh after a 401 (rotation by Codex CLI, clock skew).
        try:
            access_token, account_id = await get_companion_access_token(
                session,
                subject.provider_id,
                http_client=http_client,
                force_refresh=attempt_index == 1,
                failed_token=failed_token,
            )
        except CompanionAuthError as exc:
            return quota_result(
                subject,
                status="error",
                code="companion_auth_failed",
                message=str(exc),
                companion_linked=True,
            )
        attempt = await _attempt_chatgpt_usage(
            subject,
            http_client=http_client,
            access_token=access_token,
            account_id=account_id,
            siwc_client_id=siwc_client_id,
        )
        if not attempt.auth_expired:
            return attempt.result
        failed_token = access_token
    return attempt.result


__all__ = [
    "CHATGPT_APPS_URL",
    "CHATGPT_USAGE_URL",
    "CREDITS_CURRENCY",
    "ChatGptUsage",
    "chatgpt_headers",
    "fetch_openai_chatgpt",
    "format_plan_name",
    "parse_chatgpt_usage",
]
