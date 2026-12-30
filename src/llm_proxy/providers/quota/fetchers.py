"""Quota and balance fetchers for the API-key providers.

Each fetcher maps one upstream payload onto :class:`ProviderQuotaRead` and turns
every upstream or credential failure into a structured non-``ok`` result instead
of raising, so the admin quota endpoint never answers 500 for an upstream problem.
"""

import asyncio
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from llm_proxy.models.provider_quota import (
    ProviderBalanceItem,
    ProviderQuotaRead,
    ProviderQuotaWindow,
)
from llm_proxy.providers.opencode.dialect import derive_models_url
from llm_proxy.providers.quota.results import (
    QuotaSubject,
    http_error_result,
    quota_result,
    transport_error_result,
)
from llm_proxy.providers.quota.util import (
    JsonResponse,
    clamp_percent,
    coerce_float,
    fetch_json,
    normalize_reset_time,
    remaining_percent,
    window_sort_key,
)

_OPENCODE_GO_DEFAULT_BASE = "https://opencode.ai/inference/go"
_OPENCODE_GO_WINDOWS: tuple[tuple[str, str, str, int | None], ...] = (
    ("rolling", "five_hour", "5h", 18000),
    ("weekly", "weekly", "Weekly", 604800),
    ("monthly", "monthly", "Monthly", None),
)

_COMMAND_CODE_DEFAULT_BASE = "https://api.commandcode.ai/provider/v1"
_COMMAND_CODE_DEFAULT_ORIGIN = "https://api.commandcode.ai"
_COMMAND_CODE_WINDOWS: tuple[tuple[str, str, str, int], ...] = (
    ("fiveHour", "five_hour", "5h", 18000),
    ("weekly", "weekly", "Weekly", 604800),
)
_COMMAND_CODE_PLAN_NAMES: frozendict[str, str] = frozendict(
    {
        "individual-go": "Go",
        "individual-go-v1": "Go",
        "pro": "Pro",
        "max": "Max",
        "ultra": "Ultra",
    }
)

_DEEPSEEK_DEFAULT_BASE = "https://api.deepseek.com/v1"
_OPENROUTER_DEFAULT_BASE = "https://openrouter.ai/api/v1"
_OLLAMA_CLOUD_DEFAULT_BASE = "https://ollama.com"
_OLLAMA_LEGACY_WINDOWS: tuple[tuple[str, str, str, int | None], ...] = (
    # Ollama's documented legacy session cap resets every five hours; supplying the
    # duration lets the quota estimate turn session usage into an equivalent window.
    ("session", "session", "Session", 18000),
    ("weekly", "weekly", "Weekly", 604800),
)


def _json_headers(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}


def _as_response(value: Any) -> JsonResponse:
    """Normalize a ``return_exceptions=True`` slot back into a JsonResponse."""
    return value if isinstance(value, JsonResponse) else JsonResponse(error="network")


def opencode_usage_url(base_url: str | None) -> str:
    """Derive the usage endpoint from the configured Go base URL."""
    base = (base_url or "").strip() or _OPENCODE_GO_DEFAULT_BASE
    return f"{derive_models_url(base).removesuffix('/models')}/usage"


def command_code_origin(base_url: str | None) -> str:
    """The Command Code site origin (``scheme://netloc``) serving the billing API."""
    base = (base_url or "").strip() or _COMMAND_CODE_DEFAULT_BASE
    parsed = urlparse(base)
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}"
    return _COMMAND_CODE_DEFAULT_ORIGIN


def deepseek_balance_url(base_url: str | None) -> str:
    """Derive ``/user/balance`` from the chat base URL, stripping the ``/v1`` alias."""
    base = ((base_url or "").strip() or _DEEPSEEK_DEFAULT_BASE).rstrip("/")
    if base.endswith("/v1"):
        base = base[: -len("/v1")].rstrip("/")
    return f"{base}/user/balance"


def openrouter_base_url(base_url: str | None) -> str:
    """The OpenRouter API root without a trailing slash."""
    return ((base_url or "").strip() or _OPENROUTER_DEFAULT_BASE).rstrip("/")


def ollama_balance_url(base_url: str | None) -> str:
    """Derive ``/api/balance`` from the configured Ollama Cloud base URL."""
    base = ((base_url or "").strip() or _OLLAMA_CLOUD_DEFAULT_BASE).rstrip("/")
    for suffix in ("/api/chat", "/api", "/v1"):
        if base.endswith(suffix):
            base = base[: -len(suffix)].rstrip("/")
            break
    return f"{base}/api/balance"


def format_command_code_plan(raw: str) -> str:
    """Map a Command Code plan id onto its display name, else keep the raw id."""
    key = raw.strip().lower()
    if not key:
        return raw
    name = _COMMAND_CODE_PLAN_NAMES.get(key)
    if name is not None:
        return name
    if key.startswith("individual-go"):
        return "Go"
    return raw.strip()


async def _get_with_key_retry(
    *,
    http_client: Any,
    url: str,
    api_keys: tuple[str, ...],
    timeout: float = 15.0,
) -> JsonResponse:
    """GET ``url`` with each key in turn; another key is tried only on a 401."""
    response = JsonResponse(error="network")
    for index, api_key in enumerate(api_keys):
        response = await fetch_json(
            http_client, url, headers=_json_headers(api_key), timeout=timeout
        )
        if response.status == 401 and index + 1 < len(api_keys):
            continue
        break
    return response


async def _fetch_pair_with_key_retry(
    *,
    http_client: Any,
    primary_url: str,
    secondary_url: str,
    api_keys: tuple[str, ...],
    timeout: float = 15.0,
    retry_on: int = 0,
) -> tuple[JsonResponse, JsonResponse]:
    """GET two URLs in parallel per key; retry another key only when ``retry_on`` slot is 401."""
    responses = (JsonResponse(error="network"), JsonResponse(error="network"))
    for index, api_key in enumerate(api_keys):
        headers = _json_headers(api_key)
        results = await asyncio.gather(
            fetch_json(http_client, primary_url, headers=headers, timeout=timeout),
            fetch_json(http_client, secondary_url, headers=headers, timeout=timeout),
            return_exceptions=True,
        )
        responses = (_as_response(results[0]), _as_response(results[1]))
        if responses[retry_on].status == 401 and index + 1 < len(api_keys):
            continue
        break
    return responses


async def fetch_opencode_go(subject: QuotaSubject, *, http_client: Any) -> ProviderQuotaRead:
    """Read the OpenCode Go subscription usage windows."""
    response = await _get_with_key_retry(
        http_client=http_client,
        url=opencode_usage_url(subject.base_url),
        api_keys=subject.api_keys,
    )
    if response.error is not None:
        return transport_error_result(subject, response)
    if response.status == 403:
        return quota_result(
            subject,
            status="unavailable",
            code="no_subscription",
            message="This API key's workspace has no active OpenCode Go subscription.",
        )
    if response.status != 200 or not isinstance(response.payload, dict):
        return http_error_result(subject, response.status)

    usage = response.payload.get("usage")
    if not isinstance(usage, dict):
        return quota_result(
            subject,
            status="error",
            code="upstream_error",
            message="OpenCode Go returned an unexpected quota payload.",
        )

    windows: list[ProviderQuotaWindow] = []
    for key, window_id, label, seconds in _OPENCODE_GO_WINDOWS:
        item = usage.get(key)
        if not isinstance(item, dict):
            continue
        used = clamp_percent(coerce_float(item.get("percent")))
        raw_status = item.get("status")
        windows.append(
            ProviderQuotaWindow(
                id=window_id,
                label=label,
                used_percent=used,
                remaining_percent=remaining_percent(used),
                resets_at=normalize_reset_time(item.get("resetsAt")),
                window_seconds=seconds,
                status=raw_status if isinstance(raw_status, str) else None,
            )
        )
    if not windows:
        return quota_result(
            subject,
            status="unavailable",
            code="no_windows",
            message="OpenCode Go did not report any quota windows for this key.",
        )
    return quota_result(subject, status="ok", supported=True, windows=windows)


def _parse_command_code_windows(
    limits: dict[str, Any], monthly: float | None, granted: float | None, period_end: str | None
) -> list[ProviderQuotaWindow]:
    windows: list[ProviderQuotaWindow] = []
    for key, window_id, label, seconds in _COMMAND_CODE_WINDOWS:
        item = limits.get(key)
        if not isinstance(item, dict):
            continue
        cap = coerce_float(item.get("cap"))
        if cap is None or cap <= 0:
            continue
        used_amount = coerce_float(item.get("used")) or 0.0
        used = clamp_percent(used_amount / cap * 100.0)
        windows.append(
            ProviderQuotaWindow(
                id=window_id,
                label=label,
                used_percent=used,
                remaining_percent=remaining_percent(used),
                resets_at=normalize_reset_time(item.get("resetAt")),
                window_seconds=seconds,
            )
        )
    if granted is not None and granted > 0 and monthly is not None:
        used = clamp_percent((granted - monthly) / granted * 100.0)
        windows.append(
            ProviderQuotaWindow(
                id="monthly",
                label="Monthly",
                used_percent=used,
                remaining_percent=remaining_percent(used),
                resets_at=period_end,
            )
        )
    windows.sort(key=lambda window: window_sort_key(window.id))
    return windows


def _parse_command_code_balances(credits: dict[str, Any]) -> list[ProviderBalanceItem]:
    balances: list[ProviderBalanceItem] = []
    monthly = coerce_float(credits.get("monthlyCredits"))
    granted = coerce_float(credits.get("monthlyCreditsGranted"))
    if monthly is not None:
        balances.append(
            ProviderBalanceItem(
                id="monthly_credits",
                label="Monthly credits",
                amount=monthly,
                currency="USD",
                limit=granted if granted else None,
            )
        )
    purchased = coerce_float(credits.get("purchasedCredits"))
    if purchased is not None:
        balances.append(
            ProviderBalanceItem(
                id="extra_credits", label="Extra credits", amount=purchased, currency="USD"
            )
        )
    free = coerce_float(credits.get("freeCredits"))
    if free is not None and free > 0:
        balances.append(
            ProviderBalanceItem(
                id="free_credits", label="Free credits", amount=free, currency="USD"
            )
        )
    return balances


async def fetch_command_code(subject: QuotaSubject, *, http_client: Any) -> ProviderQuotaRead:
    """Read Command Code billing credits plus the optional plan metadata."""
    origin = command_code_origin(subject.base_url)
    credits_response, subscriptions_response = await _fetch_pair_with_key_retry(
        http_client=http_client,
        primary_url=f"{origin}/alpha/billing/credits",
        secondary_url=f"{origin}/alpha/billing/subscriptions",
        api_keys=subject.api_keys,
        timeout=20.0,
        retry_on=0,
    )

    if credits_response.error is not None:
        return transport_error_result(subject, credits_response)
    if credits_response.status != 200 or not isinstance(credits_response.payload, dict):
        return http_error_result(subject, credits_response.status)

    credits = credits_response.payload.get("credits")
    if not isinstance(credits, dict):
        return quota_result(
            subject,
            status="error",
            code="upstream_error",
            message="Command Code returned an unexpected billing payload.",
        )

    balances = _parse_command_code_balances(credits)
    limits = credits_response.payload.get("windowLimits")
    if not isinstance(limits, dict):
        nested = credits.get("windowLimits")
        limits = nested if isinstance(nested, dict) else {}

    subscription_ok = (
        subscriptions_response.error is None
        and subscriptions_response.status == 200
        and isinstance(subscriptions_response.payload, dict)
    )
    plan_name: str | None = None
    period_end: str | None = None
    if subscription_ok:
        data = subscriptions_response.payload.get("data")
        if isinstance(data, dict):
            raw_plan = data.get("planId")
            if isinstance(raw_plan, str) and raw_plan.strip():
                plan_name = format_command_code_plan(raw_plan)
            period_end = normalize_reset_time(data.get("currentPeriodEnd"))

    monthly = coerce_float(credits.get("monthlyCredits"))
    granted = coerce_float(credits.get("monthlyCreditsGranted"))
    windows = _parse_command_code_windows(limits, monthly, granted, period_end)
    supported = bool(windows or balances)

    if not subscription_ok:
        return quota_result(
            subject,
            status="partial",
            supported=supported,
            code="partial_subscription_info",
            message="Command Code plan details could not be loaded; showing billing credits only.",
            plan_name=plan_name,
            windows=windows,
            balances=balances,
        )
    return quota_result(
        subject,
        status="ok",
        supported=supported,
        plan_name=plan_name,
        windows=windows,
        balances=balances,
    )


async def fetch_deepseek(subject: QuotaSubject, *, http_client: Any) -> ProviderQuotaRead:
    """Read the DeepSeek account balance."""
    response = await _get_with_key_retry(
        http_client=http_client,
        url=deepseek_balance_url(subject.base_url),
        api_keys=subject.api_keys,
    )
    if response.error is not None:
        return transport_error_result(subject, response)
    if response.status != 200 or not isinstance(response.payload, dict):
        return http_error_result(subject, response.status)

    raw_available = response.payload.get("is_available")
    available = None if raw_available is None else bool(raw_available)
    balances: list[ProviderBalanceItem] = []
    infos = response.payload.get("balance_infos")
    if isinstance(infos, list):
        for info in infos:
            if not isinstance(info, dict):
                continue
            amount = coerce_float(info.get("total_balance"))
            if amount is None:
                continue
            currency = info.get("currency")
            currency_code = (
                currency.strip() if isinstance(currency, str) and currency.strip() else "USD"
            )
            balances.append(
                ProviderBalanceItem(
                    id="balance",
                    label="Balance",
                    amount=amount,
                    currency=currency_code,
                    granted=coerce_float(info.get("granted_balance")),
                    topped_up=coerce_float(info.get("topped_up_balance")),
                )
            )
    message = (
        "DeepSeek reports the account balance is not available for API calls."
        if available is False
        else None
    )
    return quota_result(
        subject,
        status="ok",
        supported=bool(balances) or available is not None,
        available=available,
        balances=balances,
        message=message,
    )


def _openrouter_key_limit(
    data: dict[str, Any],
) -> tuple[ProviderBalanceItem | None, ProviderQuotaWindow | None]:
    """The per-key cap of an OpenRouter key, from ``limit`` or ``effective_budget``."""
    limit = coerce_float(data.get("limit"))
    limit_remaining = coerce_float(data.get("limit_remaining"))
    raw_interval = data.get("limit_reset")
    reset_interval = raw_interval if isinstance(raw_interval, str) else None

    if limit is not None and limit_remaining is not None:
        balance = ProviderBalanceItem(
            id="key_limit",
            label="Key limit",
            amount=limit_remaining,
            currency="USD",
            limit=limit,
            used=coerce_float(data.get("usage")),
            reset_interval=reset_interval,
        )
        if limit <= 0:
            return balance, None
        used = clamp_percent((limit - limit_remaining) / limit * 100.0)
        return balance, ProviderQuotaWindow(
            id="key_limit",
            label="Key limit",
            used_percent=used,
            remaining_percent=remaining_percent(used),
            reset_interval=reset_interval,
        )

    if limit is None:
        budget = data.get("effective_budget")
        if isinstance(budget, dict):
            budget_limit = coerce_float(budget.get("limit_usd"))
            budget_remaining = coerce_float(budget.get("remaining_usd"))
            if budget_limit is not None and budget_remaining is not None:
                budget_interval = budget.get("reset_interval")
                interval = budget_interval if isinstance(budget_interval, str) else reset_interval
                resets_at = normalize_reset_time(budget.get("resets_at") or budget.get("reset_at"))
                balance = ProviderBalanceItem(
                    id="key_limit",
                    label="Key limit",
                    amount=budget_remaining,
                    currency="USD",
                    limit=budget_limit,
                    used=coerce_float(budget.get("used_usd")),
                    reset_interval=interval,
                )
                if budget_limit <= 0:
                    return balance, None
                used = clamp_percent((budget_limit - budget_remaining) / budget_limit * 100.0)
                return balance, ProviderQuotaWindow(
                    id="key_limit",
                    label="Key limit",
                    used_percent=used,
                    remaining_percent=remaining_percent(used),
                    resets_at=resets_at,
                    reset_interval=interval,
                )
    return None, None


async def fetch_openrouter(subject: QuotaSubject, *, http_client: Any) -> ProviderQuotaRead:
    """Read the OpenRouter account credits and the per-key limit."""
    base = openrouter_base_url(subject.base_url)
    credits_response, key_response = await _fetch_pair_with_key_retry(
        http_client=http_client,
        primary_url=f"{base}/credits",
        secondary_url=f"{base}/key",
        api_keys=subject.api_keys,
        timeout=15.0,
        retry_on=1,
    )

    credits_restricted = credits_response.error is None and credits_response.status == 403
    credits_balance: ProviderBalanceItem | None = None
    if (
        credits_response.error is None
        and credits_response.status == 200
        and isinstance(credits_response.payload, dict)
    ):
        data = credits_response.payload.get("data")
        if isinstance(data, dict):
            total = coerce_float(data.get("total_credits"))
            used = coerce_float(data.get("total_usage"))
            if total is not None and used is not None:
                # Negative remaining is real debt on OpenRouter and stays visible.
                credits_balance = ProviderBalanceItem(
                    id="balance",
                    label="Credits",
                    amount=total - used,
                    currency="USD",
                    limit=total,
                    used=used,
                )

    key_hard_failed = key_response.error is None and key_response.status == 401
    key_balance: ProviderBalanceItem | None = None
    key_window: ProviderQuotaWindow | None = None
    if (
        key_response.error is None
        and key_response.status == 200
        and isinstance(key_response.payload, dict)
    ):
        data = key_response.payload.get("data")
        if isinstance(data, dict):
            key_balance, key_window = _openrouter_key_limit(data)

    balances: list[ProviderBalanceItem] = []
    windows: list[ProviderQuotaWindow] = []
    if credits_balance is not None:
        balances.append(credits_balance)
    if key_balance is not None:
        balances.append(key_balance)
    if key_window is not None:
        windows.append(key_window)

    if credits_balance is not None:
        if key_hard_failed:
            return quota_result(
                subject,
                status="partial",
                supported=True,
                balances=balances,
                windows=windows,
                message="OpenRouter rejected this API key when reading its per-key limit.",
            )
        if key_response.error is not None or key_response.status != 200:
            return quota_result(
                subject,
                status="partial",
                supported=True,
                balances=balances,
                windows=windows,
                message="OpenRouter per-key limit details could not be loaded.",
            )
        return quota_result(
            subject, status="ok", supported=True, balances=balances, windows=windows
        )

    if key_hard_failed:
        return quota_result(
            subject,
            status="error",
            code="upstream_auth_failed",
            message="OpenRouter rejected the API key.",
        )
    if credits_restricted:
        if key_response.error is not None:
            return transport_error_result(subject, key_response)
        if key_balance is not None:
            return quota_result(
                subject,
                status="partial",
                supported=True,
                code="credits_requires_management_key",
                message=(
                    "Account balance requires an OpenRouter management key or admin key; "
                    "showing this API key's limit and spend."
                ),
                balances=balances,
                windows=windows,
            )
        return quota_result(
            subject,
            status="unavailable",
            code="credits_requires_management_key",
            message=(
                "Account balance requires an OpenRouter management key or admin key, "
                "and this API key has no per-key credit cap."
            ),
        )

    if credits_response.error is not None:
        if key_balance is not None:
            return quota_result(
                subject,
                status="partial",
                supported=True,
                code="credits_unavailable",
                message=(
                    "OpenRouter account credits could not be loaded; "
                    "showing this API key's limit and spend."
                ),
                balances=balances,
                windows=windows,
            )
        return transport_error_result(subject, credits_response)
    if key_response.error is not None:
        return transport_error_result(subject, key_response)
    if key_balance is not None:
        return quota_result(
            subject, status="partial", supported=True, balances=balances, windows=windows
        )
    return quota_result(
        subject,
        status="error",
        code="upstream_error",
        message="OpenRouter returned an unexpected quota payload.",
    )


def _parse_ollama_legacy_windows(included: dict[str, Any]) -> list[ProviderQuotaWindow]:
    windows: list[ProviderQuotaWindow] = []
    for key, window_id, label, seconds in _OLLAMA_LEGACY_WINDOWS:
        item = included.get(key)
        if not isinstance(item, dict):
            continue
        remaining = clamp_percent(coerce_float(item.get("remaining_percent")))
        if remaining is None:
            continue
        used = remaining_percent(remaining)
        windows.append(
            ProviderQuotaWindow(
                id=window_id,
                label=label,
                used_percent=used,
                remaining_percent=remaining,
                resets_at=normalize_reset_time(item.get("resets_at")),
                window_seconds=seconds,
            )
        )
    return windows


@dataclass(frozen=True, slots=True)
class _OllamaIncludedCredit:
    """Included credit allowance from an Ollama Cloud balance payload."""

    balance: float | None
    allowance: float | None

    @property
    def limit(self) -> float | None:
        return self.allowance if self.allowance is not None and self.allowance > 0 else None

    @property
    def used(self) -> float | None:
        if self.balance is None or self.limit is None:
            return None
        return self.limit - self.balance


def _ollama_included_credit(included: dict[str, Any]) -> _OllamaIncludedCredit:
    return _OllamaIncludedCredit(
        balance=coerce_float(included.get("balance_usd")),
        allowance=coerce_float(included.get("allowance_usd")),
    )


def _parse_ollama_included_window(
    included: dict[str, Any], credit: _OllamaIncludedCredit
) -> ProviderQuotaWindow | None:
    if credit.limit is None or credit.used is None:
        return None
    used = clamp_percent(credit.used / credit.limit * 100.0)
    period = included.get("period")
    resets_at = normalize_reset_time(period.get("until")) if isinstance(period, dict) else None
    return ProviderQuotaWindow(
        id="monthly",
        label="Monthly",
        used_percent=used,
        remaining_percent=remaining_percent(used),
        resets_at=resets_at,
    )


def _parse_ollama_cloud_balances(
    credit: _OllamaIncludedCredit, purchased: dict[str, Any]
) -> list[ProviderBalanceItem]:
    balances: list[ProviderBalanceItem] = []
    if credit.balance is not None:
        balances.append(
            ProviderBalanceItem(
                id="monthly_credits",
                label="Included credits",
                amount=credit.balance,
                currency="USD",
                limit=credit.limit,
                used=credit.used,
            )
        )
    purchased_balance = coerce_float(purchased.get("balance_usd"))
    if purchased_balance is not None:
        balances.append(
            ProviderBalanceItem(
                id="purchased_credits",
                label="Purchased credits",
                amount=purchased_balance,
                currency="USD",
            )
        )
    return balances


async def fetch_ollama_cloud(subject: QuotaSubject, *, http_client: Any) -> ProviderQuotaRead:
    """Read Ollama Cloud credits for both new plans and legacy window plans."""
    response = await _get_with_key_retry(
        http_client=http_client,
        url=ollama_balance_url(subject.base_url),
        api_keys=subject.api_keys,
    )
    if response.error is not None:
        return transport_error_result(subject, response)
    if response.status != 200 or not isinstance(response.payload, dict):
        return http_error_result(subject, response.status)

    payload = response.payload
    raw_included = payload.get("included")
    included = raw_included if isinstance(raw_included, dict) else {}
    raw_purchased = payload.get("purchased")
    purchased = raw_purchased if isinstance(raw_purchased, dict) else {}

    included_credit = _ollama_included_credit(included)
    windows = _parse_ollama_legacy_windows(included)
    allowance_window = _parse_ollama_included_window(included, included_credit)
    if allowance_window is not None:
        windows.append(allowance_window)
    windows.sort(key=lambda window: window_sort_key(window.id))
    balances = _parse_ollama_cloud_balances(included_credit, purchased)

    if not windows and not balances:
        return quota_result(
            subject,
            status="error",
            code="upstream_error",
            message="Ollama Cloud returned an unexpected balance payload.",
        )
    return quota_result(
        subject,
        status="ok",
        supported=True,
        windows=windows,
        balances=balances,
    )


__all__ = [
    "command_code_origin",
    "deepseek_balance_url",
    "fetch_command_code",
    "fetch_deepseek",
    "fetch_ollama_cloud",
    "fetch_opencode_go",
    "fetch_openrouter",
    "format_command_code_plan",
    "ollama_balance_url",
    "opencode_usage_url",
    "openrouter_base_url",
]
