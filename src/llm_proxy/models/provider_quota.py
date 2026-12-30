"""Provider subscription quota and balance models.

Shared by the quota fetchers under :mod:`llm_proxy.providers.quota` and the admin
API schemas, so providers never import from ``api`` (mirrors ``models.provider``).
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

QuotaKind = Literal["subscription", "balance", "mixed", "none"]
QuotaStatus = Literal["ok", "partial", "web_only", "unavailable", "not_configured", "error"]
QuotaCode = Literal[
    "api_key_missing",
    "companion_auth_failed",
    "companion_mismatch",
    "companion_required",
    "credits_requires_management_key",
    "credits_unavailable",
    "no_subscription",
    "no_windows",
    "oauth_not_connected",
    "partial_subscription_info",
    "stale_cache",
    "unsupported_provider",
    "upstream_auth_failed",
    "upstream_error",
    "upstream_timeout",
]


class ProviderQuotaWindow(BaseModel):
    """One quota window of a provider (session, rolling 5h, weekly, monthly, per-key cap)."""

    id: str = Field(
        ...,
        description="Stable window id (session, five_hour, weekly, monthly, key_limit)",
    )
    label: str = Field(..., description="Short display label")
    used_percent: float | None = Field(None, description="Percent of the window used (0..100)")
    remaining_percent: float | None = Field(
        None, description="Percent of the window remaining (0..100)"
    )
    resets_at: str | None = Field(None, description="ISO 8601 UTC reset time")
    window_seconds: int | None = Field(None, description="Window length in seconds")
    status: str | None = Field(None, description="Upstream window status (e.g. 'ok')")
    reset_interval: str | None = Field(None, description="Upstream reset interval label")


class ProviderBalanceItem(BaseModel):
    """One remaining-balance figure (account credits, per-key limit, ...)."""

    id: str = Field(
        ...,
        description=("Stable balance id (balance, monthly_credits, purchased_credits, key_limit)"),
    )
    label: str = Field(..., description="Short display label")
    amount: float | None = Field(None, description="Remaining amount; may be negative")
    currency: str = Field("USD", description="Currency code (USD, CNY, ...)")
    limit: float | None = Field(None, description="Total or cap if meaningful")
    used: float | None = Field(None, description="Used amount if meaningful")
    granted: float | None = Field(None, description="Granted balance (DeepSeek)")
    topped_up: float | None = Field(None, description="Topped-up balance (DeepSeek)")
    reset_interval: str | None = Field(None, description="Upstream reset interval label")


class ProviderQuotaRead(BaseModel):
    """Quota snapshot of one provider as served to the admin console."""

    provider_name: str = Field(..., description="Configured provider name")
    provider_type: str = Field(..., description="Provider type")
    supported: bool = Field(
        False, description="True when any numerical window or balance data was returned"
    )
    kind: QuotaKind = Field(
        "none", description="What the provider reports: windows, balances or both"
    )
    status: QuotaStatus = Field(..., description="Outcome of this quota read")
    code: QuotaCode | None = Field(None, description="Machine-readable reason for non-ok states")
    message: str | None = Field(None, description="Sanitized diagnostic, never contains secrets")
    plan_name: str | None = Field(None, description="Plan name or id when the upstream reports one")
    available: bool | None = Field(None, description="Account availability flag when reported")
    windows: list[ProviderQuotaWindow] = Field(default_factory=list)
    balances: list[ProviderBalanceItem] = Field(default_factory=list)
    management_url: str | None = Field(
        None, description="Provider web console for quota management"
    )
    companion_linked: bool = Field(
        False, description="Whether a Codex companion login is stored (openai-chatgpt only)"
    )
    fetched_at: datetime = Field(..., description="UTC timestamp of this quota read")
    cached: bool = Field(False, description="True when served from the TTL cache")
    stale: bool = Field(False, description="True when serving last-known-good data after a failure")


class ProviderQuotaCompanionStatusRead(BaseModel):
    """Non-secret status of the stored Codex companion login."""

    connected: bool
    account_email: str | None = None
    expires_at: datetime | None = None
    has_refresh_token: bool = False


class ProviderQuotaCompanionStartRequest(BaseModel):
    """Request to start the Codex companion OAuth flow."""

    redirect_uri: str | None = None


class ProviderQuotaCompanionStartResponse(BaseModel):
    """Authorization URL and transaction metadata for the Codex companion login."""

    authorization_url: str
    state: str
    redirect_uri: str
    expires_in: int = 600


class ProviderQuotaCompanionCompleteRequest(BaseModel):
    """Manual OAuth completion payload (full callback URL or query string)."""

    callback_url: str
