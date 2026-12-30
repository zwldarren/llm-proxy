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


class ProviderQuotaEstimateUsage(BaseModel):
    """Recorded proxy usage for one lookback period or quota window."""

    requests: int = Field(0, description="Recorded usage rows in the period")
    input_tokens: int = Field(0, description="Sum of recorded prompt tokens")
    output_tokens: int = Field(0, description="Sum of recorded completion tokens")
    total_tokens: int = Field(0, description="Sum of recorded total tokens")
    equivalent_api_cost_usd: float | None = Field(
        None,
        description=(
            "Recorded usage valued at configured API model prices; null when no usage "
            "row has a usable price"
        ),
    )
    unpriced_requests: int = Field(
        0, description="Usage rows whose equivalent API price could not be resolved"
    )


QuotaEstimateBasis = Literal["model_calibrated", "blended_mix", "insufficient_data"]


class ProviderQuotaModelEquivalent(BaseModel):
    """Equivalent quota allowance when one model consumes the plan window.

    Subscription plans can consume quota at model-specific rates, so the same window
    is worth different API-equivalent dollars depending on the model. ``calibrated``
    marks weights fitted from observed percentage changes across recorded model usage;
    uncalibrated weights fall back to the API-price prior.
    """

    model: str | None = Field(None, description="Recorded model name; null when unattributed")
    usage_cost_usd: float | None = Field(
        None, description="Equivalent API cost for this model in the current window"
    )
    usage_requests: int = Field(0, description="Recorded requests for this model in the window")
    usage_total_tokens: int = Field(0, description="Recorded tokens for this model in the window")
    quota_percent_per_usd: float | None = Field(
        None, description="Calibrated quota percentage points consumed per API-equivalent USD"
    )
    estimated_limit_usd: float | None = Field(
        None, description="Full-window value in API-equivalent USD for this model"
    )
    estimated_remaining_usd: float | None = Field(
        None, description="Remaining window value in API-equivalent USD for this model"
    )
    calibrated: bool = Field(
        False, description="True when observations fitted this model's weight beyond the prior"
    )
    confidence: Literal["low", "medium", "high"] = Field(
        "low", description="Confidence of this model's weight"
    )


class ProviderQuotaEstimateWindow(BaseModel):
    """Estimated equivalent allowance for one percentage-only upstream quota window."""

    id: str = Field(..., description="Matches the upstream window id")
    label: str = Field(..., description="Short display label")
    window_start: datetime | None = Field(None, description="UTC start of the current window")
    resets_at: datetime | None = Field(None, description="UTC window reset time")
    usage: ProviderQuotaEstimateUsage = Field(
        ..., description="Recorded usage during the current window"
    )
    burn_rate_usd_per_day: float | None = Field(
        None, description="Recorded API-equivalent spend pace inside the current window"
    )
    percent_burn_per_day: float | None = Field(
        None, description="Model-weighted quota percentage points consumed per day"
    )
    estimated_limit_usd: float | None = Field(
        None,
        description=("Implied full-window value in equivalent API USD at the current model mix"),
    )
    estimated_remaining_usd: float | None = Field(
        None,
        description=("Implied remaining value in equivalent API USD at the current model mix"),
    )
    estimated_exhausted_at: datetime | None = Field(
        None, description="Projected window exhaustion time at the weighted burn rate"
    )
    exhausts_before_reset: bool | None = Field(
        None, description="True when exhaustion is projected before the window resets"
    )
    confidence: Literal["low", "medium", "high"] = Field(
        "low", description="Confidence of the implied allowance and model weights"
    )
    basis: QuotaEstimateBasis = Field(
        "insufficient_data",
        description=(
            "How model weights were derived: calibrated from observations, blended from "
            "current usage, or unavailable"
        ),
    )
    calibration_pairs: int = Field(
        0, description="Observation intervals used to fit model-specific quota weights"
    )
    models: list[ProviderQuotaModelEquivalent] = Field(
        default_factory=list,
        description="Per-model equivalent allowance and remaining value for this window",
    )


class ProviderQuotaEstimateBalance(BaseModel):
    """Projected depletion for one explicit USD balance at the current burn rate."""

    id: str = Field(..., description="Matches the upstream balance id")
    label: str = Field(..., description="Short display label")
    amount: float | None = Field(None, description="Remaining amount; may be negative")
    currency: str = Field("USD", description="Currency code; projections only run for USD")
    resets_at: datetime | None = Field(None, description="Matching window reset time when known")
    burn_rate_usd_per_day: float | None = Field(
        None, description="Equivalent API spend pace used for the projection"
    )
    estimated_exhausted_at: datetime | None = Field(
        None, description="Projected balance exhaustion time at the current burn rate"
    )
    exhausts_before_reset: bool | None = Field(
        None, description="True when exhaustion is projected before the window resets"
    )


class ProviderQuotaEstimate(BaseModel):
    """Usage-derived quota estimate for a provider whose upstream cap is unknown."""

    generated_at: datetime = Field(..., description="UTC timestamp this estimate was computed")
    usage_24h: ProviderQuotaEstimateUsage
    usage_7d: ProviderQuotaEstimateUsage
    usage_30d: ProviderQuotaEstimateUsage
    burn_rate_24h_usd_per_day: float | None = Field(
        None, description="Equivalent API spend over the last 24 hours"
    )
    burn_rate_7d_usd_per_day: float | None = Field(
        None, description="Average equivalent API spend per day over the last 7 days"
    )
    burn_rate_usd_per_day: float | None = Field(
        None, description="Preferred burn rate (7-day average, else 24-hour pace)"
    )
    projected_30d_usd: float | None = Field(
        None, description="Projected equivalent API spend over 30 days at the preferred rate"
    )
    windows: list[ProviderQuotaEstimateWindow] = Field(default_factory=list)
    balances: list[ProviderQuotaEstimateBalance] = Field(default_factory=list)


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
    estimate: ProviderQuotaEstimate | None = Field(
        None,
        description=(
            "Usage-derived equivalent quota estimate computed from recorded proxy usage; "
            "attached to responses and null on cache entries"
        ),
    )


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
