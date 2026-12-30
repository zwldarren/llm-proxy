"""Schemas for the providers resource.

Serves the admin provider config (``api/routers/config/providers.py``), the provider
model listing (``api/routers/config/provider_models.py``) and the provider quota
reads (``api/routers/config/provider_quota.py``).
"""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator, model_validator

from llm_proxy.config.types.provider import AppAttributionValidators
from llm_proxy.core.exceptions import ValidationError
from llm_proxy.models.provider import ProviderModelInfo

# The quota schemas live in ``models.provider_quota`` (providers never import from
# ``api``) and are re-exported here so every provider route imports one schema module.
from llm_proxy.models.provider_quota import (
    ProviderBalanceItem as ProviderBalanceItem,
)
from llm_proxy.models.provider_quota import (
    ProviderQuotaCompanionCompleteRequest as ProviderQuotaCompanionCompleteRequest,
)
from llm_proxy.models.provider_quota import (
    ProviderQuotaCompanionStartRequest as ProviderQuotaCompanionStartRequest,
)
from llm_proxy.models.provider_quota import (
    ProviderQuotaCompanionStartResponse as ProviderQuotaCompanionStartResponse,
)
from llm_proxy.models.provider_quota import (
    ProviderQuotaCompanionStatusRead as ProviderQuotaCompanionStatusRead,
)
from llm_proxy.models.provider_quota import (
    ProviderQuotaEstimate as ProviderQuotaEstimate,
)
from llm_proxy.models.provider_quota import (
    ProviderQuotaEstimateBalance as ProviderQuotaEstimateBalance,
)
from llm_proxy.models.provider_quota import (
    ProviderQuotaEstimateUsage as ProviderQuotaEstimateUsage,
)
from llm_proxy.models.provider_quota import (
    ProviderQuotaEstimateWindow as ProviderQuotaEstimateWindow,
)
from llm_proxy.models.provider_quota import (
    ProviderQuotaModelEquivalent as ProviderQuotaModelEquivalent,
)
from llm_proxy.models.provider_quota import ProviderQuotaRead as ProviderQuotaRead
from llm_proxy.models.provider_quota import ProviderQuotaWindow as ProviderQuotaWindow

from .common import ValidatorMixin
from .models import ModelRead


class AppAttributionSchema(BaseModel, AppAttributionValidators):
    """App-attribution identity for upstreams that track client applications.

    OpenRouter reads these to credit usage on its public rankings; other upstreams ignore
    them, and unset values fall back to the adapter defaults. Values become raw HTTP header
    values, so they are validated as printable ASCII with an absolute http(s) URL and at most
    two categories (see :class:`AppAttributionValidators`).
    """

    url: str | None = Field(None, description="Application URL (OpenRouter's HTTP-Referer header)")
    title: str | None = Field(
        None, description="Application display name (OpenRouter's X-OpenRouter-Title header)"
    )
    categories: list[str] = Field(
        default_factory=list, description="Marketplace categories (OpenRouter only)"
    )
    visibility: Literal["public", "hidden"] | None = Field(
        None, description="Public listing for a newly created app (OpenRouter only)"
    )


class ProviderBase(BaseModel, ValidatorMixin):
    name: str = Field(..., description="Unique name of the provider")
    type: str = Field(..., description="Provider type (e.g., openai, anthropic)")
    base_url: str | None = Field(None, description="Base URL for the API")
    api_version: str | None = Field(None, description="API version")
    timeout: float = Field(300.0, description="Request timeout in seconds")
    rate_limit: int | None = Field(None, description="Rate limit (requests per minute)")
    custom_headers: dict[str, str] = Field(default_factory=dict, description="Custom headers")
    provider_models: list[str] = Field(default_factory=list, description="List of available models")
    enabled: bool = Field(default=True, description="Whether this provider is enabled")
    priority: int = Field(default=0, description="Priority for provider selection")
    provider_metadata: dict[str, Any] = Field(
        default_factory=dict, description="Additional metadata"
    )
    parameter_overrides: dict[str, Any] = Field(
        default_factory=dict,
        description="Parameter overrides to enforce for all requests to this provider",
    )
    endpoint_base_urls: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Per-endpoint base URL overrides. "
            "Use this when different endpoints need different base URLs. "
            "Keys are endpoint names (e.g., 'embeddings', 'chat_completion'), "
            "values are full URLs (e.g., 'https://model-specific.host.ai/v1/embeddings'). "
            "When set, the URL is used as-is without appending the endpoint path."
        ),
    )
    icon_url: str | None = Field(
        None,
        description="Optional URL to an icon image for this provider",
    )
    native_web_search: bool = Field(
        default=False,
        description="When True, web_search tools pass through to the upstream provider "
        "for native handling instead of being intercepted by the proxy.",
    )
    app_attribution: AppAttributionSchema = Field(
        default_factory=AppAttributionSchema,
        description="App-attribution identity for upstreams that track client applications",
    )


class ProviderApiKeyWrite(BaseModel):
    """One entry of a provider's key ring in create/update payloads.

    Existing rows are referenced by ``id``; omitting their plaintext ``api_key``
    keeps the stored secret, supplying a non-empty one rotates it. Entries
    without an ``id`` are new and require ``api_key``.
    """

    id: int | None = Field(None, description="Existing key id; omit for a new key")
    label: str | None = Field(None, max_length=100, description="Optional display label")
    api_key: str | None = Field(
        None, description="Plaintext key; omitted/empty keeps an existing key"
    )
    weight: float = Field(
        default=1.0,
        ge=0,
        description="Relative traffic weight across this provider's keys (0 = last resort)",
    )
    enabled: bool = Field(default=True, description="Whether this key may be selected")

    @model_validator(mode="after")
    def validate_new_key_has_secret(self) -> ProviderApiKeyWrite:
        if self.id is None and not (self.api_key or "").strip():
            raise ValidationError("New provider API keys require api_key.")
        return self


class ProviderKeyCooldownRead(BaseModel):
    """Current process-local cooldown state of one upstream key."""

    model_config = ConfigDict(from_attributes=True)

    cooling: bool = True
    remaining_seconds: float
    until: str | None = None
    status_code: int | None = None
    reason: str | None = None


class ProviderApiKeyRead(BaseModel):
    """Sanitized view of one provider key; the plaintext never leaves the server."""

    id: int | None = None
    label: str | None = None
    masked_api_key: str = ""
    weight: float = 1.0
    enabled: bool = True
    cooldown: ProviderKeyCooldownRead | None = None


class ProviderCreate(ProviderBase):
    api_key: str = Field(
        default="",
        description="API key for the provider.",
    )
    api_keys: list[ProviderApiKeyWrite] | None = Field(
        default=None,
        description="Provider key ring; use instead of the singular api_key.",
    )

    @model_validator(mode="after")
    def validate_key_payload_exclusive(self) -> ProviderCreate:
        if "api_key" in self.model_fields_set and "api_keys" in self.model_fields_set:
            raise ValidationError("Provide either api_key or api_keys, not both.")
        return self

    @field_validator("name", mode="before")
    @classmethod
    def validate_name_not_empty(cls, v):
        if not v or (isinstance(v, str) and not v.strip()):
            raise ValidationError("Provider name cannot be empty")
        return v.strip() if isinstance(v, str) else v


class ProviderUpdate(BaseModel):
    type: str | None = None
    api_key: str | None = None
    api_keys: list[ProviderApiKeyWrite] | None = None
    base_url: str | None = None
    api_version: str | None = None
    timeout: float | None = None
    rate_limit: int | None = None
    custom_headers: dict[str, str] | None = None
    provider_models: list[str] | None = None
    enabled: bool | None = None
    priority: int | None = None
    provider_metadata: dict[str, Any] | None = None
    parameter_overrides: dict[str, Any] | None = None
    endpoint_base_urls: dict[str, str] | None = None
    icon_url: str | None = None
    native_web_search: bool | None = None
    app_attribution: AppAttributionSchema | None = None

    @model_validator(mode="after")
    def validate_key_payload_exclusive(self) -> ProviderUpdate:
        if "api_key" in self.model_fields_set and "api_keys" in self.model_fields_set:
            raise ValidationError("Provide either api_key or api_keys, not both.")
        return self


def mask_api_key(value: str | None) -> str:
    """Mask an API key for display (first 3 + last 4 chars).

    The plaintext key must never appear in admin API responses; this is the single masking
    helper for provider keys, so the format stays consistent across responses.
    """
    if not value:
        return ""
    if len(value) > 8:
        return f"{value[:3]}...{value[-4:]}"
    return "***"


class ProviderOAuthStatusRead(BaseModel):
    """Non-secret OAuth connection status for OAuth-backed providers."""

    connected: bool
    has_plan_usage_scope: bool = False
    account_email: str | None = None
    account_name: str | None = None
    account_sub: str | None = None
    client_id: str | None = None
    expires_at: datetime | None = None
    has_refresh_token: bool = False
    updated_at: datetime | None = None

    @classmethod
    def from_credential(cls, cred: Any) -> ProviderOAuthStatusRead:
        """Project a credential row onto the non-secret status shape.

        The one builder for both the OAuth routes and the provider read models: a new status
        field wired into only one of them would silently diverge.
        """
        # Imported inside the method so this schema carries no module-scope import of a
        # provider implementation (and no cost to load its SDK stack) for a one-line check.
        from llm_proxy.providers.openai_chatgpt.oauth import has_plan_usage_scope

        if cred is None:
            return cls(connected=False)
        scope = getattr(cred, "scope", "") or ""
        return cls(
            connected=bool(getattr(cred, "access_token", None)),
            has_plan_usage_scope=has_plan_usage_scope(scope),
            account_email=getattr(cred, "account_email", None),
            account_name=getattr(cred, "account_name", None),
            account_sub=getattr(cred, "account_sub", None),
            client_id=getattr(cred, "client_id", None),
            expires_at=getattr(cred, "expires_at", None),
            has_refresh_token=bool(getattr(cred, "refresh_token", None)),
            updated_at=getattr(cred, "updated_at", None),
        )


class ProviderOAuthStartRequest(BaseModel):
    """Request to begin Sign in with ChatGPT OAuth for a provider."""

    redirect_uri: str | None = None
    client_id: str | None = None
    client_secret: str | None = None
    force_new_registration: bool = False


class ProviderOAuthStartResponse(BaseModel):
    """Authorization URL and transaction metadata for Sign in with ChatGPT."""

    authorization_url: str
    state: str
    redirect_uri: str
    expires_in: int


class ProviderOAuthCompleteRequest(BaseModel):
    """Manual OAuth completion payload (full callback URL or extracted code + state)."""

    callback_url: str | None = None
    code: str | None = None
    state: str | None = None
    client_id: str | None = None


class ProviderRead(ProviderBase):
    """Provider configuration as read back by the admin API (sanitized).

    ``api_key`` is never serialized: it only feeds the ``masked_api_key`` computed field, so
    the plaintext key cannot leak into responses. The default keeps
    ``ProviderDetails(**model_dump())`` construction valid.
    """

    id: int
    api_key: str = Field(default="", exclude=True)  # Never serialized
    api_keys: list[ProviderApiKeyRead] = Field(default_factory=list)
    oauth_status: ProviderOAuthStatusRead | None = None

    @computed_field
    @property
    def masked_api_key(self) -> str:
        return mask_api_key(self.api_key)

    model_config = ConfigDict(from_attributes=True)


class ProviderDetails(ProviderRead):
    models: list[ModelRead] = Field(default_factory=list, description="Configured models")


class ProviderKeyReveal(BaseModel):
    """Response for the explicit provider API key reveal endpoint.

    The plaintext key is only ever returned here (never by list/detail/update responses,
    which carry ``masked_api_key``); every reveal is recorded in the audit log.
    """

    name: str
    api_key: str
    key_id: int | None = None
    label: str | None = None


class ProviderKeyResetResponse(BaseModel):
    """Response for clearing one key's process-local cooldown."""

    name: str
    key_id: int | None = None
    reset: bool
    message: str


class ProviderTypeRead(BaseModel):
    """Branding metadata for an available provider type (adapter).

    Served by the admin provider catalog so the frontend can render provider types without
    a per-provider static list. Names are localized server-side; ``icon_id``/
    ``icon_variant`` feed the frontend's Lobe icon CDN URL builder (variant is "mono" or
    "color").

    Field names mirror ``core.adapter.ProviderTypeInfo`` one-to-one (projected with
    ``from_attributes``), so keep the two in sync.
    """

    model_config = ConfigDict(from_attributes=True)

    type: str
    name_en: str
    name_zh: str
    icon_id: str | None = None
    icon_variant: str = "color"
    supports_quota: bool = False


class ProviderModelsResponse(BaseModel):
    provider_name: str = Field(..., description="Name of the provider")
    provider_type: str = Field(..., description="Type of the provider")
    models: list[ProviderModelInfo] = Field(
        default_factory=list, description="List of available models"
    )
