import time as _time
import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    false,
    text,
    true,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from llm_proxy.database.base import Base
from llm_proxy.security.passwords import has_password_hash


class ProviderRecord(Base):
    __tablename__ = "providers"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(100), unique=True, index=True)
    type: Mapped[str] = mapped_column(String(50))
    # Text, not String(500): Fernet adds ~190 characters of overhead, so a
    # legacy 500-character plaintext key would not fit after re-encryption.
    api_key: Mapped[str] = mapped_column(Text)
    base_url: Mapped[str | None] = mapped_column(String(500), nullable=True)
    api_version: Mapped[str | None] = mapped_column(String(50), nullable=True)
    timeout: Mapped[float] = mapped_column(default=300.0)
    rate_limit: Mapped[int | None] = mapped_column(nullable=True)
    custom_headers: Mapped[dict[str, str]] = mapped_column(JSON, default=dict)
    provider_models: Mapped[list[str]] = mapped_column(JSON, default=list)
    enabled: Mapped[bool] = mapped_column(default=True)
    priority: Mapped[int] = mapped_column(default=0)
    provider_metadata: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    definition_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    icon_url: Mapped[str | None] = mapped_column(String(500), nullable=True)

    model_provider_mappings: Mapped[list[ModelProviderRecord]] = relationship(
        "ModelProviderRecord", back_populates="provider", cascade="all, delete-orphan"
    )
    api_keys: Mapped[list[ProviderApiKeyRecord]] = relationship(
        "ProviderApiKeyRecord",
        back_populates="provider",
        order_by="ProviderApiKeyRecord.id",
        cascade="all, delete-orphan",
    )
    oauth_credential: Mapped[ProviderOAuthCredentialRecord | None] = relationship(
        "ProviderOAuthCredentialRecord",
        back_populates="provider",
        uselist=False,
        cascade="all, delete-orphan",
    )

    def __repr__(self) -> str:
        return f"<ProviderRecord(id={self.id}, name='{self.name}', type='{self.type}')>"


class ProviderApiKeyRecord(Base):
    """One encrypted upstream credential in a provider's key ring.

    Rows are ordered by ``id`` so every worker derives the same ring order. Ids
    are the runtime identity for cooldowns, sticky pins and log attribution.
    """

    __tablename__ = "provider_api_keys"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    provider_id: Mapped[int] = mapped_column(
        ForeignKey("providers.id", ondelete="CASCADE"), nullable=False, index=True
    )
    label: Mapped[str | None] = mapped_column(String(100), nullable=True)
    api_key: Mapped[str] = mapped_column(Text, nullable=False, default="")
    weight: Mapped[float] = mapped_column(
        Float, default=1.0, server_default=text("1.0"), nullable=False
    )
    enabled: Mapped[bool] = mapped_column(
        Boolean, default=True, server_default=true(), nullable=False
    )

    provider: Mapped[ProviderRecord] = relationship("ProviderRecord", back_populates="api_keys")

    def __repr__(self) -> str:
        return (
            f"<ProviderApiKeyRecord(id={self.id}, provider_id={self.provider_id}, "
            f"label='{self.label}', enabled={self.enabled})>"
        )


class ProviderOAuthCredentialRecord(Base):
    """Encrypted OAuth credentials bound to an OAuth-backed provider (e.g. ``openai-chatgpt``)."""

    __tablename__ = "provider_oauth_credentials"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    provider_id: Mapped[int] = mapped_column(
        ForeignKey("providers.id", ondelete="CASCADE"), unique=True, index=True, nullable=False
    )
    client_id: Mapped[str] = mapped_column(String(255), nullable=False)
    client_secret: Mapped[str | None] = mapped_column(Text, nullable=True)
    ext_agent_host_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    access_token: Mapped[str] = mapped_column(Text, nullable=False)
    refresh_token: Mapped[str | None] = mapped_column(Text, nullable=True)
    token_type: Mapped[str] = mapped_column(String(50), default="Bearer", nullable=False)
    scope: Mapped[str] = mapped_column(Text, default="", nullable=False)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    account_sub: Mapped[str | None] = mapped_column(String(255), nullable=True)
    account_email: Mapped[str | None] = mapped_column(String(320), nullable=True)
    account_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
        nullable=False,
    )

    provider: Mapped[ProviderRecord] = relationship(
        "ProviderRecord", back_populates="oauth_credential"
    )

    def __repr__(self) -> str:
        return (
            f"<ProviderOAuthCredentialRecord(id={self.id}, provider_id={self.provider_id}, "
            f"client_id='{self.client_id}')>"
        )


class ModelProviderRecord(Base):
    """Join of model to provider with priority, weight and per-mapping pricing.

    Multiple providers per model give fallback support; the weight splits
    traffic inside a priority group.
    """

    __tablename__ = "model_providers"
    __table_args__ = (
        Index("ix_model_providers_model_priority", "model_id", "priority"),
        Index("ix_model_providers_provider_model_name", "provider_model_name"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    model_id: Mapped[int] = mapped_column(
        ForeignKey("models.id", ondelete="CASCADE"), nullable=False
    )
    provider_id: Mapped[int] = mapped_column(
        ForeignKey("providers.id", ondelete="CASCADE"), nullable=False
    )
    priority: Mapped[int] = mapped_column(default=0)
    # Selection weight inside this priority group: 1 is neutral, 0 keeps the
    # mapping as a last-resort fallback only. Its meaning per strategy lives in
    # core/provider_strategy.py (probability share or score preference).
    # Non-null so a mapping inserted outside the ORM still parses as "normal".
    weight: Mapped[float] = mapped_column(Float, default=1.0, server_default=text("1.0"))
    provider_model_name: Mapped[str | None] = mapped_column(String(200), nullable=True)

    # Per-provider pricing (overrides model-level pricing when set)
    input_cost_per_1m: Mapped[float | None] = mapped_column(Float, nullable=True)
    output_cost_per_1m: Mapped[float | None] = mapped_column(Float, nullable=True)
    cached_read_cost_per_1m: Mapped[float | None] = mapped_column(Float, nullable=True)
    cached_write_cost_per_1m: Mapped[float | None] = mapped_column(Float, nullable=True)
    cached_write_long_cost_per_1m: Mapped[float | None] = mapped_column(Float, nullable=True)
    audio_input_cost_per_1m: Mapped[float | None] = mapped_column(Float, nullable=True)
    audio_output_cost_per_1m: Mapped[float | None] = mapped_column(Float, nullable=True)
    image_input_cost_per_1m: Mapped[float | None] = mapped_column(Float, nullable=True)
    reasoning_cost_per_1m: Mapped[float | None] = mapped_column(Float, nullable=True)
    # Unit-based pricing (non-token dimensions)
    cost_per_image: Mapped[float | None] = mapped_column(Float, nullable=True)
    audio_cost_per_minute: Mapped[float | None] = mapped_column(Float, nullable=True)
    tts_cost_per_1m_chars: Mapped[float | None] = mapped_column(Float, nullable=True)
    web_search_cost_per_1k: Mapped[float | None] = mapped_column(Float, nullable=True)
    # Context-based pricing tiers: [{"threshold": int, "input_cost_per_1m": float, ...}]
    pricing_tiers: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON, nullable=True)
    # Time-of-day price windows (peak/off-peak): [{"start": "HH:MM", "end": "HH:MM", ...}]
    pricing_time_windows: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON, nullable=True)
    # Per-service-tier rate overrides (models.dev experimental.modes): {"flex": {...}}
    service_tier_pricing: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    parameter_overrides: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    model: Mapped[ModelRecord] = relationship("ModelRecord", back_populates="provider_mappings")
    provider: Mapped[ProviderRecord] = relationship(
        "ProviderRecord", back_populates="model_provider_mappings"
    )

    def __repr__(self) -> str:
        return (
            f"<ModelProviderRecord(id={self.id}, model_id={self.model_id}, "
            f"provider_id={self.provider_id}, priority={self.priority}, "
            f"weight={self.weight})>"
        )


class ModelRecord(Base):
    __tablename__ = "models"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(100), unique=True, index=True)
    timeout: Mapped[float | None] = mapped_column(nullable=True)
    max_retries: Mapped[int | None] = mapped_column(nullable=True)
    input_cost_per_1m: Mapped[float | None] = mapped_column(Float, nullable=True)
    output_cost_per_1m: Mapped[float | None] = mapped_column(Float, nullable=True)
    cached_read_cost_per_1m: Mapped[float | None] = mapped_column(Float, nullable=True)
    cached_write_cost_per_1m: Mapped[float | None] = mapped_column(Float, nullable=True)
    cached_write_long_cost_per_1m: Mapped[float | None] = mapped_column(Float, nullable=True)
    audio_input_cost_per_1m: Mapped[float | None] = mapped_column(Float, nullable=True)
    audio_output_cost_per_1m: Mapped[float | None] = mapped_column(Float, nullable=True)
    image_input_cost_per_1m: Mapped[float | None] = mapped_column(Float, nullable=True)
    reasoning_cost_per_1m: Mapped[float | None] = mapped_column(Float, nullable=True)
    # Unit-based pricing (non-token dimensions)
    cost_per_image: Mapped[float | None] = mapped_column(Float, nullable=True)
    audio_cost_per_minute: Mapped[float | None] = mapped_column(Float, nullable=True)
    tts_cost_per_1m_chars: Mapped[float | None] = mapped_column(Float, nullable=True)
    web_search_cost_per_1k: Mapped[float | None] = mapped_column(Float, nullable=True)
    # Context-based pricing tiers: [{"threshold": int, "input_cost_per_1m": float, ...}]
    pricing_tiers: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON, nullable=True)
    # Time-of-day price windows (peak/off-peak): [{"start": "HH:MM", "end": "HH:MM", ...}]
    pricing_time_windows: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON, nullable=True)
    # Per-service-tier rate overrides (models.dev experimental.modes): {"flex": {...}}
    service_tier_pricing: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    icon_url: Mapped[str | None] = mapped_column(String(500), nullable=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    homepage_url: Mapped[str | None] = mapped_column(String(500), nullable=True)
    context_length: Mapped[int | None] = mapped_column(nullable=True)
    model_metadata: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    auto_eligible: Mapped[bool] = mapped_column(
        default=False, nullable=False, server_default=false()
    )
    quality_tier: Mapped[str | None] = mapped_column(String(20), nullable=True)
    routing_assignments: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    supports_images: Mapped[bool] = mapped_column(
        default=False, nullable=False, server_default=false()
    )
    #: Media input beyond vision: an audio clip or a video frame the model accepts.
    #: Smart routing filters the candidate pool by these, like ``supports_images``.
    supports_audio_input: Mapped[bool] = mapped_column(
        default=False, nullable=False, server_default=false()
    )
    supports_video_input: Mapped[bool] = mapped_column(
        default=False, nullable=False, server_default=false()
    )
    # Manually configured model-type capabilities (shown in the model catalog).
    supports_image_generation: Mapped[bool] = mapped_column(
        default=False, nullable=False, server_default=false()
    )
    supports_tts: Mapped[bool] = mapped_column(
        default=False, nullable=False, server_default=false()
    )
    supports_stt: Mapped[bool] = mapped_column(
        default=False, nullable=False, server_default=false()
    )
    supports_embedding: Mapped[bool] = mapped_column(
        default=False, nullable=False, server_default=false()
    )
    supports_rerank: Mapped[bool] = mapped_column(
        default=False, nullable=False, server_default=false()
    )
    supports_realtime: Mapped[bool] = mapped_column(
        default=False, nullable=False, server_default=false()
    )
    supports_systemone: Mapped[bool] = mapped_column(
        default=False, nullable=False, server_default=false()
    )

    # Display-only attributes aligned with models.dev model fields so
    # operators can map entries 1:1. None of these gate proxy behavior
    # (unlike the supports_* flags above).
    attachment: Mapped[bool] = mapped_column(default=False, nullable=False, server_default=false())
    reasoning: Mapped[bool] = mapped_column(default=False, nullable=False, server_default=false())
    tool_call: Mapped[bool] = mapped_column(default=False, nullable=False, server_default=false())
    structured_output: Mapped[bool] = mapped_column(
        default=False, nullable=False, server_default=false()
    )
    temperature: Mapped[bool] = mapped_column(default=False, nullable=False, server_default=false())
    experimental: Mapped[bool] = mapped_column(
        default=False, nullable=False, server_default=false()
    )
    open_weights: Mapped[bool] = mapped_column(
        default=False, nullable=False, server_default=false()
    )
    # models.dev status: "beta" | "deprecated"
    status: Mapped[str | None] = mapped_column(String(20), nullable=True)
    family: Mapped[str | None] = mapped_column(String(100), nullable=True)
    knowledge: Mapped[str | None] = mapped_column(String(20), nullable=True)
    release_date: Mapped[str | None] = mapped_column(String(20), nullable=True)
    # models.dev limit.output: maximum output tokens in a single response
    max_output_tokens: Mapped[int | None] = mapped_column(nullable=True)

    # Relationships via join table
    provider_mappings: Mapped[list[ModelProviderRecord]] = relationship(
        "ModelProviderRecord",
        back_populates="model",
        cascade="all, delete-orphan",
        # Priority is the only meaningful ordering, so mappings sharing one need
        # an explicit tiebreak: without it the order differs across engines,
        # workers and after rewrites. Consumers read position: routing price
        # estimates take the first mapping, and the provider selector derives
        # its mapping keys from a deterministic enumeration
        # (core/provider_selector.py).
        order_by="desc(ModelProviderRecord.priority), ModelProviderRecord.id",
    )

    @property
    def provider_name(self) -> str:
        """Name of the provider with the highest-priority mapping."""
        if self.provider_mappings:
            return self.provider_mappings[0].provider.name
        return ""

    @property
    def model_name(self) -> str | None:
        """Upstream model name of the highest-priority mapping."""
        if self.provider_mappings:
            return self.provider_mappings[0].provider_model_name
        return None

    def __repr__(self) -> str:
        return f"<ModelRecord(id={self.id}, name='{self.name}')>"


class ServerConfigRecord(Base):
    __tablename__ = "server_config"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    key: Mapped[str] = mapped_column(String(100), unique=True, index=True)
    value: Mapped[Any] = mapped_column(JSON)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)

    def __repr__(self) -> str:
        return f"<ServerConfigRecord(id={self.id}, key='{self.key}')>"


class ApiKeyRecord(Base):
    __tablename__ = "api_keys"

    name: Mapped[str] = mapped_column(String(255), primary_key=True)
    key_hash: Mapped[str] = mapped_column(String(255), nullable=False, unique=True)
    allowed_models: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    allowed_mcp_servers: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), nullable=False
    )
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    is_active: Mapped[bool] = mapped_column(default=True, nullable=False)
    # NULL means the key never expires. Checked at request-auth time against
    # the cached record, so an expired key can work up to one cache TTL longer.
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # Spending cap in USD. NULL means unlimited. Reaching the cap in the
    # current period rejects requests (429) until the budget is raised or the
    # period counter is manually reset.
    budget_usd: Mapped[float | None] = mapped_column(Float, nullable=True)
    # Budget window: 'daily' | 'weekly' | 'monthly' (UTC calendar boundaries).
    # NULL means a lifetime budget: cumulative spend since the last manual
    # reset. Only meaningful when budget_usd is set.
    budget_period: Mapped[str | None] = mapped_column(String(10), nullable=True)
    # Day of month (1-31) on which a monthly budget window restarts; NULL means
    # the 1st. Only meaningful when budget_period == 'monthly'.
    budget_reset_day: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # Manual reset point: current-period spend counts usage at or after
    # max(period_start, budget_reset_at).
    budget_reset_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # Per-key rate limit in requests/minute. NULL means unlimited. Enforced at
    # request-auth time against the cached record; admin-only (a quota tool,
    # not a self-service preference).
    rate_limit_rpm: Mapped[int | None] = mapped_column(Integer, nullable=True)
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id"), nullable=False, index=True
    )

    def __repr__(self) -> str:
        return f"<ApiKeyRecord(name='{self.name}', is_active={self.is_active})>"


class UserRecord(Base):
    """Admin/UI users; the credentials that authenticate into the admin UI.

    The admin account is created on first run via the frontend setup screen.
    """

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(100), unique=True, index=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    # Optional login alias, stored normalized (trimmed, lowercased) so the
    # unique index is case-insensitive; SQLite does not support functional
    # indexes uniformly across versions.
    email: Mapped[str | None] = mapped_column(String(320), unique=True, index=True, nullable=True)
    email_verified_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # How verification happened: ``email`` (an emailed link, whatever
    # transport delivered it), ``invite``, ``oidc``, or ``admin`` (attested).
    # Pre-Resend rows carry ``smtp``, which means the same as ``email``.
    email_verified_by: Mapped[str | None] = mapped_column(String(20), nullable=True)
    # Least-privilege default: every creation path passes a role explicitly;
    # the DB-level default must never silently grant admin.
    role: Mapped[str] = mapped_column(
        String(20), default="viewer", server_default="viewer", nullable=False
    )
    is_active: Mapped[bool] = mapped_column(default=True, nullable=False)
    # When true, the user must set a new password before accessing anything
    # beyond the password-change endpoint. Set on admin-created accounts and
    # admin password resets; cleared by a successful self-service change.
    must_change_password: Mapped[bool] = mapped_column(
        default=False, nullable=False, server_default=false()
    )
    # Monotonic token version embedded in issued JWTs ("tv" claim); bumping it
    # (password change or admin reset) immediately invalidates all previously
    # issued tokens for this user.
    token_version: Mapped[int] = mapped_column(default=0, server_default="0", nullable=False)
    # Per-user model allowlist; NULL means unrestricted. Non-admin users may
    # only create API keys within this set, and each key's effective permission
    # is intersected with it at request time.
    allowed_models: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    # Admin-set account-level requests/minute cap, aggregated across all of
    # the user's keys (including the UI session key). NULL means unlimited.
    # This is the member-level quota; per-key limits are admin-only (keys are
    # owner-scoped).
    rate_limit_rpm: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # Admin-set account-level spending cap in USD, aggregated across all of
    # the user's API keys. NULL means unlimited. Reaching the cap in the
    # current period rejects (429) all of the user's keys until the budget is
    # raised or the period counter is manually reset. Key-level budgets are
    # purely self-service; this is the admin-controlled envelope.
    budget_usd: Mapped[float | None] = mapped_column(Float, nullable=True)
    # Budget window: 'daily' | 'weekly' | 'monthly' (UTC calendar boundaries).
    # NULL means a lifetime budget: cumulative spend since the last manual
    # reset. Only meaningful when budget_usd is set.
    budget_period: Mapped[str | None] = mapped_column(String(10), nullable=True)
    # Day of month (1-31) on which a monthly budget window restarts; NULL means
    # the 1st. Only meaningful when budget_period == 'monthly'.
    budget_reset_day: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # Manual reset point: current-period spend counts usage at or after
    # max(period_start, budget_reset_at).
    budget_reset_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # Per-user tracing/observability configuration. When absent (NULL) the
    # user's requests fall back to the admin-managed global tracing config.
    tracing_config: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), nullable=False
    )

    def __repr__(self) -> str:
        return f"<UserRecord(id={self.id}, username='{self.username}', role='{self.role}')>"

    @property
    def email_verified(self) -> bool:
        """Whether the current email has been verified (or admin-attested)."""
        return self.email_verified_at is not None

    @property
    def has_password(self) -> bool:
        """Whether this account has a password (OAuth/passkey-only accounts do not)."""
        return has_password_hash(self.password_hash)


class UserSessionRecord(Base):
    """Admin UI session API keys, auto-generated on login for ``/v1/*`` auth."""

    __tablename__ = "user_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    token_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    token_prefix: Mapped[str] = mapped_column(String(8), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), nullable=False
    )
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    is_active: Mapped[bool] = mapped_column(default=True, nullable=False)
    # Last time this session satisfied a step-up challenge; sensitive
    # endpoints require this within the configured window.
    last_verified_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        nullable=False,
        server_default=text("CURRENT_TIMESTAMP"),
    )
    # Primary factor that created the session: password, passkey, oidc.
    auth_method: Mapped[str] = mapped_column(
        String(20), default="password", server_default="password", nullable=False
    )

    def __repr__(self) -> str:
        return (
            f"<UserSessionRecord(id='{self.id}', user_id={self.user_id}, active={self.is_active})>"
        )


class PasskeyCredentialRecord(Base):
    """A WebAuthn credential registered by a console user.

    ``credential_public_key`` is the COSE public key, base64url-encoded so the
    row is portable across SQLite and PostgreSQL without a binary-column
    migration.
    """

    __tablename__ = "passkey_credentials"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    credential_id: Mapped[str] = mapped_column(Text, unique=True, nullable=False, index=True)
    credential_public_key: Mapped[str] = mapped_column(Text, nullable=False)
    sign_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    transports: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    aaguid: Mapped[str | None] = mapped_column(String(64), nullable=True)
    name: Mapped[str] = mapped_column(
        String(100), default="Passkey", server_default="Passkey", nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        server_default=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    def __repr__(self) -> str:
        return f"<PasskeyCredentialRecord(id={self.id}, user_id={self.user_id})>"


class TotpCredentialRecord(Base):
    """One TOTP secret per user, encrypted at rest."""

    __tablename__ = "totp_credentials"

    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )
    secret: Mapped[str] = mapped_column(Text, nullable=False)
    confirmed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        server_default=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )

    def __repr__(self) -> str:
        return (
            f"<TotpCredentialRecord(user_id={self.user_id}, "
            f"confirmed={self.confirmed_at is not None})>"
        )


class RecoveryCodeRecord(Base):
    """A one-time 2FA recovery code (SHA-256 hash, never plaintext)."""

    __tablename__ = "recovery_codes"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    code_hash: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        server_default=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )


class InvitationRecord(Base):
    """An email invitation to join the console.

    The plaintext token is shown to the admin once; only its SHA-256 hash is
    stored. ``accepted_by_user_id`` is set when the invitation is consumed.
    """

    __tablename__ = "invitations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    email: Mapped[str] = mapped_column(String(320), nullable=False, index=True)
    token_hash: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    role: Mapped[str] = mapped_column(
        String(20), default="viewer", server_default="viewer", nullable=False
    )
    allowed_models: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    budget_usd: Mapped[float | None] = mapped_column(Float, nullable=True)
    budget_period: Mapped[str | None] = mapped_column(String(10), nullable=True)
    budget_reset_day: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_by_user_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        server_default=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    accepted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    accepted_by_user_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class OAuthIdentityRecord(Base):
    """A verified external identity bound to one console user."""

    __tablename__ = "oauth_identities"
    __table_args__ = (UniqueConstraint("provider", "subject", name="uq_oauth_provider_subject"),)

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    provider: Mapped[str] = mapped_column(String(50), nullable=False)
    subject: Mapped[str] = mapped_column(String(255), nullable=False)
    email: Mapped[str] = mapped_column(String(320), nullable=False)
    email_verified: Mapped[bool] = mapped_column(
        Boolean, default=False, server_default=false(), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        server_default=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    def __repr__(self) -> str:
        return f"<OAuthIdentityRecord(provider='{self.provider}', user_id={self.user_id})>"


class McpServerRecord(Base):
    __tablename__ = "mcp_servers"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(100), unique=True, index=True)
    type: Mapped[str] = mapped_column(String(50))
    command: Mapped[str | None] = mapped_column(String(500), nullable=True)
    args: Mapped[list[str]] = mapped_column(JSON, default=list)
    base_url: Mapped[str | None] = mapped_column(String(500), nullable=True)
    env: Mapped[dict[str, str]] = mapped_column(JSON, default=dict)
    enabled: Mapped[bool] = mapped_column(default=True)
    proxy_url: Mapped[str | None] = mapped_column(String(500), nullable=True)
    server_metadata: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
        nullable=False,
    )

    def __repr__(self) -> str:
        return f"<McpServerRecord(id={self.id}, name='{self.name}', type='{self.type}')>"


#: Longest trace id the log can store. A caller-supplied ``x-trace-id`` /
#: ``x-langfuse-trace-id`` header reaches this column verbatim, so the width is a
#: limit on somebody else's value, not on ours: ``api.dependencies.extract_trace_id``
#: drops anything longer instead of letting PostgreSQL reject the row insert.
TRACE_ID_MAX_LENGTH = 255
#: ``request_logs.session_id`` width. Shared with the clip at the intake edge so
#: the column and the truncation cannot drift apart.
SESSION_ID_MAX_LENGTH = 64
#: ``request_logs.resource_id`` width — a path or model name, never a body.
RESOURCE_ID_MAX_LENGTH = 255


class RequestLog(Base):
    __tablename__ = "request_logs"

    __table_args__ = (
        Index("ix_request_logs_timestamp", "timestamp"),
        Index("ix_request_logs_request_id", "request_id"),
        Index("ix_request_logs_trace_id", "trace_id"),
        Index("ix_request_logs_status_code", "status_code"),
        Index("ix_request_logs_model", "model"),
        Index("ix_request_logs_provider", "provider"),
        Index("ix_request_logs_timestamp_status", "timestamp", "status_code"),
        Index("ix_request_logs_ts_status_model", "timestamp", "status_code", "model"),
        Index("ix_request_logs_cost_usd", "cost_usd"),
        Index("ix_request_logs_total_tokens", "total_tokens"),
        Index("ix_request_logs_event_type", "event_type"),
        Index("ix_request_logs_outcome", "outcome"),
        Index("ix_request_logs_client_ip", "client_ip"),
        Index("ix_request_logs_timestamp_sequence", "timestamp", "sequence_number"),
        # Covering index for log_type-scoped counts, latest-timestamp checks,
        # dashboard request/success-rate summaries, and per-tab pagination
        # without reading inline request/response bodies.
        Index("ix_request_logs_log_type_ts_status", "log_type", "timestamp", "status_code"),
        Index("ix_request_logs_user_type_ts", "user_id", "log_type", "timestamp"),
        Index("ix_request_logs_type_api_key_ts", "log_type", "api_key_name", "timestamp"),
        # Partial index for fallback counts and had_fallback=true filtering;
        # fallback_count sits at the tail of the row after large JSON bodies,
        # so scanning it without an index walks every overflow page in SQLite.
        Index(
            "ix_request_logs_fallback_ts",
            "log_type",
            "timestamp",
            sqlite_where=text("fallback_count > 0"),
            postgresql_where=text("fallback_count > 0"),
        ),
        # Partial index for audit-integrity verification, which walks the chain
        # in sequence order and must not scan non-audit rows.
        Index(
            "ix_request_logs_audit_seq",
            "sequence_number",
            sqlite_where=text("log_type = 'audit' AND sequence_number IS NOT NULL"),
            postgresql_where=text("log_type = 'audit' AND sequence_number IS NOT NULL"),
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    # Unix timestamp in seconds (float) for easy range filtering in SQLite
    timestamp: Mapped[float] = mapped_column(Float, nullable=False)

    request_id: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    # The correlation id the tracing backends use as their trace id: the only
    # SQL link between a stored row and an exported trace (Langfuse carries the
    # request id in its metadata), hence a column and index rather than a
    # ``log_metadata`` key. Deliberately wider than the proxy's own
    # ``uuid4().hex``: a trusted peer may hand us its own correlation id (see
    # ``TRACE_ID_MAX_LENGTH``). NULL on rows written before it existed.
    trace_id: Mapped[str | None] = mapped_column(String(TRACE_ID_MAX_LENGTH), nullable=True)
    endpoint: Mapped[str] = mapped_column(String(500), nullable=False)
    log_type: Mapped[str] = mapped_column(String(20), nullable=True, default="endpoint")
    method: Mapped[str] = mapped_column(String(16), nullable=False)
    status_code: Mapped[int | None] = mapped_column(Integer, nullable=True)
    response_time_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)

    user_identity: Mapped[str | None] = mapped_column(String(200), nullable=True)
    model: Mapped[str | None] = mapped_column(String(200), nullable=True)
    provider: Mapped[str | None] = mapped_column(String(100), nullable=True)
    provider_key_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    provider_key_label: Mapped[str | None] = mapped_column(String(100), nullable=True)

    request_headers: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    request_body: Mapped[Any] = mapped_column(JSON, default=dict)
    response_headers: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    response_body: Mapped[Any] = mapped_column(JSON, default=dict)

    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_stack_trace: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Dedicated columns for frequently-queried metrics (extracted from log_metadata)
    prompt_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    completion_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cost_usd: Mapped[float | None] = mapped_column(Float, nullable=True)

    cache_creation_input_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cache_read_input_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cached_prompt_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cache_savings_usd: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Number of provider switches (fallbacks) needed before serving. Not
    # interchangeable: NULL means the row predates this column (fact unknown),
    # 0 means no fallback, >0 is the count. A successful fallback row is
    # otherwise a plain ``2xx`` with empty ``error_message``, so this is the
    # only column that can answer "which requests had a provider fail?" in SQL.
    fallback_count: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # Audio tokens (Realtime / audio-capable models)
    audio_input_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    audio_output_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # Keep log_metadata for additional fields, but exclude the extracted fields
    log_metadata: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    api_key_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    user_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    ttft_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)  # Time to first token

    client_ip: Mapped[str | None] = mapped_column(String(45), nullable=True)  # IPv6 max length
    user_agent: Mapped[str | None] = mapped_column(String(500), nullable=True)
    session_id: Mapped[str | None] = mapped_column(String(SESSION_ID_MAX_LENGTH), nullable=True)
    auth_method: Mapped[str | None] = mapped_column(String(20), nullable=True)  # api_key, jwt, none

    server_hostname: Mapped[str | None] = mapped_column(String(255), nullable=True)
    service_name: Mapped[str | None] = mapped_column(String(100), nullable=True)
    service_version: Mapped[str | None] = mapped_column(String(50), nullable=True)

    event_type: Mapped[str | None] = mapped_column(String(30), nullable=True)  # EventType enum
    action_category: Mapped[str | None] = mapped_column(
        String(20), nullable=True
    )  # ActionCategory enum
    resource_type: Mapped[str | None] = mapped_column(
        String(30), nullable=True
    )  # ResourceType enum
    resource_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    outcome: Mapped[str | None] = mapped_column(String(20), nullable=True)  # Outcome enum

    # Integrity fields for the hash chain
    sequence_number: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    content_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)  # SHA-256 hex
    previous_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    content_hash_version: Mapped[int] = mapped_column(
        Integer, nullable=False, default=2, server_default=text("'2'")
    )  # Audit hash algorithm version. The default is an inert placeholder for
    # rows written outside the chain; writers stamp
    # ``log_repository.CONTENT_HASH_VERSION``, the version the chain uses.

    def __repr__(self) -> str:
        return (
            "<RequestLog("
            f"id={self.id}, request_id='{self.request_id}', method='{self.method}', "
            f"endpoint='{self.endpoint}', log_type='{self.log_type}', "
            f"status_code={self.status_code})>"
        )


class UsageRecord(Base):
    """Usage stats (tokens, costs, cache metrics), stored separately from
    request logs so they persist when logs are deleted or logging is disabled.
    """

    __tablename__ = "usage_records"

    __table_args__ = (
        Index("ix_usage_records_timestamp", "timestamp"),
        Index("ix_usage_records_model", "model"),
        Index("ix_usage_records_provider", "provider"),
        Index("ix_usage_records_timestamp_model", "timestamp", "model"),
        Index("ix_usage_records_timestamp_provider", "timestamp", "provider"),
        Index("ix_usage_records_api_key", "api_key_name"),
        Index("ix_usage_records_api_key_ts", "api_key_name", "timestamp"),
        Index("ix_usage_records_user_ts", "user_id", "timestamp"),
        Index("ix_usage_records_provider_ts", "provider", "timestamp"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    # Unix timestamp in seconds (float) for easy range filtering
    timestamp: Mapped[float] = mapped_column(Float, nullable=False)
    # Optional link to request log (may be None if log was deleted)
    request_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)

    model: Mapped[str | None] = mapped_column(String(200), nullable=True)
    provider: Mapped[str | None] = mapped_column(String(100), nullable=True)
    provider_key_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    provider_key_label: Mapped[str | None] = mapped_column(String(100), nullable=True)

    prompt_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    completion_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)

    cost_usd: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Cache tokens (Anthropic-style)
    cache_creation_input_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cache_read_input_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # Cache tokens (OpenAI-style)
    cached_prompt_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cache_savings_usd: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Audio tokens (Realtime / audio-capable models)
    audio_input_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    audio_output_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)

    response_time_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    status_code: Mapped[int | None] = mapped_column(Integer, nullable=True)
    user_identity: Mapped[str | None] = mapped_column(String(200), nullable=True)
    api_key_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    user_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )

    is_streaming: Mapped[bool] = mapped_column(default=False)
    ttft_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)  # Time to first token

    # Log type for filtering (endpoint, audit, etc.)
    log_type: Mapped[str | None] = mapped_column(String(20), nullable=True)

    def __repr__(self) -> str:
        return (
            "<UsageRecord("
            f"id={self.id}, model='{self.model}', provider='{self.provider}', "
            f"prompt_tokens={self.prompt_tokens}, completion_tokens={self.completion_tokens}, "
            f"cost_usd={self.cost_usd})>"
        )


class ProviderQuotaObservation(Base):
    """One upstream quota-percentage observation used to calibrate model weights.

    ``interval_usage`` stores the per-model equivalent API cost consumed between the
    previous observation and this one, so calibration can fit how much quota each
    model consumes without re-querying usage history on every read.
    """

    __tablename__ = "provider_quota_observations"
    __table_args__ = (
        UniqueConstraint(
            "provider_name",
            "window_id",
            "observed_at",
            name="uq_provider_quota_observation",
        ),
        Index(
            "ix_provider_quota_obs_provider_window_time",
            "provider_name",
            "window_id",
            "observed_at",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    provider_name: Mapped[str] = mapped_column(String(100), nullable=False)
    window_id: Mapped[str] = mapped_column(String(50), nullable=False)
    observed_at: Mapped[float] = mapped_column(Float, nullable=False)
    used_percent: Mapped[float] = mapped_column(Float, nullable=False)
    resets_at: Mapped[float | None] = mapped_column(Float, nullable=True)
    window_seconds: Mapped[int | None] = mapped_column(Integer, nullable=True)
    interval_usage: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)

    def __repr__(self) -> str:
        return (
            "<ProviderQuotaObservation("
            f"provider_name='{self.provider_name}', window_id='{self.window_id}', "
            f"observed_at={self.observed_at}, used_percent={self.used_percent})"
        )


class AuditSequence(Base):
    """Sequence counter for the audit log hash chain (log_type='audit' rows).

    A single row (id=1) tracks the chain's current sequence and last hash;
    updates take its lock so the next chain entry is computed atomically.
    """

    __tablename__ = "audit_sequence"

    id: Mapped[int] = mapped_column(primary_key=True, default=1)
    current_sequence: Mapped[int] = mapped_column(Integer, default=0)
    last_hash: Mapped[str] = mapped_column(String(64), default="GENESIS")
    updated_at: Mapped[float] = mapped_column(Float, default=_time.time)

    def __repr__(self) -> str:
        return (
            f"<AuditSequence(id={self.id}, current_sequence={self.current_sequence}, "
            f"last_hash='{self.last_hash[:16]}...')>"
        )


class ModelExperienceRecord(Base):
    """Per-model EWMA stats for Thompson sampling in smart routing."""

    __tablename__ = "model_experience"

    name: Mapped[str] = mapped_column(
        ForeignKey("models.name", ondelete="CASCADE", onupdate="CASCADE"), primary_key=True
    )
    samples: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    quality_samples: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    reward_mean: Mapped[float] = mapped_column(Float, default=0.5, nullable=False)
    latency: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    reliability: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    feedback: Mapped[float] = mapped_column(Float, default=0.5, nullable=False)
    cache_affinity: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    quality_reward: Mapped[float] = mapped_column(Float, default=0.5, nullable=False)
    updated_at: Mapped[float] = mapped_column(Float, nullable=False, default=_time.time)

    def __repr__(self) -> str:
        return f"<ModelExperienceRecord(name='{self.name}', samples={self.samples})>"


class ModelExperienceBucketRecord(Base):
    """Per-(model, scope, bucket) EWMA for tier- or task-specialized routing."""

    __tablename__ = "model_experience_buckets"

    name: Mapped[str] = mapped_column(
        ForeignKey("models.name", ondelete="CASCADE", onupdate="CASCADE"), primary_key=True
    )
    scope: Mapped[str] = mapped_column(String(32), primary_key=True)
    bucket: Mapped[str] = mapped_column(String(32), primary_key=True)
    samples: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    quality_samples: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    reward_mean: Mapped[float] = mapped_column(Float, default=0.5, nullable=False)
    quality_reward: Mapped[float] = mapped_column(Float, default=0.5, nullable=False)
    reliability: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    updated_at: Mapped[float] = mapped_column(Float, default=_time.time, nullable=False)


class FeedbackRecord(Base):
    """Explicit user feedback (ok/weak/strong) on a routed request.

    One row per request_id: the primary key enforces idempotency. Rows double
    as calibration eval samples (joined with the request log's
    routing_confidence) for future Platt temperature re-fitting.
    """

    __tablename__ = "feedback_records"
    __table_args__ = (Index("ix_feedback_records_created_at", "created_at"),)

    request_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    signal: Mapped[str] = mapped_column(String(16), nullable=False)
    # Resolved concrete model the feedback applies to (snapshot at submit time).
    model: Mapped[str] = mapped_column(String(255), nullable=False)
    user_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[float] = mapped_column(Float, nullable=False, default=_time.time)

    def __repr__(self) -> str:
        return f"<FeedbackRecord(request_id='{self.request_id}', signal='{self.signal}')>"


#: ``batch_files.id`` / ``batch_jobs.id`` width. Ids are proxy-minted as
#: ``file-<32 hex>`` / ``batch_<32 hex>``, so the column is comfortably wider
#: than anything this module writes.
BATCH_ID_MAX_LENGTH = 64
#: ``batch_files.filename`` width — the client's own upload name.
BATCH_FILENAME_MAX_LENGTH = 255
#: ``batch_files.owner`` width. An owner scope is an API key name or a console
#: user identity, the same vocabulary ``request_logs.user_identity`` stores.
BATCH_OWNER_MAX_LENGTH = 200


class BatchFileRecord(Base):
    """A JSONL file the batch surface stores on the client's behalf.

    The OpenAI batch API is file-based and the other two are not, so the proxy
    has to own this storage: an uploaded input file is what a client references
    by ``input_file_id``, and a materialized output file is what it downloads
    from ``GET /v1/files/{id}/content``. Content is kept verbatim because the
    batch service may translate it again on a retry. Only the proxy's copy
    lives here; ``batch_jobs.upstream_file_id`` records the upstream's own
    (if any).
    """

    __tablename__ = "batch_files"

    __table_args__ = (
        Index("ix_batch_files_owner_created", "owner", "created_at"),
        Index("ix_batch_files_created_at", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(BATCH_ID_MAX_LENGTH), primary_key=True)
    owner: Mapped[str] = mapped_column(String(BATCH_OWNER_MAX_LENGTH), nullable=False)
    filename: Mapped[str] = mapped_column(String(BATCH_FILENAME_MAX_LENGTH), nullable=False)
    purpose: Mapped[str] = mapped_column(String(32), nullable=False)
    bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[int] = mapped_column(Integer, nullable=False)

    def __repr__(self) -> str:
        return f"<BatchFileRecord(id='{self.id}', filename='{self.filename}')>"


class BatchJobRecord(Base):
    """A batch job as the proxy knows it: one row per client-visible batch.

    ``upstream_id`` is the provider's job id; the row's ``id`` is what the
    client polls. Status names are normalized to OpenAI's enum (ADR-0058) and
    timestamps are unix seconds. ``results_materialized_at`` is the proxy's
    own bookkeeping, not a wire field: the first poll that observes a terminal
    status claims it, so a second poll never downloads the same results again
    (including for a batch that finished with no results).
    """

    __tablename__ = "batch_jobs"

    __table_args__ = (
        Index("ix_batch_jobs_owner_created", "owner", "created_at"),
        Index("ix_batch_jobs_created_at", "created_at"),
        Index("ix_batch_jobs_input_file_id", "input_file_id"),
        Index("ix_batch_jobs_output_file_id", "output_file_id"),
        Index("ix_batch_jobs_error_file_id", "error_file_id"),
    )

    id: Mapped[str] = mapped_column(String(BATCH_ID_MAX_LENGTH), primary_key=True)
    owner: Mapped[str] = mapped_column(String(BATCH_OWNER_MAX_LENGTH), nullable=False)
    #: The user the job bills to, when the caller was authenticated as one (an
    #: API key's owner or a console user). The usage row written at
    #: materialization carries it so a user's own usage view and budget window
    #: include batch spend; ``owner`` alone cannot express it.
    user_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    #: Configured provider name (the operator's label), plus its adapter type —
    #: the type is what decides which dialect reads the upstream back.
    provider: Mapped[str] = mapped_column(String(100), nullable=False)
    provider_type: Mapped[str] = mapped_column(String(50), nullable=False)
    provider_key_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    provider_key_label: Mapped[str | None] = mapped_column(String(100), nullable=True)
    upstream_id: Mapped[str] = mapped_column(String(200), nullable=False, index=True)
    #: The input file the provider stored for this job, when it stores one
    #: (OpenAI), e.g. ``file-abc``. Never exposed to clients; logged at submit so
    #: support can find the upstream artefact.
    upstream_file_id: Mapped[str | None] = mapped_column(String(200), nullable=True)
    #: The model the client asked for, and the upstream model name it maps to.
    model: Mapped[str] = mapped_column(String(300), nullable=False)
    upstream_model: Mapped[str] = mapped_column(String(300), nullable=False)
    endpoint: Mapped[str] = mapped_column(String(100), nullable=False)
    completion_window: Mapped[str] = mapped_column(String(20), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    input_file_id: Mapped[str] = mapped_column(String(BATCH_ID_MAX_LENGTH), nullable=False)
    output_file_id: Mapped[str | None] = mapped_column(String(BATCH_ID_MAX_LENGTH), nullable=True)
    error_file_id: Mapped[str | None] = mapped_column(String(BATCH_ID_MAX_LENGTH), nullable=True)
    request_counts: Mapped[dict[str, int]] = mapped_column(JSON, default=dict)
    #: Client-supplied ``metadata``. The attribute cannot be called ``metadata``:
    #: SQLAlchemy's declarative base already owns that name.
    batch_metadata: Mapped[dict[str, Any]] = mapped_column("metadata", JSON, default=dict)
    #: The batch's custom ids in submission order — the only way to name Gemini's
    #: result entries, which carry no client id.
    custom_ids: Mapped[list[str]] = mapped_column(JSON, default=list)
    errors: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON, nullable=True)
    usage: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    #: When the results pull was claimed (unix seconds). Null on a live job and
    #: on a terminal one whose pull has not been attempted yet; a terminal job
    #: with this set is never fetched from the upstream again.
    results_materialized_at: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[int] = mapped_column(Integer, nullable=False)
    in_progress_at: Mapped[int | None] = mapped_column(Integer, nullable=True)
    finalizing_at: Mapped[int | None] = mapped_column(Integer, nullable=True)
    completed_at: Mapped[int | None] = mapped_column(Integer, nullable=True)
    failed_at: Mapped[int | None] = mapped_column(Integer, nullable=True)
    expired_at: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cancelling_at: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cancelled_at: Mapped[int | None] = mapped_column(Integer, nullable=True)
    expires_at: Mapped[int | None] = mapped_column(Integer, nullable=True)

    def __repr__(self) -> str:
        return f"<BatchJobRecord(id='{self.id}', status='{self.status}')>"
