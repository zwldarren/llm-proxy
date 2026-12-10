"""Global application settings backed by pydantic-settings.

All startup-time configuration is centralized here. Environment variables,
``.env`` files, and defaults are unified into a single typed hierarchy.
Dynamic runtime configuration (providers, models, server config from DB)
continues to live in ``DatabaseConfigManager``.
"""

import os
import threading
from typing import TYPE_CHECKING, Any, Literal

from dotenv import load_dotenv
from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()

if TYPE_CHECKING:
    from .types import LoggingConfig, ProxyAuthConfig, RedisConfig


class AuthSettings(BaseSettings):
    """Authentication-related environment variables.

    Authentication is always enabled, so there is no toggle; the only env var
    kept is ``JWT_SECRET``, an explicit override whose value (>= 32 characters)
    wins over the database-persisted secret. Admin credentials and API keys are
    managed from the admin UI."""

    model_config = SettingsConfigDict(env_prefix="", extra="ignore")

    jwt_secret: SecretStr | None = Field(default=None, alias="JWT_SECRET")


class LoggingSettings(BaseSettings):
    """Request/response logging environment variables.

    Only ``LOG_LEVEL`` stays an env var: the logging pipeline is built at
    startup, before the database is available. All behavioral fields (masking,
    sampling, retention, sensitive keys) are UI-managed in the ``logging``
    server_config key (see ``load_logging_config``)."""

    model_config = SettingsConfigDict(env_prefix="LOG_", extra="forbid")

    level: str = "INFO"


class RedisSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="REDIS_", extra="forbid")

    enabled: bool = False
    url: str = "redis://localhost:6379"
    pool_size: int = Field(default=10, ge=1)
    timeout: float = Field(default=5.0, gt=0)
    rate_limit_enabled: bool = False
    rate_limit_prefix: str = "rate_limit:"
    cache_enabled: bool = False
    cache_prefix: str = "cache:"
    cache_ttl_provider_config: int = Field(default=300, ge=0)
    cache_ttl_model_mapping: int = Field(default=300, ge=0)
    logging_enabled: bool = False
    logging_prefix: str = "logs:"
    logging_ttl_days: int = Field(default=30, ge=0)
    logging_batch_size: int = Field(default=50, ge=1)
    logging_flush_interval_ms: int = Field(default=250, ge=1)


class DBSettings(BaseSettings):
    # env_ignore_empty: an exported-but-empty DB_* var (e.g. a compose overlay
    # passing ``DB_POOL_SIZE=${X:-}``) means "unset", not "0".
    model_config = SettingsConfigDict(env_prefix="", extra="forbid", env_ignore_empty=True)

    database_url: str | None = Field(default=None, alias="DATABASE_URL")
    db_path: str | None = Field(default=None, alias="LLM_PROXY_DB_PATH")
    pool_size: int | None = Field(default=None, alias="DB_POOL_SIZE", ge=1)
    max_overflow: int | None = Field(default=None, alias="DB_MAX_OVERFLOW", ge=0)
    pool_recycle_seconds: int = Field(default=3600, alias="DB_POOL_RECYCLE_SECONDS", ge=60)
    pool_timeout_seconds: int = Field(default=30, alias="DB_POOL_TIMEOUT_SECONDS", ge=1)


#: Environment variables that, when set, mean an outbound proxy is in use.
#: Kept at module scope so the Pydantic settings model does not treat it as a field.
_PROXY_ENV_VARS: tuple[str, ...] = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)


class HTTPSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="HTTP_", extra="forbid")

    max_connections: int = Field(default=200, alias="HTTP_MAX_CONNECTIONS", ge=1)
    max_keepalive: int = Field(
        default=200,
        alias="HTTP_MAX_KEEPALIVE",
        ge=0,
    )
    disable_http2: bool = Field(default=True, alias="HTTP_DISABLE_HTTP2")
    # Outbound HTTP backend. "auto" (default) picks aiohttp unless an outbound
    # proxy is configured; "httpx2"/"aiohttp" force one. aiohttp (see
    # llm_proxy.http.aiohttp_backend) is faster on the gateway hot path but does
    # not honour HTTP_PROXY/HTTPS_PROXY, so "auto" falls back to httpx2 when a
    # proxy is set.
    client_backend: Literal["auto", "httpx2", "aiohttp"] = Field(
        default="auto", alias="HTTP_CLIENT_BACKEND"
    )
    # Comma-separated hostnames/IPs exempt from the SSRF private-address ban,
    # for self-hosted providers on private networks (Ollama/vLLM on a LAN host).
    # Off by default: every entry weakens SSRF protection, so list only what
    # you control.
    allowed_hosts: str = Field(default="", alias="HTTP_ALLOWED_HOSTS")
    # Largest body a client-supplied image URL may make the proxy buffer: 20 MiB
    # is the per-image ceiling of the largest mainstream vision APIs, so the cap
    # never cuts a picture an upstream would have accepted. Enforced while
    # streaming, so an oversized download costs a rejected request.
    max_download_bytes: int = Field(default=20 * 1024 * 1024, alias="HTTP_MAX_DOWNLOAD_BYTES", ge=1)
    # Largest upstream response the proxy will buffer. Buffered provider calls
    # are read through the streaming API and measured on the way in, so a broken
    # or hostile endpoint cannot exhaust worker memory; a failed read answers
    # 502. 64 MiB leaves room for a base64 image response.
    max_response_bytes: int = Field(default=64 * 1024 * 1024, alias="HTTP_MAX_RESPONSE_BYTES", ge=1)
    # Total inlined media one request may retain across all its URLs: the same
    # figure as the request body (64 MiB default), so a request cannot grow by
    # inlining pictures far beyond the body it arrived as. Enforced in
    # llm_proxy.http.media.RequestDownloads.
    max_request_download_bytes: int = Field(
        default=64 * 1024 * 1024, alias="HTTP_MAX_REQUEST_DOWNLOAD_BYTES", ge=1
    )

    def effective_client_backend(self) -> Literal["httpx2", "aiohttp"]:
        """The backend in use, applying the ``auto`` policy: aiohttp unless an
        outbound proxy variable is set, when httpx2 (which honours them) is
        kept."""
        if self.client_backend != "auto":
            return self.client_backend
        if any(os.environ.get(var) for var in _PROXY_ENV_VARS):
            return "httpx2"
        return "aiohttp"


# Networks trusted to set forwarded headers (X-Forwarded-For / X-Real-IP).
# By default the common private ranges plus loopback and link-local are trusted,
# mirroring mature reverse-proxy-aware servers, so the typical Docker/traefik
# same-host deployment resolves the real client IP out of the box and public
# peers are never trusted (IP spoofing cannot poison rate-limiting or lockout
# attribution). Set ``TRUSTED_PROXIES=`` (empty) to trust nobody, suitable for
# direct public exposure.
DEFAULT_TRUSTED_PROXIES: list[str] = [
    "10.0.0.0/8",
    "172.16.0.0/12",
    "192.168.0.0/16",
    "127.0.0.0/8",
    "169.254.0.0/16",
    "::1/128",
    "fc00::/7",
    "fe80::/10",
]


class SecuritySettings(BaseSettings):
    """Security environment variables.

    Only ``TRUSTED_PROXIES`` is an env var: it feeds uvicorn's
    ``forwarded_allow_ips`` startup parameter and cannot be hot-reloaded. All
    other security / rate-limiting parameters are UI-managed via the
    ``security`` server_config key (``SecurityParams``)."""

    model_config = SettingsConfigDict(env_prefix="", extra="forbid")

    trusted_proxies: list[str] = Field(
        default_factory=lambda: list(DEFAULT_TRUSTED_PROXIES),
        alias="TRUSTED_PROXIES",
    )

    @field_validator("trusted_proxies", mode="before")
    @classmethod
    def _parse_trusted_proxies(cls, v: Any) -> list[str]:
        if v is None or v == "":
            return []
        if isinstance(v, list):
            return [str(item).strip() for item in v if str(item).strip()]
        if isinstance(v, str):
            return [item.strip() for item in v.split(",") if item.strip()]
        return [str(v).strip()]

    @field_validator("trusted_proxies")
    @classmethod
    def _validate_trusted_proxies(cls, v: list[str]) -> list[str]:
        import ipaddress

        errors: list[str] = []
        for item in v:
            try:
                ipaddress.ip_network(item, strict=False)
            except ValueError as exc:
                errors.append(f"{item}: {exc}")
        if errors:
            raise ValueError(f"Invalid TRUSTED_PROXIES entries: {', '.join(errors)}")
        return v


class BatchWriterSettings(BaseSettings):
    """Base for the background batch writers; subclasses declare their own
    ``env_prefix`` via ``model_config``."""

    model_config = SettingsConfigDict(extra="forbid")

    queue_size: int = Field(default=2000, ge=1)
    batch_size: int = Field(default=100, ge=1)
    flush_interval_ms: int = Field(default=500, ge=1)


class LogBatchWriterSettings(BatchWriterSettings):
    model_config = SettingsConfigDict(env_prefix="LOG_WRITE_", extra="forbid")


class UsageBatchWriterSettings(BatchWriterSettings):
    model_config = SettingsConfigDict(env_prefix="USAGE_WRITE_", extra="forbid")
    batch_size: int = Field(default=200, ge=1)  # usage batches are larger


class UvicornSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="")

    timeout_keepalive: int = Field(default=600, alias="UVICORN_TIMEOUT_KEEPALIVE")
    # Unset = auto: the CPU budget (capped at 16) on PostgreSQL, 1 on SQLite.
    # See llm_proxy.cli.workers.resolve_workers for the precedence rules.
    workers: int | None = Field(default=None, alias="UVICORN_WORKERS", ge=1)


class UpdateCheckSettings(BaseSettings):
    """GitHub-based update-check environment variables.

    When enabled, ``GET /api/system/info`` compares the running version against
    the repository's highest tag (cached in memory); disabled, the server never
    calls out to GitHub."""

    model_config = SettingsConfigDict(env_prefix="UPDATE_CHECK__", extra="forbid")

    enabled: bool = True


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    auth: AuthSettings = Field(default_factory=AuthSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)
    redis: RedisSettings = Field(default_factory=RedisSettings)
    db: DBSettings = Field(default_factory=DBSettings)
    http: HTTPSettings = Field(default_factory=HTTPSettings)
    security: SecuritySettings = Field(default_factory=SecuritySettings)
    log_batch: LogBatchWriterSettings = Field(default_factory=LogBatchWriterSettings)
    usage_batch: UsageBatchWriterSettings = Field(default_factory=UsageBatchWriterSettings)
    uvicorn: UvicornSettings = Field(default_factory=UvicornSettings)
    update_check: UpdateCheckSettings = Field(default_factory=UpdateCheckSettings)

    encryption_key: SecretStr | None = Field(default=None, alias="ENCRYPTION_KEY")


_settings: Settings | None = None
_settings_lock = threading.Lock()


def get_settings() -> Settings:
    """Get or create the global ``Settings`` singleton (thread-safe)."""
    global _settings
    if _settings is None:
        with _settings_lock:
            if _settings is None:
                _settings = Settings()
    return _settings


def get_auth_config() -> ProxyAuthConfig:
    """Validated authentication configuration; raises ``ConfigurationError``
    when required fields are missing or invalid."""
    from .manager import load_auth_config

    return load_auth_config()


def get_logging_config(
    overrides: dict[str, str | int | float | bool] | None = None,
) -> LoggingConfig:
    from .manager import load_logging_config

    return load_logging_config(overrides)


def get_redis_config() -> RedisConfig:
    from .manager import load_redis_config

    return load_redis_config()


def set_settings(s: Settings) -> None:
    """Replace the global ``Settings`` singleton (useful in tests)."""
    global _settings
    with _settings_lock:
        _settings = s


def reset_settings() -> None:
    """Clear the global ``Settings`` singleton so it re-reads on next call."""
    global _settings
    with _settings_lock:
        _settings = None
