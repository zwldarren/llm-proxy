"""Server configuration types."""

import ipaddress
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from llm_proxy.config.types.auth import ProxyAuthConfig
from llm_proxy.config.types.console_auth import ConsoleAuthSettings
from llm_proxy.config.types.logging_config import LoggingConfig
from llm_proxy.config.types.web_search import WebSearchConfig

#: How a conversion treats request fields the provider's wire does not declare,
#: and blocks it cannot carry. The vocabulary lives here, in the config layer,
#: and ``serialization/context.py`` aliases it: owning it in the serialization
#: layer would make importing any config type execute that package's
#: ``__init__``, which auto-discovers every provider module.
UnknownFieldsPolicy = Literal["ignore", "passthrough", "error"]
UnsupportedBlockPolicy = Literal["drop", "degrade", "error"]

#: Global request-policy selection values. ``"default"`` means "not configured":
#: the per-adapter default applies (e.g. vLLM/SGLang pass unknown fields
#: through). Any other value is an explicit operator choice.
UnknownFieldsPolicySelection = Literal["default", UnknownFieldsPolicy]

UnsupportedBlockPolicySelection = Literal["default", UnsupportedBlockPolicy]


class CircuitBreakerParams(BaseModel):
    enabled: bool = Field(
        default=True,
        description="Enable circuit breaker to skip failing providers temporarily",
    )
    failure_threshold: int = Field(
        default=5,
        ge=1,
        description="Consecutive failures before a provider is skipped",
    )
    cooldown_seconds: float = Field(
        default=60.0,
        ge=1.0,
        description="Seconds before a skipped provider is probed again",
    )


class SecurityParams(BaseModel):
    """Security / rate-limiting parameters (UI-managed, server_config ``security``);
    hot-reloaded via the config manager, so consumers reading the cached
    ``ProxyConfig`` see changes immediately."""

    models_endpoint_auth_required: bool = Field(
        default=False,
        description=(
            "Require an API key on GET /v1/models. Off by default, so the model list "
            "is public and returns every configured model. When on, requests need a "
            "valid API key and the list is filtered by the key's model allowlist."
        ),
    )
    login_lockout_enabled: bool = Field(
        default=False,
        description=(
            "Lock an account after repeated failed logins (keyed by username). "
            "Off by default: a hard per-account lockout lets anyone who knows the "
            "admin username lock the account out on purpose. Per-IP throttling "
            "(auth.login bucket) and the auth failure delay still apply when off."
        ),
    )
    max_failed_login_attempts: int = Field(
        default=5, ge=1, description="Failed login attempts before account lockout"
    )
    lockout_duration_seconds: int = Field(
        default=900, ge=1, description="Account lockout duration in seconds"
    )
    api_key_lockout_enabled: bool = Field(
        default=False,
        description=(
            "Lock a client IP after repeated failed API key authentications. "
            "Off by default for the same reason login lockout is: the lockout is "
            "keyed by IP, so one client with bad credentials locks out everyone "
            "sharing that address (a NAT gateway, a corporate egress, or every "
            "local test request arriving as 127.0.0.1). The auth failure delay "
            "still applies when off. Turn this on for instances reachable from "
            "untrusted networks."
        ),
    )
    max_failed_api_key_attempts: int = Field(
        default=10, ge=1, description="Failed API key attempts before IP lockout"
    )
    api_key_lockout_duration_seconds: int = Field(
        default=300, ge=1, description="API key lockout duration in seconds"
    )
    auth_failure_delay_ms: int = Field(
        default=100, ge=0, description="Artificial delay on failed authentication (ms)"
    )
    rate_limit_disabled: bool = Field(
        default=False,
        description=(
            "Disable request throttling entirely: the named rate-limit buckets, "
            "the per-key requests/minute caps, both failure lockouts, and the "
            "auth failure delay. Does not touch budget caps or the request body "
            "size limit — those protect spend and memory, not bandwidth. "
            "Dangerous; testing only."
        ),
    )
    redis_rate_limit_fail_closed: bool = Field(
        default=True,
        description="When the Redis rate limiter errors, block the request (true) "
        "or allow it through (false)",
    )
    hsts_enabled: bool = Field(
        default=True, description="Send the Strict-Transport-Security header"
    )
    hsts_max_age: int = Field(default=31536000, ge=0, description="HSTS max-age in seconds")
    max_request_body_size_bytes: int = Field(
        default=64 * 1024 * 1024,
        ge=0,
        description=(
            "Maximum request body size in bytes. 64 MiB leaves headroom for "
            "multimodal and batch payloads (base64 images/audio/PDFs) while "
            "bounding the memory a single request can pin. 0 disables the limit."
        ),
    )
    allowed_hosts: list[str] = Field(
        default_factory=list,
        description=(
            "Hostnames or IPs exempt from the SSRF private-address ban, merged "
            "with HTTP_ALLOWED_HOSTS and hot-reloaded without restarting."
        ),
    )

    @field_validator("allowed_hosts")
    @classmethod
    def _normalize_allowed_hosts(cls, value: list[str]) -> list[str]:
        seen: set[str] = set()
        normalized: list[str] = []
        for item in value:
            host = item.strip().lower().rstrip(".")
            if not host:
                continue
            if "://" in host or "/" in host or any(ch.isspace() for ch in host):
                raise ValueError(
                    f"Invalid allowed host '{item}': enter a bare hostname or IP "
                    "without scheme or path"
                )
            if ":" in host:
                try:
                    ipaddress.ip_address(host)
                except ValueError:
                    raise ValueError(
                        f"Invalid allowed host '{item}': omit the port (use a bare hostname or IP)"
                    ) from None
            if host not in seen:
                seen.add(host)
                normalized.append(host)
        return normalized


class KeepaliveParams(BaseModel):
    """Non-streaming response keepalive (heartbeat) parameters.

    CDNs (Cloudflare free/pro) terminate HTTP requests producing no bytes for
    ~100 seconds (error 524), which long non-streaming requests can exceed.
    Enabled: a response outlasting the grace period commits a 200 early and pads
    with RFC 8259-insignificant whitespace until the real body is ready, so
    errors surfacing afterwards arrive as a 200 + error JSON body.
    ``interval_seconds`` also drives the ": keep-alive" SSE comment heartbeats
    emitted on silent upstream gaps (which SSE parsers ignore by definition).
    Both behaviors are safe without a CDN, so default-enabled; disable here if a
    client cannot tolerate them."""

    enabled: bool = Field(default=True, description="Enable non-streaming keepalive heartbeats")
    grace_seconds: float = Field(
        default=60.0,
        gt=0,
        description="How long to wait for normal completion before switching to "
        "heartbeat mode. Must stay comfortably below the CDN's timeout.",
    )
    interval_seconds: float = Field(
        default=15.0,
        gt=0,
        description="Interval between heartbeat bytes once in heartbeat mode.",
    )


class CorsConfig(BaseModel):
    """Allowed CORS origins (server_config ``cors_origins``); an empty list
    disables CORS (same-origin deployment). Origins are full
    scheme+host(+port), e.g. "https://admin.example.com"."""

    origins: list[str] = Field(
        default_factory=list,
        description="Allowed CORS origins; empty disables CORS",
    )


class RequestPolicyConfig(BaseModel):
    """Global request policy (server_config ``request_policy``); ``"default"`` is
    stored verbatim and resolves to "not configured" at runtime, letting each
    provider apply its own default. Concrete values override every provider."""

    unknown_fields_policy: UnknownFieldsPolicySelection = Field(
        default="default",
        description=(
            "How to handle unknown request fields globally: "
            "'default' (per-provider default), "
            "'ignore' (strip fields silently), "
            "'passthrough' (keep unknown fields in body), "
            "'error' (reject request with validation error)"
        ),
    )
    unsupported_block_policy: UnsupportedBlockPolicySelection = Field(
        default="default",
        description=(
            "How to handle content blocks the provider cannot serialize: "
            "'default' (per-provider default), "
            "'drop' (remove unsupported blocks silently), "
            "'degrade' (convert to a supported fallback representation), "
            "'error' (reject request with validation error)"
        ),
    )


class ResilienceConfig(BaseModel):
    max_retries: int = Field(
        default=3,
        ge=0,
        description=(
            "Same-provider retry attempts for transient errors (rate limit, "
            "timeout, network) and server errors (5xx, 408). Client errors "
            "(401/403/400/422) are not retried in place -- they fall back "
            "directly. Overridable per-model via ModelConfig.max_retries"
        ),
    )
    max_fallback_attempts: int = Field(
        default=10,
        ge=0,
        description="Maximum number of fallback provider switches across all providers",
    )
    circuit_breaker: CircuitBreakerParams = Field(
        default_factory=CircuitBreakerParams,
        description="Circuit breaker configuration for provider fallback",
    )


class ServerParams(BaseModel):
    max_fallback_attempts: int = Field(
        default=10,
        ge=0,
        description="Maximum number of fallback provider switches across all providers",
    )
    max_retries: int = Field(
        default=3,
        ge=0,
        description=(
            "Default retry count per provider; overridable per-model via ModelConfig.max_retries"
        ),
    )
    auth: ProxyAuthConfig = Field(
        default_factory=ProxyAuthConfig,
        description="Authentication configuration",
    )
    console_auth: ConsoleAuthSettings = Field(
        default_factory=ConsoleAuthSettings,
        description=(
            "Console authentication, email delivery and OIDC settings (server_config: console_auth)"
        ),
    )
    logging: LoggingConfig = Field(
        default_factory=LoggingConfig,
        description="Request/response logging configuration",
    )
    web_search: WebSearchConfig | None = Field(
        default=None,
        description="Web search tool configuration for non-Anthropic providers",
    )
    # ``None`` means "not configured": the per-adapter default applies (see
    # ``BaseHttpProvider.DEFAULT_UNKNOWN_FIELDS_POLICY``). A concrete value is an
    # explicit operator choice and overrides every adapter's default.
    unknown_fields_policy: Literal["ignore", "passthrough", "error"] | None = Field(
        default=None,
        description=(
            "How to handle unknown request fields globally: "
            "'ignore' (strip fields silently), "
            "'passthrough' (keep unknown fields in body), "
            "'error' (reject request with validation error). "
            "When unset, each provider's own default applies ('passthrough' "
            "for chat requests, 'ignore' for non-chat union endpoints). "
            "Note: native passthrough requests (client protocol identical to the "
            "upstream's wire format) are forwarded verbatim and bypass this policy."
        ),
    )
    unsupported_block_policy: Literal["drop", "degrade", "error"] | None = Field(
        default=None,
        description=(
            "How to handle content blocks the provider cannot serialize: "
            "'drop' (remove unsupported blocks silently), "
            "'degrade' (convert to a supported fallback representation), "
            "'error' (reject request with validation error). "
            "When unset, each provider's own default applies."
        ),
    )
    circuit_breaker: CircuitBreakerParams = Field(
        default_factory=CircuitBreakerParams,
        description="Circuit breaker configuration for provider fallback",
    )
    security: SecurityParams = Field(
        default_factory=SecurityParams,
        description="Security / rate-limiting parameters (server_config: security)",
    )
    keepalive: KeepaliveParams = Field(
        default_factory=KeepaliveParams,
        description="Non-streaming response keepalive parameters (server_config: keepalive)",
    )
    rate_limits: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Per-bucket rate limit overrides as 'N/period' specs "
            "(server_config: rate_limits). Missing buckets use code defaults."
        ),
    )
    cors_origins: list[str] = Field(
        default_factory=list,
        description=(
            "Allowed CORS origins (server_config: cors_origins). Empty means "
            "CORS is disabled (same-origin deployment). Hot-reloaded."
        ),
    )
