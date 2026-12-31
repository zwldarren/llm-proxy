"""Provider descriptors and result builders shared by the quota fetchers."""

from dataclasses import dataclass
from datetime import UTC, datetime

from llm_proxy.models.provider_quota import (
    ProviderBalanceItem,
    ProviderQuotaRead,
    ProviderQuotaWindow,
    QuotaCode,
    QuotaKind,
    QuotaStatus,
)
from llm_proxy.providers.quota.util import JsonResponse


@dataclass(frozen=True, slots=True)
class QuotaProviderSpec:
    kind: QuotaKind
    management_url: str


#: Provider types whose quota or balance this proxy can read.
QUOTA_PROVIDERS: frozendict[str, QuotaProviderSpec] = frozendict(
    {
        "opencode-go": QuotaProviderSpec(kind="subscription", management_url="https://opencode.ai"),
        "command-code": QuotaProviderSpec(kind="mixed", management_url="https://commandcode.ai"),
        "kimi-code": QuotaProviderSpec(
            kind="subscription", management_url="https://www.kimi.com/coding"
        ),
        "deepseek": QuotaProviderSpec(
            kind="balance", management_url="https://platform.deepseek.com/usage"
        ),
        "openrouter": QuotaProviderSpec(
            kind="mixed", management_url="https://openrouter.ai/settings/credits"
        ),
        "ollama-cloud": QuotaProviderSpec(
            kind="mixed", management_url="https://ollama.com/settings"
        ),
        "openai-chatgpt": QuotaProviderSpec(
            kind="mixed", management_url="https://chatgpt.com/settings/usage"
        ),
    }
)

SUPPORTED_QUOTA_TYPES: frozenset[str] = frozenset(QUOTA_PROVIDERS)

OPENAI_COMPANION_REQUIRED_MESSAGE = (
    "OpenAI does not expose quota APIs to Sign in with ChatGPT tokens. View usage on ChatGPT, "
    "or connect a Codex login on the same ChatGPT account to read plan limits here."
)


@dataclass(frozen=True, slots=True)
class QuotaSubject:
    """What a quota fetch needs to know about one configured provider."""

    name: str
    provider_type: str
    base_url: str | None = None
    provider_id: int = 0
    api_keys: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "provider_type", (self.provider_type or "").strip().lower())

    @property
    def kind(self) -> QuotaKind:
        spec = QUOTA_PROVIDERS.get(self.provider_type)
        return spec.kind if spec is not None else "none"

    @property
    def management_url(self) -> str | None:
        spec = QUOTA_PROVIDERS.get(self.provider_type)
        return spec.management_url if spec is not None else None


def quota_result(
    subject: QuotaSubject,
    *,
    status: QuotaStatus,
    supported: bool = False,
    code: QuotaCode | None = None,
    message: str | None = None,
    kind: QuotaKind | None = None,
    plan_name: str | None = None,
    available: bool | None = None,
    windows: list[ProviderQuotaWindow] | None = None,
    balances: list[ProviderBalanceItem] | None = None,
    management_url: str | None = None,
    companion_linked: bool = False,
) -> ProviderQuotaRead:
    """Build a quota result, defaulting kind and management URL from the provider type."""
    return ProviderQuotaRead(
        provider_name=subject.name,
        provider_type=subject.provider_type,
        supported=supported,
        kind=kind if kind is not None else subject.kind,
        status=status,
        code=code,
        message=message,
        plan_name=plan_name,
        available=available,
        windows=windows or [],
        balances=balances or [],
        management_url=management_url if management_url is not None else subject.management_url,
        companion_linked=companion_linked,
        fetched_at=datetime.now(UTC),
    )


def transport_error_result(
    subject: QuotaSubject,
    response: JsonResponse,
    *,
    kind: QuotaKind | None = None,
    companion_linked: bool = False,
) -> ProviderQuotaRead:
    """Result for a timeout or transport fault; its code is eligible for stale fallback."""
    if response.error == "timeout":
        return quota_result(
            subject,
            status="error",
            code="upstream_timeout",
            message="The provider quota endpoint timed out.",
            kind=kind,
            companion_linked=companion_linked,
        )
    return quota_result(
        subject,
        status="error",
        code="upstream_error",
        message="Could not reach the provider quota endpoint.",
        kind=kind,
        companion_linked=companion_linked,
    )


def http_error_result(
    subject: QuotaSubject,
    status_code: int,
    *,
    kind: QuotaKind | None = None,
    companion_linked: bool = False,
) -> ProviderQuotaRead:
    """Result for a non-2xx upstream answer; 401/403 read as an auth failure."""
    status = int(status_code or 0)
    if status in {401, 403}:
        return quota_result(
            subject,
            status="error",
            code="upstream_auth_failed",
            message=f"The provider rejected the credential (HTTP {status}).",
            kind=kind,
            companion_linked=companion_linked,
        )
    return quota_result(
        subject,
        status="error",
        code="upstream_error",
        message=f"The provider quota endpoint returned HTTP {status or 'an unknown status'}.",
        kind=kind,
        companion_linked=companion_linked,
    )


__all__ = [
    "OPENAI_COMPANION_REQUIRED_MESSAGE",
    "QUOTA_PROVIDERS",
    "SUPPORTED_QUOTA_TYPES",
    "QuotaProviderSpec",
    "QuotaSubject",
    "http_error_result",
    "quota_result",
    "transport_error_result",
]
