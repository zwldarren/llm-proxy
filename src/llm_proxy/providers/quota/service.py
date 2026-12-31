"""Fetch and cache provider subscription quota / balance snapshots."""

import hashlib
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from llm_proxy.database.repositories.provider_oauth import ProviderOAuthCredentialRepository
from llm_proxy.models.provider_quota import ProviderQuotaRead
from llm_proxy.observability.logger import get_logger
from llm_proxy.providers.openai_chatgpt.oauth import has_plan_usage_scope
from llm_proxy.providers.quota import cache as quota_cache
from llm_proxy.providers.quota import fetchers, openai_quota
from llm_proxy.providers.quota.cache import ProviderQuotaCache
from llm_proxy.providers.quota.codex_companion import (
    CompanionAuthError,
    load_companion_credentials,
)
from llm_proxy.providers.quota.results import (
    OPENAI_COMPANION_REQUIRED_MESSAGE,
    SUPPORTED_QUOTA_TYPES,
    QuotaSubject,
    quota_result,
)

logger = get_logger(__name__)

type ApiKeyQuotaFetcher = Callable[..., Awaitable[ProviderQuotaRead]]

_API_KEY_FETCHERS: frozendict[str, ApiKeyQuotaFetcher] = frozendict(
    {
        "opencode-go": fetchers.fetch_opencode_go,
        "command-code": fetchers.fetch_command_code,
        "kimi-code": fetchers.fetch_kimi_code,
        "deepseek": fetchers.fetch_deepseek,
        "ollama-cloud": fetchers.fetch_ollama_cloud,
        "openrouter": fetchers.fetch_openrouter,
    }
)

#: Failures eligible for last-good fallback. An auth failure, a missing
#: subscription or a companion mismatch must surface instead of hiding behind data.
_TRANSIENT_CODES: frozenset[str] = frozenset({"upstream_error", "upstream_timeout"})


@dataclass(slots=True)
class _Preflight:
    """Credential fingerprint plus any result that needs no upstream call."""

    fingerprint: str = ""
    immediate: ProviderQuotaRead | None = None
    siwc_client_id: str = ""


async def _openai_preflight(subject: QuotaSubject, session: AsyncSession) -> _Preflight:
    cred = await ProviderOAuthCredentialRepository(session).get_by_provider_name(
        subject.name, decrypt=False
    )
    try:
        companion = await load_companion_credentials(session, subject.provider_id)
    except CompanionAuthError as exc:
        return _Preflight(
            immediate=quota_result(
                subject,
                status="error",
                code="companion_auth_failed",
                message=str(exc),
                companion_linked=True,
            )
        )
    companion_linked = companion is not None
    if cred is None or not has_plan_usage_scope(getattr(cred, "scope", None)):
        return _Preflight(
            immediate=quota_result(
                subject,
                status="not_configured",
                code="oauth_not_connected",
                kind="none",
                message="Connect Sign in with ChatGPT for this provider to read its quota.",
                companion_linked=companion_linked,
            )
        )
    if companion is None or not companion.access_token:
        return _Preflight(
            immediate=quota_result(
                subject,
                status="web_only",
                code="companion_required",
                kind="none",
                message=OPENAI_COMPANION_REQUIRED_MESSAGE,
                companion_linked=False,
            )
        )
    token_digest = hashlib.sha256(companion.access_token.encode()).hexdigest()
    raw = f"siwc:{cred.client_id}|companion:{companion.account_id or ''}|token:{token_digest}"
    return _Preflight(
        fingerprint=hashlib.sha256(raw.encode()).hexdigest(),
        siwc_client_id=str(cred.client_id or ""),
    )


def _api_key_preflight(subject: QuotaSubject) -> _Preflight:
    if not subject.api_keys:
        return _Preflight(
            immediate=quota_result(
                subject,
                status="not_configured",
                code="api_key_missing",
                message=f"Provider '{subject.name}' has no enabled API key.",
            )
        )
    raw = "api_keys:" + "\n".join(subject.api_keys)
    return _Preflight(fingerprint=hashlib.sha256(raw.encode()).hexdigest())


async def _preflight(subject: QuotaSubject, session: AsyncSession) -> _Preflight:
    if subject.provider_type == "openai-chatgpt":
        return await _openai_preflight(subject, session)
    return _api_key_preflight(subject)


async def _run_fetch(
    subject: QuotaSubject,
    *,
    session: AsyncSession,
    http_client: Any,
    preflight: _Preflight,
) -> ProviderQuotaRead:
    api_key_fetcher = _API_KEY_FETCHERS.get(subject.provider_type)
    if api_key_fetcher is not None:
        return await api_key_fetcher(subject, http_client=http_client)
    return await openai_quota.fetch_openai_chatgpt(
        subject,
        session=session,
        http_client=http_client,
        siwc_client_id=preflight.siwc_client_id,
    )


def _finish(
    cache: ProviderQuotaCache,
    provider_name: str,
    fingerprint: str,
    result: ProviderQuotaRead,
) -> ProviderQuotaRead:
    """Cache ``result``, falling back to the last good snapshot on a transient failure."""
    if result.code in _TRANSIENT_CODES and not quota_cache.is_success(result):
        last_good = cache.get_last_good(provider_name, fingerprint)
        if last_good is not None:
            stale = last_good.model_copy(
                update={
                    "status": "partial",
                    "code": "stale_cache",
                    "message": "Showing the last known quota; the latest refresh failed.",
                    "supported": True,
                    "cached": True,
                    "stale": True,
                }
            )
            cache.store(provider_name, fingerprint, stale, ttl=quota_cache.FAILURE_TTL_SECONDS)
            return stale
    cache.store(provider_name, fingerprint, result, ttl=quota_cache.ttl_for(result))
    return result


async def get_provider_quota(
    subject: QuotaSubject,
    *,
    session: AsyncSession,
    http_client: Any,
    cache: ProviderQuotaCache | None = None,
    force: bool = False,
) -> ProviderQuotaRead:
    """Return one provider's quota snapshot, served from cache while fresh.

    ``force`` skips the TTL read but joins a fetch already in flight for the same
    provider. Upstream and credential failures come back as structured non-``ok``
    results; only transient ones fall back to the last good snapshot.
    """
    if subject.provider_type not in SUPPORTED_QUOTA_TYPES:
        return quota_result(
            subject,
            status="unavailable",
            code="unsupported_provider",
            message=f"Quota reads are not supported for provider type '{subject.provider_type}'.",
            kind="none",
        )

    preflight = await _preflight(subject, session)
    if preflight.immediate is not None:
        return preflight.immediate

    async def _execute() -> ProviderQuotaRead:
        try:
            return await _run_fetch(
                subject, session=session, http_client=http_client, preflight=preflight
            )
        except Exception:
            logger.warning(f"Provider quota fetch failed for '{subject.name}'", exc_info=True)
            return quota_result(
                subject,
                status="error",
                code="upstream_error",
                message="Unexpected error while reading provider quota.",
            )

    if cache is None:
        return await _execute()

    fingerprint = preflight.fingerprint
    if not force:
        hit = cache.get(subject.name, fingerprint)
        if hit is not None:
            return hit

    started_at = time.time()
    async with cache.lock(subject.name):
        if not force:
            hit = cache.get(subject.name, fingerprint)
            if hit is not None:
                return hit
        else:
            joined = cache.get_joined(subject.name, fingerprint, started_at)
            if joined is not None:
                return joined
        result = await _execute()
        return _finish(cache, subject.name, fingerprint, result)


__all__ = ["get_provider_quota"]
