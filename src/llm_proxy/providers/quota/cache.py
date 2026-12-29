"""Process-local TTL cache and single-flight locks for provider quota reads.

Entries are keyed by ``(provider_name, credential_fingerprint)``: the fingerprint is
a sha256 digest of the credential material, so switching a provider's API key or
companion login never shows another account's cached quota.
"""

import asyncio
import time

from llm_proxy.models.provider_quota import ProviderQuotaRead
from llm_proxy.providers.quota.util import LoopLockMap

SUCCESS_TTL_SECONDS = 60.0
FAILURE_TTL_SECONDS = 15.0
LAST_GOOD_MAX_AGE_SECONDS = 6 * 3600.0


def is_success(result: ProviderQuotaRead) -> bool:
    return result.status in {"ok", "partial"} and result.supported


def ttl_for(result: ProviderQuotaRead) -> float:
    """How long a result may be served without a new upstream fetch."""
    return SUCCESS_TTL_SECONDS if is_success(result) else FAILURE_TTL_SECONDS


class _Entry:
    __slots__ = ("expires_at", "result", "stored_at")

    def __init__(self, result: ProviderQuotaRead, stored_at: float, expires_at: float) -> None:
        self.result = result
        self.stored_at = stored_at
        self.expires_at = expires_at


class _LastGood:
    __slots__ = ("result", "stored_at")

    def __init__(self, result: ProviderQuotaRead, stored_at: float) -> None:
        self.result = result
        self.stored_at = stored_at


class ProviderQuotaCache:
    """Freshness cache, six-hour last-good fallback and per-provider fetch locks."""

    def __init__(self) -> None:
        self._entries: dict[tuple[str, str], _Entry] = {}
        self._last_good: dict[tuple[str, str], _LastGood] = {}
        self._locks: LoopLockMap[str] = LoopLockMap()

    def get(
        self, provider_name: str, fingerprint: str, *, now: float | None = None
    ) -> ProviderQuotaRead | None:
        """The cached snapshot when still fresh, marked ``cached``; else ``None``."""
        current = time.time() if now is None else now
        entry = self._entries.get((provider_name, fingerprint))
        if entry is None or entry.expires_at <= current:
            return None
        return entry.result.model_copy(update={"cached": True})

    def get_joined(
        self, provider_name: str, fingerprint: str, since: float
    ) -> ProviderQuotaRead | None:
        """A snapshot stored after ``since``, i.e. one an in-flight fetch just produced.

        A ``force`` refresh waits on the per-provider lock; when the fetch it waited
        for finished while it queued, that snapshot is its result instead of a second
        upstream call.
        """
        entry = self._entries.get((provider_name, fingerprint))
        if entry is None or entry.stored_at < since:
            return None
        return entry.result.model_copy(update={"cached": True})

    def store(
        self,
        provider_name: str,
        fingerprint: str,
        result: ProviderQuotaRead,
        *,
        ttl: float,
        now: float | None = None,
    ) -> None:
        """Cache ``result`` for ``ttl`` seconds; successes also become last-good."""
        current = time.time() if now is None else now
        self._entries[(provider_name, fingerprint)] = _Entry(result, current, current + ttl)
        if is_success(result) and not result.stale:
            self._last_good[(provider_name, fingerprint)] = _LastGood(result, current)
        # A rotated credential abandons the previous fingerprint's data for this
        # provider instead of letting dead entries accumulate.
        self._prune_other_fingerprints(provider_name, fingerprint)

    def get_last_good(
        self, provider_name: str, fingerprint: str, *, now: float | None = None
    ) -> ProviderQuotaRead | None:
        """The last successful snapshot for this credential, up to six hours old."""
        current = time.time() if now is None else now
        entry = self._last_good.get((provider_name, fingerprint))
        if entry is None or current - entry.stored_at > LAST_GOOD_MAX_AGE_SECONDS:
            return None
        return entry.result

    def invalidate(self, provider_name: str) -> None:
        """Drop every cached snapshot and last-good entry for one provider."""
        for store in (self._entries, self._last_good):
            for key in [k for k in store if k[0] == provider_name]:
                store.pop(key, None)

    def clear(self) -> None:
        """Drop all cached data and reset the per-provider locks."""
        self._entries.clear()
        self._last_good.clear()
        self._locks.clear()

    def lock(self, provider_name: str) -> asyncio.Lock:
        """The single-flight lock for ``provider_name``."""
        return self._locks.get(provider_name)

    def _prune_other_fingerprints(self, provider_name: str, fingerprint: str) -> None:
        for store in (self._entries, self._last_good):
            for key in [k for k in store if k[0] == provider_name and k[1] != fingerprint]:
                store.pop(key, None)


__all__ = [
    "FAILURE_TTL_SECONDS",
    "LAST_GOOD_MAX_AGE_SECONDS",
    "SUCCESS_TTL_SECONDS",
    "ProviderQuotaCache",
    "is_success",
    "ttl_for",
]
