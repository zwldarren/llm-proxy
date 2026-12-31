"""Parsing helpers shared by the provider quota fetchers.

Every helper tolerates malformed upstream input and returns ``None`` instead of
raising, because a single odd field must not turn an operator's quota panel into
an error page.
"""

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

import httpx2

JsonFetchError = Literal["timeout", "network", "invalid_json"]

# Values above this are epoch milliseconds; epoch seconds stay below it until 2286.
_EPOCH_MS_THRESHOLD = 10_000_000_000

#: Window ids in display order; unknown ids sort after the known ones.
WINDOW_ORDER: frozendict[str, int] = frozendict(
    {"session": 0, "five_hour": 1, "weekly": 2, "monthly": 3, "key_limit": 4, "total_quota": 5}
)


def coerce_float(value: Any) -> float | None:
    """Numeric value from a number or numeric string; bools are not numbers here."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            return None
    return None


def clamp_percent(value: float | None) -> float | None:
    """Clamp a percentage into 0..100, rounded to two decimals."""
    if value is None:
        return None
    return round(min(100.0, max(0.0, value)), 2)


def remaining_percent(used_percent: float | None) -> float | None:
    """The complement of ``used_percent``, clamped the same way."""
    if used_percent is None:
        return None
    return clamp_percent(100.0 - used_percent)


def normalize_reset_time(value: Any) -> str | None:
    """Normalize epoch seconds, epoch ms, numeric strings or ISO text to UTC ISO 8601."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        seconds = float(value)
        if seconds > _EPOCH_MS_THRESHOLD:
            seconds /= 1000.0
        try:
            return datetime.fromtimestamp(seconds, tz=UTC).isoformat()
        except OverflowError, OSError, ValueError:
            return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        numeric = coerce_float(text)
        if numeric is not None:
            return normalize_reset_time(numeric)
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC).isoformat()
    return None


def humanize_seconds(seconds: int) -> str:
    """Compact duration label for an unlabelled quota window (e.g. ``5h``, ``30d``)."""
    if seconds <= 0:
        return "Window"
    if seconds % 86400 == 0:
        return f"{seconds // 86400}d"
    if seconds % 3600 == 0:
        return f"{seconds // 3600}h"
    if seconds % 60 == 0:
        return f"{seconds // 60}m"
    return f"{seconds}s"


def window_sort_key(window_id: str) -> tuple[int, str]:
    """Sort key placing session, 5h, weekly, monthly, key_limit windows in that order."""
    return (WINDOW_ORDER.get(window_id, len(WINDOW_ORDER)), window_id)


class LoopLockMap[K]:
    """Per-key ``asyncio.Lock`` map that resets when the running event loop changes."""

    __slots__ = ("_loop", "_locks")

    def __init__(self) -> None:
        self._locks: dict[K, asyncio.Lock] = {}
        self._loop: asyncio.AbstractEventLoop | None = None

    def get(self, key: K) -> asyncio.Lock:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is not self._loop:
            self._locks.clear()
            self._loop = loop
        lock = self._locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[key] = lock
        return lock

    def clear(self) -> None:
        self._locks.clear()
        self._loop = None


@dataclass(slots=True)
class JsonResponse:
    """Outcome of one GET JSON call; transport and payload faults never raise."""

    status: int = 0
    payload: Any = None
    error: JsonFetchError | None = None


async def fetch_json(
    http_client: Any,
    url: str,
    *,
    headers: dict[str, str],
    timeout: float = 15.0,
) -> JsonResponse:
    """GET ``url`` with redirects off and decode its JSON body defensively."""
    if http_client is None:
        return JsonResponse(error="network")
    try:
        # ``allow_redirects`` is the httpx2 spelling the pooled session translates.
        response = await http_client.get(
            url, headers=headers, timeout=timeout, allow_redirects=False
        )
    except httpx2.TimeoutException:
        return JsonResponse(error="timeout")
    except httpx2.HTTPError, TimeoutError, OSError:
        return JsonResponse(error="network")
    status = int(getattr(response, "status_code", 0) or 0)
    if status <= 0:
        return JsonResponse(error="network")
    if status >= 400:
        return JsonResponse(status=status)
    try:
        payload = response.json()
    except Exception:
        return JsonResponse(status=status, error="invalid_json")
    return JsonResponse(status=status, payload=payload)


__all__ = [
    "JsonFetchError",
    "JsonResponse",
    "LoopLockMap",
    "WINDOW_ORDER",
    "clamp_percent",
    "coerce_float",
    "fetch_json",
    "humanize_seconds",
    "normalize_reset_time",
    "remaining_percent",
    "window_sort_key",
]
