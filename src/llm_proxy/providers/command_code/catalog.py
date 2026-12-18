"""Command Code's ``/models`` endpoint — the per-model wire dialect data.

Each entry's ``supported_endpoints`` lists the chat wires that serve the model
(``/chat/completions``, ``/responses``, ``/messages``); :func:`dialect_for_model`
narrows that set by client protocol, falling back to the most universal wire.
``typesafe/jev`` decision models live on ``/systemone`` and resolve directly.
The public list is cached process-wide per models URL with a TTL and single flight.
"""

import asyncio
import time
from typing import Any

from llm_proxy.observability.logger import get_logger
from llm_proxy.providers.opencode.dialect import Dialect

logger = get_logger(__name__)

#: ``supported_endpoints`` values mapped onto the gateway's dialect vocabulary.
ENDPOINT_DIALECTS: dict[str, Dialect] = {
    "/chat/completions": Dialect.CHAT,
    "/responses": Dialect.RESPONSES,
    "/messages": Dialect.ANTHROPIC,
}

#: Client protocol -> the dialect whose wire the client already speaks.
PROTOCOL_DIALECTS: dict[str, Dialect] = {
    "openai": Dialect.CHAT,
    "openresponses": Dialect.RESPONSES,
    "anthropic": Dialect.ANTHROPIC,
}

#: Fallback order when the client's own protocol is not served by the model.
PREFERENCE: tuple[Dialect, ...] = (Dialect.CHAT, Dialect.RESPONSES, Dialect.ANTHROPIC)

#: Model-id namespace of the System One decision endpoint.
SYSTEMONE_MODEL_PREFIX = "typesafe/"

_POSITIVE_TTL_SECONDS = 6 * 60 * 60
_NEGATIVE_TTL_SECONDS = 5 * 60
_FETCH_TIMEOUT_SECONDS = 10.0

# Process-wide cache keyed by models URL: ``(fetched_at, table)``; ``None`` in the
# table slot marks a failed fetch (negative cache).
_cache: dict[str, tuple[float, dict[str, frozenset[Dialect]] | None]] = {}
_fetch_lock = asyncio.Lock()


def is_systemone_model(model: str | None) -> bool:
    """Whether a model id belongs to the System One decision endpoint."""
    return bool(model) and model.startswith(SYSTEMONE_MODEL_PREFIX)


def parse_models(payload: Any) -> dict[str, frozenset[Dialect]]:
    """Parse the Provider API's model list into per-model dialect sets."""
    if not isinstance(payload, dict):
        raise ValueError("Command Code model list is not a JSON object")
    data = payload.get("data")
    if not isinstance(data, list):
        raise ValueError("Command Code model list has no data array")
    table: dict[str, frozenset[Dialect]] = {}
    for entry in data:
        if not isinstance(entry, dict):
            continue
        model_id = entry.get("id")
        endpoints = entry.get("supported_endpoints")
        if not isinstance(model_id, str) or not model_id.strip():
            continue
        if not isinstance(endpoints, list):
            continue
        dialects = frozenset(
            ENDPOINT_DIALECTS[endpoint]
            for endpoint in endpoints
            if isinstance(endpoint, str) and endpoint in ENDPOINT_DIALECTS
        )
        if dialects:
            table[model_id] = dialects
    if not table:
        raise ValueError("Command Code model list carries no supported endpoints")
    return table


def dialect_for_model(
    table: dict[str, frozenset[Dialect]],
    model: str | None,
    protocol_name: str | None,
) -> Dialect | None:
    """The wire dialect to build for ``model`` on a client ``protocol_name``.

    System One ids resolve to the System One dialect even though they are absent
    from ``/models``. A model not in the table (or without a usable endpoint
    list) is unresolved and returns None rather than guessing Chat.
    """
    if not model:
        return None
    if is_systemone_model(model):
        return Dialect.SYSTEMONE
    supported = table.get(model)
    if not supported:
        return None
    preferred = PROTOCOL_DIALECTS.get(protocol_name or "")
    if preferred is not None and preferred in supported:
        return preferred
    for dialect in PREFERENCE:
        if dialect in supported:
            return dialect
    return None


def _cached(url: str) -> dict[str, frozenset[Dialect]] | None:
    """Return the table when warm, else None (failed fetches stay warm briefly)."""
    entry = _cache.get(url)
    if entry is None:
        return None
    fetched_at, table = entry
    age = time.monotonic() - fetched_at
    if table is None:
        return {} if age <= _NEGATIVE_TTL_SECONDS else None
    return table if age <= _POSITIVE_TTL_SECONDS else None


async def load_catalog(client: Any, *, url: str) -> dict[str, frozenset[Dialect]]:
    """Return the parsed per-model dialect table, fetching through ``client`` once."""
    cached = _cached(url)
    if cached is not None:
        return cached

    async with _fetch_lock:
        cached = _cached(url)
        if cached is not None:
            return cached
        from llm_proxy.http.client import fetch_json

        try:
            payload = await asyncio.wait_for(
                fetch_json(client, url, headers={"Accept": "application/json"}),
                timeout=_FETCH_TIMEOUT_SECONDS,
            )
            table = parse_models(payload)
        except Exception as exc:
            logger.warning(f"Command Code model catalog unavailable: {exc}")
            _cache[url] = (time.monotonic(), None)
            return {}
        _cache[url] = (time.monotonic(), table)
        return table


def peek(url: str) -> dict[str, frozenset[Dialect]]:
    """Return the warm cache without fetching ({} when cold or failed)."""
    return _cached(url) or {}


def reset_cache_for_tests() -> None:
    """Drop the module cache (test isolation; not used in production paths)."""
    _cache.clear()


__all__ = [
    "ENDPOINT_DIALECTS",
    "PREFERENCE",
    "PROTOCOL_DIALECTS",
    "SYSTEMONE_MODEL_PREFIX",
    "dialect_for_model",
    "is_systemone_model",
    "load_catalog",
    "parse_models",
    "peek",
    "reset_cache_for_tests",
]
