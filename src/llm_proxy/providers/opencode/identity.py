"""The client-identity headers the OpenCode edge expects from a coding agent.

Beyond authentication the edge identifies the caller: ``User-Agent``,
``x-opencode-client``, ``x-opencode-project``, a conversation-scoped
``x-opencode-session`` and a per-request ``x-opencode-request``. Free-tier models
answer ``403 FreeTierError`` when the identity set is missing, and the Zen edge also
rejects default-library User-Agents, so Zen keeps the CLI's ``opencode/<version>``
stamp while Go identifies the proxy itself (``llm-proxy/<version>``) as the Go docs
ask. ``custom_headers`` overrides any of it.

The ids replicate the CLI's snowflake shape (12 hex timestamp chars plus 20 base-62
random chars): sessions are minted descending from a timestamp three seconds in the
past, requests ascending from now. The session id is resolved per conversation by
:mod:`llm_proxy.providers.opencode.session`; the random mint here is only the
last-resort fallback.
"""

import hashlib
import secrets
import string
import threading
import time

from llm_proxy.version import get_version

#: The opencode CLI's own User-Agent shape, pinned to a known-good release. The Zen
#: edge checks the ``opencode/`` prefix, not an exact version; ``custom_headers``
#: overrides it.
OPENCODE_USER_AGENT = "opencode/1.18.31 ai-sdk/provider-utils/4.0.40 runtime/bun/1.3.14"

#: Static identity values the CLI sends on every request.
CLIENT_ID_HEADERS: dict[str, str] = {
    "User-Agent": OPENCODE_USER_AGENT,
    "x-opencode-client": "cli",
    "x-opencode-project": "global",
}

_ID_CHARS = string.digits + string.ascii_uppercase + string.ascii_lowercase
_ID_RANDOM_LENGTH = 14
_TIME_HEX_LENGTH = 12  # the low 48 bits of the 64-bit slot, hex-encoded
_TIME_MASK = (1 << 48) - 1
_COUNTER_BITS = 12  # the per-millisecond counter occupies the low 12 bits
_COUNTER_MASK = (1 << _COUNTER_BITS) - 1
_SESSION_LAG_MS = 3000  # sessions are minted from a timestamp slightly in the past

_counter = 0
_last_timestamp = 0
_counter_lock = threading.Lock()


def _next_timestamp_slot(timestamp_ms: int) -> int:
    """Advance the per-millisecond counter shared by both id flavors."""
    global _counter, _last_timestamp
    with _counter_lock:
        if timestamp_ms != _last_timestamp:
            _last_timestamp = timestamp_ms
            _counter = 0
        _counter += 1
        return ((timestamp_ms << _COUNTER_BITS) | (_counter & _COUNTER_MASK)) & ((1 << 64) - 1)


def _id(prefix: str, timestamp_ms: int, *, descending: bool) -> str:
    """One ``{prefix}_{time}{random}`` identifier in the CLI's shape.

    The CLI writes the slot's low 48 bits as 12 hex chars, so the descending flavor
    is two's-complement within those 48 bits, not over the full 64.
    """
    current = _next_timestamp_slot(timestamp_ms)
    if descending:
        current = ~current & ((1 << 64) - 1)
    time_hex = f"{current & _TIME_MASK:{_TIME_HEX_LENGTH}x}"
    random_part = "".join(secrets.choice(_ID_CHARS) for _ in range(_ID_RANDOM_LENGTH))
    return f"{prefix}_{time_hex}{random_part}"


def llm_proxy_user_agent() -> str:
    """The proxy's own User-Agent stamp for the Go lane: the Go docs ask clients to
    identify themselves rather than send a generic SDK name.
    """
    return f"llm-proxy/{get_version()}"


def identity_headers(
    *,
    session_id: str | None = None,
    user_agent: str | None = None,
) -> dict[str, str]:
    """The full identity header set for one request.

    ``session_id`` is the conversation's stable upstream id; when it is absent a
    fresh CLI-shaped id is minted. ``user_agent`` replaces the lane's default stamp;
    the per-request ``x-opencode-request`` id is always freshly minted.
    """
    now_ms = time.time_ns() // 1_000_000
    headers = dict(CLIENT_ID_HEADERS)
    if user_agent:
        headers["User-Agent"] = user_agent
    headers["x-opencode-session"] = session_id or mint_session_id(now_ms=now_ms)
    headers["x-opencode-request"] = _id("msg", now_ms, descending=False)
    return headers


def mint_session_id(*, now_ms: int | None = None) -> str:
    """A fresh CLI-shaped session id for a request with no session signal."""
    timestamp_ms = time.time_ns() // 1_000_000 if now_ms is None else now_ms
    return _id("ses", timestamp_ms - _SESSION_LAG_MS, descending=True)


def session_id_from_seed(seed: str) -> str:
    """A deterministic CLI-shaped session id derived from a conversation seed.

    The same seed yields the same id in every worker and process, so a conversation
    stays pinned to one backend with no stored state. The digest is placed in the
    CLI's shape so the value looks like every other session id on the wire.
    """
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    time_hex = digest[:6].hex()
    random_part = "".join(_ID_CHARS[byte % len(_ID_CHARS)] for byte in digest[6:20])
    return f"ses_{time_hex}{random_part}"


__all__ = [
    "CLIENT_ID_HEADERS",
    "OPENCODE_USER_AGENT",
    "identity_headers",
    "llm_proxy_user_agent",
    "mint_session_id",
    "session_id_from_seed",
]
