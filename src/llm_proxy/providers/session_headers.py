"""Client upstream-session capture shared by the protocol layers.

OpenCode Go rejects requests without a stable per-conversation
``x-opencode-session`` (HTTP 400 ``MissingSessionID``) and uses the value to pin
a conversation to one backend so its prompt cache stays warm. The priority order
is :data:`SESSION_HEADER_PRIORITY`; capture is per-task through a contextvar, so
concurrent requests cannot see each other's headers.

This is the **upstream** session id, a provider-scoped affinity key, not the
request-fact ``session_id`` (ADR-0022), which carries the client's log-correlation
id. Body-based fallbacks live in :mod:`llm_proxy.core.conversation_key` and
:mod:`llm_proxy.providers.opencode.session`.
"""

import contextvars
import hashlib
import json
from collections.abc import Mapping
from typing import Any

from llm_proxy.core.conversation_key import (
    conversation_key,
    prompt_cache_key_from_request,
    session_id_from_request_metadata,
)

#: Session headers, highest priority first. A client-sent
#: ``x-opencode-session`` or ``commandcode-session-id`` is authoritative. The rest
#: are the native headers the OpenCode edge recognizes plus the spellings coding
#: agents actually use (Codex's ``session_id`` / ``thread-id``, Claude Code, Pi,
#: Goose, Amp). Generic spellings sit below the client-specific thread ids because
#: they are not always conversation-scoped (ZCode's is process-wide).
#: Deliberately excluded: ``x-client-request-id`` (some clients mint it per
#: request), ``acp-connection-id`` (one id per editor connection), and
#: ``x-omp-session-id`` (no client sends it; OMP carries its session only in
#: the body's ``prompt_cache_key``).
SESSION_HEADER_PRIORITY: tuple[str, ...] = (
    "x-opencode-session",
    "commandcode-session-id",
    "x-claude-code-session-id",
    "session-id",
    "session_id",
    "thread-id",
    "thread_id",
    "x-deepseek-harness-session-id",
    "agent-session-id",
    "x-session-affinity",
    "n-session",
    "x-amp-thread-id",
    "x-session-id",
    "x-conversation-id",
    "conversation_id",
    "conversation-id",
)

#: Codex bundles its session id in this JSON header, preferring it over the
#: legacy ``session_id`` spelling.
TURN_METADATA_HEADER = "x-codex-turn-metadata"

#: Longest accepted session id. Real ids are far shorter; the cap keeps a
#: hostile client from forcing an unbounded header upstream.
MAX_SESSION_ID_LENGTH = 256

#: Longest Codex turn-metadata envelope worth forwarding. The canonical
#: ``x-opencode-session`` already carries the id, so an oversized envelope is
#: dropped rather than reflected upstream.
MAX_TURN_METADATA_LENGTH = 8192

_KNOWN_HEADERS = frozenset(SESSION_HEADER_PRIORITY) | {TURN_METADATA_HEADER}

#: Keys inside Codex's turn-metadata JSON that carry the conversation id.
_TURN_METADATA_KEYS = (
    "session_id",
    "sessionId",
    "conversation_id",
    "conversationId",
    "thread_id",
    "threadId",
)

# None default (ruff B039: no mutable ContextVar defaults); accessors treat
# None as "no headers captured".
_upstream_session_headers: contextvars.ContextVar[dict[str, str] | None] = contextvars.ContextVar(
    "client_upstream_session_headers", default=None
)


def normalize_session_id(value: Any) -> str | None:
    """Return a header-safe session id, or None when the value is unusable.

    Values are trimmed, capped at :data:`MAX_SESSION_ID_LENGTH`, and must be
    printable non-space ASCII. Rejecting control characters keeps a
    client-supplied value from injecting a second header; rejecting commas
    avoids treating merged header values as one opaque id.
    """
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not value or len(value) > MAX_SESSION_ID_LENGTH:
        return None
    if "," in value:
        return None
    if any(not 0x21 <= ord(char) <= 0x7E for char in value):
        return None
    return value


def _is_header_value_safe(value: str) -> bool:
    """Whether a raw header value can be reflected upstream unchanged."""
    return all(0x20 <= ord(char) <= 0x7E or char == "\t" for char in value)


def _session_id_from_turn_metadata(raw: str) -> str | None:
    """Read a session id out of Codex's ``x-codex-turn-metadata`` JSON blob."""
    if len(raw) > MAX_TURN_METADATA_LENGTH or not _is_header_value_safe(raw):
        return None
    try:
        data = json.loads(raw)
    except TypeError, ValueError:
        return None
    if not isinstance(data, dict):
        return None
    for key in _TURN_METADATA_KEYS:
        candidate = normalize_session_id(data.get(key))
        if candidate:
            return candidate
    return None


def capture_session_headers(headers: Mapping[str, str]) -> None:
    """Store the session-relevant subset of one incoming request's headers."""
    selected: dict[str, str] = {}
    for key, value in headers.items():
        lowered = key.lower()
        if lowered in _KNOWN_HEADERS:
            selected[lowered] = value
    _upstream_session_headers.set(selected)


def get_client_upstream_session_id() -> str | None:
    """The client's own conversation id, in priority order (None if absent).

    A present-but-invalid higher-priority value falls through to the next
    source: it can never reach the wire, and a valid lower source beats a fresh
    random id.
    """
    captured = _upstream_session_headers.get() or {}
    for name in SESSION_HEADER_PRIORITY:
        candidate = normalize_session_id(captured.get(name))
        if candidate:
            return candidate
    metadata = captured.get(TURN_METADATA_HEADER)
    if metadata:
        return _session_id_from_turn_metadata(metadata)
    return None


#: OpenAI caps ``prompt_cache_key`` at 64 characters; derived keys are hashed
#: when a client session id is longer, so a forwarded session never turns into
#: an upstream 400.
MAX_PROMPT_CACHE_KEY_LENGTH = 64


def _bounded_cache_key(value: str) -> str:
    if len(value) <= MAX_PROMPT_CACHE_KEY_LENGTH:
        return value
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def prompt_cache_key_for_session_id(session_id: str | None) -> str | None:
    """Bound a resolved session id to OpenAI's prompt-cache key limit."""
    return _bounded_cache_key(session_id) if session_id else None


def is_session_header(name: str) -> bool:
    """Whether *name* is a session header owned by this module's resolver."""
    return name.lower() in _KNOWN_HEADERS


def resolve_conversation_session_id(request: Any) -> str | None:
    """Stable upstream-affinity id for a request, or None when nothing identifies it.

    Precedence mirrors the OpenCode resolver: the client's own session header,
    then explicit request metadata (session/conversation/thread ids, the Anthropic
    metadata session, or an explicit ``prompt_cache_key``), then a deterministic
    fingerprint of the first real user message so header-less clients share one
    cache affinity across turns and workers.
    """
    client_id = get_client_upstream_session_id()
    if client_id:
        return client_id
    metadata_id = normalize_session_id(session_id_from_request_metadata(request))
    if metadata_id:
        return metadata_id
    conversation = getattr(request, "conversation", None)
    messages = getattr(conversation, "messages", None) or []
    return conversation_key(None, messages)


def prompt_cache_key_for_request(request: Any) -> str | None:
    """The ``prompt_cache_key`` to send upstream: client value wins, else affinity id."""
    explicit = prompt_cache_key_from_request(request)
    if explicit:
        return explicit
    return prompt_cache_key_for_session_id(resolve_conversation_session_id(request))


def get_client_upstream_session_headers(
    session_id: str | None, *, bound_values: bool = False
) -> dict[str, str]:
    """The captured native headers that carry *this* resolved id.

    Only headers whose value is the resolved session id are forwarded: a client
    that sent conflicting spellings must not make the edge choose a value the
    proxy did not resolve. With ``bound_values`` a long id is hashed to
    :data:`MAX_PROMPT_CACHE_KEY_LENGTH` so the header matches the bounded body
    ``prompt_cache_key``.
    """
    if not session_id:
        return {}

    header_value = _bounded_cache_key(session_id) if bound_values else session_id
    captured = _upstream_session_headers.get() or {}
    selected: dict[str, str] = {}
    for name in SESSION_HEADER_PRIORITY:
        if name in ("x-opencode-session", "commandcode-session-id"):
            continue
        if normalize_session_id(captured.get(name)) == session_id:
            selected[name] = header_value

    metadata = captured.get(TURN_METADATA_HEADER)
    if metadata and _session_id_from_turn_metadata(metadata) == session_id:
        selected[TURN_METADATA_HEADER] = metadata
    return selected


def clear_session_headers() -> None:
    """Drop the captured session headers (request-scoped cleanup)."""
    _upstream_session_headers.set(None)


__all__ = [
    "MAX_PROMPT_CACHE_KEY_LENGTH",
    "MAX_SESSION_ID_LENGTH",
    "MAX_TURN_METADATA_LENGTH",
    "SESSION_HEADER_PRIORITY",
    "TURN_METADATA_HEADER",
    "capture_session_headers",
    "clear_session_headers",
    "get_client_upstream_session_headers",
    "get_client_upstream_session_id",
    "is_session_header",
    "normalize_session_id",
    "prompt_cache_key_for_request",
    "prompt_cache_key_for_session_id",
    "resolve_conversation_session_id",
]
