"""Conversation-key derivation shared by routing and provider layers.

Callers: smart routing (model continuity), ``session_sticky`` provider
selection, provider request building (an upstream ``prompt_cache_key``), and
the OpenCode adapter's upstream session affinity. A key is an explicit session
id when the client is a trusted proxy, otherwise a hash of the first real user
message. This module also owns the definition of *which* message identifies a
conversation: clients such as GitHub Copilot prepend ``<environment_info>`` /
``<context>`` boilerplate that is identical across chats and must not key one.
"""

import hashlib
from collections.abc import Mapping
from typing import Any

# Content-part types that carry conversational text (OpenAI parts, Anthropic
# blocks, Responses items). A part with a ``text`` string but an unknown type is
# accepted too; non-text parts contribute nothing, so the key stays stable
# across turns.
_TEXT_PART_TYPES = frozenset({"text", "input_text", "output_text"})

# Claude Code embeds the session id in ``metadata.user_id`` after this marker:
# ``user_<id>_account_<account>_session_<session>``.
_SESSION_MARKER = "_session_"

_BOILERPLATE_TAGS = ("environment_info", "context")

#: Session/conversation id spellings shared by request metadata, nested
#: conversation objects, and Codex's turn-metadata JSON; SDKs use both casings.
SESSION_ID_ALIASES = (
    "session_id",
    "sessionId",
    "conversation_id",
    "conversationId",
)
THREAD_ID_ALIASES = ("thread_id", "threadId")

# Request-metadata keys that carry a conversation id directly. An explicit id is
# more trustworthy than a derived cache key, so these are read first.
_METADATA_SESSION_KEYS = (
    *SESSION_ID_ALIASES,
    "conversation",
    *THREAD_ID_ALIASES,
)

#: Keys tried on a nested ``conversation`` object; ``id`` is the object's own.
_NESTED_SESSION_KEYS = ("id", *SESSION_ID_ALIASES)

#: Longest accepted session id. Real ids are far shorter; the cap keeps a
#: hostile client from forcing an unbounded header upstream.
MAX_SESSION_ID_LENGTH = 256

#: Literal values SDKs sometimes send for an unset variable; Command Code
#: rejects both, so resolution treats them as absent.
_UNUSABLE_SESSION_IDS = frozenset({"null", "undefined"})


def normalize_session_id(value: Any) -> str | None:
    """Return a trimmed, header-safe session id, or None when unusable."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not value or len(value) > MAX_SESSION_ID_LENGTH:
        return None
    if value.lower() in _UNUSABLE_SESSION_IDS:
        return None
    if "," in value:
        # A comma merges with the next value when reflected as a header.
        return None
    if any(not 0x21 <= ord(char) <= 0x7E for char in value):
        # Control or non-ASCII characters could inject a second header upstream.
        return None
    return value


def session_id_from_client_metadata(metadata: Any) -> str | None:
    """Extract a session identifier from Anthropic-style request metadata.

    Claude Code sends ``metadata.user_id`` as
    ``user_<id>_account_<account>_session_<session>``; splitting at the first
    ``_session_`` marker keeps the whole session id even when the id contains the
    marker. An explicit ``metadata.session_id`` is honoured as a fallback. Non-dict
    metadata and blank values yield None.
    """
    if not isinstance(metadata, dict):
        return None
    user_id = metadata.get("user_id")
    if isinstance(user_id, str):
        marker_at = user_id.find(_SESSION_MARKER)
        if marker_at != -1:
            session = user_id[marker_at + len(_SESSION_MARKER) :]
            candidate = normalize_session_id(session)
            if candidate:
                return candidate
    return normalize_session_id(metadata.get("session_id"))


def prompt_cache_key_from_request(request: Any) -> str | None:
    """Resolve the upstream ``prompt_cache_key`` for a request.

    The client's explicit ``params.openai.prompt_cache_key`` wins; otherwise the
    session id from Anthropic client metadata keeps conversation-level KV caches
    warm across turns. Shared by the Chat Completions request builder and the
    Responses provider serializer.
    """
    params = getattr(request, "params", None)
    openai_params = getattr(params, "openai", None)
    cache_key = getattr(openai_params, "prompt_cache_key", None)
    if cache_key is not None:
        return cache_key
    anthropic_params = getattr(params, "anthropic", None)
    return session_id_from_client_metadata(getattr(anthropic_params, "metadata", None))


def _session_from_value(value: Any) -> str | None:
    """Session id in one metadata field, unwrapping a nested conversation object."""
    if isinstance(value, Mapping):
        for nested_key in _NESTED_SESSION_KEYS:
            nested = value.get(nested_key)
            if nested is not None:
                value = nested
                break
        else:
            return None
    return normalize_session_id(value)


def _first_metadata_session(metadata: Any) -> str | None:
    """First valid explicit session id in a metadata mapping.

    The Responses API's ``conversation`` field may carry the id in an object
    instead of a string. Invalid values fall through to the next key rather
    than collapsing every caller onto one bucket.
    """
    if not isinstance(metadata, Mapping):
        return None
    for key in _METADATA_SESSION_KEYS:
        candidate = _session_from_value(metadata.get(key))
        if candidate:
            return candidate
    return None


def _request_field(request: Any, name: str) -> Any:
    """Read *name* off a parsed request, a protocol request model or a raw body mapping."""
    if isinstance(request, Mapping):
        return request.get(name)
    return getattr(request, name, None)


def _top_level_session(request: Any) -> str | None:
    """Explicit session field carried at the top level of a protocol request."""
    for key in _METADATA_SESSION_KEYS:
        candidate = _session_from_value(_request_field(request, key))
        if candidate:
            return candidate
    return None


def session_id_from_request_metadata(request: Any) -> str | None:
    """A session id carried by the request body rather than a header.

    Explicit ``session_id`` / ``conversation_id`` / ``conversation`` /
    ``thread_id`` fields win over the derived ``prompt_cache_key`` and the session
    embedded in Anthropic ``metadata.user_id``: a client that sends both is naming
    the conversation explicitly, while a cache key may be minted per request.

    Accepts both a parsed ``InternalRequest`` (fields under ``params``/``extra``)
    and a protocol-level request model or raw body mapping (fields at the top
    level), which is what the API layer passes to :func:`sticky_conversation_key`.
    """
    params = getattr(request, "params", None)
    for section_name in ("openai", "anthropic"):
        section = getattr(params, section_name, None)
        candidate = _first_metadata_session(getattr(section, "metadata", None))
        if candidate:
            return candidate

    extra = getattr(request, "extra", None)
    candidate = _first_metadata_session(extra)
    if candidate:
        return candidate
    if isinstance(extra, dict):
        # Responses requests keep unmodeled top-level fields (including a body-level
        # session id) under this carrier until a provider builder unpacks them.
        raw_fields = extra.get("responses_raw_fields")
        candidate = _first_metadata_session(raw_fields)
        if candidate:
            return candidate
        # Anthropic-protocol and Responses clients sometimes send the cache key as
        # an unmodeled top-level field instead of params.openai.
        for container in (extra, raw_fields):
            if isinstance(container, dict):
                candidate = normalize_session_id(container.get("prompt_cache_key"))
                if candidate:
                    return candidate

    # Protocol-level requests (ChatCompletionRequest, MessagesRequest,
    # ResponsesRequest or a raw body dict) carry these fields at the top level;
    # without this the sticky key falls back to the first user message, so a
    # rewritten history or a stateless follow-up re-rolls the provider.
    metadata = _request_field(request, "metadata")
    candidate = _first_metadata_session(metadata)
    if candidate:
        return candidate
    candidate = _top_level_session(request)
    if candidate:
        return candidate
    candidate = session_id_from_client_metadata(metadata)
    if candidate:
        return candidate
    candidate = normalize_session_id(_request_field(request, "prompt_cache_key"))
    if candidate:
        return candidate

    return normalize_session_id(prompt_cache_key_from_request(request))


def _content_text(content: Any) -> str:
    """Flatten message content to plain text for key derivation.

    Accepts strings, OpenAI content-part lists, Anthropic blocks and Responses
    items. Parts join without separators, so one part and several consecutive
    text parts with the same total content hash the same.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                ptype = part.get("type")
                text = part.get("text")
                if ptype in _TEXT_PART_TYPES and isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


def message_text(message: Any) -> str:
    """The message's textual content, whichever message shape it uses.

    Parsed requests carry :class:`~llm_proxy.models.Message` instances with their
    ``text_content`` property; routing passes role/content dicts.
    """
    if isinstance(message, dict):
        return _content_text(message.get("content", "")).strip()
    text = getattr(message, "text_content", None)
    if isinstance(text, str) and text.strip():
        return text.strip()
    return _content_text(getattr(message, "content", None)).strip()


def _strip_leading_boilerplate(text: str) -> str:
    """Remove leading ``<environment_info>`` / ``<context>`` blocks.

    A message carrying a preamble *and* the real prompt (Copilot puts both in the
    same message) yields the prompt; a boilerplate-only message yields the empty
    string.
    """
    remaining = text.lstrip()
    while remaining:
        for tag in _BOILERPLATE_TAGS:
            opening = f"<{tag}>"
            if not remaining.startswith(opening):
                continue
            closing = f"</{tag}>"
            end = remaining.find(closing, len(opening))
            if end == -1:
                return ""
            remaining = remaining[end + len(closing) :].lstrip()
            break
        else:
            return remaining
    return ""


def first_user_text(messages: Any) -> str | None:
    """The first user message text that identifies a conversation.

    Boilerplate-only messages are skipped in favour of the first real prompt;
    when every user message is boilerplate, the first one is returned so the
    conversation still gets a stable key.
    """
    fallback: str | None = None
    for message in messages or []:
        role = message.get("role") if isinstance(message, dict) else getattr(message, "role", None)
        if role != "user":
            continue
        text = message_text(message)
        if not text:
            continue
        if fallback is None:
            fallback = text
        real = _strip_leading_boilerplate(text)
        if real:
            return real
    return fallback


def first_text(messages: Any) -> str | None:
    """The first message of any role that carries textual content."""
    for message in messages or []:
        text = message_text(message)
        if text:
            return text
    return None


def conversation_key(session_id: str | None, messages: list[dict]) -> str | None:
    """Derive a stable continuity key for a conversation.

    The session id when available (trusted proxy), else a hash of the 200-character
    prefix of the first real user message. Returns None when neither exists.
    """
    if session_id:
        return session_id
    text = first_user_text(messages)
    if text is None:
        return None
    prefix = text[:200]
    return hashlib.sha256(prefix.encode()).hexdigest()[:16]


def sticky_conversation_key(
    request: Any,
    messages: list[dict],
    header_session_id: str | None = None,
    proxy_session_id: str | None = None,
) -> str | None:
    """The conversation handle ``session_sticky`` provider selection pins on.

    An affinity key (prompt-cache warmth), not the request fact ``session_id``
    (ADR-0022). Precedence: the client's own session header (the value the
    OpenCode lane forwards as ``x-opencode-session``), an explicit
    request-metadata session id, ``proxy_session_id``, then a hash of the first
    real user message; the header survives compaction and history rewrites, which
    a hash does not (ADR-0052, ADR-0054).
    """
    for candidate in (
        header_session_id,
        session_id_from_request_metadata(request),
        proxy_session_id,
    ):
        normalized = normalize_session_id(candidate)
        if normalized:
            return normalized
    return conversation_key(None, messages)


__all__ = [
    "MAX_SESSION_ID_LENGTH",
    "SESSION_ID_ALIASES",
    "THREAD_ID_ALIASES",
    "conversation_key",
    "first_text",
    "first_user_text",
    "message_text",
    "normalize_session_id",
    "prompt_cache_key_from_request",
    "session_id_from_client_metadata",
    "session_id_from_request_metadata",
    "sticky_conversation_key",
]
