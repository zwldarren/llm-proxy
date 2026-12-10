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

# Request-metadata keys that carry a conversation id directly. An explicit id is
# more trustworthy than a derived cache key, so these are read first.
_METADATA_SESSION_KEYS = ("session_id", "conversation_id", "conversation", "thread_id")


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
            if session.strip():
                return session
    session_id = metadata.get("session_id")
    if isinstance(session_id, str) and session_id.strip():
        return session_id
    return None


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


def _first_metadata_session(metadata: Any) -> str | None:
    """First explicit session id in a metadata mapping.

    The Responses API's ``conversation`` field may carry the id in an object
    instead of a string.
    """
    if not isinstance(metadata, dict):
        return None
    for key in _METADATA_SESSION_KEYS:
        value = metadata.get(key)
        if isinstance(value, dict):
            value = value.get("id") or value.get("conversation_id") or value.get("session_id")
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def session_id_from_request_metadata(request: Any) -> str | None:
    """A session id carried by the request body rather than a header.

    Explicit ``session_id`` / ``conversation_id`` / ``conversation`` /
    ``thread_id`` fields win over the derived ``prompt_cache_key`` and the session
    embedded in Anthropic ``metadata.user_id``: a client that sends both is naming
    the conversation explicitly, while a cache key may be minted per request.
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

    return prompt_cache_key_from_request(request)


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
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return conversation_key(None, messages)


__all__ = [
    "conversation_key",
    "first_text",
    "first_user_text",
    "message_text",
    "prompt_cache_key_from_request",
    "session_id_from_client_metadata",
    "session_id_from_request_metadata",
    "sticky_conversation_key",
]
