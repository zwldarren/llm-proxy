"""Which reasoning credential may be replayed to which upstream dialect.

A credential is admissible only at the vendor that minted it, and the *carrier*
rules differ per wire: real Anthropic rejects a thinking block it did not sign,
DeepSeek's and Kimi's Anthropic-compatible endpoints reject a tool turn whose
thinking block is missing but never read the signature, DeepSeek's Responses
endpoint reads only plaintext ``content``, and Gemini wants its own
``thoughtSignature`` on the current turn's calls.

One table (:data:`_WIRE_PROFILES`, overridden per provider) states those rules
and :class:`TargetAdmission` binds it to one attempt's target. Two projections
apply it — :func:`sanitize_blocks` for the rebuilt tier (``ContentBlock`` objects
carrying ``signature_origin``) and :func:`sanitize_wire_body` for the verbatim
tiers (client JSON with provenance in tags) — and they must agree, which
``tests/core/test_reasoning_admission.py`` asserts. An untagged credential reads
as native to the wire it rides, except at Gemini, which is matched strictly
because it rejects a value it did not mint. Full rationale: ADR-0072.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import StrEnum

from llm_proxy.core.reasoning_cache import get as cached_reasoning
from llm_proxy.core.reasoning_cache import message_text_key
from llm_proxy.core.reasoning_credentials import GEMINI_ISSUER, split_credential
from llm_proxy.models.content_blocks import (
    ContentBlock,
    RedactedThinkingBlock,
    ServerToolUseBlock,
    TextBlock,
    ThinkingBlock,
    ToolUseBlock,
)
from llm_proxy.models.content_blocks.core import SignatureOrigin
from llm_proxy.models.conversation import ConversationContext


class WireDialect(StrEnum):
    """The upstream wire contract whose reasoning rules apply to a body."""

    ANTHROPIC_MESSAGES = "anthropic_messages"
    OPENAI_RESPONSES = "openai_responses"
    OPENAI_CHAT = "openai_chat"
    GEMINI_GENERATE_CONTENT = "gemini_generate_content"
    GEMINI_INTERACTIONS = "gemini_interactions"
    OLLAMA_CHAT = "ollama_chat"
    COHERE_CHAT = "cohere_chat"


class ThinkingAdmission(StrEnum):
    """What a wire does with a thinking block it did not mint."""

    #: The block is invalid without a same-vendor credential: drop it (the API
    #: accepts the omission, losing the reasoning, but rejects the block).
    NATIVE_ONLY = "native_only"
    #: Keep the block; a foreign credential is stripped, the text stays.
    KEEP_TEXT = "keep_text"
    #: Keep the block and, on a tool-call turn with none, synthesize one from the
    #: reasoning cache: the wire rejects the turn otherwise.
    REQUIRE_TEXT = "require_text"


class SignatureAdmission(StrEnum):
    """What a wire does with a ``thoughtSignature`` on a tool call."""

    #: Keep a credential the target minted; drop a known-foreign one.
    SAME_ISSUER = "same_issuer"
    DROP = "drop"


@dataclass(frozen=True)
class AdmissionProfile:
    """One wire dialect's reasoning admission rules."""

    wire: WireDialect
    thinking: ThinkingAdmission
    #: Whether an opaque redacted payload is accepted at all (Anthropic only).
    accepts_redacted: bool
    thought_signature: SignatureAdmission
    #: Whether the wire is the structured ``reasoning_details`` home (OpenRouter,
    #: NanoGPT, MiniMax). Every other chat dialect is noise that leaks another
    #: vendor's blob.
    forwards_reasoning_details: bool
    #: ``True`` matches credentials strictly (``origin == issuer``), ``False``
    #: treats an untagged value as native. Gemini requires the strict reading.
    strict_credentials: bool = False

    def permits(self, origin: SignatureOrigin | None, issuer: str) -> bool:
        """Whether a credential ``origin`` may travel to a target ``issuer``."""
        if origin is None:
            return not self.strict_credentials
        return origin == issuer

    def knows_foreign(self, origin: SignatureOrigin | None, issuer: str) -> bool:
        """Whether the credential is known to come from another provider."""
        return origin is not None and origin != issuer


@dataclass(frozen=True)
class TargetAdmission:
    """One attempt's target, resolved to the rules it imposes on this history.

    The three facts travel together because every projection needs all of them,
    and because resolving the profile here is what keeps an operator's
    ``reasoning_admission`` override from being skipped by a caller that forgot
    to pass it.
    """

    profile: AdmissionProfile
    issuer: str
    #: Whether a tool turn may gain the thinking block the target requires. Off
    #: for a caller that is not a live chat turn (a token count, a compaction
    #: snapshot) and for a request that disables thinking.
    ensure_tool_turn_text: bool = True
    #: Stable tenant identifier partitioning the shared reasoning cache.
    tenant_id: str | None = None


_WIRE_PROFILES: frozendict[WireDialect, AdmissionProfile] = frozendict(
    {
        WireDialect.ANTHROPIC_MESSAGES: AdmissionProfile(
            wire=WireDialect.ANTHROPIC_MESSAGES,
            thinking=ThinkingAdmission.NATIVE_ONLY,
            accepts_redacted=True,
            thought_signature=SignatureAdmission.DROP,
            forwards_reasoning_details=False,
        ),
        WireDialect.OPENAI_RESPONSES: AdmissionProfile(
            wire=WireDialect.OPENAI_RESPONSES,
            thinking=ThinkingAdmission.KEEP_TEXT,
            # A redacted payload is an Anthropic block; no Responses endpoint reads it.
            accepts_redacted=False,
            thought_signature=SignatureAdmission.SAME_ISSUER,
            forwards_reasoning_details=False,
        ),
        WireDialect.OPENAI_CHAT: AdmissionProfile(
            wire=WireDialect.OPENAI_CHAT,
            thinking=ThinkingAdmission.KEEP_TEXT,
            accepts_redacted=False,
            thought_signature=SignatureAdmission.SAME_ISSUER,
            forwards_reasoning_details=False,
        ),
        WireDialect.GEMINI_GENERATE_CONTENT: AdmissionProfile(
            wire=WireDialect.GEMINI_GENERATE_CONTENT,
            thinking=ThinkingAdmission.KEEP_TEXT,
            accepts_redacted=False,
            thought_signature=SignatureAdmission.SAME_ISSUER,
            forwards_reasoning_details=False,
            strict_credentials=True,
        ),
        WireDialect.GEMINI_INTERACTIONS: AdmissionProfile(
            wire=WireDialect.GEMINI_INTERACTIONS,
            thinking=ThinkingAdmission.KEEP_TEXT,
            accepts_redacted=False,
            thought_signature=SignatureAdmission.SAME_ISSUER,
            forwards_reasoning_details=False,
            strict_credentials=True,
        ),
        WireDialect.OLLAMA_CHAT: AdmissionProfile(
            wire=WireDialect.OLLAMA_CHAT,
            thinking=ThinkingAdmission.KEEP_TEXT,
            accepts_redacted=False,
            thought_signature=SignatureAdmission.DROP,
            forwards_reasoning_details=False,
        ),
        WireDialect.COHERE_CHAT: AdmissionProfile(
            wire=WireDialect.COHERE_CHAT,
            thinking=ThinkingAdmission.KEEP_TEXT,
            accepts_redacted=False,
            thought_signature=SignatureAdmission.DROP,
            forwards_reasoning_details=False,
        ),
    }
)

#: The Anthropic Messages wire is validated by exactly one vendor. Every other
#: provider serving it (DeepSeek, Kimi/Moonshot, GLM, MiniMax, Qwen, the
#: gateways, self-hosted vLLM/SGLang) requires the block to be *present* on a
#: tool turn and does not check the signature value.
_STRICT_ANTHROPIC_PROVIDERS = frozenset({"anthropic"})

#: Chat dialects that consume their own structured ``reasoning_details``.
#: OpenRouter/NanoGPT standardize on the array; MiniMax M2 documents passing
#: ``reasoning_details`` back to keep its interleaved chain of thought.
_REASONING_DETAILS_PROVIDERS = frozenset({"openrouter", "nanogpt", "minimax"})

#: Client protocol -> the wire dialect the raw body is written in.
_PROTOCOL_WIRES: frozendict[str, WireDialect] = frozendict(
    {
        "anthropic": WireDialect.ANTHROPIC_MESSAGES,
        "openresponses": WireDialect.OPENAI_RESPONSES,
        "openai": WireDialect.OPENAI_CHAT,
    }
)


def wire_for_protocol(protocol_name: str | None) -> WireDialect | None:
    """The wire a client protocol body is written in, or ``None`` for non-chat protocols."""
    if protocol_name is None:
        return None
    return _PROTOCOL_WIRES.get(protocol_name)


def profile_for(provider_type: str, wire: WireDialect) -> AdmissionProfile:
    """Resolve the admission rules for one provider on one wire."""
    base = _WIRE_PROFILES[wire]
    if wire is WireDialect.ANTHROPIC_MESSAGES and provider_type not in _STRICT_ANTHROPIC_PROVIDERS:
        return replace(base, thinking=ThinkingAdmission.REQUIRE_TEXT, accepts_redacted=False)
    if wire is WireDialect.OPENAI_CHAT and provider_type in _REASONING_DETAILS_PROVIDERS:
        return replace(base, forwards_reasoning_details=True)
    return base


#: Wires whose credentials Google mints by construction of the format, whoever
#: serves the dialect (ADR-0072 item 2). A gateway such as OpenCode forwarding
#: Gemini must compare against the same issuer the Gemini parsers stamp, or its
#: own provider type would read every thoughtSignature as foreign.
_GEMINI_WIRES: frozenset[WireDialect] = frozenset(
    {WireDialect.GEMINI_GENERATE_CONTENT, WireDialect.GEMINI_INTERACTIONS}
)


def admission_for(
    wire: WireDialect,
    provider_type: str,
    *,
    profile: AdmissionProfile | None = None,
    ensure_tool_turn_text: bool = True,
    tenant_id: str | None = None,
) -> TargetAdmission:
    """Bind ``wire``'s rules to one target, defaulting to the table's row.

    ``profile`` carries an adapter's resolved rules (an operator override);
    ``provider_type`` is the issuer used to compare credentials against, except
    on the Gemini wires where the dialect's credential issuer is ``gemini``.
    """
    issuer = GEMINI_ISSUER if wire in _GEMINI_WIRES else provider_type
    return TargetAdmission(
        profile=profile or profile_for(provider_type, wire),
        issuer=issuer,
        ensure_tool_turn_text=ensure_tool_turn_text,
        tenant_id=tenant_id,
    )


def sanitize_blocks(
    blocks: list[ContentBlock],
    admission: TargetAdmission,
) -> list[ContentBlock]:
    """Apply ``admission`` to one message's blocks, returning the survivors.

    Credentials are stripped by rebuilding the block, so a caller holding the
    original conversation sees no mutation.
    """
    profile = admission.profile
    sanitized: list[ContentBlock] = []
    for block in blocks:
        if isinstance(block, RedactedThinkingBlock):
            if _keep_redacted(block.signature_origin, admission):
                sanitized.append(block)
            continue
        if isinstance(block, ThinkingBlock):
            admitted = _sanitize_thinking_block(block, admission)
            if admitted is not None:
                sanitized.append(admitted)
            continue
        if (
            isinstance(block, (ToolUseBlock, ServerToolUseBlock))
            and block.thought_signature
            and (
                profile.thought_signature is SignatureAdmission.DROP
                or not profile.permits(block.thought_signature_origin, admission.issuer)
            )
        ):
            extra = dict(block.extra)
            extra.pop("thought_signature", None)
            sanitized.append(replace(block, extra=extra, thought_signature_origin=None))
            continue
        sanitized.append(block)
    return sanitized


def _sanitize_thinking_block(
    block: ThinkingBlock,
    admission: TargetAdmission,
) -> ThinkingBlock | None:
    profile = admission.profile
    permitted = profile.permits(block.signature_origin, admission.issuer)
    signature = block.signature if permitted else None
    encrypted = block.encrypted_content if permitted else None
    extra = block.extra
    if not profile.forwards_reasoning_details and "reasoning_details" in extra:
        # The structured array is another vendor's credential carrier (its
        # encrypted entries are foreign blobs); only its home dialects read it.
        # The chat converter would otherwise emit it verbatim on this tier too.
        extra = {key: value for key, value in extra.items() if key != "reasoning_details"}
    if profile.thinking is ThinkingAdmission.NATIVE_ONLY and not (signature or encrypted):
        # Nothing the wire will verify: it rejects a thinking block without its
        # own credential just as firmly as one carrying a foreign credential, so
        # the text cannot ride as a thinking block here. Omission is documented
        # as accepted (the model continues without that reasoning).
        return None
    if (
        not block.thinking
        and not signature
        and not encrypted
        and not extra.get("reasoning_details")
    ):
        # A details-only block is the encrypted/summarized reasoning carrier
        # OpenRouter and NanoGPT home; dropping it loses it on the rebuilt tier.
        return None
    if (
        signature is block.signature
        and encrypted is block.encrypted_content
        and extra is block.extra
    ):
        return block
    return replace(block, signature=signature, encrypted_content=encrypted, extra=extra)


def _keep_redacted(origin: SignatureOrigin | None, admission: TargetAdmission) -> bool:
    """An opaque payload is only replayable to the vendor that minted it."""
    profile = admission.profile
    if not profile.accepts_redacted or profile.knows_foreign(origin, admission.issuer):
        return False
    return not profile.strict_credentials or origin == admission.issuer


def ensure_thinking_text(
    blocks: list[ContentBlock],
    admission: TargetAdmission,
    reasoning_lookup: Callable[[str], str | None] = cached_reasoning,
) -> list[ContentBlock]:
    """Guarantee a tool-call turn carries a thinking block where the wire demands one.

    DeepSeek and Kimi answer HTTP 400 when a replayed tool turn has no thinking
    block, so the cached plaintext of a turn served by another vendor is restored
    where one exists. A turn with no cached text is left as-is for the upstream
    to accept or reject.
    """
    if admission.profile.thinking is not ThinkingAdmission.REQUIRE_TEXT:
        return blocks
    if any(isinstance(block, ThinkingBlock) for block in blocks):
        return blocks
    call_ids = [block.id for block in blocks if isinstance(block, ToolUseBlock)]
    text = (
        _cached_thinking_text(call_ids, reasoning_lookup, tenant_id=admission.tenant_id)
        if call_ids
        else None
    )
    if text is None:
        visible = "".join(block.text for block in blocks if isinstance(block, TextBlock))
        text = _cached_message_text(visible, reasoning_lookup, tenant_id=admission.tenant_id)
    if text is None:
        return blocks
    return [ThinkingBlock(thinking=text), *blocks]


def _cached_thinking_text(
    call_ids: list[str],
    reasoning_lookup: Callable[..., str | None] = cached_reasoning,
    *,
    tenant_id: str | None = None,
) -> str | None:
    """Cached plaintext for a tool turn served elsewhere; None when unknown."""
    if not tenant_id:
        return None
    texts = [reasoning_lookup(call_id, tenant=tenant_id) for call_id in call_ids]
    return next((text for text in texts if text), None)


def _cached_message_text(
    text: str,
    reasoning_lookup: Callable[..., str | None] = cached_reasoning,
    *,
    tenant_id: str | None = None,
) -> str | None:
    """Cached plaintext for an assistant turn without tool calls; None when unknown."""
    if not tenant_id or not text:
        return None
    key = message_text_key(text)
    if key is None:
        return None
    return reasoning_lookup(key, tenant=tenant_id)


def sanitize_wire_body(
    body: dict,
    *,
    wire: WireDialect | None,
    admission: TargetAdmission,
) -> dict:
    """Apply the target dialect's admission rules to a client wire body.

    ``wire`` is the body's own dialect; ``None`` (a non-chat protocol) leaves it
    untouched. Returns ``body``.
    """
    if wire is None:
        return body
    if wire is WireDialect.ANTHROPIC_MESSAGES:
        _sanitize_anthropic_body(body, admission)
    elif wire is WireDialect.OPENAI_RESPONSES:
        _sanitize_responses_body(body, admission)
    elif wire is WireDialect.OPENAI_CHAT:
        _sanitize_chat_body(body, admission)
    return body


def _block_origin(value: object) -> SignatureOrigin | None:
    issuer, _ = split_credential(value) if isinstance(value, str) else (None, None)
    return issuer


def _payload(value: object) -> object:
    """The untagged payload of a credential, preserving non-string values."""
    if not isinstance(value, str):
        return value
    return split_credential(value)[1]


def _assign(container: dict, key: str, value: object) -> None:
    """Rewrite an existing credential field, never inventing an absent one."""
    if key not in container:
        return
    unwrapped = _payload(value)
    if unwrapped is None:
        container.pop(key, None)
    else:
        container[key] = unwrapped


def _sanitize_anthropic_body(body: dict, admission: TargetAdmission) -> None:
    messages = body.get("messages")
    if not isinstance(messages, list):
        return
    profile = admission.profile
    sanitized_messages: list = []
    for message in messages:
        if not isinstance(message, dict):
            sanitized_messages.append(message)
            continue
        content = message.get("content")
        if not isinstance(content, list):
            sanitized_messages.append(message)
            continue
        kept: list[dict] = []
        for block in content:
            if not isinstance(block, dict):
                kept.append(block)
                continue
            block_type = block.get("type")
            if block_type == "redacted_thinking":
                origin = _block_origin(block.get("data"))
                if _keep_redacted(origin, admission):
                    kept.append(_unwrapped_copy(block, "data"))
                continue
            if block_type != "thinking":
                kept.append(block)
                continue
            origin = _block_origin(block.get("signature"))
            if profile.thinking is ThinkingAdmission.NATIVE_ONLY and (
                profile.knows_foreign(origin, admission.issuer) or not block.get("signature")
            ):
                # Foreign or absent: the block is invalid either way, and an
                # omitted block is accepted where an unsigned one is not.
                continue
            if origin is not None and origin != admission.issuer:
                stripped = {k: v for k, v in block.items() if k != "signature"}
                kept.append(stripped)
                continue
            admitted = _unwrapped_copy(block, "signature")
            if not admitted.get("thinking") and not admitted.get("signature"):
                continue
            kept.append(admitted)
        # A turn whose only blocks were dropped is omitted rather than sent empty:
        # Anthropic rejects ``content: []``, and this seam must not manufacture a
        # 400 out of a history it declined to forward (ADR-0072 item 8).
        if kept or not content:
            sanitized_messages.append({**message, "content": kept})

    if profile.thinking is ThinkingAdmission.REQUIRE_TEXT and admission.ensure_tool_turn_text:
        _insert_missing_thinking_blocks(sanitized_messages, tenant_id=admission.tenant_id)
    body["messages"] = sanitized_messages


def _unwrapped_copy(container: dict, key: str) -> dict:
    """A copy of ``container`` with its tagged ``key`` payload restored."""
    copied = dict(container)
    _assign(copied, key, copied.get(key))
    return copied


def _insert_missing_thinking_blocks(messages: list, *, tenant_id: str | None = None) -> None:
    """Give each tool-call assistant turn a thinking block when it has none.

    The plaintext of a turn served elsewhere is unrecoverable from the wire body;
    when the cache has none the turn is forwarded without the block and the
    upstream decides.
    """
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        if any(isinstance(block, dict) and block.get("type") == "thinking" for block in content):
            continue
        tool_ids = [
            block.get("id")
            for block in content
            if isinstance(block, dict) and block.get("type") == "tool_use"
        ]
        text = _cached_thinking_text(tool_ids, tenant_id=tenant_id) if tool_ids else None
        if text is None:
            visible = "".join(
                block.get("text", "")
                for block in content
                if isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
            )
            key = message_text_key(visible)
            if key and tenant_id:
                text = cached_reasoning(key, tenant=tenant_id)
        if text is None:
            continue
        content.insert(0, {"type": "thinking", "thinking": text})


def _sanitize_responses_body(body: dict, admission: TargetAdmission) -> None:
    items = body.get("input")
    if not isinstance(items, list):
        return
    kept: list = []
    for item in _expand_compaction_items(items):
        if not isinstance(item, dict):
            kept.append(item)
            continue
        item_type = item.get("type")
        if item_type == "compaction":
            origin = _block_origin(item.get("encrypted_content"))
            if admission.profile.knows_foreign(origin, admission.issuer):
                continue
            kept.append(_unwrapped_copy(item, "encrypted_content"))
            continue
        if item_type == "function_call":
            # Gemini's ``thoughtSignature`` rides a function call here, so this
            # item needs the same gate the chat wire gives its tool calls.
            kept.append(_admit_thought_signature(item, admission))
            continue
        if item_type != "reasoning":
            kept.append(item)
            continue
        text = _reasoning_item_text(item)
        admitted = dict(item)
        origin = _block_origin(admitted.get("encrypted_content"))
        if admission.profile.knows_foreign(origin, admission.issuer):
            admitted.pop("encrypted_content", None)
        else:
            _assign(admitted, "encrypted_content", admitted.get("encrypted_content"))
        _ensure_reasoning_item_text(admitted, text)
        if not text and not admitted.get("encrypted_content"):
            continue
        kept.append(admitted)
    body["input"] = kept


def _expand_compaction_items(items: list) -> list:
    """Splice this proxy's own compaction blobs back into their items.

    A native Responses upstream cannot decrypt a blob this proxy minted, and a
    non-OpenAI one ignores the unknown item type (losing the history inside it).
    Rehydration is local and lossless, so it happens before either target sees
    the body; a foreign blob (Codex's own) stays opaque.
    """
    if not any(isinstance(item, dict) and item.get("type") == "compaction" for item in items):
        return items
    from llm_proxy.protocols.openresponses.compaction import decode_compaction_blob

    expanded: list = []
    for item in items:
        if not isinstance(item, dict) or item.get("type") != "compaction":
            expanded.append(item)
            continue
        rehydrated = decode_compaction_blob(item.get("encrypted_content") or "")
        if rehydrated is None:
            expanded.append(item)
        else:
            expanded.extend(rehydrated)
    return expanded


def _reasoning_item_text(item: dict) -> str:
    """Plaintext held by a Responses reasoning item, ``content`` first."""
    for key in ("content", "summary"):
        parts = item.get(key)
        if not isinstance(parts, list):
            continue
        texts = [
            part.get("text", "")
            for part in parts
            if isinstance(part, dict) and isinstance(part.get("text"), str) and part.get("text")
        ]
        if texts:
            return "\n".join(texts)
    return ""


def _ensure_reasoning_item_text(item: dict, text: str) -> None:
    """Carry the plaintext in both fields a Responses endpoint may read.

    ``summary`` is the OpenAI shape; ``content`` with a ``reasoning_text`` part is
    what DeepSeek reads (it documents ``summary`` as unsupported, so a
    summary-only item loses the reasoning silently). Both are schema-valid on
    OpenAI, so one item serves either endpoint.
    """
    if not text:
        return
    content = item.get("content")
    if not isinstance(content, list) or not content:
        item["content"] = [{"type": "reasoning_text", "text": text}]
    summary = item.get("summary")
    if not isinstance(summary, list) or not summary:
        item["summary"] = [{"type": "summary_text", "text": text}]


def _sanitize_chat_body(body: dict, admission: TargetAdmission) -> None:
    messages = body.get("messages")
    if not isinstance(messages, list):
        return
    sanitized_messages: list = []
    for message in messages:
        if not isinstance(message, dict):
            sanitized_messages.append(message)
            continue
        admitted = dict(message)
        if "reasoning_is_redacted" in admitted:
            # The opaque payload is another vendor's block and the marker
            # placeholder is not reasoning; both only pollute this context.
            for key in (
                "encrypted_content",
                "reasoning_is_redacted",
                "reasoning_content",
                "reasoning",
            ):
                admitted.pop(key, None)
        for field in ("reasoning_signature", "encrypted_content"):
            origin = _block_origin(admitted.get(field))
            if admission.profile.knows_foreign(origin, admission.issuer):
                admitted.pop(field, None)
            else:
                _assign(admitted, field, admitted.get(field))
        _sanitize_chat_segments(admitted, admission)
        if not admission.profile.forwards_reasoning_details:
            admitted.pop("reasoning_details", None)
        _sanitize_chat_tool_calls(admitted, admission)
        sanitized_messages.append(admitted)
    body["messages"] = sanitized_messages


def _sanitize_chat_segments(message: dict, admission: TargetAdmission) -> None:
    segments = message.get("reasoning_segments")
    if not isinstance(segments, list):
        return
    kept: list = []
    for segment in segments:
        if not isinstance(segment, dict):
            kept.append(segment)
            continue
        origin = _block_origin(segment.get("signature")) or _block_origin(segment.get("data"))
        if admission.profile.knows_foreign(origin, admission.issuer):
            stripped = {
                k: v
                for k, v in segment.items()
                if k not in ("signature", "encrypted_content", "data")
            }
            if not stripped.get("text"):
                continue
            kept.append(stripped)
            continue
        admitted = dict(segment)
        for field in ("signature", "encrypted_content", "data"):
            _assign(admitted, field, admitted.get(field))
        kept.append(admitted)
    if kept:
        message["reasoning_segments"] = kept
    else:
        message.pop("reasoning_segments", None)


def _admit_thought_signature(call: dict, admission: TargetAdmission) -> dict:
    """Keep a call's ``thought_signature`` only where the target accepts it."""
    if (
        admission.profile.thought_signature is SignatureAdmission.DROP
        or admission.profile.knows_foreign(
            _block_origin(call.get("thought_signature")), admission.issuer
        )
    ):
        return {key: value for key, value in call.items() if key != "thought_signature"}
    return _unwrapped_copy(call, "thought_signature")


def _sanitize_chat_tool_calls(message: dict, admission: TargetAdmission) -> None:
    tool_calls = message.get("tool_calls")
    if not isinstance(tool_calls, list):
        return
    message["tool_calls"] = [
        _admit_thought_signature(call, admission) if isinstance(call, dict) else call
        for call in tool_calls
    ]


def sanitize_conversation(
    conversation: ConversationContext,
    admission: TargetAdmission,
) -> ConversationContext:
    """Apply ``admission`` to a whole conversation for the rebuilt tier.

    Returns a new conversation; the caller's history stays untouched so a
    fallback attempt can sanitize it again for a different target.
    """
    messages = []
    for message in conversation.messages:
        blocks = sanitize_blocks(list(message.content), admission)
        if message.role == "assistant" and admission.ensure_tool_turn_text:
            blocks = ensure_thinking_text(blocks, admission)
        messages.append(replace(message, content=blocks))
    return replace(conversation, messages=messages)


__all__ = [
    "AdmissionProfile",
    "SignatureAdmission",
    "TargetAdmission",
    "ThinkingAdmission",
    "WireDialect",
    "admission_for",
    "ensure_thinking_text",
    "profile_for",
    "sanitize_blocks",
    "sanitize_conversation",
    "sanitize_wire_body",
    "wire_for_protocol",
]
