"""Shared content-block parsing helpers used by protocol and provider serializers."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from llm_proxy.core.reasoning_credentials import (
    GEMINI_ISSUER,
    untag_block_credential,
    untag_block_credentials,
)
from llm_proxy.core.utils import (
    create_image_source_from_url,
    image_media_type_from_name,
    normalize_media_type,
    parse_data_uri,
)
from llm_proxy.models import (
    AudioBlock,
    ContentBlock,
    DocumentBlock,
    FileBlock,
    ImageBlock,
    RedactedThinkingBlock,
    TextBlock,
    ThinkingBlock,
    VideoBlock,
)
from llm_proxy.models.content_blocks.anthropic_builtin import CacheControl
from llm_proxy.models.types import AudioSource, ImageSource, VideoSource
from llm_proxy.serialization._shared_degradation import (
    degrade_block_to_text,
    should_degrade_block,
)

#: Placeholder text emitted for ``RedactedThinkingBlock`` summaries on the
#: client wire; the opaque payload rides ``encrypted_content`` and this marker
#: is only a display placeholder the parse side recognizes on round-trip.
REDACTED_THINKING_TEXT = "[redacted]"

#: Chat Completions ``input_audio.format`` container names, onto media types.
_CHAT_AUDIO_FORMAT_MEDIA_TYPES: frozendict[str, str] = frozendict(
    {"wav": "audio/wav", "mp3": "audio/mpeg"}
)

#: Text opening the user turn that carries media a tool message cannot hold. A
#: turn of images only says so; anything else says "content", because the label
#: is the sole signal telling the model why a user turn follows a tool result.
TOOL_MEDIA_IMAGE_LABEL = "Tool output image(s):"
TOOL_MEDIA_CONTENT_LABEL = "Tool output content:"


def agent_message_content_text(content: Any) -> str:
    """Join an ``agent_message`` content array's text; encrypted parts are skipped."""
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for part in content:
        if isinstance(part, dict) and part.get("type") == "input_text":
            text = part.get("text")
            if isinstance(text, str):
                parts.append(text)
    return "\n".join(parts)


def file_block_image_media_type(block: FileBlock) -> str | None:
    """The image media type a ``file`` block carries, or None when it is not an image.

    A provider-side ``file`` part declares no media type, so the payload's data URI
    or the filename/URL suffix decides. A data URI's declared media type wins: a PDF
    uploaded as ``scan.png`` is not a picture.
    """
    parsed = parse_data_uri(block.file_data) if block.file_data else None
    if parsed is not None and parsed[0]:
        media_type = normalize_media_type(parsed[0])
        return media_type if media_type.startswith("image/") else None
    return (
        image_media_type_from_name(block.filename)
        or image_media_type_from_name(block.file_url)
        or image_media_type_from_name(block.file_data)
    )


def document_block_text(block: DocumentBlock) -> str | None:
    """Extract plain-text content from a ``DocumentBlock`` when it carries text.

    ``text``/``content`` sources and base64 ``text/*`` media decode to text;
    binary documents return ``None`` so the caller can degrade or drop them.
    """
    import base64

    source = block.source
    source_type = source.type
    data = source.data

    if source_type in ("text", "content"):
        if isinstance(data, str):
            return data if data else None
        if isinstance(data, list):
            parts: list[str] = []
            for chunk in data:
                if isinstance(chunk, dict):
                    if chunk.get("type") == "text":
                        text = chunk.get("text", "")
                        if text:
                            parts.append(text)
                    else:
                        parts.append(f"[{chunk.get('type', 'content')}]")
                elif isinstance(chunk, str) and chunk:
                    parts.append(chunk)
            return " ".join(parts) if parts else None
        return str(data) if data else None

    if (
        source_type == "base64"
        and isinstance(source.media_type, str)
        and source.media_type.startswith("text/")
    ):
        if not isinstance(data, str) or not data:
            return None
        try:
            decoded = base64.b64decode(data).decode("utf-8", errors="replace")
        except Exception:
            return None
        return decoded or None

    return None


def collapse_text_blocks(blocks: Sequence[ContentBlock], *, drop_empty: bool = False) -> str | None:
    """The ``"\\n"``-joined text when *blocks* are all plain text, else None.

    A text-only tool output travels as one string (Chat Completions tool content is
    a string), so an array of text blocks collapses back to it; a cache breakpoint
    or any other block type keeps the list structured.
    """
    if not blocks:
        return None
    if not all(isinstance(b, TextBlock) and not b.prompt_cache_breakpoint for b in blocks):
        return None
    texts = [b.text for b in blocks if isinstance(b, TextBlock)]
    return "\n".join(text for text in texts if text) if drop_empty else "\n".join(texts)


@dataclass(frozen=True, slots=True)
class LiftedMediaPart[T]:
    """One wire part lifted out of a tool result; *is_image* only labels the turn."""

    part: T
    is_image: bool


def tool_media_label(lifted: Sequence[LiftedMediaPart[Any]]) -> str:
    """The label opening the user turn that carries *lifted* parts."""
    if all(part.is_image for part in lifted):
        return TOOL_MEDIA_IMAGE_LABEL
    return TOOL_MEDIA_CONTENT_LABEL


def lift_tool_media[T](
    content: Any,
    to_media: Callable[[ContentBlock], LiftedMediaPart[T] | None],
) -> tuple[list[ContentBlock], list[LiftedMediaPart[T]]]:
    """Split a tool result's content into lifted media and the blocks left behind.

    A wire with no media slot inside a tool message (Chat Completions
    ``role: "tool"``, Ollama, Cohere ``ToolContent``) lifts what *to_media* renders
    into the following user turn, so a picture in a tool output reaches the model
    instead of a placeholder; the leftovers degrade to text in the tool message.
    """
    if not isinstance(content, list):
        return [], []
    leftovers: list[ContentBlock] = []
    media: list[LiftedMediaPart[T]] = []
    for block in content:
        lifted = to_media(block)
        if lifted is None:
            leftovers.append(block)
        else:
            media.append(lifted)
    return leftovers, media


def tool_message_text(
    blocks: Sequence[ContentBlock],
    *,
    policy: str,
    provider_name: str,
    supported_blocks: frozenset[type[ContentBlock]] | None = None,
    degrade: Callable[[ContentBlock], str] = degrade_block_to_text,
    separator: str = "\n",
) -> str:
    """Render the blocks a tool message must carry as text.

    A block the message cannot hold is degraded rather than lost, even when its
    type is supported (an image with no fetchable source); an unsupported type
    still follows ``policy``, so ``drop`` and ``error`` behave as they do for a
    whole request.
    """
    supported = supported_blocks or frozenset()
    texts: list[str] = []
    for block in blocks:
        if isinstance(block, TextBlock):
            if block.text:
                texts.append(block.text)
            continue
        if type(block) not in supported and not should_degrade_block(
            policy, block, provider_name, supported_blocks=supported
        ):
            continue
        degraded = degrade(block)
        if degraded:
            texts.append(degraded)
    return separator.join(texts)


def tool_call_thought_signature(tool_call: dict) -> tuple[str | None, str | None]:
    """Return ``(value, inferred_origin)`` for a Chat Completions tool call.

    The proxy's own carrier is the top-level ``thought_signature``; Google's
    OpenAI-compatible Gemini wire puts the same credential under
    ``extra_content.google.thought_signature`` (the namespace names the issuer).
    """
    value = tool_call.get("thought_signature")
    if isinstance(value, str) and value:
        return value, None
    extra = tool_call.get("extra_content")
    if isinstance(extra, dict):
        google = extra.get("google")
        if isinstance(google, dict):
            for key in ("thought_signature", "thoughtSignature"):
                google_value = google.get(key)
                if isinstance(google_value, str) and google_value:
                    return google_value, GEMINI_ISSUER
    return None, None


def thinking_chunk_content(part: dict) -> tuple[str, str | None]:
    """Text and signature of a Mistral-style ``content`` thinking chunk.

    Mistral reasoning models put ``{"type": "thinking", "thinking": [{"type":
    "text", "text": ...}], "signature": ...}`` in the assistant's content array
    (and in streaming deltas) instead of a flat ``reasoning_content`` field.
    """
    value = part.get("thinking")
    texts: list[str] = []
    if isinstance(value, str):
        texts.append(value)
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                texts.append(item["text"])
    signature = part.get("signature")
    return "".join(texts), signature if isinstance(signature, str) and signature else None


def parse_reasoning_content(msg: dict) -> ThinkingBlock | RedactedThinkingBlock | None:
    """Parse OpenAI-style reasoning_content into a ThinkingBlock.

    Callers insert the result at the front of the block list (reasoning precedes
    the answer text). Accepts OpenRouter/NanoGPT's ``reasoning`` spelling. A
    segment with no text but a ``reasoning_signature`` or ``encrypted_content``
    is kept: those are integrity payloads verified on replay, so dropping a
    signature-only block breaks interleaved-thinking continuations.
    """
    reasoning_text = msg.get("reasoning_content")
    if not isinstance(reasoning_text, str) or not reasoning_text:
        alternate = msg.get("reasoning")
        if isinstance(alternate, str) and alternate:
            reasoning_text = alternate
    if not isinstance(reasoning_text, str):
        reasoning_text = ""
    encrypted = msg.get("encrypted_content")
    if not isinstance(encrypted, str):
        encrypted = None
    signature = msg.get("reasoning_signature")
    if not isinstance(signature, str):
        signature = None
    if msg.get("reasoning_is_redacted", False):
        # The opaque payload rides ``encrypted_content``; ``reasoning_content`` is
        # only the "[redacted]" display placeholder, so prefer the real payload.
        data = encrypted or reasoning_text
        if not data:
            return None
        redacted_block: RedactedThinkingBlock = RedactedThinkingBlock(data=data)
        untag_block_credential(redacted_block)
        return redacted_block
    if not reasoning_text and not signature and not encrypted:
        return None
    thinking_block = ThinkingBlock(
        thinking=reasoning_text,
        signature=signature,
        encrypted_content=encrypted,
    )
    untag_block_credential(thinking_block)
    return thinking_block


def parse_reasoning_segments(
    msg: dict,
) -> list[tuple[ThinkingBlock | RedactedThinkingBlock, int]]:
    """Parse reasoning segments plus their position relative to tool calls.

    Returns ``(block, after_tool_calls)`` pairs in original order, where the
    position is the number of tool calls that preceded the segment (written by
    the OpenAI protocol formatter as ``after_tool_calls``); callers re-interleave
    reasoning and tool calls as the model emitted them. The single-segment
    fallback has no recorded position and reports ``0``.
    """
    segments = msg.get("reasoning_segments")
    if isinstance(segments, list) and segments:
        parsed: list[tuple[ThinkingBlock | RedactedThinkingBlock, int]] = []
        for segment in segments:
            if not isinstance(segment, dict):
                continue
            position = segment.get("after_tool_calls")
            position = position if isinstance(position, int) and position > 0 else 0
            if segment.get("type") == "redacted":
                data = segment.get("data")
                if isinstance(data, str) and data:
                    parsed.append((RedactedThinkingBlock(data=data), position))
                continue
            text = segment.get("text")
            signature = segment.get("signature")
            encrypted = segment.get("encrypted_content")
            if text or signature or encrypted:
                parsed.append(
                    (
                        ThinkingBlock(
                            thinking=text if isinstance(text, str) else "",
                            signature=signature if isinstance(signature, str) else None,
                            encrypted_content=encrypted if isinstance(encrypted, str) else None,
                        ),
                        position,
                    )
                )
        if parsed:
            untag_block_credentials([block for block, _ in parsed])
            return parsed
    single = parse_reasoning_content(msg)
    return [(single, 0)] if single is not None else []


def parse_reasoning_blocks(msg: dict) -> list[ThinkingBlock | RedactedThinkingBlock]:
    """Parse every reasoning segment from an OpenAI-format assistant message.

    Prefers ``reasoning_segments`` (the multi-segment carrier the OpenAI
    protocol formatter writes for interleaved thinking), falling back to
    ``parse_reasoning_content``; blocks come back in original order.
    """
    return [block for block, _ in parse_reasoning_segments(msg)]


def parse_text_block(part: dict) -> TextBlock | None:
    part_type = part.get("type", "text")
    if part_type == "text":
        text = part.get("text", "")
        cache_control = _parse_text_block_cache_control(part)
        return TextBlock(
            text=text,
            cache_control=cache_control,
            prompt_cache_breakpoint=extract_prompt_cache_breakpoint(part),
        )
    return None


def extract_prompt_cache_breakpoint(part: dict) -> dict[str, Any] | None:
    """Return an OpenAI explicit prompt-cache breakpoint from a content part.

    ``prompt_cache_breakpoint`` (``{"mode": "explicit"}``) is spelled the same
    on Chat Completions and the Responses API (also on content items inside a
    ``function_call_output``). Kept as a verbatim copy of the raw dict so an
    OpenAI target re-emits the client's exact boundary.
    """
    raw = part.get("prompt_cache_breakpoint")
    return dict(raw) if isinstance(raw, dict) else None


def attach_prompt_cache_breakpoint(
    part: dict[str, Any], block: Any, *, supported: bool = True
) -> None:
    """Carry an explicit OpenAI prompt-cache breakpoint onto an emitted part.

    The breakpoint is stored on the unified block and re-emitted verbatim so the
    client's explicit cache boundary reaches the native upstream. ``supported``
    guards emission: only native OpenAI and Responses targets accept the field;
    other Chat Completions providers reject the unknown content-part key.
    """
    if not supported:
        return
    breakpoint = getattr(block, "prompt_cache_breakpoint", None)
    if breakpoint and "prompt_cache_breakpoint" not in part:
        part["prompt_cache_breakpoint"] = breakpoint


def _parse_text_block_cache_control(part: dict) -> CacheControl | None:
    """Extract cache control for a text content part.

    Anthropic-style ``cache_control`` plus OpenAI Responses-style
    ``prompt_cache_breakpoint`` (treated as an ephemeral Anthropic breakpoint).
    """
    raw = part.get("cache_control")
    if raw:
        if isinstance(raw, dict):
            return CacheControl(
                type=raw.get("type", "ephemeral"),
                ttl=raw.get("ttl"),
            )
        return CacheControl(type="ephemeral")
    if part.get("prompt_cache_breakpoint"):
        return CacheControl(type="ephemeral")
    return None


def unparseable_image_placeholder(part_type: str) -> TextBlock:
    """Text placeholder for an image part whose source cannot be parsed.

    Chosen over dropping the part so the model still sees that an image of this
    kind was sent, matching the no-silent-loss behavior for other content.
    """
    return TextBlock(text=f"[{part_type}: unparseable image source]")


def extract_image_reference(part: dict) -> tuple[str, str | None]:
    """Extract ``(url, detail)`` from an OpenAI image content part.

    Accepts the documented object shape and the bare-string shape some
    OpenAI-compatible clients emit. ``detail`` lives inside the object on Chat
    Completions but at the part level on Responses, so both locations are
    checked. An unparseable ``image_url`` yields an empty URL, which callers
    treat as unparseable.
    """
    raw = part.get("image_url")
    if isinstance(raw, dict):
        url = raw.get("url")
        detail = raw.get("detail") or part.get("detail")
    elif isinstance(raw, str):
        url = raw
        detail = part.get("detail")
    else:
        url = ""
        detail = part.get("detail")
    return (url if isinstance(url, str) else ""), detail


def parse_image_block_openai(part: dict) -> ImageBlock | None:
    if part.get("type") != "image_url":
        return None
    url, detail = extract_image_reference(part)
    source = create_image_source_from_url(url)
    if source:
        return ImageBlock(
            source=source,
            detail=detail,
            prompt_cache_breakpoint=extract_prompt_cache_breakpoint(part),
        )
    return None


def parse_image_block_anthropic(part: dict) -> ImageBlock | None:
    if part.get("type") != "image":
        return None
    source = part.get("source", {})
    source_type = source.get("type", "base64")
    if source_type == "file":
        source_type = "file_id"
    data = source.get("data", source.get("url", source.get("file_id", "")))
    return ImageBlock(
        source=ImageSource(
            type=source_type,
            data=data,
            media_type=source.get("media_type"),
        )
    )


def parse_audio_block_anthropic(part: dict) -> AudioBlock | None:
    if part.get("type") != "audio":
        return None
    source = part.get("source", {})
    source_type = source.get("type", "base64")
    if source_type == "file":
        source_type = "file_id"
    data = source.get("data", source.get("url", source.get("file_id", "")))
    return AudioBlock(
        source=AudioSource(
            type=source_type,
            data=data,
            media_type=source.get("media_type"),
        )
    )


def parse_audio_block_openai(part: dict) -> AudioBlock | None:
    """Parse a Chat Completions ``input_audio`` part.

    ``format`` is a container name on Chat Completions and an object on Responses
    (raw PCM carries ``sample_rate``); the object form is kept verbatim in
    ``AudioBlock.extra`` so a Responses upstream gets its sample rate back.
    """
    if part.get("type") != "input_audio":
        return None
    audio = part.get("input_audio") or {}
    data = audio.get("data")
    if not isinstance(data, str):
        data = ""
    raw_format = audio.get("format", "wav")
    extra: dict[str, Any] = {}
    if isinstance(raw_format, dict):
        kept = {key: value for key, value in raw_format.items() if value is not None}
        media_type = raw_format.get("type")
        media_type = media_type if isinstance(media_type, str) else "audio/pcm"
        extra = {"format": kept}
    elif isinstance(raw_format, str) and raw_format:
        media_type = _CHAT_AUDIO_FORMAT_MEDIA_TYPES.get(raw_format, f"audio/{raw_format}")
    else:
        media_type = "audio/wav"
    return AudioBlock(
        source=AudioSource(type="base64", data=data, media_type=media_type),
        prompt_cache_breakpoint=extract_prompt_cache_breakpoint(part),
        extra=extra,
    )


def parse_file_block_openai(part: dict) -> FileBlock | None:
    if part.get("type") != "file":
        return None
    file_info = part.get("file") or {}
    # Accept both the OpenAI nested shape ({"file": {...}}) and the DeepSeek
    # top-level shape ({"file_id": ..., "file_data": ...}); nested wins.
    return FileBlock(
        file_data=file_info.get("file_data") or part.get("file_data"),
        file_url=file_info.get("file_url") or part.get("file_url"),
        file_id=file_info.get("file_id") or part.get("file_id"),
        filename=file_info.get("filename") or part.get("filename"),
        prompt_cache_breakpoint=extract_prompt_cache_breakpoint(part),
    )


def parse_file_block_anthropic(part: dict) -> FileBlock | None:
    if part.get("type") != "file":
        return None
    return FileBlock(
        file_data=part.get("file_data"),
        file_id=part.get("file_id"),
        filename=part.get("filename"),
    )


def parse_video_block_openai(part: dict) -> VideoBlock | None:
    """Parse either OpenAI-dialect video part into a VideoBlock.

    Chat Completions spells a URL ``video_url: {url}``; the Responses API spells it
    ``input_video: {video_url}`` and a handle as ``input_video_reference`` with a
    flat ``file_id``/``video_id``. Both reach a non-OpenAI target from another SDK,
    so both parse here rather than degrading to text before the policy sees them.
    """
    part_type = part.get("type")
    if part_type == "video_url":
        payload = part.get("video_url")
        url = (payload.get("url") if isinstance(payload, dict) else payload) or ""
        source = create_image_source_from_url(url) if isinstance(url, str) else None
        if source is None:
            return None
        return VideoBlock(
            source=VideoSource(
                type=source.type,
                data=source.data,
                media_type=source.media_type,
            )
        )
    if part_type not in ("input_video", "input_video_reference"):
        return None
    # ``execution`` says who inspects the video; the wire field carrying the source
    # already names it, so it rides ``extra`` instead of becoming the source type.
    extra: dict[str, Any] = {}
    if part.get("execution") is not None:
        extra["execution"] = part["execution"]
    for source_type in ("video_id", "file_id"):
        value = part.get(source_type)
        if value:
            return VideoBlock(
                source=VideoSource(type=source_type, data=value, media_type=None),
                extra=extra,
            )
    url = part.get("video_url")
    if not isinstance(url, str) or not url:
        return None
    source = create_image_source_from_url(url)
    if source is None:
        return None
    return VideoBlock(
        source=VideoSource(
            type=source.type,
            data=source.data,
            media_type=source.media_type,
        ),
        extra=extra,
    )


def parse_video_block_anthropic(part: dict) -> VideoBlock | None:
    """Parse an Anthropic-format ``video`` content block into a VideoBlock.

    Anthropic's own API has no video block; MiniMax's Anthropic-compatible
    Messages endpoint does. Parsing to the shared VideoBlock keeps the video
    instead of degrading to a text placeholder when translated to a chat wire.
    MiniMax's source-level knobs (``fps``, ``max_long_side_pixel``) ride in
    ``VideoBlock.extra`` for the Anthropic formatter to replay verbatim.
    """
    if part.get("type") != "video":
        return None
    source = part.get("source")
    if not isinstance(source, dict):
        return None

    source_type = source.get("type", "base64")
    if source_type == "url":
        url = source.get("url", "")
        if not url:
            return None
        parsed = create_image_source_from_url(url)
        if parsed is None:
            return None
        video_source = VideoSource(
            type=parsed.type,
            data=parsed.data,
            media_type=parsed.media_type or source.get("media_type"),
        )
    elif source_type == "base64":
        data = source.get("data", "")
        if not data:
            return None
        video_source = VideoSource(
            type="base64",
            data=data,
            media_type=source.get("media_type"),
        )
    else:
        return None

    extra = {k: v for k, v in source.items() if k not in ("type", "url", "data", "media_type")}
    return VideoBlock(source=video_source, extra=extra)
