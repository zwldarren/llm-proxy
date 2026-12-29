"""The segment accumulator: one engine assembles canonical content blocks.

A turn arrives as interleaved segments (text, thinking with its signature and
encrypted/redacted variants, tool-call arguments, media, refusal) and this
module owns the machine deciding when a segment opens, closes and which
canonical :class:`ContentBlock` it becomes (ADR-0031). Protocols declare a
:class:`SegmentPolicy` and map the returned :class:`SegmentEvent` stream onto
their wire (ADR-0003, ADR-0009); the native/wire rebuilds stay separate
machines by design.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal

from llm_proxy.core.utils import create_image_source_from_url
from llm_proxy.models.content_blocks import (
    AudioBlock,
    ContentBlock,
    CustomToolUseBlock,
    ImageBlock,
    RedactedThinkingBlock,
    RefusalBlock,
    ServerToolUseBlock,
    TextBlock,
    ThinkingBlock,
    ToolUseBlock,
)
from llm_proxy.models.content_blocks.extended import SignatureOrigin
from llm_proxy.models.types import AudioSource
from llm_proxy.serialization.content_parsers import (
    thinking_chunk_content,
    tool_call_thought_signature,
)
from llm_proxy.serialization.tool_arguments import RAW_ARGUMENTS_KEY

#: The segment kinds the engine distinguishes. Wire-only notions (citations,
#: raw provider blocks) stay out until a protocol needs one as an event kind.
DeltaKind = Literal["text", "reasoning", "tool", "media", "refusal"]

#: The order segments close in: canonical content order (reasoning precedes
#: visible content, which precedes tool calls), used both for the eviction
#: a newly-arriving kind performs and for the terminal flush.
_CLOSE_ORDER: tuple[str, ...] = ("reasoning", "text", "refusal", "tool", "media")

ToolVariant = Literal["function", "custom", "server_tool_use"]


class Coexistence(Enum):
    """How tool lanes coexist within one open tool segment.

    ``PARALLEL`` pools calls by provider index (Chat Completions streams
    several concurrently); ``SEQUENTIAL`` closes the open call when a new one
    starts (Anthropic's one-block-at-a-time wire).
    """

    PARALLEL = "parallel"
    SEQUENTIAL = "sequential"


class CursorPolicy(Enum):
    """Who owns the block index the web-search continuation extends.

    ``NONE``: the protocol tracks no cursor (Chat Completions). ``NEXT_FREE``:
    the engine's closed-block count is the next free index (Anthropic).
    """

    NONE = "none"
    NEXT_FREE = "next_free"


@dataclass(frozen=True)
class SegmentPolicy:
    """What a protocol declares about its segments; everything else is engine.

    Fields exist only where two real adapters disagree.
    """

    tool_coexistence: Coexistence = Coexistence.PARALLEL
    cursor: CursorPolicy = CursorPolicy.NONE
    #: Block variant chosen at tool open; ``None`` keeps the structural default
    #: (custom deltas make custom blocks, the server-tool marker is ignored).
    classify_tool: ToolClassifier | None = None
    #: When set, the turn accumulates whole: a delta never evicts other kinds'
    #: open lanes and ``finish()`` closes them in this order (the Gemini-family
    #: converters buffer the entire turn). ``None`` closes a lane on the next
    #: delta of another kind.
    whole_turn_close_order: tuple[DeltaKind, ...] | None = None


@dataclass(frozen=True)
class CanonicalDelta:
    """One segment-bearing fragment, extracted from a canonical delta.

    The engine's feed unit; item-addressed callers build these themselves.
    """

    kind: DeltaKind
    #: Text carried by the segment: visible text, reasoning text, a refusal,
    #: or a tool-arguments fragment (concatenated per lane).
    text: str = ""
    #: Image markdown appended under the lane's separator rule rather than
    #: concatenated blind, so a text lane keeps the newline before an image.
    markdown: str = ""
    #: Reasoning signature fragment (concatenated per lane).
    signature: str | None = None
    #: Which provider produced the signature, stamped on the block.
    signature_origin: SignatureOrigin | None = None
    #: The encrypted reasoning payload (or the opaque redacted one).
    encrypted_content: str | None = None
    is_redacted: bool = False
    #: OpenRouter's structured reasoning array; last non-empty snapshot wins.
    reasoning_details: tuple[dict[str, Any], ...] | None = None
    #: Tool call identity (parallel lanes pool by provider index).
    tool_index: int = 0
    tool_id: str | None = None
    tool_name: str | None = None
    tool_variant: Literal["function", "custom"] | None = None
    #: The converter's server-side marker (``server_tool_use`` on the raw
    #: ``tool_calls`` entry); the Anthropic classifier turns it into a
    #: ``ServerToolUseBlock``, the structural default ignores it.
    server_tool: bool = False
    #: Programmatic tool-call provenance and toolset carried through streaming.
    caller: dict[str, Any] | None = None
    toolset_name: str | None = None
    #: An explicit empty ``thinking_delta`` (omitted thinking) that must render.
    emit_empty: bool = False
    thought_signature: str | None = None
    #: Which provider produced the thought signature, stamped on the block.
    thought_signature_origin: SignatureOrigin | None = None
    #: Media payload: ``{"image": {...}}`` or ``{"audio_data": str,
    #: "audio_transcript": str}``.
    payload: dict[str, Any] | None = None
    #: The wire explicitly carried an arguments/input string (even empty), so
    #: string protocols preserve it instead of synthesizing ``"{}"``.
    args_present: bool = False
    #: Close the open lane of ``kind`` before feeding this delta, so two
    #: same-kind deltas materialize as separate blocks. An item-addressed
    #: caller states its item/part boundary this way; the default merges a
    #: run of same-kind deltas into one block.
    close: bool = False


#: Decides a tool call's block variant at open time. The default is structural
#: (custom vs function); Anthropic overrides it with the web-search rule.
ToolClassifier = Callable[[CanonicalDelta], ToolVariant]


@dataclass(frozen=True)
class SegmentOpened:
    """A segment opened; ``index`` is the block index it will occupy."""

    kind: DeltaKind
    index: int | None
    delta: CanonicalDelta


@dataclass(frozen=True)
class SegmentAppended:
    """A fragment appended to the open segment of its kind."""

    kind: DeltaKind
    index: int | None
    delta: CanonicalDelta


@dataclass(frozen=True)
class SegmentClosed:
    """A segment closed into one or more canonical blocks (a media lane into several)."""

    kind: DeltaKind
    index: int | None
    blocks: tuple[ContentBlock, ...]


SegmentEvent = SegmentOpened | SegmentAppended | SegmentClosed


@dataclass
class _TextLane:
    text: str = ""


@dataclass
class _ReasoningLane:
    text: str = ""
    signature: str = ""
    signature_origin: SignatureOrigin | None = None
    encrypted_content: str | None = None
    is_redacted: bool = False
    details: list[dict[str, Any]] | None = None
    emit_empty: bool = False


@dataclass
class _ToolLane:
    index: int
    id: str = ""
    name: str = ""
    args: str = ""
    args_present: bool = False
    variant: ToolVariant = "function"
    thought_signature: str | None = None
    thought_signature_origin: SignatureOrigin | None = None
    caller: dict[str, Any] | None = None
    toolset_name: str | None = None


@dataclass
class _MediaLane:
    images: list[dict[str, Any]] = field(default_factory=list)
    audio_data: str = ""
    audio_transcript: str = ""
    #: The chunk's inline MIME type; empty falls back to ``audio/wav``.
    audio_media_type: str = ""


def _build_reasoning_block(lane: _ReasoningLane) -> ThinkingBlock | RedactedThinkingBlock:
    """Materialize a reasoning lane; a signature-only segment stays a block.

    A redacted block only falls back to the buffered text, which on that path is
    the ``[redacted]`` display placeholder, never a real payload to echo.
    """
    details = lane.details or None
    extra: dict[str, Any] = {"reasoning_details": details} if details else {}
    if lane.emit_empty:
        extra["_empty_thinking_delta"] = True
    if lane.is_redacted:
        return RedactedThinkingBlock(
            data=lane.encrypted_content or lane.text,
            extra=extra,
            signature_origin=lane.signature_origin,
        )
    return ThinkingBlock(
        thinking=lane.text,
        signature=lane.signature or None,
        signature_origin=lane.signature_origin,
        encrypted_content=lane.encrypted_content,
        extra=extra,
    )


def _build_tool_block(
    lane: _ToolLane,
) -> ToolUseBlock | ServerToolUseBlock | CustomToolUseBlock | None:
    """Materialize one tool call; a call missing its id or name is dropped.

    Function arguments are JSON-parsed at close, falling back to ``{}`` on
    ``JSONDecodeError``/``TypeError``; the ``custom`` variant's freeform input is
    carried verbatim (ADR-0031).
    """
    if not (lane.id and lane.name):
        return None
    raw_arguments: str | None = None
    try:
        if lane.args and lane.variant != "custom":
            import json

            parsed = json.loads(lane.args)
            if not isinstance(parsed, dict):
                raise TypeError("tool arguments must be a JSON object")
            tool_input = parsed
        elif lane.variant != "custom" and lane.args_present:
            tool_input = {}
            raw_arguments = lane.args
        else:
            tool_input = {}
    except ValueError, TypeError:
        tool_input = {}
        raw_arguments = lane.args
    extra: dict[str, Any] = (
        {"thought_signature": lane.thought_signature} if lane.thought_signature else {}
    )
    if raw_arguments is not None:
        extra[RAW_ARGUMENTS_KEY] = raw_arguments
    if lane.caller is not None:
        extra["caller"] = lane.caller
    if lane.toolset_name:
        extra["toolset_name"] = lane.toolset_name
    if lane.variant == "server_tool_use":
        return ServerToolUseBlock(
            id=lane.id,
            name=lane.name,
            input=tool_input,
            extra=extra,
            thought_signature_origin=lane.thought_signature_origin,
        )
    if lane.variant == "custom":
        return CustomToolUseBlock(id=lane.id, name=lane.name, input=lane.args)
    return ToolUseBlock(
        id=lane.id,
        name=lane.name,
        input=tool_input,
        extra=extra,
        thought_signature_origin=lane.thought_signature_origin,
    )


def _build_media_blocks(lane: _MediaLane) -> list[ContentBlock]:
    """Materialize buffered images and audio; an unparseable image URL drops."""
    blocks: list[ContentBlock] = []
    for img in lane.images:
        if isinstance(img, dict) and img.get("type") == "image_url":
            image_url = img.get("image_url") or {}
            source = create_image_source_from_url(image_url.get("url", ""))
            if source:
                blocks.append(ImageBlock(source=source))
    if lane.audio_data:
        blocks.append(
            AudioBlock(
                source=AudioSource(
                    type="base64",
                    data=lane.audio_data,
                    media_type=lane.audio_media_type or "audio/wav",
                    transcript=lane.audio_transcript or None,
                )
            )
        )
    return blocks


class SegmentAccumulator:
    """Assembles canonical content blocks from a streaming turn's segments.

    The single open segment per kind is the core invariant: a delta of one kind
    closes the other kinds' open lanes (in canonical content order) and appends
    to its own; tool lanes pool or evict per policy. :meth:`blocks` is
    observable at any moment, including mid-stream, with open
    text/reasoning/refusal segments projected in their current state; tool and
    media lanes appear only once closed. ``finish()`` is idempotent,
    non-latching and nothing on the assembly path raises (ADR-0031).
    """

    def __init__(self, policy: SegmentPolicy | None = None) -> None:
        self._policy = policy or SegmentPolicy()
        self._closed: list[ContentBlock] = []
        self._open_text: _TextLane | None = None
        self._open_reasoning: _ReasoningLane | None = None
        self._open_refusal: _TextLane | None = None
        self._open_media: _MediaLane | None = None
        # Parallel: pooled by provider index; sequential: the single open call.
        self._open_tools: dict[int, _ToolLane] = {}
        self._open_tool: _ToolLane | None = None
        self._pending_encrypted: str | None = None
        #: Issuer of the held blob, so the block it becomes carries provenance.
        self._pending_encrypted_origin: str | None = None
        #: Whether the held blob is a redacted payload rather than reasoning.
        self._pending_encrypted_redacted: bool = False

    def feed(self, delta: dict[str, Any]) -> tuple[SegmentEvent, ...]:
        """Lower one canonical chat-completions delta and feed its fragments.

        The lowering is canonical-dialect knowledge (``reasoning`` /
        ``reasoning_content``, content parts, tool calls, OpenRouter images,
        audio, refusal), shared by every chat-shaped consumer; malformed members
        are skipped. Returns the ordered segment events: accumulating callers
        ignore them, wire-driving adapters render them.
        """
        if not isinstance(delta, dict):
            return ()
        events: list[SegmentEvent] = []
        for fragment in self._lower(delta):
            events.extend(self.feed_delta(fragment))
        return tuple(events)

    def feed_delta(self, delta: CanonicalDelta) -> tuple[SegmentEvent, ...]:
        """Feed one pre-extracted delta (item-addressed callers use this)."""
        events: list[SegmentEvent] = []
        if (
            delta.close
            and delta.kind == "reasoning"
            and self._open_reasoning is None
            and self._pending_encrypted is not None
        ):
            self._materialize_held_blob()
        if delta.close:
            events.extend(self._close_kind(delta.kind))
        # A held encrypted blob belongs to the reasoning segment that preceded
        # it; when another kind opens, materialize it now so canonical order (and
        # the Anthropic wire block order) keeps the reasoning before the new segment.
        if (
            self._policy.whole_turn_close_order is None
            and delta.kind != "reasoning"
            and self._open_reasoning is None
            and self._pending_encrypted is not None
        ):
            self._materialize_held_blob()
            events.extend(self._close_kind("reasoning"))
        # A delta of one kind closes the other kinds' open lanes in canonical
        # content order. Media is the exception: every current machine buffers
        # it for the whole turn (OpenRouter interleaves image deltas with text),
        # so it never evicts and is never evicted.
        if delta.kind != "media" and self._policy.whole_turn_close_order is None:
            for kind in _CLOSE_ORDER:
                if kind not in (delta.kind, "media"):
                    events.extend(self._close_kind(kind))
        match delta.kind:
            case "reasoning":
                events.extend(self._feed_reasoning(delta))
            case "text":
                events.extend(self._feed_text(delta))
            case "tool":
                events.extend(self._feed_tool(delta))
            case "media":
                events.extend(self._feed_media(delta))
            case "refusal":
                events.extend(self._feed_refusal(delta))
        return tuple(events)

    def close_kind(self, kind: DeltaKind) -> tuple[SegmentEvent, ...]:
        """Close only the open lane of ``kind`` (an explicit wire block end)."""
        return tuple(self._close_kind(kind))

    def finish(self) -> tuple[SegmentEvent, ...]:
        """Close every non-empty lane in the turn's close order.

        Idempotent, and non-latching: feeding afterwards re-opens buffering and
        appends after the finalized blocks.
        """
        self._materialize_held_blob()
        events: list[SegmentEvent] = []
        for kind in self._policy.whole_turn_close_order or _CLOSE_ORDER:
            events.extend(self._close_kind(kind))
        return tuple(events)

    def blocks(self) -> list[ContentBlock]:
        """Every closed block, plus open text/reasoning/refusal projections.

        The returned list is a copy; replacing a closed block is
        :meth:`supersede`'s job.
        """
        result = list(self._closed)
        if self._open_text and self._open_text.text:
            result.append(TextBlock(text=self._open_text.text))
        lane = self._open_reasoning
        if lane and (lane.text or lane.signature or lane.details or lane.encrypted_content):
            result.append(_build_reasoning_block(lane))
        elif lane is None and self._pending_encrypted is not None:
            # Not materialized yet (only ``finish`` opens a lane for it), so the
            # mid-stream reader sees the turn's reasoning too.
            if self._pending_encrypted_redacted:
                result.append(
                    RedactedThinkingBlock(
                        data=self._pending_encrypted,
                        signature_origin=self._pending_encrypted_origin,
                    )
                )
            else:
                result.append(
                    ThinkingBlock(
                        thinking="",
                        encrypted_content=self._pending_encrypted,
                        signature_origin=self._pending_encrypted_origin,
                    )
                )
        if self._open_refusal and self._open_refusal.text:
            result.append(RefusalBlock(refusal=self._open_refusal.text))
        return result

    def cursor(self) -> int | None:
        """The next free block index under ``NEXT_FREE``, else ``None``.

        Blocks emitted at explicit indices never move it.
        """
        if self._policy.cursor is CursorPolicy.NEXT_FREE:
            return len(self._closed)
        return None

    def supersede(self, index: int, block: ContentBlock) -> None:
        """Replace a closed block — the one mutation a caller may perform.

        Typed for the web-search substitution of ``ToolUseBlock`` by
        ``ServerToolUseBlock`` (ADR-0007). An out-of-range index raises.
        """
        if not 0 <= index < len(self._closed):
            raise IndexError(f"no closed block at index {index}")
        self._closed[index] = block

    def adopt(self, block: ContentBlock) -> tuple[SegmentEvent, ...]:
        """Close every open lane, then append a pre-built block as closed.

        For protocol-level blocks outside the segment vocabulary (Anthropic's
        ``raw_content_block`` replay): the block lands after the lanes close, so
        canonical order matches wire order. The adopted block is not announced.
        """
        events: list[SegmentEvent] = []
        for kind in self._policy.whole_turn_close_order or _CLOSE_ORDER:
            events.extend(self._close_kind(kind))
        self._closed.append(block)
        return tuple(events)

    def _lower(self, delta: dict[str, Any]) -> list[CanonicalDelta]:
        """Extract one canonical delta's segment fragments, in content order."""
        fragments: list[CanonicalDelta] = []

        reasoning = delta.get("reasoning_content")
        if not isinstance(reasoning, str) or not reasoning:
            alternate = delta.get("reasoning")
            reasoning = alternate if isinstance(alternate, str) and alternate else ""
        signature = delta.get("reasoning_signature")
        encrypted = delta.get("encrypted_content")
        details = delta.get("reasoning_details")
        has_signature = isinstance(signature, str) and bool(signature)
        has_encrypted = isinstance(encrypted, str) and bool(encrypted)
        has_details = isinstance(details, list) and bool(details)
        emit_empty = bool(delta.get("_thinking_delta"))
        if reasoning or has_signature or has_encrypted or has_details or emit_empty:
            origin = delta.get("signature_origin")
            fragments.append(
                CanonicalDelta(
                    kind="reasoning",
                    text=reasoning,
                    signature=signature if has_signature else None,
                    signature_origin=origin if isinstance(origin, str) and origin else None,
                    encrypted_content=encrypted if has_encrypted else None,
                    is_redacted=bool(delta.get("reasoning_is_redacted")),
                    close=bool(delta.get("_reasoning_close")),
                    reasoning_details=tuple(d for d in details if isinstance(d, dict))
                    if has_details
                    else None,
                    emit_empty=emit_empty,
                )
            )

        content = delta.get("content")
        if content is not None:
            text_parts: list[str] = []
            image_parts: list[str] = []
            if isinstance(content, str):
                if content:
                    text_parts.append(content)
            elif isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    part_type = part.get("type")
                    if part_type == "thinking":
                        # Mistral reasoning models stream reasoning as content
                        # chunks (a ThinkChunk, then text chunks).
                        thinking_text, signature = thinking_chunk_content(part)
                        if thinking_text or signature:
                            fragments.append(
                                CanonicalDelta(
                                    kind="reasoning",
                                    text=thinking_text,
                                    signature=signature,
                                )
                            )
                    elif part_type == "text":
                        text = part.get("text", "")
                        if text:
                            text_parts.append(text)
                    elif part_type == "image_url":
                        url = part.get("image_url", {}).get("url", "")
                        if url:
                            image_parts.append(f"![image]({url})")
            if text_parts or image_parts:
                fragments.append(
                    CanonicalDelta(
                        kind="text",
                        text="".join(text_parts),
                        markdown="\n".join(image_parts),
                    )
                )

        tool_calls = delta.get("tool_calls")
        if isinstance(tool_calls, list):
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                index = tc.get("index", 0)
                index = index if isinstance(index, int) and not isinstance(index, bool) else 0
                custom_raw = tc.get("custom")
                custom: dict[str, Any] | None = custom_raw if isinstance(custom_raw, dict) else None
                function = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                variant: Literal["function", "custom"]
                if custom is not None or tc.get("type") == "custom":
                    variant = "custom"
                else:
                    variant = "function"
                args_present = False
                if (
                    variant == "custom"
                    and custom is not None
                    and isinstance(custom.get("input"), str)
                ):
                    args = custom["input"]
                    args_present = True
                elif isinstance(function.get("arguments"), str):
                    args = function["arguments"]
                    args_present = True
                else:
                    args = ""
                name = (custom or {}).get("name") or function.get("name") or None
                signature, signature_origin = tool_call_thought_signature(tc)
                explicit_origin = tc.get("thought_signature_origin")
                if isinstance(explicit_origin, str) and explicit_origin:
                    signature_origin = explicit_origin
                fragments.append(
                    CanonicalDelta(
                        kind="tool",
                        tool_index=index,
                        tool_id=tc.get("id") if isinstance(tc.get("id"), str) else None,
                        tool_name=name if isinstance(name, str) else None,
                        tool_variant=variant,
                        args_present=args_present,
                        server_tool=bool(tc.get("server_tool_use")),
                        caller=tc.get("caller") if isinstance(tc.get("caller"), dict) else None,
                        toolset_name=tc.get("toolset_name")
                        if isinstance(tc.get("toolset_name"), str)
                        else None,
                        text=args,
                        thought_signature=signature,
                        thought_signature_origin=signature_origin,
                    )
                )

        images = delta.get("images")
        if isinstance(images, list):
            for img in images:
                if isinstance(img, dict):
                    fragments.append(CanonicalDelta(kind="media", payload={"image": img}))

        audio = delta.get("audio")
        if isinstance(audio, dict):
            audio_data = audio.get("data")
            audio_transcript = audio.get("transcript")
            audio_media_type = audio.get("mime_type")
            audio_data = audio_data if isinstance(audio_data, str) else ""
            audio_transcript = audio_transcript if isinstance(audio_transcript, str) else ""
            audio_media_type = audio_media_type if isinstance(audio_media_type, str) else ""
            if audio_data or audio_transcript:
                fragments.append(
                    CanonicalDelta(
                        kind="media",
                        payload={
                            "audio_data": audio_data,
                            "audio_transcript": audio_transcript,
                            "audio_media_type": audio_media_type,
                        },
                    )
                )

        refusal = delta.get("refusal")
        if isinstance(refusal, str) and refusal:
            fragments.append(CanonicalDelta(kind="refusal", text=refusal))

        return fragments

    def _feed_reasoning(self, delta: CanonicalDelta) -> list[SegmentEvent]:
        lane = self._open_reasoning
        events: list[SegmentEvent] = []
        if (
            lane is not None
            and not lane.is_redacted
            and delta.is_redacted
            and (delta.text or delta.signature or delta.reasoning_details)
        ):
            # A redacted marker landing in a non-redacted lane is a *new*
            # upstream block (Anthropic's thinking → redacted_thinking): close
            # the open lane so the canonical list keeps two blocks.
            events.extend(self._close_reasoning())
            lane = None
        if lane is None:
            # An encrypted blob never opens a lane on its own; it waits for
            # the next reasoning fragment to join (ADR-0031).
            if not (delta.text or delta.signature or delta.reasoning_details or delta.emit_empty):
                if delta.encrypted_content:
                    if (
                        self._policy.whole_turn_close_order is None
                        and self._pending_encrypted is not None
                    ):
                        self._materialize_held_blob()
                        events.extend(self._close_reasoning())
                    self._pending_encrypted = delta.encrypted_content
                    self._pending_encrypted_origin = delta.signature_origin
                    self._pending_encrypted_redacted = delta.is_redacted
                return events
            lane = _ReasoningLane()
            if self._pending_encrypted is not None:
                lane.encrypted_content = self._pending_encrypted
                lane.signature_origin = self._pending_encrypted_origin
                lane.is_redacted = self._pending_encrypted_redacted
                self._pending_encrypted = None
                self._pending_encrypted_origin = None
                self._pending_encrypted_redacted = False
            self._open_reasoning = lane
            events.append(SegmentOpened(kind="reasoning", index=self._index(), delta=delta))
        if delta.text:
            lane.text += delta.text
        if delta.emit_empty:
            lane.emit_empty = True
        if delta.signature:
            lane.signature += delta.signature
        if delta.signature_origin:
            lane.signature_origin = delta.signature_origin
        if delta.encrypted_content:
            # A delta's own payload wins over a held one (the machine's rule).
            lane.encrypted_content = delta.encrypted_content
        if delta.is_redacted:
            lane.is_redacted = True
        if delta.reasoning_details:
            lane.details = list(delta.reasoning_details)
        events.append(SegmentAppended(kind="reasoning", index=self._index(), delta=delta))
        return events

    def _feed_text(self, delta: CanonicalDelta) -> list[SegmentEvent]:
        lane = self._open_text
        events: list[SegmentEvent] = []
        if lane is None:
            lane = _TextLane()
            self._open_text = lane
            events.append(SegmentOpened(kind="text", index=self._index(), delta=delta))
        if delta.text:
            lane.text += delta.text
        if delta.markdown:
            lane.text += ("\n" + delta.markdown) if lane.text else delta.markdown
        events.append(SegmentAppended(kind="text", index=self._index(), delta=delta))
        return events

    def _feed_tool(self, delta: CanonicalDelta) -> list[SegmentEvent]:
        events: list[SegmentEvent] = []
        if self._policy.tool_coexistence is Coexistence.SEQUENTIAL:
            lane = self._open_tool
            if lane is not None and delta.tool_id and delta.tool_name:
                # A new call starts: the sequential wire closes the open one.
                events.extend(self._close_tool_sequential())
                lane = None
            if lane is None:
                lane = _ToolLane(index=0, variant=self._variant_for(delta))
                self._open_tool = lane
                events.append(SegmentOpened(kind="tool", index=self._index(), delta=delta))
            self._merge_tool_lane(lane, delta)
            events.append(SegmentAppended(kind="tool", index=self._index(), delta=delta))
            return events

        lane = self._open_tools.get(delta.tool_index)
        if lane is None:
            lane = _ToolLane(index=delta.tool_index, variant=self._variant_for(delta))
            self._open_tools[delta.tool_index] = lane
            events.append(SegmentOpened(kind="tool", index=self._index(), delta=delta))
        self._merge_tool_lane(lane, delta)
        events.append(SegmentAppended(kind="tool", index=self._index(), delta=delta))
        return events

    def _variant_for(self, delta: CanonicalDelta) -> ToolVariant:
        """Classify a tool call at open (ADR-0031: decide-at-open).

        The policy's classifier wins when declared; the default is structural
        (custom vs function).
        """
        if self._policy.classify_tool is not None:
            return self._policy.classify_tool(delta)
        return delta.tool_variant or "function"

    @staticmethod
    def _merge_tool_lane(lane: _ToolLane, delta: CanonicalDelta) -> None:
        if delta.tool_id:
            lane.id = delta.tool_id
        if delta.tool_name:
            lane.name = delta.tool_name
        # The variant is decided once, at open; later fragments carry the
        # structural default and must not clobber the classifier's verdict.
        if delta.args_present:
            lane.args_present = True
        if delta.text:
            lane.args += delta.text
        if delta.thought_signature:
            lane.thought_signature = delta.thought_signature
        if delta.thought_signature_origin:
            lane.thought_signature_origin = delta.thought_signature_origin
        if delta.caller is not None:
            lane.caller = delta.caller
        if delta.toolset_name:
            lane.toolset_name = delta.toolset_name

    def _feed_media(self, delta: CanonicalDelta) -> list[SegmentEvent]:
        lane = self._open_media
        events: list[SegmentEvent] = []
        if lane is None:
            lane = _MediaLane()
            self._open_media = lane
            events.append(SegmentOpened(kind="media", index=self._index(), delta=delta))
        payload = delta.payload or {}
        image = payload.get("image")
        if isinstance(image, dict) and image not in lane.images:
            lane.images.append(image)
        if isinstance(payload.get("audio_data"), str) and payload["audio_data"]:
            lane.audio_data += payload["audio_data"]
        if isinstance(payload.get("audio_transcript"), str) and payload["audio_transcript"]:
            lane.audio_transcript += payload["audio_transcript"]
        if isinstance(payload.get("audio_media_type"), str) and payload["audio_media_type"]:
            lane.audio_media_type = payload["audio_media_type"]
        events.append(SegmentAppended(kind="media", index=self._index(), delta=delta))
        return events

    def _feed_refusal(self, delta: CanonicalDelta) -> list[SegmentEvent]:
        lane = self._open_refusal
        events: list[SegmentEvent] = []
        if lane is None:
            lane = _TextLane()
            self._open_refusal = lane
            events.append(SegmentOpened(kind="refusal", index=self._index(), delta=delta))
        lane.text += delta.text
        events.append(SegmentAppended(kind="refusal", index=self._index(), delta=delta))
        return events

    def _close_kind(self, kind: str) -> list[SegmentEvent]:
        match kind:
            case "reasoning":
                return self._close_reasoning()
            case "text":
                return self._close_text()
            case "refusal":
                return self._close_refusal()
            case "tool":
                return self._close_tools()
            case "media":
                return self._close_media()
        return []

    def _materialize_held_blob(self) -> None:
        """Give a bare encrypted payload its own block when nothing else follows.

        An OpenAI ``store: false`` turn can return a reasoning item whose only
        payload is ``encrypted_content``. The lane machinery holds the blob for the
        text or signature that usually accompanies it (ADR-0031); when the turn
        ends without one, holding it forever dropped the turn's reasoning and the
        next request had nothing to replay.
        """
        if self._pending_encrypted is None or self._open_reasoning is not None:
            return
        lane = _ReasoningLane()
        lane.encrypted_content = self._pending_encrypted
        lane.signature_origin = self._pending_encrypted_origin
        lane.is_redacted = self._pending_encrypted_redacted
        self._pending_encrypted = None
        self._pending_encrypted_origin = None
        self._pending_encrypted_redacted = False
        self._open_reasoning = lane

    def _close_reasoning(self) -> list[SegmentEvent]:
        lane = self._open_reasoning
        if lane is None:
            return []
        self._open_reasoning = None
        if not (lane.text or lane.signature or lane.details or lane.encrypted_content):
            return []
        block = _build_reasoning_block(lane)
        index = self._index()
        self._closed.append(block)
        return [SegmentClosed(kind="reasoning", index=index, blocks=(block,))]

    def _close_text(self) -> list[SegmentEvent]:
        lane = self._open_text
        if lane is None or not lane.text:
            self._open_text = None
            return []
        self._open_text = None
        block = TextBlock(text=lane.text)
        index = self._index()
        self._closed.append(block)
        return [SegmentClosed(kind="text", index=index, blocks=(block,))]

    def _close_refusal(self) -> list[SegmentEvent]:
        lane = self._open_refusal
        if lane is None or not lane.text:
            self._open_refusal = None
            return []
        self._open_refusal = None
        block = RefusalBlock(refusal=lane.text)
        index = self._index()
        self._closed.append(block)
        return [SegmentClosed(kind="refusal", index=index, blocks=(block,))]

    def _close_tools(self) -> list[SegmentEvent]:
        if self._policy.tool_coexistence is Coexistence.SEQUENTIAL:
            return self._close_tool_sequential()
        events: list[SegmentEvent] = []
        for tool_index in sorted(self._open_tools):
            lane = self._open_tools.pop(tool_index)
            block = _build_tool_block(lane)
            if block is None:
                continue
            index = self._index()
            self._closed.append(block)
            events.append(SegmentClosed(kind="tool", index=index, blocks=(block,)))
        return events

    def _close_tool_sequential(self) -> list[SegmentEvent]:
        lane = self._open_tool
        if lane is None:
            return []
        self._open_tool = None
        block = _build_tool_block(lane)
        if block is None:
            return []
        index = self._index()
        self._closed.append(block)
        return [SegmentClosed(kind="tool", index=index, blocks=(block,))]

    def _close_media(self) -> list[SegmentEvent]:
        lane = self._open_media
        if lane is None:
            return []
        self._open_media = None
        blocks = tuple(_build_media_blocks(lane))
        if not blocks:
            return []
        index = self._index()
        self._closed.extend(blocks)
        return [SegmentClosed(kind="media", index=index, blocks=blocks)]

    def _index(self) -> int | None:
        """The next free block index under ``NEXT_FREE``, else ``None``.

        Always measured before an append, so open and close events pair on it.
        """
        if self._policy.cursor is CursorPolicy.NEXT_FREE:
            return len(self._closed)
        return None
