"""Anthropic SSE wire for canonical ``chat.completion.chunk`` payloads.

Protocol-side transformer; the provider-side chunk converter lives in
``serialization/anthropic/streaming_converter.py``.
"""

import json
from typing import Any

import orjson

from llm_proxy.core.exceptions import ProviderError
from llm_proxy.core.reasoning_credentials import tag_credential
from llm_proxy.core.utils import server_tool_id
from llm_proxy.models import RawBlock, RedactedThinkingBlock, ThinkingBlock
from llm_proxy.models.content_blocks import ContentBlock
from llm_proxy.models.finish_reasons import to_anthropic_stop_reason
from llm_proxy.models.tools import is_web_search_tool_name
from llm_proxy.models.types import Usage
from llm_proxy.protocols.anthropic.usage_payload import build_usage_payload
from llm_proxy.serialization._shared_degradation import (
    image_url_from_part,
    media_type_placeholder,
    media_url_placeholder,
)
from llm_proxy.serialization.anthropic import (
    ANTHROPIC_USAGE_EXTENSION_KEYS,
    parse_usage_and_provider_extras,
)
from llm_proxy.serialization.anthropic.citations import (
    to_anthropic_citation,
    url_citation_visible_text,
)
from llm_proxy.serialization.content_parsers import REDACTED_THINKING_TEXT
from llm_proxy.serialization.usage import UsageAccumulator
from llm_proxy.streaming.accumulation import (
    CanonicalDelta,
    Coexistence,
    CursorPolicy,
    SegmentAccumulator,
    SegmentClosed,
    SegmentEvent,
    SegmentOpened,
    SegmentPolicy,
    ToolVariant,
)
from llm_proxy.streaming.sse_parse import iter_sse_data_events, parse_sse_data_line
from llm_proxy.streaming.transformer import (
    PendingTerminalState,
    StreamingTransformer,
)


def _media_placeholder(frag: CanonicalDelta) -> str | None:
    """Text stand-in for an opened media segment, or None when it names no media.

    Messages carries no audio block and an image is input-only, so the URL or media
    type rides a text block instead of the segment being dropped.
    """
    payload = frag.payload or {}
    image = payload.get("image")
    if isinstance(image, dict):
        url = image_url_from_part(image)
        if url:
            return media_url_placeholder("Image", url)
        return media_type_placeholder("Image", None)
    if payload.get("audio_data") is not None:
        mime_type = payload.get("audio_media_type")
        return media_type_placeholder("Audio", mime_type if isinstance(mime_type, str) else None)
    return None


def _thinking_block_start() -> dict[str, Any]:
    """The official ``thinking`` block-start shape.

    ``signature`` is required on the block; omitting it makes SDK clients reject
    the event.
    """
    return {"type": "thinking", "thinking": "", "signature": ""}


def _bridged_signature(origin: Any, payload: str) -> str:
    """Tag a foreign credential the way the non-streaming formatter does."""
    if origin in (None, "anthropic"):
        return payload
    return tag_credential(origin, payload) or payload


def _validate_tool_arguments(raw: str, name: str) -> None:
    """Reject a complete non-object or unparseable final argument payload."""
    if not raw.strip():
        return
    try:
        parsed = json.loads(raw)
    except ValueError:
        # A partial JSON stream is allowed to be invalid until its final chunk.
        return
    if not isinstance(parsed, dict):
        raise ProviderError(
            message=(
                f"Tool call '{name}' arguments are not a JSON object and cannot be "
                f"emitted on the Anthropic wire: {raw!r}"
            ),
            error_type="api_error",
            status_code=502,
            provider_name="anthropic",
        )


def _message_delta_usage(usage: dict) -> dict:
    """Shape the terminal ``message_delta`` usage block.

    The single usage builder emits the exclusive ``input_tokens`` and every
    ``MessageDeltaUsage`` field; ``service_tier`` belongs to the full ``Usage``
    object on ``message_start``.
    """
    return build_usage_payload(usage, delta=True)


class AnthropicStreamingTransformer(PendingTerminalState, StreamingTransformer):
    """Transform OpenAI SSE chunks to Anthropic SSE format."""

    # Native frames carry the content the canonical path builds blocks from, so
    # the native tier can log a reassembled body too (see accumulate_native_frame).
    native_frame_accumulation = True

    # Renders results as web_search_tool_result blocks and the count on message_delta.
    supports_web_search_continuation = True

    def __init__(
        self,
        model: str = "",
        request_id: str | None = None,
        estimated_input_tokens: int = 0,
        intercept_web_search: bool = True,
    ):
        super().__init__(model, request_id)
        self._intercept_web_search = intercept_web_search
        # Emission state: what the client's message_start/message_delta carry.
        self._input_tokens = estimated_input_tokens
        self._output_tokens = 0
        # What the proxy bills from: the canonical parse of the same usage blocks
        # (ADR-0025). This transformer consumes canonical chunks, so chat dialect.
        self._usage = UsageAccumulator("chat")
        self._sent_message_start = False
        self._current_block_index = 0
        # The kind of block open on the wire. The engine tracks lanes; the two
        # views differ where the wire has blocks the canonical model does not
        # (estimated-tokens thinking, citations text) or the reverse.
        self._wire_open_kind: str | None = None
        # Why the wire-open block exists: ``engine`` — a lane backs it;
        # ``closed`` — the lane closed and the wire block lingers until a visible
        # boundary needs the slot; ``wire_only``/``adoptable`` — no live lane, so
        # a later segment of the same kind adopts it.
        self._wire_block_state: str = "engine"
        # Whether the wire-open block is ``redacted_thinking``: its payload is
        # complete in the start event, so the canonical ``[redacted]``
        # placeholder must never be rendered as a delta inside it.
        self._wire_is_redacted = False
        # Whether the current wire thinking block already emitted a signature_delta.
        self._wire_signature_emitted = False
        # The wire keeps Anthropic's rule that thinking never resumes after text;
        # the canonical model no longer enforces it (ADR-0031).
        self._text_output_started = False
        # Accumulated visible text for slicing ``cited_text`` when another
        # provider's ``url_citation`` annotation is projected onto Anthropic.
        self._citations_text = ""
        # Wire-side tool call buffers keyed by source index so interleaved
        # argument fragments never bleed into another call's block.
        self._tool_entries: dict[int, dict[str, Any]] = {}
        self._tool_order: list[int] = []
        self._open_tool_source: int | None = None
        self._deferred_reasoning_text = ""
        self._deferred_reasoning_empty = False
        self._saw_refusal = False
        self._saw_terminal = False
        # Segment engine for the canonical blocks (ADR-0031): parallel tool
        # lanes pool by provider index; the wire renderer emits them sequentially.
        self._segments = SegmentAccumulator(
            SegmentPolicy(
                tool_coexistence=Coexistence.PARALLEL,
                cursor=CursorPolicy.NEXT_FREE,
                classify_tool=self._classify_tool,
            )
        )
        # Which tier this instance serves, flipped by the first native frame. The
        # routing behind ``get_accumulated_output``/``flush_pending_accumulation``
        # stays stable for the instance's whole life.
        self._native_tier = False
        # Pending terminal state is owned by ``PendingTerminalState``; captured in
        # ``_transform_openai_chunk`` and flushed in ``finalize``. The
        # cache-diagnostics beta object is replayed inside message_start.
        self._pending_diagnostics: dict[str, Any] | None = None
        # Cache-diagnostics beta for the log, kept apart from the pending one that
        # ``message_start`` clears: ``null`` is a meaningful state, so presence is
        # tracked rather than truthiness.
        self._has_log_diagnostics = False
        self._log_diagnostics: Any = None
        # Native-frame accumulation for the log (see accumulate_native_frame): the
        # block being built by wire ``index``, plus buffered ``input_json_delta``.
        self._native_blocks: dict[int, dict[str, Any]] = {}
        self._native_partial_json: dict[int, str] = {}
        # Closed native blocks by wire index: a flush re-queues them so the logged
        # body stays in index order even when several blocks were left open.
        self._native_log_blocks: dict[int, RawBlock] = {}
        # Native passthrough keeps its own wire-rebuilt list, the RawBlocks
        # replayed verbatim into the log body (ADR-0015); the converted tier's
        # canonical blocks live in the segment engine (ADR-0031).
        self._accumulated_output: list[ContentBlock] = []
        # Where native blocks start in ``_accumulated_output``; None until the first.
        self._native_output_start: int | None = None
        # Raw usage payloads from native ``message_start``/``message_delta``, kept
        # for the usage-level extras the non-streaming parser collects.
        self._native_usage: dict[str, Any] = {}
        # Top-level ``service_tier`` off ``message_start`` (usage wins upstream).
        self._native_service_tier: str | None = None

    def accumulate_native_frame(self, frame: str | dict[str, Any]) -> None:
        """Accumulate one Anthropic-native frame for the request log.

        Native passthrough forwards events verbatim, so the side-effect
        accumulation in :meth:`transform` never runs. Each block is rebuilt
        exactly as the client received it and stored as a ``RawBlock`` holding
        its Anthropic payload, beta blocks the internal model does not represent
        included.
        """
        if isinstance(frame, dict):
            self._native_tier = True
            self._accumulate_native_event("", frame)
            return
        if not isinstance(frame, str) or not frame.strip():
            return
        self._native_tier = True
        for event_type, payload in iter_sse_data_events(frame):
            if isinstance(payload, dict):
                self._accumulate_native_event(event_type, payload)

    def flush_pending_accumulation(self) -> None:
        """Queue blocks left open when the stream ended before ``content_block_stop``.

        An abort or upstream cut ends the stream without the closing events, so
        the partial block would be missing from the log; queued blocks are
        re-emitted in wire ``index`` order. The converted tier flushes the segment
        engine instead — the native rebuild is outside its scope (ADR-0031).
        """
        if self._native_tier:
            for index in sorted(self._native_blocks):
                self._close_native_block(index)
            if self._native_output_start is None:
                return
            self._accumulated_output[self._native_output_start :] = [
                self._native_log_blocks[index] for index in sorted(self._native_log_blocks)
            ]
            self._native_log_blocks.clear()
            self._native_output_start = None
            return
        self._segments.finish()

    def get_accumulated_output(self) -> list[ContentBlock]:
        """The canonical blocks of the stream.

        The native tier accumulates ``RawBlock``s on the base list; the converted
        tier reads the segment engine (ADR-0031).
        """
        if self._native_tier:
            return self._accumulated_output
        return self._segments.blocks()

    def supersede(self, index: int, block: ContentBlock) -> None:
        """Replace a closed canonical block, as the web-search interception needs.

        It substitutes the fulfilled ``ToolUseBlock`` with a
        ``ServerToolUseBlock``; the verb routes by the same tier flag as
        :meth:`get_accumulated_output`.
        """
        if self._native_tier:
            self._accumulated_output[index] = block
            return
        self._segments.supersede(index, block)

    def adopt(self, block: ContentBlock) -> tuple[SegmentEvent, ...]:
        """Close every open lane, then append a pre-built block as closed.

        The converted path's window for blocks outside the segment vocabulary
        (``raw_content_block`` replays); see :meth:`SegmentAccumulator.adopt`.
        """
        return self._segments.adopt(block)

    def get_terminal_provider_info(self) -> dict[str, Any] | None:
        """Terminal extras for the reassembled log body.

        Mirrors the non-streamed ``provider_info`` so both log the same fields:
        the terminal extras plus the usage-level ones the formatter re-emits
        inside ``usage``. Read before ``finalize`` flushes the pending state.
        """
        info: dict[str, Any] = self._provider_extras()
        if self._pending_stop_sequence:
            info["stop_sequence"] = self._pending_stop_sequence
        if self._pending_stop_details:
            info["stop_details"] = self._pending_stop_details
        if self._pending_container:
            info["container"] = self._pending_container
        if self._has_log_diagnostics:
            info["diagnostics"] = self._log_diagnostics
        if self._pending_safeguard_results is not None:
            info["safeguard_results"] = self._pending_safeguard_results
        return info or None

    def _provider_extras(self) -> dict[str, Any]:
        """Usage-level extras, as the non-streaming parse puts them in ``provider_info``.

        ``parse_usage_and_provider_extras`` owns which keys belong there, so the
        streamed and non-streamed bodies stay equal. Only one of ``_pending_usage``
        (converted) and ``_native_usage`` (native frames) is ever filled.
        """
        _, extras = parse_usage_and_provider_extras(
            {"usage": {**(self._pending_usage or {}), **self._native_usage}}
        )
        if self._native_service_tier is not None:
            # Same precedence as the non-streaming parse: usage wins, the
            # top-level field fills in when usage carries none.
            extras.setdefault("service_tier", self._native_service_tier)
        return extras

    def _merge_native_usage(self, usage: Any) -> None:
        """Fold one native ``usage`` payload into the logged body's extras."""
        if not isinstance(usage, dict):
            return
        for key, value in usage.items():
            if value is not None:
                self._native_usage[key] = value

    def _accumulate_native_event(self, event_type: str | None, payload: dict[str, Any]) -> None:
        event = payload.get("type") or event_type
        if event == "message_start":
            message = payload.get("message")
            if isinstance(message, dict):
                message_id = message.get("id")
                if isinstance(message_id, str) and message_id:
                    # Frames are forwarded verbatim, so the client saw the
                    # upstream's id; the log echoes it, not the generated one.
                    self.response_id = message_id
                if "diagnostics" in message:
                    self._has_log_diagnostics = True
                    self._log_diagnostics = message["diagnostics"]
                # ``message`` is the full response shape: capture the terminal
                # extras a non-streaming parse would read off it.
                self._merge_native_usage(message.get("usage"))
                self.capture_stop_sequence(message.get("stop_sequence"))
                self.capture_stop_details(message.get("stop_details"))
                self.capture_container(message.get("container"))
                service_tier = message.get("service_tier")
                if isinstance(service_tier, str) and service_tier:
                    self._native_service_tier = service_tier
        elif event == "content_block_start":
            index = payload.get("index")
            block = payload.get("content_block")
            if isinstance(index, int) and isinstance(block, dict):
                self._native_blocks[index] = dict(block)
        elif event == "content_block_delta":
            self._accumulate_native_delta(payload)
        elif event == "content_block_stop":
            self._close_native_block(payload.get("index"))
        elif event == "message_delta":
            delta = payload.get("delta")
            if isinstance(delta, dict):
                # For the log body: the formatter would otherwise default every
                # stream to ``end_turn``, hiding truncation and tool turns.
                self.capture_stop_reason(delta.get("stop_reason"))
                self.capture_stop_sequence(delta.get("stop_sequence"))
                self.capture_stop_details(delta.get("stop_details"))
                self.capture_container(delta.get("container"))
            self._merge_native_usage(payload.get("usage"))

    def _accumulate_native_delta(self, payload: dict[str, Any]) -> None:
        index = payload.get("index")
        delta = payload.get("delta")
        if not isinstance(index, int) or not isinstance(delta, dict):
            return
        block = self._native_blocks.get(index)
        if block is None:
            return
        delta_type = delta.get("type", "")
        if delta_type == "input_json_delta":
            partial = delta.get("partial_json")
            if isinstance(partial, str):
                self._native_partial_json[index] = (
                    self._native_partial_json.get(index, "") + partial
                )
            return
        if delta_type == "citations_delta":
            citation = delta.get("citation")
            if isinstance(citation, dict):
                existing = block.get("citations")
                citations = list(existing) if isinstance(existing, list) else []
                citations.append(citation)
                block["citations"] = citations
            return
        # ``text_delta``, ``thinking_delta``, ``signature_delta`` and future
        # deltas append onto the matching key of the block opened at start.
        for key, value in delta.items():
            if key == "type":
                continue
            existing = block.get(key)
            if isinstance(existing, str) and isinstance(value, str):
                block[key] = existing + value
            else:
                block[key] = value

    def _close_native_block(self, index: Any) -> None:
        if not isinstance(index, int):
            return
        block = self._native_blocks.pop(index, None)
        if block is None:
            return
        partial = self._native_partial_json.pop(index, "")
        if partial:
            try:
                block["input"] = orjson.loads(partial)
            except orjson.JSONDecodeError:
                block["input"] = {}
        raw = RawBlock(provider_type=f"anthropic:{block.get('type', 'unknown')}", data=block)
        if self._native_output_start is None:
            # First native block: everything queued from here on is native, so a
            # flush can re-queue the tail in wire order.
            self._native_output_start = len(self._accumulated_output)
        self._native_log_blocks[index] = raw
        self._accumulated_output.append(raw)

    @classmethod
    def continuation(
        cls,
        model: str,
        request_id: str,
        start_index: int,
        *,
        intercept_web_search: bool = True,
    ) -> AnthropicStreamingTransformer:
        """Create a transformer that continues an existing stream.

        Skips the already-emitted message_start and starts block indices at
        ``start_index``; ``intercept_web_search`` is forwarded so both hops agree
        on whether the proxy executes searches.
        """
        instance = cls(
            model=model, request_id=request_id, intercept_web_search=intercept_web_search
        )
        instance._sent_message_start = True
        instance._current_block_index = start_index
        return instance

    def block_cursor(self) -> int:
        """Absolute next content-block index (result blocks don't advance it)."""
        return self._current_block_index

    def continuation_start_index(self, result_count: int, fallback: int) -> int:
        """Next free block index after ``result_count`` emitted result blocks."""
        return self._current_block_index + result_count

    def transform(self, chunk: str | dict[str, Any]) -> str | None:
        """Transform a chunk into Anthropic SSE events, or None when filtered."""
        if isinstance(chunk, dict):
            return self._transform_openai_chunk(chunk)

        if not chunk or not chunk.strip():
            return None

        # Skip non-data lines and the exact [DONE] sentinel; model text may
        # legitimately contain the string "[DONE]".
        data = parse_sse_data_line(chunk)
        if not data or data == "[DONE]":
            return None

        try:
            parsed = orjson.loads(data)
            return self._transform_openai_chunk(parsed)
        except orjson.JSONDecodeError:
            return None

    def _transform_openai_chunk(self, chunk: dict) -> str | None:
        result_chunks = []

        choices = chunk.get("choices", [])
        usage = chunk.get("usage")
        if chunk.get("_stream_terminal"):
            self._saw_terminal = True

        if usage:
            input_tokens = self._extract_input_tokens(usage)
            output_tokens = self._extract_output_tokens(usage)
            if input_tokens > 0 or self._input_tokens == 0:
                self._input_tokens = input_tokens
            if output_tokens > 0 or self._output_tokens == 0:
                self._output_tokens = output_tokens
            # Billing reads the canonical record; the counters above are emission
            # state for the client's own usage blocks.
            self._usage.observe(chunk)
            normalized_usage = self._normalize_usage(usage)
            # Missing counters keep the emission state already computed (e.g. the
            # prompt estimate or the earlier message_start input), never zero.
            normalized_usage.setdefault("input_tokens", self._input_tokens)
            normalized_usage.setdefault("output_tokens", self._output_tokens)
            # Fold before message_start so its ``usage`` carries the full shape
            # (cache keys, server_tool_use).
            self.fold_usage(normalized_usage)
            if not choices:
                self._saw_terminal = True
        # Capture before message_start so the first message already carries it.
        if "diagnostics" in chunk:
            diag = chunk["diagnostics"]
            if diag is not None:
                self._pending_diagnostics = diag
            self._has_log_diagnostics = True
            self._log_diagnostics = diag

        top_level_events: tuple[SegmentEvent, ...] = ()
        encrypted = chunk.get("encrypted_content")
        if isinstance(encrypted, str) and encrypted:
            top_level_events = self._segments.feed(
                {
                    "encrypted_content": encrypted,
                    "signature_origin": chunk.get("signature_origin"),
                    "_reasoning_close": chunk.get("_reasoning_close"),
                }
            )

        if not self._sent_message_start and (choices or usage):
            self._sent_message_start = True
            result_chunks.append(
                self._message_start(
                    input_tokens=self._input_tokens,
                    output_tokens=self._output_tokens,
                )
            )
        if top_level_events:
            if not self._sent_message_start:
                self._sent_message_start = True
                result_chunks.append(
                    self._message_start(
                        input_tokens=self._input_tokens,
                        output_tokens=self._output_tokens,
                    )
                )
            self._render_segments(top_level_events, result_chunks)

        if choices:
            for choice in choices:
                if choice is None:
                    continue
                delta = choice.get("delta", {})
                if not isinstance(delta, dict):
                    delta = {}
                finish_reason = choice.get("finish_reason")
                if finish_reason:
                    self._saw_terminal = True
                self._accumulate_citation_text(delta)

                # This adapter renders the wire from the engine's segment events.
                if delta:
                    block_end = delta.get("_content_block_end")
                    if "tool_calls" in delta:
                        delta = self._prepare_tool_delta(delta, result_chunks)
                    feed_delta = {} if block_end and set(delta) == {"_content_block_end"} else delta
                    if feed_delta:
                        self._render_segments(
                            self._segments.feed(feed_delta),
                            result_chunks,
                            estimated=feed_delta.get("reasoning_estimated_tokens"),
                        )
                    if block_end:
                        self._handle_block_end(block_end, result_chunks)
                    self._drain_tool_wire(result_chunks)

                # Server-side tool results from the converter
                # (web_search_tool_result, container_upload, ...): replay as a
                # start+stop pair so native-shaped clients keep the full block.
                raw_block = delta.get("raw_content_block")
                if isinstance(raw_block, dict):
                    self._render_segments(
                        self._segments.adopt(
                            RawBlock(
                                provider_type=f"anthropic:{raw_block.get('type', 'unknown')}",
                                data=raw_block,
                            )
                        ),
                        result_chunks,
                    )
                    # adopt() closes the lanes, but wire stops are lazy: free the
                    # open wire block's slot so the replay starts at a fresh index.
                    self._flush_wire_block(result_chunks)
                    result_chunks.append(
                        self._content_block_start(self._current_block_index, raw_block)
                    )
                    result_chunks.append(self._content_block_stop(self._current_block_index))
                    self._current_block_index += 1
                    if str(raw_block.get("type", "")).endswith("_tool_result"):
                        # Server-tool results begin a new thinking phase.
                        self._text_output_started = False

                # Citations attach only to text blocks: close any tool/thinking
                # block first, then land the citation on a (possibly fresh) text
                # block. They are wire-only; the canonical TextBlock lacks them.
                citation = delta.get("citations")
                if isinstance(citation, dict):
                    self._emit_wire_citation(citation, result_chunks)

                annotations = delta.get("annotations")
                if isinstance(annotations, list):
                    for annotation in annotations:
                        converted = to_anthropic_citation(annotation, self._citations_text)
                        if converted is not None:
                            self._emit_wire_citation(converted, result_chunks)
                        else:
                            link = url_citation_visible_text(annotation)
                            if link is not None:
                                self._emit_visible_link(link, result_chunks)

                if finish_reason:
                    self._flush_all_tool_calls(result_chunks)
                    # Close the lanes: the interceptor reads the canonical blocks right
                    # after this chunk. finish() is idempotent and non-latching
                    # (ADR-0031), so finalize's call is a no-op.
                    self._render_segments(self._segments.finish(), result_chunks)
                    self._flush_wire_block(result_chunks)
                    mapped_reason = self._map_finish_reason(finish_reason)
                    if self._saw_refusal and mapped_reason == "end_turn":
                        mapped_reason = "refusal"
                    self.capture_stop_reason(mapped_reason)
                # Native terminal fields on the canonical channel. Read regardless
                # of finish_reason so finalize replays them even without one.
                self.capture_stop_sequence(choice.get("stop_sequence"))
                self.capture_stop_details(choice.get("stop_details"))
                self.capture_container(choice.get("container"))
                # Server-side auto mode: classifier results on the terminal chunk,
                # replayed inside the terminal message_delta.
                self.capture_safeguard_results(choice.get("safeguard_results"))

        return "".join(result_chunks) if result_chunks else None

    def _accumulate_citation_text(self, delta: dict[str, Any]) -> None:
        content = delta.get("content")
        if isinstance(content, str):
            self._citations_text += content
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    text = part.get("text")
                    if isinstance(text, str):
                        self._citations_text += text

    def _emit_visible_link(self, text: str, result_chunks: list[str]) -> None:
        """Render a URL annotation as visible text when no Anthropic citation fits."""
        if self._wire_open_kind in ("tool", "reasoning", "refusal"):
            self._flush_wire_block(result_chunks)
        if self._wire_open_kind != "text":
            result_chunks.append(
                self._content_block_start(self._current_block_index, {"type": "text", "text": ""})
            )
            self._wire_open_kind = "text"
            self._wire_block_state = "wire_only"
        self._text_output_started = True
        result_chunks.append(
            self._content_block_delta(
                self._current_block_index, {"type": "text_delta", "text": f" {text}"}
            )
        )

    def _prepare_tool_delta(
        self, delta: dict[str, Any], result_chunks: list[str]
    ) -> dict[str, Any]:
        """Collect interleaved tool-call fragments into per-index wire buffers."""
        raw_calls = delta.get("tool_calls")
        if not isinstance(raw_calls, list):
            return delta
        new_calls = []
        for tc in raw_calls:
            if not isinstance(tc, dict):
                continue
            tc = dict(tc)
            index = tc.get("index", 0)
            index = index if isinstance(index, int) and not isinstance(index, bool) else 0
            raw_function = tc.get("function")
            function: dict[str, Any] = raw_function if isinstance(raw_function, dict) else {}
            raw_arguments = function.get("arguments")
            args_text = raw_arguments if isinstance(raw_arguments, str) else ""
            entry: dict[str, Any] | None = self._tool_entries.get(index)
            if entry is None:
                entry = {
                    "id": "",
                    "name": "",
                    "args": "",
                    "server": False,
                    "caller": None,
                    "toolset_name": None,
                    "opened": False,
                    "wire_args_len": 0,
                }
                self._tool_entries[index] = entry
                self._tool_order.append(index)
            raw_id = tc.get("id")
            if isinstance(raw_id, str) and raw_id:
                entry["id"] = raw_id
            raw_name = function.get("name")
            if isinstance(raw_name, str) and raw_name:
                entry["name"] = raw_name
            if isinstance(tc.get("caller"), dict):
                entry["caller"] = tc["caller"]
            if isinstance(tc.get("toolset_name"), str) and tc["toolset_name"]:
                entry["toolset_name"] = tc["toolset_name"]
            if tc.get("server_tool_use"):
                entry["server"] = True
            if (
                entry["id"]
                and entry["name"]
                and not entry["server"]
                and is_web_search_tool_name(entry["name"])
                and self._intercept_web_search
            ):
                entry["server"] = True
            if entry["server"] and entry["id"] and not entry["id"].startswith("srvtoolu_"):
                entry["id"] = server_tool_id(entry["id"])
                tc["id"] = entry["id"]
            if args_text:
                entry["args"] += args_text
                _validate_tool_arguments(entry["args"], entry.get("name", ""))
                if entry["opened"] and self._open_tool_source == index:
                    result_chunks.append(
                        self._content_block_delta(
                            self._current_block_index,
                            {"type": "input_json_delta", "partial_json": args_text},
                        )
                    )
                    entry["wire_args_len"] = len(entry["args"])
            new_calls.append(tc)
        return {**delta, "tool_calls": new_calls}

    def _drain_tool_wire(self, result_chunks: list[str]) -> None:
        """Open/stream/close buffered tool calls in source order as they complete."""
        while self._tool_order:
            index = self._tool_order[0]
            entry = self._tool_entries.get(index)
            if entry is None:
                self._tool_order.pop(0)
                continue
            if not entry["opened"]:
                if not (entry["id"] and entry["name"]):
                    return
                if self._wire_open_kind is not None:
                    self._flush_wire_block(result_chunks)
                block_type = (
                    "server_tool_use"
                    if entry["server"]
                    or self._classify_tool(
                        CanonicalDelta(
                            kind="tool", tool_name=entry["name"], server_tool=entry["server"]
                        )
                    )
                    == "server_tool_use"
                    else "tool_use"
                )
                block: dict[str, Any] = {
                    "type": block_type,
                    "id": entry["id"],
                    "name": entry["name"],
                    "input": {},
                }
                if entry["caller"] is not None:
                    block["caller"] = entry["caller"]
                if entry["toolset_name"] and block_type == "tool_use":
                    block["toolset_name"] = entry["toolset_name"]
                result_chunks.append(self._content_block_start(self._current_block_index, block))
                self._wire_open_kind = "tool"
                self._wire_block_state = "engine"
                self._open_tool_source = index
                entry["opened"] = True
                pending = entry["args"][entry["wire_args_len"] :]
                if pending:
                    result_chunks.append(
                        self._content_block_delta(
                            self._current_block_index,
                            {"type": "input_json_delta", "partial_json": pending},
                        )
                    )
                    entry["wire_args_len"] = len(entry["args"])
            complete = False
            if entry["args"]:
                try:
                    parsed_args = orjson.loads(entry["args"])
                except orjson.JSONDecodeError:
                    parsed_args = None
                    complete = False
                else:
                    if isinstance(parsed_args, dict):
                        complete = True
                    elif parsed_args is not None:
                        _validate_tool_arguments(entry["args"], entry.get("name", ""))
            if not complete:
                return
            self._close_tool_wire(index, result_chunks)

    def _close_tool_wire(self, index: int, result_chunks: list[str]) -> None:
        entry = self._tool_entries.pop(index, None)
        if index in self._tool_order:
            self._tool_order.remove(index)
        if self._open_tool_source == index:
            self._flush_wire_block(result_chunks)
            self._open_tool_source = None
        elif entry is not None and entry.get("opened"):
            # Should not happen; close at the current slot so indices stay paired.
            self._flush_wire_block(result_chunks)

    def _flush_all_tool_calls(self, result_chunks: list[str]) -> None:
        """Emit every buffered tool call on a terminal boundary (complete or not)."""
        guard = 0
        while self._tool_order and guard < 1000:
            guard += 1
            index = self._tool_order[0]
            entry = self._tool_entries[index]
            if entry["args"]:
                try:
                    parsed_args = orjson.loads(entry["args"])
                except orjson.JSONDecodeError:
                    raise ProviderError(
                        message=(
                            f"Tool call '{entry.get('name', '')}' arguments are not valid "
                            f"JSON: {entry['args']!r}"
                        ),
                        error_type="api_error",
                        status_code=502,
                        provider_name="anthropic",
                    ) from None
                if not isinstance(parsed_args, dict):
                    _validate_tool_arguments(entry["args"], entry.get("name", ""))
            if not (entry["id"] and entry["name"]):
                self._tool_order.pop(0)
                self._tool_entries.pop(index, None)
                continue
            if not entry["opened"]:
                self._drain_tool_wire(result_chunks)
                if not self._tool_order or self._tool_order[0] != index:
                    continue
                if not entry["opened"]:
                    # open manually
                    if self._wire_open_kind is not None:
                        self._flush_wire_block(result_chunks)
                    block_type = (
                        "server_tool_use"
                        if entry["server"]
                        or self._classify_tool(
                            CanonicalDelta(
                                kind="tool", tool_name=entry["name"], server_tool=entry["server"]
                            )
                        )
                        == "server_tool_use"
                        else "tool_use"
                    )
                    block = {
                        "type": block_type,
                        "id": entry["id"],
                        "name": entry["name"],
                        "input": {},
                    }
                    if entry["caller"] is not None:
                        block["caller"] = entry["caller"]
                    if entry["toolset_name"] and block_type == "tool_use":
                        block["toolset_name"] = entry["toolset_name"]
                    result_chunks.append(
                        self._content_block_start(self._current_block_index, block)
                    )
                    self._wire_open_kind = "tool"
                    self._wire_block_state = "engine"
                    self._open_tool_source = index
                    entry["opened"] = True
            pending = entry["args"][entry["wire_args_len"] :]
            if pending:
                result_chunks.append(
                    self._content_block_delta(
                        self._current_block_index,
                        {"type": "input_json_delta", "partial_json": pending},
                    )
                )
                entry["wire_args_len"] = len(entry["args"])
            self._close_tool_wire(index, result_chunks)

    def _handle_block_end(self, block_type: str, result_chunks: list[str]) -> None:
        if block_type in ("tool_use", "server_tool_use"):
            self._flush_all_tool_calls(result_chunks)
            return
        kind = (
            "text"
            if block_type == "text"
            else "reasoning"
            if block_type
            in (
                "thinking",
                "redacted_thinking",
            )
            else None
        )
        if kind is None:
            return
        self._render_segments(self._segments.close_kind(kind), result_chunks)
        self._flush_wire_block(result_chunks)

    def _emit_wire_citation(self, citation: dict[str, Any], result_chunks: list[str]) -> None:
        if self._wire_open_kind in ("tool", "reasoning"):
            self._flush_wire_block(result_chunks)
        if self._wire_open_kind != "text":
            result_chunks.append(
                self._content_block_start(self._current_block_index, {"type": "text", "text": ""})
            )
            self._wire_open_kind = "text"
            self._wire_block_state = "wire_only"
        result_chunks.append(
            self._content_block_delta(
                self._current_block_index,
                {"type": "citations_delta", "citation": citation},
            )
        )

    def _map_finish_reason(self, finish_reason: str) -> str:
        """Map to an official ``stop_reason``.

        Unknown values (OpenRouter ``eos``, legacy ``function_call``, the internal
        ``error`` sentinel) collapse to ``end_turn`` instead of leaking an illegal
        enum member.
        """
        return to_anthropic_stop_reason(finish_reason)

    def _extract_token_count(self, usage: dict | None, *keys: str) -> int:
        """Extract token count from usage while preserving explicit zero values."""
        if not usage:
            return 0

        for key in keys:
            if key in usage and usage[key] is not None:
                return int(usage[key])
        return 0

    def _extract_input_tokens(self, usage: dict | None) -> int:
        return self._extract_token_count(usage, "prompt_tokens", "input_tokens")

    def _extract_output_tokens(self, usage: dict | None) -> int:
        return self._extract_token_count(usage, "completion_tokens", "output_tokens")

    def _normalize_usage(self, usage: dict) -> dict[str, Any]:
        normalized: dict[str, Any] = {}

        if "prompt_tokens" in usage and usage["prompt_tokens"] is not None:
            normalized["input_tokens"] = int(usage["prompt_tokens"])
        elif "input_tokens" in usage and usage["input_tokens"] is not None:
            normalized["input_tokens"] = int(usage["input_tokens"])

        if "completion_tokens" in usage and usage["completion_tokens"] is not None:
            normalized["output_tokens"] = int(usage["completion_tokens"])
        elif "output_tokens" in usage and usage["output_tokens"] is not None:
            normalized["output_tokens"] = int(usage["output_tokens"])

        for key in (
            *ANTHROPIC_USAGE_EXTENSION_KEYS,
            "cache_creation_input_tokens",
            "cache_read_input_tokens",
            "server_tool_use",
            "prompt_tokens_details",
            "completion_tokens_details",
            "cache_creation",
            "inference_geo",
            "prompt_cache_hit_tokens",
        ):
            if key in usage and usage[key] is not None:
                normalized[key] = usage[key]

        return normalized

    def _message_start(self, input_tokens: int = 0, output_tokens: int = 0) -> str:
        # message_start.usage carries the full shape: the builder fills what is
        # not known yet (cache counters, thinking tokens, server-tool use) with
        # ``null``, since a generated client type declares those keys required.
        pending = dict(self._pending_usage or {})
        pending["input_tokens"] = input_tokens
        pending["output_tokens"] = output_tokens
        message: dict[str, Any] = {
            "id": self.response_id,
            "type": "message",
            "role": "assistant",
            "model": self.model,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "stop_details": None,
            "container": None,
            "usage": build_usage_payload(pending),
        }
        if self._pending_diagnostics is not None:
            # Official streams attach the beta ``diagnostics`` to this message.
            message["diagnostics"] = self._pending_diagnostics
            self._pending_diagnostics = None
        return self._sse_event("message_start", {"type": "message_start", "message": message})

    def _content_block_start(self, index: int, block: dict[str, Any]) -> str:
        """Generate a content_block_start event.

        ``citations`` is required-nullable on a text block, so it is always
        emitted; ``caller`` on tool_use is not nullable and only appears when the
        upstream reported one.
        """
        block = dict(block)
        if block.get("type") == "text":
            block.setdefault("citations", None)
        return self._sse_event(
            "content_block_start",
            {"type": "content_block_start", "index": index, "content_block": block},
        )

    def _content_block_delta(self, index: int, delta: dict[str, Any]) -> str:
        return self._sse_event(
            "content_block_delta", {"type": "content_block_delta", "index": index, "delta": delta}
        )

    def _content_block_stop(self, index: int) -> str:
        return self._sse_event("content_block_stop", {"type": "content_block_stop", "index": index})

    def _message_delta_with_stop_reason_and_usage(
        self, stop_reason: str, usage: dict[str, Any]
    ) -> str:
        delta: dict[str, Any] = {"stop_reason": stop_reason}
        # Official terminal deltas always carry ``stop_sequence`` (``null`` when
        # none matched), so emit it on every turn.
        delta["stop_sequence"] = self._pending_stop_sequence
        self._pending_stop_sequence = None
        # ``MessageDelta`` declares both required-nullable: emit ``null`` rather
        # than dropping the key.
        delta["stop_details"] = self._pending_stop_details
        self._pending_stop_details = None
        delta["container"] = self._pending_container
        self._pending_container = None
        if self._pending_safeguard_results is not None:
            # Claude Code reads the classifier results off this terminal delta.
            delta["safeguard_results"] = self._pending_safeguard_results
            self._pending_safeguard_results = None
        return self._sse_event(
            "message_delta",
            {
                "type": "message_delta",
                "delta": delta,
                "usage": usage,
            },
        )

    def usage_delta(self, usage: dict[str, Any]) -> str:
        merged = dict(self._pending_usage or {})
        for key, value in usage.items():
            if key == "output_tokens":
                merged[key] = max(merged.get(key) or 0, value or 0)
            elif key == "server_tool_use" and isinstance(value, dict):
                existing = merged.get("server_tool_use")
                if isinstance(existing, dict):
                    merged["server_tool_use"] = {**existing, **value}
                else:
                    merged["server_tool_use"] = value
            elif value is not None:
                merged[key] = value
        merged.setdefault("input_tokens", self._input_tokens)
        merged.setdefault("output_tokens", self._output_tokens)
        return self._sse_event(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_details": None, "container": None},
                "usage": _message_delta_usage(merged),
            },
        )

    def _message_delta_with_safeguard_results(self) -> str:
        """Emit a message_delta carrying only auto-mode classifier results.

        Degenerate fallback: the upstream sent ``safeguard_results`` with no
        stop_reason and no usage, and dropping the delta would make the session
        fall back to its own classifier.
        """
        delta: dict[str, Any] = {"safeguard_results": self._pending_safeguard_results}
        self._pending_safeguard_results = None
        return self._sse_event(
            "message_delta",
            {
                "type": "message_delta",
                "delta": delta,
                "usage": {"output_tokens": 0},
            },
        )

    def _message_stop(self) -> str:
        return self._sse_event("message_stop", {"type": "message_stop"})

    def web_search_result_block(
        self,
        index: int,
        tool_use_id: str,
        results: list[dict[str, Any]] | list[str],
        is_error: bool = False,
        query: str = "",
        error_message: str | None = None,
    ) -> str:
        """Generate a complete web_search_tool_result block (start + stop).

        ``query`` and ``error_message`` are ignored: the Anthropic wire error
        object defines only ``error_code`` and clients echo it back verbatim, so
        an extra field would break the round trip.
        """
        events = []
        if is_error:
            default_error: dict[str, Any] = {
                "type": "web_search_tool_result_error",
                "error_code": "unavailable",
            }
            raw_error = results[0] if results else default_error
            if isinstance(raw_error, dict):
                content = raw_error
            elif isinstance(raw_error, str):
                try:
                    parsed = orjson.loads(raw_error)
                    content = parsed if isinstance(parsed, dict) else default_error
                except orjson.JSONDecodeError:
                    content = default_error
            else:
                content = default_error
            events.append(
                self._content_block_start(
                    index,
                    {
                        "type": "web_search_tool_result",
                        "tool_use_id": tool_use_id,
                        "content": content,
                    },
                )
            )
        else:
            events.append(
                self._content_block_start(
                    index,
                    {
                        "type": "web_search_tool_result",
                        "tool_use_id": tool_use_id,
                        "content": results,
                    },
                )
            )
        events.append(self._content_block_stop(index))
        return "".join(events)

    def _classify_tool(self, delta: CanonicalDelta) -> ToolVariant:
        """Decide a tool call's block variant at open (ADR-0031).

        The upstream ``server_tool_use`` marker and the intercepted ``web_search``
        name both make it a ``ServerToolUseBlock``. Deciding once, at open, keeps
        ``content_block_start`` and the canonical block from disagreeing.
        """
        if delta.server_tool or (
            is_web_search_tool_name(delta.tool_name or "") and self._intercept_web_search
        ):
            return "server_tool_use"
        return delta.tool_variant or "function"

    def _open_is_suppressed(self, kind: str, frag: CanonicalDelta) -> bool:
        """Whether a segment open renders nothing on the wire."""
        if kind == "reasoning" and self._text_output_started:
            return bool(frag.text or frag.is_redacted)
        return False

    def _flush_wire_block(self, chunks: list[str]) -> None:
        """Emit ``content_block_stop`` for the wire-open block and free its slot."""
        if self._wire_open_kind is None:
            return
        chunks.append(self._content_block_stop(self._current_block_index))
        self._current_block_index += 1
        self._wire_open_kind = None
        self._wire_block_state = "engine"
        self._wire_is_redacted = False
        self._wire_signature_emitted = False

    def _open_reasoning_wire(
        self, frag: CanonicalDelta | None, chunks: list[str], *, redacted_data: str | None = None
    ) -> None:
        if self._wire_open_kind is not None:
            self._flush_wire_block(chunks)
        if redacted_data is not None:
            self._wire_is_redacted = True
            self._wire_signature_emitted = True
            chunks.append(
                self._content_block_start(
                    self._current_block_index,
                    {"type": "redacted_thinking", "data": redacted_data},
                )
            )
        else:
            self._wire_is_redacted = False
            self._wire_signature_emitted = False
            chunks.append(
                self._content_block_start(self._current_block_index, _thinking_block_start())
            )
        self._wire_open_kind = "reasoning"
        self._wire_block_state = "engine"

    def _open_wire_block(self, kind: str, frag: CanonicalDelta, chunks: list[str]) -> None:
        """Start the wire block for an opened segment, unless one is already open."""
        if kind == "tool":
            return
        if kind == "media":
            placeholder = _media_placeholder(frag)
            if placeholder is None:
                return
            if self._wire_open_kind is not None:
                self._flush_wire_block(chunks)
            chunks.append(
                self._content_block_start(self._current_block_index, {"type": "text", "text": ""})
            )
            self._wire_open_kind = "media"
            self._wire_block_state = "engine"
            self._wire_is_redacted = False
            self._text_output_started = True
            chunks.append(
                self._content_block_delta(
                    self._current_block_index,
                    {"type": "text_delta", "text": placeholder},
                )
            )
            return
        if kind == "refusal":
            if self._wire_open_kind is not None:
                self._flush_wire_block(chunks)
            chunks.append(
                self._content_block_start(self._current_block_index, {"type": "text", "text": ""})
            )
            self._wire_open_kind = "refusal"
            self._wire_block_state = "engine"
            self._wire_is_redacted = False
            self._wire_signature_emitted = False
            return
        if kind == "reasoning":
            if self._open_is_suppressed(kind, frag):
                return
            if not (frag.signature or frag.encrypted_content or frag.is_redacted):
                # Buffer unsigned external reasoning until a credential proves
                # it is replayable; never emit a forged empty signature.
                return
            if self._wire_open_kind == kind and self._wire_block_state in (
                "wire_only",
                "adoptable",
            ):
                self._wire_block_state = "engine"
                return
            if frag.is_redacted and (frag.encrypted_content or frag.text == REDACTED_THINKING_TEXT):
                self._open_reasoning_wire(
                    frag, chunks, redacted_data=frag.encrypted_content or frag.text
                )
            else:
                self._open_reasoning_wire(frag, chunks)
            return
        if self._wire_open_kind == kind and self._wire_block_state in (
            "wire_only",
            "adoptable",
        ):
            self._wire_block_state = "engine"
            return
        if self._wire_open_kind is not None:
            self._flush_wire_block(chunks)
        self._wire_is_redacted = False
        self._wire_signature_emitted = False
        if kind == "text":
            chunks.append(
                self._content_block_start(self._current_block_index, {"type": "text", "text": ""})
            )
        self._wire_open_kind = kind

    def _emit_signature_delta(self, signature: str, chunks: list[str]) -> None:
        if self._wire_open_kind != "reasoning":
            self._open_reasoning_wire(None, chunks)
        chunks.append(
            self._content_block_delta(
                self._current_block_index,
                {"type": "signature_delta", "signature": signature},
            )
        )
        self._wire_signature_emitted = True

    def _emit_deferred_reasoning_text(self, fallback: str, chunks: list[str]) -> None:
        text = self._deferred_reasoning_text
        emit_empty = self._deferred_reasoning_empty
        self._deferred_reasoning_text = ""
        self._deferred_reasoning_empty = False
        if text:
            chunks.append(
                self._content_block_delta(
                    self._current_block_index,
                    {"type": "thinking_delta", "thinking": text},
                )
            )
        elif not fallback and emit_empty:
            chunks.append(
                self._content_block_delta(
                    self._current_block_index,
                    {"type": "thinking_delta", "thinking": ""},
                )
            )

    def _emit_closed_reasoning_signature(self, event: SegmentClosed, chunks: list[str]) -> None:
        if self._wire_open_kind == "reasoning" and self._wire_block_state == "closed":
            self._flush_wire_block(chunks)
        if not event.blocks:
            self._deferred_reasoning_text = ""
            self._deferred_reasoning_empty = False
            return
        block = event.blocks[0]
        if isinstance(block, RedactedThinkingBlock):
            if self._wire_is_redacted:
                return
            self._deferred_reasoning_text = ""
            self._deferred_reasoning_empty = False
            self._open_reasoning_wire(None, chunks, redacted_data=block.data)
            return
        if not isinstance(block, ThinkingBlock):
            return
        payload = block.signature or block.encrypted_content
        if not payload:
            self._deferred_reasoning_text = ""
            self._deferred_reasoning_empty = False
            return
        if self._wire_open_kind == "reasoning" and self._wire_signature_emitted:
            return
        if self._text_output_started and self._wire_open_kind != "reasoning":
            self._deferred_reasoning_text = ""
            self._deferred_reasoning_empty = False
            return
        opened_here = self._wire_open_kind != "reasoning"
        if opened_here:
            self._open_reasoning_wire(None, chunks)
            if block.thinking and not self._deferred_reasoning_text:
                # A deferred block's text was buffered outside the wire; use the
                # canonical block when the incremental pieces were not emitted.
                self._deferred_reasoning_text = block.thinking
            if block.extra.get("_empty_thinking_delta"):
                self._deferred_reasoning_empty = True
            self._emit_deferred_reasoning_text(block.thinking, chunks)
        self._emit_signature_delta(_bridged_signature(block.signature_origin, payload), chunks)

    def _render_segments(
        self,
        events: tuple[SegmentEvent, ...],
        chunks: list[str],
        estimated: Any = None,
    ) -> None:
        """Render segment events onto the wire, as the engine's first event consumer."""
        pending_estimated = estimated
        for pos, event in enumerate(events):
            if isinstance(event, SegmentClosed):
                if event.kind == "tool":
                    continue
                if event.kind == "reasoning":
                    self._emit_closed_reasoning_signature(event, chunks)
                if self._wire_open_kind == event.kind:
                    nxt = events[pos + 1] if pos + 1 < len(events) else None
                    if (
                        event.kind == "text"
                        and isinstance(nxt, SegmentOpened)
                        and self._open_is_suppressed(nxt.kind, nxt.delta)
                    ):
                        self._wire_block_state = "adoptable"
                    else:
                        self._wire_block_state = "closed"
                continue
            if isinstance(event, SegmentOpened):
                if event.kind == "tool":
                    continue
                self._open_wire_block(event.kind, event.delta, chunks)
                continue
            kind, frag = event.kind, event.delta
            if kind == "tool":
                continue
            if kind == "text":
                self._text_output_started = True
                if frag.text:
                    chunks.append(
                        self._content_block_delta(
                            self._current_block_index,
                            {"type": "text_delta", "text": frag.text},
                        )
                    )
                if frag.markdown:
                    chunks.append(
                        self._content_block_delta(
                            self._current_block_index,
                            {"type": "text_delta", "text": frag.markdown},
                        )
                    )
            elif kind == "refusal":
                self._saw_refusal = True
                self._text_output_started = True
                if self._wire_open_kind != "refusal":
                    self._open_wire_block("refusal", frag, chunks)
                if frag.text:
                    chunks.append(
                        self._content_block_delta(
                            self._current_block_index,
                            {"type": "text_delta", "text": frag.text},
                        )
                    )
            elif kind == "reasoning":
                if self._wire_open_kind == "reasoning" and not self._wire_is_redacted:
                    if (frag.text or frag.emit_empty) and not self._text_output_started:
                        thinking_delta: dict[str, Any] = {
                            "type": "thinking_delta",
                            "thinking": frag.text,
                        }
                        if pending_estimated is not None:
                            thinking_delta["estimated_tokens"] = pending_estimated
                            pending_estimated = None
                        chunks.append(
                            self._content_block_delta(self._current_block_index, thinking_delta)
                        )
                    if frag.signature:
                        self._emit_signature_delta(
                            _bridged_signature(frag.signature_origin, frag.signature), chunks
                        )
                else:
                    if frag.text and not self._text_output_started:
                        self._deferred_reasoning_text += frag.text
                    if frag.emit_empty:
                        self._deferred_reasoning_empty = True
                    if frag.signature and not self._text_output_started:
                        self._open_reasoning_wire(None, chunks)
                        self._emit_deferred_reasoning_text("", chunks)
                        self._emit_signature_delta(
                            _bridged_signature(frag.signature_origin, frag.signature), chunks
                        )
                    elif frag.is_redacted and frag.encrypted_content and not self._wire_is_redacted:
                        self._open_reasoning_wire(
                            None, chunks, redacted_data=frag.encrypted_content
                        )
            elif kind == "media":
                payload = frag.payload or {}
                placeholder = _media_placeholder(frag) if "image" in payload else None
                if placeholder and self._wire_open_kind == "media":
                    chunks.append(
                        self._content_block_delta(
                            self._current_block_index,
                            {"type": "text_delta", "text": f"\n{placeholder}"},
                        )
                    )

        if pending_estimated is not None and not self._text_output_started:
            if self._wire_open_kind != "reasoning":
                if self._wire_open_kind is not None:
                    self._flush_wire_block(chunks)
                chunks.append(
                    self._content_block_start(self._current_block_index, _thinking_block_start())
                )
                self._wire_open_kind = "reasoning"
                self._wire_block_state = "wire_only"
            chunks.append(
                self._content_block_delta(
                    self._current_block_index,
                    {
                        "type": "thinking_delta",
                        "thinking": "",
                        "estimated_tokens": pending_estimated,
                    },
                )
            )

    def _sse_event(self, event_type: str, data: dict[str, Any]) -> str:
        return f"event: {event_type}\ndata: {orjson.dumps(data).decode()}\n\n"

    def finalize(self) -> str:
        """Emit one message_delta with the cached usage/stop_reason, then message_stop."""
        result_chunks = []

        self._flush_all_tool_calls(result_chunks)
        self._render_segments(self._segments.finish(), result_chunks)
        self._flush_wire_block(result_chunks)

        has_terminal = (
            self._pending_stop_reason is not None or self._pending_safeguard_results is not None
        )
        if not has_terminal:
            # Upstream ended without a trustworthy terminal finish reason. Usage
            # captured from an earlier frame (e.g. message_start) is not a terminal
            # signal: report a protocol error instead of a bogus message_stop.
            error = {
                "type": "error",
                "error": {
                    "type": "api_error",
                    "message": "Upstream stream ended before a terminal finish reason.",
                },
            }
            result_chunks.append(self._sse_event("error", error))
            return "".join(result_chunks)

        if self._pending_stop_reason is not None:
            usage = dict(self._pending_usage or {})
            usage.setdefault("input_tokens", self._input_tokens)
            usage.setdefault("output_tokens", self._output_tokens)
            result_chunks.append(
                self._message_delta_with_stop_reason_and_usage(
                    self._pending_stop_reason,
                    _message_delta_usage(usage),
                )
            )
            self._pending_stop_reason = None
            self._has_pending_usage = False
        else:
            result_chunks.append(self._message_delta_with_safeguard_results())

        result_chunks.append(self._message_stop())
        return "".join(result_chunks)

    def error_frames(self, exc: Exception) -> list[str]:
        """Anthropic SSE errors are named events (``event: error``).

        A bare data frame would be ignored by the SDK's event dispatcher. No
        ``[DONE]`` marker: the wire terminates on connection close.
        """
        from llm_proxy.api.error_responses import ErrorResponseBuilder

        error_type = getattr(exc, "error_type", None) if isinstance(exc, ProviderError) else None
        error_data = ErrorResponseBuilder.create_anthropic_error(
            message=str(exc), error_type=error_type or "api_error"
        )
        return [f"event: error\ndata: {orjson.dumps(error_data).decode()}\n\n"]

    def _own_usage(self) -> Usage | None:
        """The canonical usage record, or None when the stream reported none.

        The chunks fed here carry usage in the chat dialect, which the intake
        adapter parses (ADR-0025); ``_input_tokens``/``_output_tokens`` are
        emission state for the client's blocks, not the billing record.
        """
        return self._usage.result()
