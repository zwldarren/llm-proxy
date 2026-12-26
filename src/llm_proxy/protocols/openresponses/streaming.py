"""OpenResponses SSE wire: convert canonical Chat chunks into semantic
``response.*`` events."""

import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import orjson
from orjson import JSONDecodeError

from llm_proxy.models import ServerToolUseBlock, TextBlock, ToolUseBlock
from llm_proxy.models.content_blocks import ContentBlock
from llm_proxy.models.tools import is_web_search_tool_name
from llm_proxy.models.types import Usage
from llm_proxy.observability.logger import get_logger
from llm_proxy.protocols.openresponses.handler import get_format_context
from llm_proxy.protocols.openresponses.serializer import (
    WEB_SEARCH_ERROR_FALLBACK,
    conversation_to_input_items,
    incomplete_reason_from_finish,
    normalize_responses_annotation,
    parse_web_search_error,
)
from llm_proxy.protocols.openresponses.streaming_emitter import StreamingContentEmitter
from llm_proxy.protocols.openresponses.streaming_events import StreamingEventFactory
from llm_proxy.serialization._shared_degradation import (
    image_url_from_part,
    media_url_placeholder,
)
from llm_proxy.serialization.responses_toolkit import generate_item_id
from llm_proxy.serialization.usage import UsageAccumulator, merge_latest
from llm_proxy.streaming.accumulation import CanonicalDelta, SegmentAccumulator
from llm_proxy.streaming.sse_parse import iter_sse_data_events, parse_sse_data_line
from llm_proxy.streaming.transformer import (
    PendingTerminalState,
    StreamingTransformer,
)

logger = get_logger(__name__)


def _image_delta_placeholder(image: Any) -> str | None:
    """Text stand-in for one streamed image, or None when it carries no source."""
    if not isinstance(image, dict) or image.get("type") != "image_url":
        return None
    url = image_url_from_part(image)
    return media_url_placeholder("Image", url) if url else None


# Raw reasoning delta/done events become the summary event family, whose names are
# identical in both specs.
_RAW_REASONING_EVENT_TYPES: frozendict[str, str] = frozendict(
    {
        "response.reasoning.delta": "response.reasoning_summary_text.delta",
        "response.reasoning_text.delta": "response.reasoning_summary_text.delta",
        "response.reasoning.done": "response.reasoning_summary_text.done",
        "response.reasoning_text.done": "response.reasoning_summary_text.done",
    }
)


def _normalize_reasoning_event(data: dict[str, Any], chunk_type: str) -> str:
    """Normalize a raw reasoning event to the summary-event family.

    Returns the emitted type: raw delta/done events become
    ``response.reasoning_summary_text.delta|done`` (gaining ``summary_index``, losing the
    content-part ``content_index``)."""
    summary_type = _RAW_REASONING_EVENT_TYPES.get(chunk_type)
    if summary_type is None:
        return chunk_type
    data["type"] = summary_type
    data["summary_index"] = data.pop("content_index", 0)
    return summary_type


def _web_search_error_fields(results: list[dict[str, Any] | str]) -> tuple[str, str]:
    """Pick the ``(error_code, error_message)`` to report for a failed search.

    The interceptor encodes failures as the Anthropic-compatible
    ``web_search_tool_result_error`` object; the client sees the real reason instead of a
    generic code, falling back to :data:`WEB_SEARCH_ERROR_FALLBACK`."""
    for candidate in results:
        parsed = parse_web_search_error(candidate)
        if parsed is not None:
            return parsed
    return WEB_SEARCH_ERROR_FALLBACK


#: Input-detail keys emitted from their canonical scalar on the state; every other
#: provider key is carried verbatim (the non-streaming body merges it as-is).
_CANONICAL_INPUT_DETAILS: frozenset[str] = frozenset(
    {"cached_tokens", "cache_write_tokens", "cache_write_tokens_details"}
)
_CANONICAL_OUTPUT_DETAILS: frozenset[str] = frozenset({"reasoning_tokens"})


def _reported_count(value: Any) -> int | None:
    """A count the wire actually reported; a bool is not a count.

    The non-streaming body gets typed ints, so a wire ``true`` must not become 1 on the
    streaming side alone."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _max_count(current: int, incoming: Any) -> int:
    """Monotonic merge for a cumulative streaming counter (missing leaves it unchanged)."""
    count = _reported_count(incoming)
    if count is None:
        return current
    return max(current, count)


def _merge_extra_details_max(target: dict[str, int], incoming: dict[str, int]) -> None:
    """Monotonically merge non-canonical detail counters from a streaming snapshot."""
    for key, value in incoming.items():
        target[key] = max(target.get(key, 0), value)


def _extra_details(block: Any, canonical: frozenset[str]) -> dict[str, int]:
    """The detail keys ``block`` reports that have no canonical scalar.

    ``audio_tokens``, ``image_tokens``, ``text_tokens``, ``video_tokens`` and the
    prediction counters are emitted inside the client's details object, so nothing else
    carries them to the streaming snapshot; dropping them is the drift this state exists
    to prevent."""
    if not isinstance(block, Mapping):
        return {}
    extra: dict[str, int] = {}
    for key, value in block.items():
        count = _reported_count(value)
        if key not in canonical and count is not None:
            extra[key] = count
    return extra


@dataclass
class OpenResponsesStreamingState:
    response_created: bool = False
    current_item_index: int = 0
    current_content_index: dict[int, int] = field(default_factory=dict)
    accumulated_text: dict[tuple[int, int], str] = field(default_factory=dict)
    accumulated_tool_args: dict[int, str] = field(default_factory=dict)
    has_tool_calls: bool = False
    tool_call_ids: dict[int, str] = field(default_factory=dict)
    tool_search_call_ids: dict[int, str | None] = field(default_factory=dict)
    tool_call_names: dict[int, str] = field(default_factory=dict)
    tool_call_executions: dict[int, str] = field(default_factory=dict)
    tool_call_statuses: dict[int, str] = field(default_factory=dict)
    tool_call_thought_signatures: dict[int, str] = field(default_factory=dict)
    # Issuer per tool-call thought signature, tagged onto the emitted value so a
    # later request can gate it (``core.reasoning_credentials``).
    tool_call_thought_signature_origins: dict[int, str] = field(default_factory=dict)
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    # The long-lifetime slice of ``cache_write_tokens`` (``ttl_12h_tokens``), emitted the
    # way the non-streaming body reports it.
    cache_write_long_tokens: int = 0
    # Detail keys with no canonical scalar (token splits, prediction counters), merged
    # into the snapshot so both paths report the same breakdown.
    input_details: dict[str, int] = field(default_factory=dict)
    output_details: dict[str, int] = field(default_factory=dict)
    reasoning_tokens: int = 0
    is_done: bool = False
    pending_items: dict[int, dict[str, Any]] = field(default_factory=dict)
    # Track current content type to detect transitions between reasoning/text
    current_content_type: str | None = None  # "reasoning_text", "output_text", etc.
    # Track content types per item (keyed by (item_idx, content_idx))
    content_types: dict[tuple[int, int], str] = field(default_factory=dict)
    # Summary text accumulated per (item, content) index from summary deltas.
    reasoning_summary_text: dict[tuple[int, int], str] = field(default_factory=dict)
    # Annotations accumulated for an output_text part, keyed by (item, content), from
    # the upstream ``response.output_text.annotation.added`` event; echoed in the part
    # and in the terminal snapshot.
    accumulated_annotations: dict[tuple[int, int], list[dict[str, Any]]] = field(
        default_factory=dict
    )
    # Whether stream_options.include_obfuscation was requested
    include_obfuscation: bool | None = None
    # Terminal error payload captured from an upstream error/failed event.
    pending_terminal_error: dict[str, Any] | None = None
    # Original upstream incomplete reason (e.g. content_filter/max_output_tokens).
    pending_incomplete_reason: str | None = None
    # Complete items carried over from earlier hops of a web-search continuation.
    adopted_output_items: dict[int, dict[str, Any]] = field(default_factory=dict)
    # Number of annotation.added events already emitted per (item, content) part.
    emitted_annotation_count: dict[tuple[int, int], int] = field(default_factory=dict)
    # Native passthrough tracking: terminal event seen and response id.
    native_terminal_seen: bool = False
    native_response_id: str | None = None
    # Current assistant message phase from the upstream (commentary/final_answer).
    current_message_phase: str | None = None
    # Sequence number for OpenResponses events (starts from -1, first event → 0)
    sequence_number: int = -1
    # Track items that have been closed (emitted output_item.done)
    closed_items: set[int] = field(default_factory=set)
    # The standalone ``output_audio`` item's slot (audio cannot ride a message
    # item: ``ResponseOutputMessage.content`` is text or refusal), plus its
    # accumulated base64 payload and transcript.
    audio_item_index: int | None = None
    accumulated_audio: dict[int, dict[str, str]] = field(default_factory=dict)
    # Provider tool_call index → output item index, so tool calls avoid pending and
    # closed content items.
    tool_call_index_map: dict[int, int] = field(default_factory=dict)
    created_at: int = field(default_factory=lambda: time.time_ns() // 1_000_000_000)
    # Reasoning config from the original request
    reasoning: dict[str, Any] | None = None
    # Encrypted reasoning blobs not yet attributed to an item, consumed FIFO as items
    # open or close, so interleaved streams keep each blob on the item that produced it.
    # Each entry carries the issuing provider type when the converter named it.
    pending_reasoning_encrypted: list[tuple[str, str | None]] = field(default_factory=list)
    # Every blob captured, for dedupe: an upstream may repeat one across events.
    seen_reasoning_encrypted: set[str] = field(default_factory=set)
    # Per-item encrypted content, attributed when the item is created or closed.
    reasoning_encrypted_contents: dict[int, str] = field(default_factory=dict)
    reasoning_encrypted_origins: dict[int, str] = field(default_factory=dict)
    # Emit encrypted reasoning when ``include`` asks for it or the response is
    # stateless (``store: false``).
    include_reasoning_encrypted: bool = False
    # Anthropic thinking signatures, bridged as item ``encrypted_content`` and tracked
    # per item.
    reasoning_signatures: dict[int, str] = field(default_factory=dict)
    reasoning_signature_origins: dict[int, str] = field(default_factory=dict)
    # Track tool call indices that are server-side web_search (not emitted to client)
    web_search_tool_indices: set[int] = field(default_factory=set)
    # Provider-executed web search calls, billed per request (interception off only).
    native_web_search_call_count: int = 0
    # Whether the proxy executes searches; when False, calls become web_search_call items.
    intercept_web_search: bool = True
    # The client declared ``web_search`` as a function tool (e.g. Hermes Agent), so it
    # gets the call back to execute; the builtin declaration gets a web_search_call.
    web_search_as_function: bool = False
    # Custom tool names from the request: a matching function_call is emitted as a
    # ``custom_tool_call`` with the unwrapped ``input``.
    custom_tool_names: set[str] = field(default_factory=set)
    # Flat tool name → namespace path, e.g. "mcp__github__list_issues" →
    # ["github", "list_issues"], for restoring names in streaming output.
    namespace_map: dict[str, list[str]] | None = None
    # Effective ``store`` (OpenAI default true): echoed in snapshots, gates persistence.
    store: bool = False
    # Tenant (API key name) partitioning the shared reasoning cache.
    tenant_id: str | None = None
    # Request-field echo for snapshots (spec: ResponseResource carries the effective
    # request configuration), populated from the FormatContext so streaming and
    # non-streaming bodies agree.
    previous_response_id: str | None = None
    instructions: str | None = None
    metadata: dict[str, str] | None = None
    temperature: float | None = None
    top_p: float | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    truncation: str | None = None
    parallel_tool_calls: bool | None = None
    max_output_tokens: int | None = None
    max_tool_calls: int | None = None
    service_tier: str | None = None
    background: bool | None = None
    safety_identifier: str | None = None
    prompt_cache_key: str | None = None
    top_logprobs: int | None = None
    text: Any | None = None
    tool_choice: Any | None = None
    raw_tools: list[dict[str, Any]] = field(default_factory=list)
    # Final snapshot, reused by the streaming processor to persist store=true responses.
    final_response_payload: dict[str, Any] | None = None
    native_created_payload: dict[str, Any] | None = None
    native_output_items: dict[int, dict[str, Any]] = field(default_factory=dict)


class OpenResponsesStreamingTransformer(PendingTerminalState, StreamingTransformer):
    """Convert Chat Completions chunks into the semantic ``response.*`` event family."""

    # Native frames carry the whole response on their terminal event, so the
    # passthrough tier logs a reassembled body too (see native_log_body).
    native_frame_accumulation = True

    # Searches render as web_search_call items, the count on response.in_progress.
    supports_web_search_continuation = True

    def __init__(
        self,
        model: str = "",
        request_id: str | None = None,
        intercept_web_search: bool = True,
        include_obfuscation: bool | None = None,
    ) -> None:
        super().__init__(
            model=model,
            request_id=request_id,
        )
        self.state = OpenResponsesStreamingState(
            intercept_web_search=intercept_web_search,
            include_obfuscation=include_obfuscation,
        )
        self._factory = StreamingEventFactory(
            state=self.state,
            response_id=self.response_id,
            model=self.model,
        )
        self._emitter = StreamingContentEmitter(
            state=self.state,
            factory=self._factory,
        )

        ctx = get_format_context()
        if ctx is not None:
            # ``store`` defaults to true (normalized in set_format_context).
            self.state.store = ctx.store if ctx.store is not None else True
            self.state.tenant_id = ctx.tenant_id
            # Echo the effective request configuration the non-streaming formatter emits.
            for echo_field in (
                "previous_response_id",
                "instructions",
                "metadata",
                "temperature",
                "top_p",
                "presence_penalty",
                "frequency_penalty",
                "truncation",
                "parallel_tool_calls",
                "max_output_tokens",
                "max_tool_calls",
                "service_tier",
                "background",
                "safety_identifier",
                "prompt_cache_key",
                "top_logprobs",
                "text",
                "tool_choice",
            ):
                echo_val = getattr(ctx, echo_field, None)
                if echo_val is not None:
                    setattr(self.state, echo_field, echo_val)
            if ctx.reasoning is not None:
                self.state.reasoning = ctx.reasoning
            # Genuine encrypted reasoning is emitted when ``include`` asks or the response is
            # stateless, matching the current OpenAI reasoning docs.
            self.state.include_reasoning_encrypted = self.state.store is False or (
                bool(ctx.include) and "reasoning.encrypted_content" in ctx.include
            )
            if ctx.tools:
                from llm_proxy.protocols.openresponses.serializer import (
                    extract_custom_tool_names,
                    web_search_declared_as_function,
                )

                self.state.custom_tool_names = extract_custom_tool_names(ctx.tools)
                self.state.web_search_as_function = web_search_declared_as_function(ctx.tools)
                self.state.raw_tools = [t for t in ctx.tools if isinstance(t, dict)]
            if ctx.namespace_map is not None:
                self.state.namespace_map = ctx.namespace_map

        # Terminal usage is owned by ``PendingTerminalState`` and written only by
        # ``usage_delta``. Billing (ADR-0025) accumulates two dialects separately — canonical
        # chat chunks and Responses-shaped events — and ``get_usage`` merges them.
        self._usage_chat = UsageAccumulator("chat")
        self._usage_responses = UsageAccumulator("responses")
        # Segment engine for the canonical blocks (ADR-0031), fed by both dialects (chat
        # deltas and Responses events). The emitter keeps its own per-item accumulation for
        # the wire's done events.
        self._segments = SegmentAccumulator()
        # Last (output_index, content_index) fed as a text/reasoning delta; a change starts
        # a new block.
        self._last_segment_key: tuple[int | None, int] | None = None
        # Finish reason whose terminal snapshot is owed to the client, held until finalize.
        self._pending_terminal_finish: str | None = None

    def accumulate_native_frame(self, frame: str | dict[str, Any]) -> None:
        """Accumulate one native Responses frame for the request log.

        The terminal ``response.completed`` / ``incomplete`` / ``failed`` event carries the whole
        response and the passthrough handler stashes it in
        :attr:`state.final_response_payload`; what is captured here is the fallback for a stream
        cut off before it: the ``response.created`` skeleton plus every item closed by
        ``response.output_item.done``."""
        if isinstance(frame, dict):
            self._accumulate_native_event("", frame)
            return
        if not isinstance(frame, str) or not frame.strip():
            return
        for event_type, payload in iter_sse_data_events(frame):
            if isinstance(payload, dict):
                self._accumulate_native_event(event_type, payload)

    def observe_native_frame(self, frame: str | dict[str, Any]) -> None:
        """Track id, sequence numbers and terminal status on native passthrough frames.

        Runs on every native frame regardless of request-log capture so mid-stream
        failure frames continue the wire's numbering and ids instead of restarting."""
        if not isinstance(frame, str) or not frame.strip():
            return
        for event_type, payload in iter_sse_data_events(frame):
            if not isinstance(payload, dict):
                continue
            event = payload.get("type") or event_type
            seq = payload.get("sequence_number")
            if isinstance(seq, int) and not isinstance(seq, bool):
                self.state.sequence_number = max(self.state.sequence_number, seq)
            response = payload.get("response")
            if isinstance(response, dict):
                rid = response.get("id")
                if isinstance(rid, str) and rid:
                    self.state.native_response_id = rid
                    self.response_id = rid
                    self._factory.response_id = rid
            if event == "response.created":
                self.state.response_created = True
            elif event in ("response.completed", "response.failed", "response.incomplete"):
                self.state.native_terminal_seen = True
                self.state.is_done = True
                if isinstance(response, dict) and response:
                    self.state.final_response_payload = response

    def native_missing_terminal_frames(self) -> str:
        """Failure frames for a native stream that ended without a terminal event."""
        if self.state.native_terminal_seen:
            return ""
        self.state.native_terminal_seen = True
        return self._factory._create_response_failed_event(
            error_code="stream_error",
            error_message="Upstream stream ended without a terminal response event.",
            error_type="server_error",
        )

    def native_log_body(self) -> dict[str, Any] | None:
        """Return the native stream's body for the request log.

        The terminal snapshot is authoritative; a stream that never reached it logs the
        ``response.created`` skeleton with the items that did close, marked ``incomplete``."""
        snapshot = self.state.final_response_payload
        if snapshot is not None:
            return snapshot
        skeleton = self.state.native_created_payload
        if skeleton is None:
            return None
        body = dict(skeleton)
        body["output"] = [item for _, item in sorted(self.state.native_output_items.items())]
        body["status"] = "incomplete"
        if self.model:
            # The client-requested model alias.
            body["model"] = self.model
        return body

    def _accumulate_native_event(self, event_type: str | None, payload: dict[str, Any]) -> None:
        event = payload.get("type") or event_type
        if event in ("response.created", "response.in_progress"):
            response = payload.get("response")
            if isinstance(response, dict) and self.state.native_created_payload is None:
                self.state.native_created_payload = response
        elif event == "response.output_item.done":
            item = payload.get("item")
            index = payload.get("output_index")
            if isinstance(item, dict) and isinstance(index, int):
                self.state.native_output_items[index] = item

    @classmethod
    def continuation(
        cls,
        model: str,
        request_id: str,
        start_index: int,
        *,
        include: list[str] | None = None,
        web_search_tool_indices: set[int] | None = None,
        intercept_web_search: bool = True,
    ) -> OpenResponsesStreamingTransformer:
        """Create a transformer that continues an existing stream.

        Skips the already-emitted ``response.created``/``in_progress`` events and starts item
        indices at ``start_index``; ``web_search_tool_indices`` and ``intercept_web_search``
        carry the first hop's search state over."""
        instance = cls(
            model=model,
            request_id=request_id,
            intercept_web_search=intercept_web_search,
        )
        instance.state.response_created = True
        instance.state.current_item_index = start_index
        if include is not None:
            instance.state.include_reasoning_encrypted = "reasoning.encrypted_content" in include
        if web_search_tool_indices is not None:
            instance.state.web_search_tool_indices = set(web_search_tool_indices)
        return instance

    def adopt_continuation_state(self, previous: Any) -> None:
        """Carry the previous hop's numbering, snapshots and reasoning decision over."""
        previous_state = getattr(previous, "state", None)
        if previous_state is None:
            return
        self.state.include_reasoning_encrypted = getattr(
            previous_state, "include_reasoning_encrypted", False
        )
        self.state.sequence_number = max(
            self.state.sequence_number, getattr(previous_state, "sequence_number", -1)
        )
        self.state.created_at = getattr(previous_state, "created_at", self.state.created_at)
        self.state.tenant_id = getattr(previous_state, "tenant_id", None) or self.state.tenant_id
        prior_adopted = getattr(previous_state, "adopted_output_items", {}) or {}
        for idx, item in prior_adopted.items():
            self.state.adopted_output_items[idx] = dict(item)
        previous_factory = getattr(previous, "_factory", None)
        if previous_factory is not None:
            previous_items = previous_factory._build_final_output()
            closed = set(getattr(previous_state, "closed_items", set()))
            combined = sorted({*previous_state.pending_items.keys(), *prior_adopted.keys()})
            for idx, item in zip(combined, previous_items, strict=False):
                if idx in prior_adopted:
                    continue
                pending = previous_state.pending_items.get(idx, {})
                if idx in closed or pending.get("type") == "web_search_call":
                    self.state.adopted_output_items[idx] = dict(item)
                    if pending.get("type") == "web_search_call":
                        self.state.closed_items.add(idx)

    def merge_terminal_state(self, other: Any) -> None:
        """Sum another hop's usage into this hop's client snapshot (ADR-0007).

        The snapshot rendered by :meth:`finalize` reads the counters on ``state``, not
        ``_pending_usage``, so multi-hop web-search usage must be added there too."""
        super().merge_terminal_state(other)
        other_state = getattr(other, "state", None)
        if other_state is None:
            return
        self.state.input_tokens += other_state.input_tokens
        self.state.output_tokens += other_state.output_tokens
        self.state.cached_tokens += other_state.cached_tokens
        self.state.cache_write_tokens += other_state.cache_write_tokens
        self.state.cache_write_long_tokens += other_state.cache_write_long_tokens
        self.state.reasoning_tokens += other_state.reasoning_tokens
        for key, value in other_state.input_details.items():
            self.state.input_details[key] = self.state.input_details.get(key, 0) + value
        for key, value in other_state.output_details.items():
            self.state.output_details[key] = self.state.output_details.get(key, 0) + value

    def _highest_claimed_index(self) -> int:
        """Highest output index a pending or closed item already occupies, or ``-1``.

        A continuation hop adopts the previous turn's unclosed ``web_search_call``
        items under their original indices, so a cursor built from
        ``current_item_index`` alone lands on an item the client already saw.
        """
        return max(
            [
                *self.state.pending_items.keys(),
                *self.state.closed_items,
                *self.state.adopted_output_items.keys(),
            ],
            default=-1,
        )

    def block_cursor(self) -> int:
        """First collision-free output-item index for streamed web search results."""
        return max(self.state.current_item_index - 1, self._highest_claimed_index()) + 1

    def continuation_start_index(self, result_count: int, fallback: int) -> int:
        return max(self.state.current_item_index, self._highest_claimed_index()) + 1

    def _has_pending_web_search_continuation(self) -> bool:
        """Whether an intercepted web search continuation follows this finish.

        True when an intercepted web_search call is present and the model ended its turn on it,
        so the proxy must run the search and stream the results before the response completes."""
        if not self.state.intercept_web_search or not self.state.web_search_tool_indices:
            return False

        accumulated = self.get_accumulated_output()
        # Walk backwards to find the last web search block
        for i in range(len(accumulated) - 1, -1, -1):
            block = accumulated[i]
            if isinstance(block, (ToolUseBlock, ServerToolUseBlock)) and (
                is_web_search_tool_name(block.name)
            ):
                return not any(
                    isinstance(b, TextBlock) and b.text.strip() for b in accumulated[i + 1 :]
                )
        return False

    def transform(self, chunk: str | dict[str, Any]) -> str | None:
        """Transform an OpenAI streaming chunk into OpenResponses events, or None to skip."""
        if isinstance(chunk, dict):
            return self._transform_chunk(chunk)

        if not isinstance(chunk, str) or not chunk.strip():
            return None

        data_str = parse_sse_data_line(chunk)
        if not data_str or data_str == "[DONE]":
            return None

        try:
            data = orjson.loads(data_str)
        except JSONDecodeError:
            logger.warning(
                f"Failed to parse chunk as JSON: {data_str[:200]}. Request ID: {self.response_id}"
            )
            return None

        return self._transform_chunk(data)

    def finalize(self) -> str:
        """Flush the deferred terminal snapshot, then the spec's ``[DONE]`` marker.

        The snapshot cannot be built on the ``finish_reason`` chunk: Chat upstreams send usage
        in a trailing chunk after it, so the snapshot would carry all-zero counts, which is
        exactly what a client's context meter reads. Holding it to the end folds that chunk in,
        as the Anthropic transformer does with ``message_delta``."""
        events = ""
        finish_reason = self._pending_terminal_finish
        self._pending_terminal_finish = None
        if finish_reason is not None:
            reason = incomplete_reason_from_finish(finish_reason)
            if finish_reason == "schema_enforcement_failed":
                events += self._factory._create_response_failed_event(
                    error_code="schema_enforcement_failed",
                    error_message="Provider response failed schema enforcement.",
                    input_tokens=self.state.input_tokens,
                    output_tokens=self.state.output_tokens,
                )
            elif finish_reason == "error":
                upstream = self.state.pending_terminal_error or {}
                code = str(upstream.get("code") or "provider_error")
                message = str(upstream.get("message") or "Provider returned a failed response.")
                error_type = upstream.get("type")
                error_type = error_type if isinstance(error_type, str) and error_type else None
                param = upstream.get("param")
                events += self._factory._create_response_failed_event(
                    error_code=code,
                    error_message=message,
                    input_tokens=self.state.input_tokens,
                    output_tokens=self.state.output_tokens,
                    error_type=error_type,
                    error_param=param if isinstance(param, str) else None,
                )
            elif reason is not None:
                reason_value = (
                    self.state.pending_incomplete_reason
                    if self.state.pending_incomplete_reason
                    else reason
                )
                events += self._factory._create_response_incomplete_event(
                    input_tokens=self.state.input_tokens,
                    output_tokens=self.state.output_tokens,
                    reason=reason_value,
                )
            else:
                events += self._factory._create_response_completed_event(
                    status="completed",
                    input_tokens=self.state.input_tokens,
                    output_tokens=self.state.output_tokens,
                )
        elif not self.state.is_done and self.state.response_created:
            events += self._factory._create_response_failed_event(
                error_code="stream_error",
                error_message="Stream ended without a terminal response event.",
                error_type="server_error",
            )
        return events + "data: [DONE]\n\n"

    def error_frames(self, exc: Exception) -> list[str]:
        """Emit the spec-required failure sequence.

        Any error incurred while streaming is followed by ``response.failed``, and the terminal
        event is the literal ``[DONE]``. The generic chat-completions error frame is not part of
        this wire format, so it is not emitted."""
        from llm_proxy.protocols.openresponses.errors import (
            client_error_message,
            openresponses_error_code,
        )

        code = openresponses_error_code(getattr(exc, "error_type", None))
        message = client_error_message(exc)
        return [
            self._factory._create_response_failed_event(error_code=code, error_message=message),
            "data: [DONE]\n\n",
        ]

    async def finalize_persistence(
        self,
        unified_request: Any,
        response_store: Any,
        event_context: Any,
    ) -> None:
        """Persist a completed streamed response when ``store`` is in effect.

        RequestExecutionStage persists non-streaming responses; streaming clients (and the
        WebSocket transport, which always streams) need the same for
        ``previous_response_id`` and ``GET /v1/responses/{id}``. The snapshot sent with
        ``response.completed`` is reused verbatim, with the conversation attached as ``input``."""
        payload = self.state.final_response_payload
        if not isinstance(payload, dict):
            return
        from llm_proxy.protocols.openresponses.handler import client_requested_store

        if getattr(unified_request, "protocol_name", None) == "openresponses":
            store_flag = client_requested_store(unified_request, payload)
        else:
            store_flag = payload.get("store")
            if store_flag is None:
                store_flag = self.state.store
        if not store_flag:
            return
        response_id = payload.get("id")
        api_key_name = event_context.api_key_name if event_context is not None else None
        if not response_id or not api_key_name:
            return

        body = dict(payload)
        conversation = getattr(unified_request, "conversation", None)
        if conversation is not None and getattr(conversation, "messages", None):
            try:
                # Continuations restore instructions from the response field, so the matching
                # system message stays out of the serialized input.
                from llm_proxy.protocols.openresponses.handler import ensure_input_item_ids

                items = conversation_to_input_items(
                    conversation, exclude_system_text=payload.get("instructions")
                )
                if items:
                    body["input"] = ensure_input_item_ids(items)
            except Exception:
                logger.debug("Failed to materialize streamed input items", exc_info=True)
        if "input" not in body:
            raw_data = unified_request._raw_protocol_data
            if isinstance(raw_data, dict) and raw_data.get("input") is not None:
                from llm_proxy.protocols.openresponses.handler import ensure_input_item_ids

                body["input"] = ensure_input_item_ids(raw_data["input"])

        await response_store.store(api_key_name, response_id, body)

    def _transform_chunk(self, data: dict[str, Any]) -> str:
        """Transform a parsed chunk into OpenResponses events.

        Chat Completions chunks (``choices[0].delta``) are converted; Responses API chunks are
        already in the target format and pass through while text and usage accumulate."""
        chunk_type = data.get("type")
        if chunk_type is not None:
            return self._transform_responses_api_chunk(data)
        return self._transform_chat_completions_chunk(data)

    def _transform_responses_api_chunk(self, data: dict[str, Any]) -> str:
        """Handle a Responses API chunk: pass it through, accumulate text and usage."""
        chunk_type = data.get("type", "")

        # The event's own usage: the terminal snapshot carries it, and the items carry the
        # billable searches this branch never counted.
        self._usage_responses.observe(data)

        # Upstream events drive the lifecycle, so the chat path emits no duplicate
        # response.created / in_progress.
        if chunk_type == "response.created":
            self.state.response_created = True
            rid = (
                data.get("response", {}).get("id")
                if isinstance(data.get("response"), dict)
                else None
            )
            if isinstance(rid, str) and rid:
                self.state.native_response_id = rid
        elif chunk_type == "response.completed":
            response_data = data.get("response", {})
            usage = response_data.get("usage")
            if usage:
                self._update_responses_api_usage(usage)
            self.state.is_done = True
            self.state.native_terminal_seen = True
            self._segments.finish()
            self.capture_stop_reason("stop")
            if isinstance(response_data, dict) and response_data:
                self.state.final_response_payload = response_data
        elif chunk_type == "response.incomplete":
            response_data = data.get("response", {})
            if isinstance(response_data, dict) and response_data:
                usage = response_data.get("usage")
                if usage:
                    self._update_responses_api_usage(usage)
                self.state.final_response_payload = response_data
            details = (
                response_data.get("incomplete_details") if isinstance(response_data, dict) else None
            )
            reason = details.get("reason") if isinstance(details, dict) else None
            if isinstance(reason, str) and reason:
                self.state.pending_incomplete_reason = reason
            self.capture_stop_reason("content_filter" if reason == "content_filter" else "length")
            self.state.is_done = True
            self.state.native_terminal_seen = True
            self._segments.finish()
        elif chunk_type == "response.failed":
            response_data = data.get("response", {})
            if isinstance(response_data, dict):
                err = response_data.get("error")
                if isinstance(err, dict):
                    self.state.pending_terminal_error = dict(err)
            self.capture_stop_reason("error")
            self.state.is_done = True
            self.state.native_terminal_seen = True
            self._segments.finish()
        elif chunk_type in (
            "response.output_text.delta",
            "response.reasoning.delta",
            "response.reasoning_text.delta",
            "response.reasoning_summary_text.delta",
        ):
            delta_text = data.get("delta", "")
            if delta_text:
                item_idx = data.get("output_index", self.state.current_item_index)
                content_idx = data.get("content_index", 0)
                key = (item_idx, content_idx)
                if chunk_type == "response.reasoning_summary_text.delta":
                    # Accumulate summaries: reasoning items expose them through summary_text.
                    self.state.reasoning_summary_text[key] = (
                        self.state.reasoning_summary_text.get(key, "") + delta_text
                    )
                else:
                    content_type = (
                        "reasoning_text"
                        if chunk_type != "response.output_text.delta"
                        else "output_text"
                    )
                    self.state.accumulated_text[key] = (
                        self.state.accumulated_text.get(key, "") + delta_text
                    )
                    self.state.content_types[key] = content_type
                    self.state.current_content_type = content_type
                    # Feed the engine (ADR-0031): a change of (item, content part) starts a
                    # new block, while same-part deltas keep merging.
                    boundary = key != self._last_segment_key
                    self._last_segment_key = key
                    self._segments.feed_delta(
                        CanonicalDelta(
                            kind="text" if content_type == "output_text" else "reasoning",
                            text=delta_text,
                            close=boundary,
                        )
                    )

        # Re-emit the upstream event, normalizing raw reasoning events to the summary family.
        # A malformed ``type`` (array or object) is unhashable and would raise in the lookup.
        if not isinstance(chunk_type, str):
            logger.warning("Dropping upstream stream chunk with invalid event type")
            return ""
        emitted_type = _normalize_reasoning_event(data, chunk_type)
        # The event name is spliced into the frame, not JSON-encoded: an upstream-controlled
        # type with CR/LF could inject a forged event line. Fall back to a known error event.
        if (
            not isinstance(emitted_type, str)
            or not emitted_type
            or "\r" in emitted_type
            or "\n" in emitted_type
        ):
            # Substituting a name while leaving the body's ``type`` untouched would break the
            # spec's event/body consistency, so drop the malformed chunk instead.
            logger.warning("Dropping upstream stream chunk with invalid event type")
            return ""
        serialized = orjson.dumps(data).decode()
        # Spec: the event field MUST match the type in the event body.
        return f"event: {emitted_type}\ndata: {serialized}\n\n"

    def _update_responses_api_usage(self, usage: dict[str, Any]) -> None:
        self.state.input_tokens = _max_count(self.state.input_tokens, usage.get("input_tokens"))
        self.state.output_tokens = _max_count(self.state.output_tokens, usage.get("output_tokens"))

        input_details = usage.get("input_tokens_details") or {}
        if isinstance(input_details, dict):
            self.state.cached_tokens = _max_count(
                self.state.cached_tokens, input_details.get("cached_tokens")
            )
            self.state.cache_write_tokens = _max_count(
                self.state.cache_write_tokens, input_details.get("cache_write_tokens")
            )
            write_details = input_details.get("cache_write_tokens_details")
            write_long = (
                write_details.get("ttl_12h_tokens") if isinstance(write_details, dict) else None
            )
            if write_long is not None:
                self.state.cache_write_long_tokens = min(
                    _max_count(self.state.cache_write_long_tokens, write_long),
                    self.state.cache_write_tokens,
                )
            _merge_extra_details_max(
                self.state.input_details,
                _extra_details(input_details, _CANONICAL_INPUT_DETAILS),
            )

        output_details = usage.get("output_tokens_details") or {}
        if isinstance(output_details, dict):
            self.state.reasoning_tokens = _max_count(
                self.state.reasoning_tokens, output_details.get("reasoning_tokens")
            )
            _merge_extra_details_max(
                self.state.output_details,
                _extra_details(output_details, _CANONICAL_OUTPUT_DETAILS),
            )

    def _transform_chat_completions_chunk(self, data: dict[str, Any]) -> str:
        events = ""

        captured_blob = self._maybe_capture_encrypted_content(data)
        chunk_error = data.get("error")
        if isinstance(chunk_error, dict):
            self.state.pending_terminal_error = dict(chunk_error)

        choices = data.get("choices", [])
        usage = data.get("usage")
        if usage:
            self._update_usage(usage)
            self._usage_chat.observe(data)

        if not self.state.response_created:
            events += self._factory._create_response_created_event()
            events += self._factory._create_response_in_progress_event()
            self.state.response_created = True

        finish_reason = None
        if choices:
            choice = choices[0]
            if not isinstance(choice, dict):
                return ""
            delta = choice.get("delta", {})
            finish_reason = choice.get("finish_reason")
            if isinstance(delta, dict) and delta.get("phase") in ("commentary", "final_answer"):
                pending = self.state.pending_items.get(self.state.current_item_index)
                if pending is not None:
                    pending["phase"] = delta["phase"]

            if delta:
                events += self._process_delta(delta)
        elif chunk_error is not None:
            finish_reason = "error"
        elif captured_blob:
            events += self._ensure_reasoning_item()

        if finish_reason and not self.state.is_done:
            incomplete_reason = data.get("incomplete_reason")
            if isinstance(incomplete_reason, str) and incomplete_reason:
                self.state.pending_incomplete_reason = incomplete_reason
            # Close the lanes: the web-search interceptor reads the canonical blocks right after
            # this chunk, and an open tool lane would hide the call. finish() is idempotent and
            # non-latching (ADR-0031).
            self._segments.finish()
            events += self._process_finish(finish_reason)

        return events

    def _maybe_capture_encrypted_content(self, data: dict[str, Any]) -> bool:
        """Capture encrypted reasoning content from the chunk when requested.

        Genuine OpenAI encrypted reasoning needs ``reasoning.encrypted_content`` in ``include``.
        Redacted-thinking payloads bypass that gate: like Anthropic signatures they are
        integrity data the client must echo back verbatim."""
        blob = data.get("encrypted_content")
        origin = data.get("signature_origin")
        redacted = False
        if not blob:
            origin = None
            choices = data.get("choices", [])
            if choices and isinstance(choices[0], dict):
                delta = choices[0].get("delta", {})
                if isinstance(delta, dict):
                    blob = delta.get("encrypted_content")
                    origin = delta.get("signature_origin")
                    redacted = bool(delta.get("reasoning_is_redacted"))
        if not blob or not isinstance(blob, str):
            return False
        if not (self.state.include_reasoning_encrypted or redacted):
            return False
        if blob in self.state.seen_reasoning_encrypted:
            return False
        self.state.seen_reasoning_encrypted.add(blob)
        self.state.pending_reasoning_encrypted.append(
            (blob, origin if isinstance(origin, str) and origin else None)
        )
        return True

    def _ensure_reasoning_item(self) -> str:
        """Open a reasoning item for credential-only deltas (no visible text yet)."""
        idx = self.state.current_item_index
        existing = self.state.pending_items.get(idx)
        if existing is not None:
            if existing.get("type") == "reasoning":
                return ""
            if idx in self.state.closed_items:
                self.state.current_item_index += 1
                idx = self.state.current_item_index
            else:
                return ""
        item_id = generate_item_id()
        self.state.pending_items[idx] = {"id": item_id, "type": "reasoning"}
        self.state.current_content_type = "reasoning_text"
        return self._factory._create_output_item_added_event(
            item_id=item_id, item_type="reasoning", item_index=idx
        )

    def _update_usage(self, usage: Any) -> None:
        if not isinstance(usage, dict):
            return

        self.state.input_tokens = _max_count(self.state.input_tokens, usage.get("prompt_tokens"))
        self.state.output_tokens = _max_count(
            self.state.output_tokens, usage.get("completion_tokens")
        )

        ptd = usage.get("prompt_tokens_details")
        ptd = ptd if isinstance(ptd, dict) else {}
        # Provider converters put native counters on flat aliases
        # (``cache_read_input_tokens``, ``reasoning_tokens``); the dialect details objects
        # below take precedence when both are present. Without this fallback the snapshot
        # reported zero cached or reasoning tokens for those providers.
        cached = ptd.get("cached_tokens")
        if cached is None:
            cached = usage.get("cache_read_input_tokens")
        if cached is not None:
            self.state.cached_tokens = _max_count(self.state.cached_tokens, cached)
        cache_write = ptd.get("cache_write_tokens")
        if cache_write is None:
            cache_write = usage.get("cache_creation_input_tokens")
        if cache_write is not None:
            self.state.cache_write_tokens = _max_count(self.state.cache_write_tokens, cache_write)
        write_details = ptd.get("cache_write_tokens_details")
        write_long = None
        if isinstance(write_details, dict):
            write_long = write_details.get("ttl_12h_tokens")
        if write_long is not None:
            self.state.cache_write_long_tokens = min(
                _max_count(self.state.cache_write_long_tokens, write_long),
                self.state.cache_write_tokens,
            )
        # Detail facts with no canonical scalar must reach the snapshot as they do the
        # non-streaming body.
        _merge_extra_details_max(
            self.state.input_details,
            _extra_details(ptd, _CANONICAL_INPUT_DETAILS),
        )

        ctd = usage.get("completion_tokens_details")
        ctd = ctd if isinstance(ctd, dict) else {}
        _merge_extra_details_max(
            self.state.output_details,
            _extra_details(ctd, _CANONICAL_OUTPUT_DETAILS),
        )
        reasoning = ctd.get("reasoning_tokens")
        if reasoning is None:
            reasoning = usage.get("reasoning_tokens")
        if reasoning is not None:
            self.state.reasoning_tokens = _max_count(self.state.reasoning_tokens, reasoning)

    def _process_delta(self, delta: dict[str, Any]) -> str:
        events = ""

        # The engine returns events that are ignored here: the emitter renders the wire from
        # the delta and its own per-item bookkeeping.
        self._segments.feed(delta)
        phase = delta.get("phase")
        if phase in ("commentary", "final_answer"):
            self.state.current_message_phase = phase

        signature = delta.get("reasoning_signature")
        if signature:
            if self.state.current_item_index not in self.state.pending_items:
                events += self._ensure_reasoning_item()
            # Provider-emitted thinking signature (Anthropic upstream).
            self.state.reasoning_signatures.setdefault(self.state.current_item_index, signature)
            origin = delta.get("signature_origin")
            if isinstance(origin, str) and origin:
                self.state.reasoning_signature_origins.setdefault(
                    self.state.current_item_index, origin
                )

        reasoning_content = delta.get("reasoning_content")
        if reasoning_content:
            events += self._emitter._emit_reasoning_content(
                reasoning_content, is_summary=bool(delta.get("_reasoning_summary"))
            )
        content = delta.get("content")
        if content:
            events += self._emitter._emit_text_content(content)

        refusal = delta.get("refusal")
        if refusal:
            events += self._emitter._emit_refusal_content(refusal)

        annotations = delta.get("annotations")
        if annotations:
            events += self._emitter._emit_annotations(annotations)

        citations = delta.get("citations")
        if citations:
            citation_list = [citations] if isinstance(citations, dict) else citations
            if isinstance(citation_list, list):
                converted = [
                    norm
                    for c in citation_list
                    if isinstance(c, dict)
                    and (norm := normalize_responses_annotation(c)) is not None
                ]
                if converted:
                    events += self._emitter._emit_annotations(converted)

        events += self._emit_streamed_media(delta)

        tool_calls = delta.get("tool_calls")
        if tool_calls:
            events += self._emitter._emit_tool_calls(tool_calls)

        return events

    def _emit_streamed_media(self, delta: dict[str, Any]) -> str:
        """Surface streamed media: images as placeholder text, audio as its item.

        The Responses wire has no output part for a model-produced image, so an image
        arrives as the same ``[Image: …]`` text stand-in the non-streaming formatter
        emits. Audio has a real slot (``output_audio``), so it goes out as
        ``response.audio.delta`` events instead of a placeholder.
        """
        events = ""
        images = delta.get("images")
        if isinstance(images, list):
            for image in images:
                placeholder = _image_delta_placeholder(image)
                if placeholder:
                    events += self._emitter._emit_text_content(placeholder)

        audio = delta.get("audio")
        if isinstance(audio, dict):
            events += self._emitter._emit_audio(audio)
        return events

    def _process_finish(self, finish_reason: str) -> str:
        events = ""
        self.capture_stop_reason(finish_reason)

        # A truncated turn's last open item is marked ``incomplete`` and must be the last item
        # emitted, matching the non-streaming formatter.
        truncation_reason = incomplete_reason_from_finish(finish_reason)
        open_indices = [
            idx for idx in self.state.pending_items if idx not in self.state.closed_items
        ]
        last_open_index = max(open_indices) if open_indices else None
        done_status = "completed"

        for item_idx, item in sorted(self.state.pending_items.items()):
            if item_idx in self.state.closed_items:
                continue

            done_status = (
                "incomplete"
                if truncation_reason is not None and item_idx == last_open_index
                else "completed"
            )
            item_id = item["id"]
            item_type = item["type"]

            content_idx = self.state.current_content_index.get(item_idx, 0)
            key = (item_idx, content_idx)

            if item_type == "function_call":
                if item_idx in self.state.web_search_tool_indices:
                    continue
                arguments = self.state.accumulated_tool_args.get(item_idx, "")
                events += self._factory._create_function_call_arguments_done_event(
                    item_index=item_idx,
                    arguments=arguments,
                    item_id=item_id,
                )
                events += self._factory._create_output_item_done_event(
                    item_id=item_id,
                    item_index=item_idx,
                    item_type=item_type,
                    status=done_status,
                )
            elif item_type in ("custom_tool_call", "tool_search_call"):
                if item_idx in self.state.web_search_tool_indices:
                    continue
                args = self.state.accumulated_tool_args.get(item_idx, "")
                if item_type == "custom_tool_call":
                    from llm_proxy.protocols.openresponses.serializer import (
                        unwrap_custom_tool_arguments,
                    )

                    events += self._factory._create_custom_tool_call_input_done_event(
                        item_index=item_idx,
                        input_text=unwrap_custom_tool_arguments(args),
                        item_id=item_id,
                    )
                events += self._factory._create_output_item_done_event(
                    item_id=item_id,
                    item_index=item_idx,
                    item_type=item_type,
                    status=done_status,
                )
            elif item_type == "web_search_call":
                if "action" not in item:
                    action = self._build_web_search_action(item_idx)
                    item["action"] = action
                    saved_index = self.state.current_item_index
                    self.state.current_item_index = item_idx
                    events += self._factory._create_output_item_added_event(
                        item_id=item_id,
                        item_type="web_search_call",
                        action=action,
                    )
                    self.state.current_item_index = saved_index

                events += self._factory._create_output_item_done_event(
                    item_id=item_id,
                    item_index=item_idx,
                    item_type=item_type,
                    status=done_status,
                )
            elif item_type == "output_audio":
                events += self._emitter._close_audio_item(item_idx, status=done_status)
            else:
                accumulated = self.state.accumulated_text.get(key, "")
                content_type = self.state.content_types.get(key, "output_text")
                annotations = self.state.accumulated_annotations.get(key)
                if item_type == "reasoning":
                    summary_text = accumulated
                    if summary_text:
                        events += self._factory._create_content_done_event(
                            item_index=item_idx,
                            content_index=content_idx,
                            text=summary_text,
                            item_id=item_id,
                            content_type="reasoning_text",
                            item_type=item_type,
                        )
                        events += self._factory._create_reasoning_summary_part_done_event(
                            item_index=item_idx,
                            summary_index=0,
                            text=summary_text,
                            item_id=item_id,
                        )
                else:
                    if accumulated:
                        events += self._factory._create_content_done_event(
                            item_index=item_idx,
                            content_index=content_idx,
                            text=accumulated,
                            item_id=item_id,
                            content_type=content_type,
                            item_type=item_type,
                        )
                    events += self._factory._create_content_part_done_event(
                        item_index=item_idx,
                        content_index=content_idx,
                        item_id=item_id,
                        content_type=content_type,
                        text=accumulated,
                        annotations=annotations,
                    )
                events += self._factory._create_output_item_done_event(
                    item_id=item_id,
                    item_index=item_idx,
                    item_type=item_type,
                    status=done_status,
                    content_type=content_type,
                    text=accumulated,
                    annotations=annotations,
                )

        if self._has_pending_web_search_continuation():
            return events

        # Hold the terminal snapshot for finalize: the trailing usage chunk has not arrived.
        self._pending_terminal_finish = finish_reason
        self.state.is_done = True

        return events

    def _build_web_search_action(self, item_idx: int) -> dict[str, Any]:
        args_str = self.state.accumulated_tool_args.get(item_idx, "")
        try:
            query = orjson.loads(args_str).get("query", "") if args_str else ""
        except JSONDecodeError:
            query = args_str

        return {
            "type": "search",
            "query": query,
            "queries": [query] if query else [],
        }

    def flush_pending_accumulation(self) -> None:
        """Close the engine's lanes when the stream ended before its terminal event.

        A client abort or upstream cut leaves the tool and media lanes unmaterialized, since
        they only complete on ``finish()``, so a completed tool call would be missing from the
        log."""
        self._segments.finish()

    def get_accumulated_output(self) -> list:
        """The canonical blocks, from the segment engine (ADR-0031).

        The engine keeps arrival order, signature-only reasoning segments, refusal deltas and
        custom-tool freeform input, and attaches tool ``thought_signature`` values as block
        extras."""
        return self._segments.blocks()

    def supersede(self, index: int, block: ContentBlock) -> None:
        """Replace a closed block in the engine's list (ADR-0031).

        Used for web-search interception's ``ToolUseBlock → ServerToolUseBlock`` substitution."""
        self._segments.supersede(index, block)

    def _own_usage(self) -> Usage | None:
        """The canonical usage record, or None when the stream reported none.

        The counters on ``state`` are emission state for the client's ``response.completed``
        block; billing reads the canonical record the intake adapter produced (ADR-0025)."""
        usage = self._usage_responses.result()
        chat_usage = self._usage_chat.result()
        if usage is None:
            usage = chat_usage
        elif chat_usage is not None:
            # Two shapes of one turn: the later observation adds facts without withdrawing any.
            merge_latest(usage, chat_usage)

        # A provider-executed search announced as a tool call is a conversion-level fact, not
        # a usage-block one. An upstream reporting both signals describes the same calls, so
        # the larger count wins (the EventContext monotonic rule).
        announced = self.state.native_web_search_call_count
        if announced:
            if usage is None:
                usage = Usage(web_search_requests=announced)
            else:
                usage.web_search_requests = max(usage.web_search_requests or 0, announced)

        return usage

    def _emit_web_search_call(
        self,
        index: int,
        action: dict[str, Any],
        status: str = "completed",
        mark_closed: bool = False,
    ) -> str:
        """Emit web_search_call output-item events.

        ``mark_closed`` prevents ``_process_finish`` from emitting a duplicate done event."""
        events = ""
        item_id = generate_item_id()

        self.state.current_item_index = index
        events += self._factory._create_output_item_added_event(
            item_id=item_id,
            item_type="web_search_call",
            action=action,
        )

        self.state.pending_items[index] = {
            "id": item_id,
            "type": "web_search_call",
            "status": status,
            "action": action,
        }

        events += self._factory._create_output_item_done_event(
            item_id=item_id,
            item_index=index,
            item_type="web_search_call",
            status=status,
        )

        if mark_closed:
            self.state.closed_items.add(index)

        return events

    def web_search_result_block(
        self,
        index: int,
        tool_use_id: str,  # noqa: ARG002 - the item id is not part of a search action
        results: list[dict[str, Any] | str],
        is_error: bool = False,
        query: str = "",
        error_message: str | None = None,
    ) -> str:
        """Generate events for a web search result from the streaming continuation.

        ``error_message`` wins over the message embedded in the error payload."""
        queries = [query] if query else []
        action: dict[str, Any] = {
            "type": "search",
            "query": query,
            "queries": queries,
        }

        if is_error:
            error_code, payload_message = _web_search_error_fields(results)
            action["error_code"] = error_code
            action["error_message"] = error_message or payload_message
        else:
            sources = []
            for r in results:
                if isinstance(r, dict):
                    sources.append({"url": r.get("url", ""), "title": r.get("title", "")})
                elif isinstance(r, str):
                    sources.append({"url": r, "title": ""})
            if sources:
                action["sources"] = sources

        status = "completed" if not is_error else "failed"
        return self._emit_web_search_call(index, action, status=status, mark_closed=True)

    def usage_delta(self, usage: dict[str, Any]) -> str:
        """Emit a response.in_progress event carrying the current usage."""
        self.capture_usage(usage)
        return self._factory._create_response_in_progress_event()


__all__ = ["OpenResponsesStreamingTransformer", "OpenResponsesStreamingState"]
