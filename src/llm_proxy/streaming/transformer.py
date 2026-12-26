from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, ClassVar

import orjson

from llm_proxy.models.content_blocks import ContentBlock
from llm_proxy.models.types import Usage

if TYPE_CHECKING:
    from llm_proxy.models import InternalRequest


def _usage_merge_verbs() -> tuple[Callable[[Usage, Usage], None], Callable[[Usage], Usage]]:
    """The usage seam's two merge verbs, imported on demand.

    A module-scope import would close a cycle: ``llm_proxy.serialization``
    imports the provider serializers, which import this module (ADR-0025).
    """
    from llm_proxy.serialization.usage import add_usage, copy_usage

    return add_usage, copy_usage


def sum_usage_dicts(target: dict[str, Any], source: dict[str, Any]) -> None:
    """Sum token keys from source into target, in place.

    The original turn and the web-search continuation are independent upstream
    calls, each billed separately, so totals add; ``max()`` would undercount
    output, cache and re-sent input tokens. Sparse ``None`` values contribute
    nothing, and nested details/server-tool-use blocks add recursively.
    """
    for key in (
        "input_tokens",
        "output_tokens",
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
        "reasoning_tokens",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
    ):
        if key in target or key in source:
            target[key] = (target.get(key) or 0) + (source.get(key) or 0)
    for key in ("prompt_tokens_details", "completion_tokens_details", "server_tool_use"):
        source_block = source.get(key)
        if isinstance(source_block, dict):
            target_block = target.get(key)
            if not isinstance(target_block, dict):
                target_block = {}
                target[key] = target_block
            _sum_mapping(target_block, source_block)


def _sum_mapping(target: dict[str, Any], source: dict[str, Any]) -> None:
    """Recursively add numeric values of *source* into *target*."""
    for key, value in source.items():
        if isinstance(value, dict):
            existing = target.get(key)
            if not isinstance(existing, dict):
                existing = {}
                target[key] = existing
            _sum_mapping(existing, value)
        elif isinstance(value, bool):
            target.setdefault(key, value)
        elif isinstance(value, int | float):
            target[key] = (target.get(key) or 0) + value
        elif key not in target or target.get(key) is None:
            target[key] = value


class PendingTerminalState:
    """Pending Anthropic-style terminal state, captured then flushed onto the terminal event.

    The pending fields and capture verbs live here so the provider-side
    converter, the protocol-side transformer and the OpenResponses transformer
    share one definition; each keeps its own flush, because the terminal wire
    shape is protocol- or provider-side knowledge (ADR-0003). Continuation code
    reaches this state only through the public verbs (``merge_terminal_state``,
    ``block_cursor``), never through ``_pending_*``.
    """

    _pending_stop_reason: str | None = None
    _pending_stop_sequence: str | None = None
    _pending_stop_details: dict[str, Any] | None = None
    _pending_container: dict[str, Any] | None = None
    _pending_safeguard_results: list[dict[str, Any]] | None = None
    _pending_usage: dict[str, Any] | None = None
    _has_pending_usage: bool = False

    def capture_stop_reason(self, stop_reason: str | None) -> None:
        """Record a pending stop_reason (later captures overwrite earlier ones)."""
        if stop_reason:
            self._pending_stop_reason = stop_reason

    def get_finish_reason(self) -> str | None:
        """Read-side of :meth:`capture_stop_reason` for the logged body (ADR-0007)."""
        return self._pending_stop_reason

    def capture_stop_sequence(self, stop_sequence: str | None) -> None:
        if stop_sequence is not None:
            self._pending_stop_sequence = stop_sequence

    def capture_stop_details(self, stop_details: dict[str, Any] | None) -> None:
        if stop_details:
            self._pending_stop_details = stop_details

    def capture_container(self, container: dict[str, Any] | None) -> None:
        if container is not None:
            self._pending_container = container

    def capture_safeguard_results(self, safeguard_results: Any) -> None:
        """Record auto-mode classifier results from the terminal event.

        Claude Code's server-side auto mode returns ``safeguard_results`` keyed
        by tool-use id so the session can skip its own billed classifier call;
        the terminal flush replays them. Presence-keyed (``None`` means "not
        sent") and forwarded verbatim.
        """
        if safeguard_results is not None:
            self._pending_safeguard_results = safeguard_results

    def capture_usage(self, usage: dict[str, Any]) -> None:
        """Record a terminal usage payload, replacing any earlier one."""
        if usage:
            self._pending_usage = usage
            self._has_pending_usage = True

    def fold_usage(self, usage: dict[str, Any]) -> None:
        """Fold a normalized usage payload into the pending usage.

        First capture adopts the payload; later ones merge in place, and a zero
        value only fills a key that is still absent, so a later zero never
        clobbers an earlier non-zero (providers repeat usage across events).
        """
        if not usage:
            return
        if self._pending_usage is None:
            self._pending_usage = usage
            self._has_pending_usage = True
            return
        for key, value in usage.items():
            if value or key not in self._pending_usage:
                self._pending_usage[key] = value


class StreamingTransformer(ABC):
    """Base class for the two streaming transformer roles.

    A **protocol-side transformer** (registered on ``ProtocolEndpoint``) turns
    canonical OpenAI ``chat.completion.chunk`` dicts into protocol SSE through
    ``transform()``; a **provider-side chunk converter** (returned by
    ``ProviderSerializer.get_chunk_converter()``) turns provider-native chunks
    into canonical dicts through ``convert_chunk()``. Both share
    ``get_accumulated_output()``, ``get_usage()`` and ``finalize()``;
    ``get_usage()`` also adds the independent calls taken in by
    ``absorb_usage_record()``.
    """

    #: True when the transformer can rebuild the request-log body from the
    #: *protocol-native* frames the passthrough tier forwards verbatim (so
    #: ``transform`` and its accumulation never run): either from accumulated
    #: content blocks (``accumulate_native_frame``, OpenAI and Anthropic) or from
    #: a terminal snapshot (``native_log_body``, OpenResponses).
    native_frame_accumulation: ClassVar[bool] = False

    #: Whether this transformer can carry a web-search continuation: render
    #: result blocks, report the search usage, build the next hop's transformer.
    #: Capability as data (ADR-0015), so the loop reads one declaration instead
    #: of probing for the verbs.
    supports_web_search_continuation: ClassVar[bool] = False

    def __init__(
        self,
        model: str = "",
        request_id: str | None = None,
        issuer: str = "",
    ):
        self.response_id = request_id or ""
        self.model = model
        #: Provider type that produced the frames this transformer sees. Chunk
        #: converters that surface a reasoning credential stamp it as the
        #: ``signature_origin`` so the next request knows who minted it.
        self.issuer = issuer
        # Usage from independent upstream calls billed with this turn, held here
        # because the transformer that observed them is gone (continuation hops).
        self._absorbed_usage: Usage | None = None

    @abstractmethod
    def transform(self, chunk: str | dict[str, Any]) -> str | None:
        """Transform one upstream chunk; ``None`` filters it from the stream.

        ``chunk`` is a raw SSE string, or a parsed dict on adapters using a
        single-serialization streaming path.
        """
        ...

    @abstractmethod
    def finalize(self) -> str:
        """Protocol-specific end-of-stream marker (e.g. ``data: [DONE]\\n\\n``)."""
        ...

    def error_frames(self, exc: Exception) -> list[str]:
        """SSE frames to emit when the stream fails mid-flight.

        Error wire shaping is protocol knowledge; the default is the OpenAI
        chat-completions shape (error frame followed by ``[DONE]``).
        """
        from llm_proxy.core.exceptions import ProviderError
        from llm_proxy.streaming.sse_builder import create_sse_error

        error_type = exc.error_type if isinstance(exc, ProviderError) else "api_error"
        param = exc.param if isinstance(exc, ProviderError) else None
        code = exc.code if isinstance(exc, ProviderError) else None
        error_dict = {
            "error": {
                "message": str(exc),
                "type": error_type,
                "param": param,
                "code": code,
            }
        }
        return [create_sse_error(error_dict, include_done=True)]

    async def finalize_persistence(  # noqa: B027
        self,
        unified_request: InternalRequest,
        response_store: Any,
        event_context: Any,
    ) -> None:
        """Persist the completed streamed response when the protocol stores responses.

        Default no-op. OpenResponses overrides it so ``previous_response_id``
        continuations and ``GET /v1/responses/{id}`` work.
        """

    def convert_chunk(self, chunk: dict[str, Any]) -> dict[str, Any] | None:
        """Provider-side verb: convert a native chunk to a canonical OpenAI chunk dict.

        Returns ``None`` when the chunk should produce no client-visible event.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement convert_chunk()")

    def finalize_chunks(self) -> list[dict[str, Any]]:
        """Chunks to flush once the stream ends (usage, finish_reason); empty by default."""
        return []

    def merge_terminal_state(self, other: Any) -> None:
        """Absorb another transformer's pending terminal state (ADR-0007).

        The continuation adopts the original turn's stop_reason when it has none
        of its own, and usage dicts are summed via ``sum_usage_dicts`` because
        the turns are independent upstream calls. This is the *client wire*'s
        pending usage; the canonical record is folded per hop by the loop.
        Generic over whatever pending state the concrete transformer tracks.
        """
        other_stop = getattr(other, "_pending_stop_reason", None)
        if other_stop and not getattr(self, "_pending_stop_reason", None):
            self._pending_stop_reason = other_stop
        other_usage = getattr(other, "_pending_usage", None)
        if not other_usage:
            return
        own_usage = getattr(self, "_pending_usage", None)
        if own_usage:
            sum_usage_dicts(own_usage, other_usage)
        else:
            self._pending_usage = other_usage
        if hasattr(self, "_has_pending_usage"):
            self._has_pending_usage = True

    def block_cursor(self) -> int | None:
        """The transformer's absolute block/item cursor, or None when untracked.

        Result blocks are emitted at caller-supplied indices and do not advance it.
        """
        return None

    def continuation_start_index(self, result_count: int, fallback: int) -> int:
        """Absolute index a continuation resumes at after ``result_count`` result blocks.

        ``fallback`` is the caller's estimate (``len(accumulated) + result_count``).
        """
        return fallback

    def web_search_result_block(
        self,
        index: int,
        tool_use_id: str,
        results: Any,
        is_error: bool = False,
        query: str = "",
        error_message: str | None = None,
    ) -> str:
        """SSE frames for one web-search result block at ``index``, or ``""``.

        Called once per search result on transformers that declare
        ``supports_web_search_continuation``. Rendering nothing is a valid
        answer: Chat Completions delivers results through the continuation
        request instead of the wire.
        """
        return ""

    def usage_delta(self, usage: dict[str, Any]) -> str:
        """SSE frames reporting a continuation's search usage, or ``""``.

        Called once after the result blocks when at least one search ran;
        protocols that already account for ``server_tool_use.web_search_requests``
        in their terminal event return nothing.
        """
        return ""

    @classmethod
    def continuation(
        cls,
        model: str,
        request_id: str,
        start_index: int,
        *,
        intercept_web_search: bool = True,
    ) -> StreamingTransformer:
        """Build the transformer for the next hop of a web-search continuation (ADR-0007).

        The continuation is one logical response split across several upstream
        calls, so each hop reuses the same class and takes the previous hop's
        state through ``adopt_continuation_state``; ``start_index`` is the
        absolute block/item index to resume at. Protocols that cannot continue a
        stream do not override this, so the default fails loudly rather than
        yielding a transformer that cannot emit the hop.
        """
        raise NotImplementedError(f"{cls.__name__} does not implement continuation()")

    def adopt_continuation_state(self, previous: Any) -> None:
        """Take over the previous hop's cross-turn state for a continuation (ADR-0007).

        Whatever the previous transformer carries across the hop boundary is
        handed over explicitly; protocols with per-hop or no state inherit this
        no-op.
        """
        return

    def get_finish_reason(self) -> str | None:
        """Terminal finish/stop reason seen while streaming, if tracked.

        Without it a truncated stream logs the formatter's ``stop`` default.
        """
        return None

    def get_terminal_provider_info(self) -> dict[str, Any] | None:
        """Provider-specific terminal extras for the logged response body.

        Reassembly has no provider response to read, so ``provider_info`` fields
        (``stop_sequence``, ``stop_details``, ``container``, ``diagnostics``) are
        asked of the transformer instead. Read before :meth:`finalize` clears the
        pending state.
        """
        return None

    def accumulate_native_frame(self, frame: Any) -> None:  # noqa: B027
        """Accumulate one protocol-native frame for the request log.

        Only called on transformers that declare ``native_frame_accumulation``;
        the frame is a raw SSE frame or an already-parsed event payload.
        """

    def flush_pending_accumulation(self) -> None:  # noqa: B027
        """Finalize content still buffered when the stream ended early.

        A client abort or an upstream cut ends the stream without its terminal
        events, so buffered content would otherwise be missing from the log.
        """

    def native_log_body(self) -> dict[str, Any] | None:
        """The whole body a native passthrough stream's terminal event already carries.

        Snapshot protocols return it here; delta protocols return ``None`` and let
        the caller assemble from ``get_accumulated_output()``.
        """
        return None

    def _make_chunk(self, data: dict[str, Any]) -> str:
        return f"data: {orjson.dumps(data).decode()}\n\n"

    def get_accumulated_output(self) -> list[ContentBlock]:
        """The canonical blocks assembled during streaming.

        The base owns no block buffer (ADR-0031 put canonical assembly in the
        segment engine), so identity and family converters inherit the empty
        answer, which is their honest one.
        """
        return []

    def get_tool_context(self) -> dict[str, list[dict[str, Any]]]:
        """Provider built-in tool context riding beside a tool call, per call id.

        Gemini 3's ``toolCall`` / ``toolResponse`` parts carry context no
        OpenAI- or Anthropic-shaped field can carry to the client; the adapter
        caches what this verb reports so the next turn can hand it back. Empty
        for every dialect without such parts.
        """
        return {}

    def supersede(self, index: int, block: ContentBlock) -> None:
        """Replace the canonical block at ``index`` with ``block`` (web-search continuation).

        Engine-backed transformers delegate to :meth:`SegmentAccumulator.supersede`;
        a wire-rebuilt list replaces in place. Reaching the base means a
        capability declared without an implementation.
        """
        raise NotImplementedError(
            f"{type(self).__name__} declares no canonical block store to supersede"
        )

    def get_usage(self) -> Usage | None:
        """The turn's canonical usage, with every absorbed independent call folded in.

        ``_own_usage()`` reports this transformer's own upstream call
        (ADR-0025); records taken in by ``absorb_usage_record()`` are added on
        top, so a caller reads one record for the whole billed turn.
        """
        own = self._own_usage()
        if self._absorbed_usage is None:
            return own
        add_usage, copy_usage = _usage_merge_verbs()
        if own is None:
            return copy_usage(self._absorbed_usage)
        merged = copy_usage(own)
        add_usage(merged, self._absorbed_usage)
        return merged

    def _own_usage(self) -> Usage | None:
        """The record this transformer's own upstream call accumulated (ADR-0025)."""
        accumulator = getattr(self, "_usage", None)
        result = getattr(accumulator, "result", None)
        return result() if callable(result) else None

    def absorb_usage_record(self, other: Any) -> None:
        """Fold another transformer's usage record into this one (ADR-0007).

        Continuation hops are independent upstream calls billed with the same
        turn, so their facts add (``add_usage``); ``get_usage()`` then answers
        for every call the turn was billed for. A ``None`` record adds nothing.
        """
        get_usage = getattr(other, "get_usage", None)
        if not callable(get_usage):
            return
        other_usage = get_usage()
        if other_usage is None:
            return
        add_usage, copy_usage = _usage_merge_verbs()
        if self._absorbed_usage is None:
            self._absorbed_usage = copy_usage(other_usage)
        else:
            add_usage(self._absorbed_usage, other_usage)
