"""Conversion seam: the single home of the conversion-tier decision and of
raw-reuse body preparation.

Three tiers exist: ``NATIVE_PASSTHROUGH`` (stashed raw body forwarded
verbatim), ``WIRE_REUSE`` (raw body copied, ``model``/``stream`` rewritten,
top-level ``None`` fields stripped), and ``FULL_CONVERSION`` (canonical parse
and rebuild). :func:`plan_conversion` decides each side independently, so a
rebuilt request can still keep a native stream (ADR-0002, ADR-0011). A
pipeline stage sets ``request.native_request_disabled`` to force the parsed
path on every side. Raw-reuse bodies are always detached from the stash,
which the fallback chain re-parses as the pristine client body (ADR-0005,
ADR-0008).
"""

import copy
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import orjson
from orjson import JSONDecodeError

from llm_proxy.core.adapter import BaseAdapter
from llm_proxy.core.reasoning_admission import (
    sanitize_wire_body,
    wire_for_protocol,
)
from llm_proxy.core.reasoning_cache import try_cache_reasoning_from_responses_output
from llm_proxy.core.role_preferences import apply_role_override
from llm_proxy.models import ConversionTier, InternalRequest
from llm_proxy.models.tools.hosted import HostedTool
from llm_proxy.models.tools.openai_builtin import web_search_options_requested
from llm_proxy.observability.event_context import EventContext
from llm_proxy.observability.logger import get_logger
from llm_proxy.serialization.hosted_tools import (
    chat_search_dialect,
    chat_search_unsupported_reason,
    is_hosted_search,
)
from llm_proxy.serialization.usage import parse_usage as parse_wire_usage
from llm_proxy.streaming.sse_parse import iter_sse_data_events, split_sse_field

if TYPE_CHECKING:
    from llm_proxy.serialization.context import BuildContext

logger = get_logger(__name__)

# Top-level ``model`` field of a chat-completion SSE frame. The key precedes
# ``choices``/content in every known upstream's serialization order, so the
# first match is the frame's model; count=1 keeps generated text that happens
# to contain the same shape untouched.
_OPENAI_CHUNK_MODEL_RE = re.compile(r'("model"\s*:\s*")(?:[^"\\]|\\.)*(")')


@dataclass(frozen=True)
class ConversionPlan:
    """The conversion verdict per side.

    ``request_tier`` is ``None`` when no ``BuildContext`` was supplied
    (stream/response-side callers); body-building callers always pass one.
    """

    request_tier: ConversionTier | None
    stream_mode: ConversionTier
    response_mode: ConversionTier


def _needs_chat_tool_rebuild(request: InternalRequest, context: BuildContext) -> bool:
    """Whether a Chat Completions request needs full conversion for hosted tools or search."""
    if context.target_endpoint != "chat_completions":
        return False
    if any(is_hosted_search(t) or isinstance(t, HostedTool) for t in (request.tools or ())):
        return True
    return bool(
        web_search_options_requested(request.chat_web_search_options)
        and (
            chat_search_dialect(context.provider_type) is not None
            or chat_search_unsupported_reason(context.provider_type) is not None
        )
    )


def plan_conversion(
    adapter: BaseAdapter,
    request: InternalRequest,
    context: BuildContext | None = None,
) -> ConversionPlan:
    """Decide the conversion tier for each side of the request.

    The decision folds in adapter capability, wire compatibility, the
    request-scoped veto, the pipeline disable flag, and stash availability.
    """
    disabled = request.native_request_disabled
    protocol = request.protocol_name

    native_request = (
        not disabled
        and adapter.supports_native_request(protocol, request)
        and request._raw_protocol_data is not None
    )

    # The request-side veto does not apply to streams: a materialized
    # conversation forces a rebuilt body, but the upstream stream can still be
    # protocol-native. Proxy-side rewrites set native_request_disabled.
    stream_mode = (
        ConversionTier.NATIVE_PASSTHROUGH
        if not disabled
        and adapter.supports_native_streaming(protocol or "")
        and not adapter.native_streaming_veto(request)
        else ConversionTier.FULL_CONVERSION
    )
    if native_request:
        response_mode = ConversionTier.NATIVE_PASSTHROUGH
    elif (
        context is not None
        and not disabled
        and protocol is not None
        and protocol in context.compatible_protocols
        and context.response_passthrough
    ):
        # The provider answers in the client's protocol, so the raw body rides
        # verbatim. ``native_request_disabled`` vetoes it: the flag's consumers
        # need a parsed InternalResponse (for example the web-search
        # continuation).
        response_mode = ConversionTier.WIRE_REUSE
    else:
        response_mode = ConversionTier.FULL_CONVERSION

    request_tier: ConversionTier | None = None
    if context is not None:
        if native_request:
            request_tier = ConversionTier.NATIVE_PASSTHROUGH
        elif (
            not disabled
            and request._raw_protocol_data is not None
            and protocol is not None
            and protocol in context.compatible_protocols
            # 'error'/'degrade' must run block validation on the rebuild path.
            and context.unsupported_block_policy == "drop"
            and not _needs_chat_tool_rebuild(request, context)
        ):
            request_tier = ConversionTier.WIRE_REUSE
        else:
            request_tier = ConversionTier.FULL_CONVERSION

    return ConversionPlan(
        request_tier=request_tier,
        stream_mode=stream_mode,
        response_mode=response_mode,
    )


def prepare_native_body(
    adapter: BaseAdapter,
    request: InternalRequest,
    *,
    stream: bool | None = None,
) -> dict[str, Any]:
    """Prepare the native passthrough body from the stashed raw protocol body.

    Drops top-level ``None`` values, substitutes the routed model, sets
    ``stream``, applies ``adapter.native_body_hook``, then admits the reasoning
    credentials the target dialect accepts
    (:mod:`llm_proxy.core.reasoning_admission`). Raises ``ValueError`` when the
    stash is missing (the caller bypassed the plan).
    """
    raw = request._raw_protocol_data
    if raw is None:
        raise ValueError(
            "prepare_native_body requires request._raw_protocol_data; "
            "native passthrough cannot forward a body that was never stashed."
        )
    # Stamp the tier for observability (ADR-0005).
    request.conversion_tier = ConversionTier.NATIVE_PASSTHROUGH
    body = {k: v for k, v in raw.items() if v is not None}
    # The proxy owns Responses background mode (ADR-0067), so HTTP-only
    # ``background_options`` must never be forwarded verbatim upstream.
    if request.protocol_name == "openresponses":
        body.pop("background_options", None)
    body["model"] = request.model
    if stream is not None:
        body["stream"] = stream
    role_override = adapter.resolve_role_override(request)
    if role_override:
        body = apply_role_override(body, role_override)
    body = adapter.native_body_hook(body)
    # The client body is written in this protocol's dialect, which is also the
    # target's: a credential minted elsewhere must not reach the upstream
    # verbatim (a signature Anthropic never issued, a foreign encrypted blob).
    wire = wire_for_protocol(request.protocol_name)
    if wire is None:
        return body
    return sanitize_wire_body(body, wire=wire, admission=adapter.target_admission(wire, request))


def prepare_wire_reuse_body(request: InternalRequest, context: BuildContext) -> dict[str, Any]:
    """Prepare the wire-reuse body from a deep-copied, detached stash.

    Substitutes ``context.model`` and ``context.stream``. Field-policy
    enforcement and ``native_body_hook`` belong to the adapter, not here.
    Raises ``ValueError`` when the stash is missing.
    """
    raw = request._raw_protocol_data
    if raw is None:
        raise ValueError(
            "prepare_wire_reuse_body requires request._raw_protocol_data; "
            "the wire-compatible rebuild shortcut reuses a body that was never stashed."
        )
    request.conversion_tier = ConversionTier.WIRE_REUSE
    body = copy.deepcopy({k: v for k, v in raw.items() if v is not None})
    body["model"] = context.model or body.get("model")
    body["stream"] = context.stream
    return body


class NativePassthroughHandler:
    """Bookkeeping for protocol-native SSE: usage, snapshots, and model aliasing.

    Native streaming bypasses the transformer, so this class parses frames
    just enough to keep billing, persistence, and model echo working.
    """

    @staticmethod
    def _replace_event_data(block: str, payload: dict[str, Any]) -> str:
        """Replace the data payload line(s) of one SSE event block."""
        new_data = orjson.dumps(payload).decode()
        lines: list[str] = []
        replaced = False
        for line in block.split("\n"):
            field, _ = split_sse_field(line)
            if field == "data":
                if not replaced:
                    lines.append(f"data: {new_data}")
                    replaced = True
                continue
            lines.append(line)
        return "\n".join(lines)

    @staticmethod
    def inject_model_into_anthropic_message_start(frame: str, model: str) -> str:
        """Rewrite ``message.model`` inside every Anthropic ``message_start`` event block."""
        blocks = frame.split("\n\n")
        for idx, block in enumerate(blocks):
            for event_type, payload in iter_sse_data_events(block):
                if not isinstance(payload, dict):
                    continue
                is_message_start = (
                    event_type == "message_start" or payload.get("type") == "message_start"
                )
                msg = payload.get("message")
                if is_message_start and isinstance(msg, dict):
                    msg["model"] = model
                    blocks[idx] = NativePassthroughHandler._replace_event_data(block, payload)
                    break
        return "\n\n".join(blocks)

    @staticmethod
    def maybe_capture_native_openresponses(
        chunk: str | dict[str, Any],
        transformer: Any,
        event_context: EventContext | None,
        model: str | None = None,
    ) -> str | dict[str, Any] | None:
        """Capture the terminal snapshot and usage from native Responses frames.

        Accepts both ``event:``-annotated and bare ``data:`` frames. When
        ``model`` is given, the terminal snapshot's ``model`` is rewritten to
        the client-requested alias.
        """
        if not isinstance(chunk, str):
            return None

        blocks = chunk.split("\n\n")
        for idx, block in enumerate(blocks):
            for event_type, parsed in iter_sse_data_events(block):
                if not isinstance(parsed, dict):
                    continue
                effective_type = event_type or parsed.get("type")
                if effective_type in (
                    "response.completed",
                    "response.incomplete",
                    "response.failed",
                ):
                    payload = parsed.get("response")
                    if isinstance(payload, dict):
                        state = getattr(transformer, "state", None)
                        if state is not None and hasattr(state, "final_response_payload"):
                            state.final_response_payload = payload
                        NativePassthroughHandler._apply_openresponses_usage(parsed, event_context)
                        # Reasoning cache: native streams bypass the
                        # transformer (whose accumulation feeds the cache on
                        # converted streams), so write it from the terminal
                        # snapshot instead. Never fatal.
                        try_cache_reasoning_from_responses_output(
                            payload.get("output"),
                            payload.get("id", "") or "",
                            logger_prefix="NativePassthrough",
                            tenant=getattr(state, "tenant_id", None)
                            or (event_context.api_key_name if event_context is not None else None),
                        )
                        if model:
                            payload["model"] = model
                            blocks[idx] = NativePassthroughHandler._replace_event_data(
                                block, parsed
                            )
                            return "\n\n".join(blocks)
        return None

    @staticmethod
    def _rewrite_openresponses_frame(frame: str, payload: dict[str, Any]) -> str:
        """Replace the data payload of the event block matching *payload*."""
        target_type = payload.get("type")
        response = payload.get("response")
        target_id = response.get("id") if isinstance(response, dict) else None
        blocks = frame.split("\n\n")
        for idx, block in enumerate(blocks):
            for _event_type, parsed in iter_sse_data_events(block):
                if not isinstance(parsed, dict):
                    continue
                if target_type is not None and parsed.get("type") != target_type:
                    continue
                parsed_response = parsed.get("response")
                parsed_id = parsed_response.get("id") if isinstance(parsed_response, dict) else None
                if target_id is not None and parsed_id != target_id:
                    continue
                blocks[idx] = NativePassthroughHandler._replace_event_data(block, payload)
                return "\n\n".join(blocks)
        return frame

    @staticmethod
    def _apply_openresponses_usage(event_data: Any, event_context: EventContext | None) -> None:
        """Write a Responses stream event's usage into the EventContext.

        The whole event is passed because a provider-executed
        ``web_search_call`` in the terminal snapshot is billable.
        """
        if event_context is None:
            return
        event_context.update_usage(parse_wire_usage("responses", event_data))

    @staticmethod
    def process_anthropic_usage_event(data: dict[str, Any], event_context: EventContext) -> None:
        """Update token counts from one Anthropic usage event.

        Extraction goes through the anthropic dialect adapter (ADR-0025); the
        EventContext merges ``message_start`` and ``message_delta``.
        """
        event_context.update_usage(parse_wire_usage("anthropic", data), anthropic=True)

    @staticmethod
    def handle_native_openai_chunk(
        chunk: Any,
        stream_request: Any,
        event_context: EventContext | None,
        adapter: BaseAdapter | None = None,
    ) -> Any:
        """Forward a native chat frame with the two required rewrites.

        The top-level ``model`` is replaced with the client-requested alias and
        the provider's reasoning field is renamed to ``reasoning_content``.
        Terminal usage frames are captured into the EventContext. ``adapter``
        records the observed reasoning field for the next request's echo.
        """
        if not isinstance(chunk, str):
            return chunk
        if '"usage"' in chunk:
            NativePassthroughHandler._capture_openai_stream_usage(chunk, event_context)
            stream_options = getattr(stream_request, "stream_options", None)
            include_usage = bool(stream_options and stream_options.include_usage)
            chunk = NativePassthroughHandler._filter_native_openai_usage(
                chunk, include_usage=include_usage
            )
            if chunk is None:
                return None
        if '"reasoning"' in chunk:
            chunk = NativePassthroughHandler._rename_openai_reasoning_fields(
                chunk, stream_request, adapter
            )
        alias = getattr(stream_request, "echo_model", None)
        if alias and alias != getattr(stream_request, "model", None):
            blocks = chunk.split("\n\n")
            for idx, block in enumerate(blocks):
                if '"model"' in block:
                    blocks[idx] = _OPENAI_CHUNK_MODEL_RE.sub(
                        lambda m: m.group(1) + alias + m.group(2), block, count=1
                    )
            chunk = "\n\n".join(blocks)
        return chunk

    @staticmethod
    def _rename_openai_reasoning_fields(
        chunk: str,
        stream_request: Any,
        adapter: BaseAdapter | None,
    ) -> str:
        """Rename the provider's reasoning field on a native chat frame.

        ``reasoning`` -> ``reasoning_content`` must match the converted tiers,
        and the learned preference converts the client's echo back on the next
        turn. Only the first choice is rewritten; a payload split across
        ``data:`` lines is left untouched.
        """
        # Lazy import: providers.__init__ imports every adapter, and adapters
        # import this module.
        from llm_proxy.providers.reasoning import (
            detect_reasoning_field_in_stream_chunk,
            normalize_reasoning_in_stream_chunk,
        )

        # Rewrite only ``data:`` lines; reserializing the whole frame would
        # drop fields the proxy does not model.
        rewritten: list[str] = []
        changed = False
        for line in chunk.split("\n"):
            field, value = split_sse_field(line.strip())
            if field == "data":
                try:
                    payload = orjson.loads(value)
                except JSONDecodeError:
                    payload = None
                if isinstance(payload, dict):
                    if adapter is not None:
                        adapter.record_reasoning_field_preference(
                            detect_reasoning_field_in_stream_chunk(payload),
                            model=getattr(stream_request, "model", None),
                            response_model=payload.get("model"),
                        )
                    normalize_reasoning_in_stream_chunk(payload)
                    rewritten.append(f"data: {orjson.dumps(payload).decode()}")
                    changed = True
                    continue
            rewritten.append(line)
        return "\n".join(rewritten) if changed else chunk

    @staticmethod
    def _filter_native_openai_usage(chunk: str, *, include_usage: bool) -> str | None:
        """Apply the client's ``include_usage`` choice to native Chat frames."""
        blocks = chunk.split("\n\n")
        kept: list[str] = []
        for block in blocks:
            if not block:
                kept.append(block)
                continue
            events = [
                payload
                for _event_type, payload in iter_sse_data_events(block)
                if isinstance(payload, dict)
            ]
            if not events:
                kept.append(block)
                continue
            new_block = block
            drop = False
            for payload in events:
                if "usage" not in payload:
                    continue
                choices = payload.get("choices")
                if not choices:
                    if include_usage:
                        continue
                    drop = True
                    break
                if not include_usage:
                    cleaned = dict(payload)
                    cleaned.pop("usage", None)
                    new_block = NativePassthroughHandler._replace_event_data(block, cleaned)
            if not drop:
                kept.append(new_block)
        joined = "\n\n".join(kept)
        return joined if joined.strip() else None

    @staticmethod
    def _capture_openai_stream_usage(chunk: str, event_context: EventContext | None) -> None:
        """Extract usage from a native chat-completions usage frame.

        Native frames bypass the transformer, so provider-reported cost and
        web-search counts are read here through the chat dialect adapter
        (ADR-0025).
        """
        if event_context is None:
            return
        for _event_type, parsed in iter_sse_data_events(chunk):
            if not isinstance(parsed, dict):
                continue
            event_context.update_usage(parse_wire_usage("chat", parsed))

    @staticmethod
    def maybe_capture_native_streaming_usage(
        chunk: str | dict[str, Any], event_context: EventContext | None
    ) -> None:
        """Extract usage from native Anthropic ``message_start``/``message_delta`` frames."""
        if event_context is None or not isinstance(chunk, str):
            return

        for event_type, parsed in iter_sse_data_events(chunk):
            if not isinstance(parsed, dict):
                continue
            effective_type = event_type or parsed.get("type")
            if effective_type in ("message_start", "message_delta"):
                NativePassthroughHandler.process_anthropic_usage_event(parsed, event_context)


__all__ = [
    "ConversionPlan",
    "NativePassthroughHandler",
    "plan_conversion",
    "prepare_native_body",
    "prepare_wire_reuse_body",
]
