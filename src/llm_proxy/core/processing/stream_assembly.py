"""Reassemble a completed stream into its non-streaming wire shape.

Request logs store the reassembled body rather than raw SSE, so a streamed and a
non-streamed call produce the same logged shape and masking applies to it. The
raw SSE text stays available behind ``logging.log_raw_stream``.
"""

from typing import Any

from llm_proxy.observability.event_context import EventContext
from llm_proxy.observability.logger import get_logger

logger = get_logger(__name__)


def can_accumulate_native_frames(transformer: Any) -> bool:
    """Whether ``transformer`` rebuilds its logged body from native frames."""
    return bool(getattr(transformer, "native_frame_accumulation", False))


def first_native_log_body(transformers: list[Any]) -> dict[str, Any] | None:
    """Return the response body a native stream already carries, if any.

    Snapshot protocols hand over the whole response on their terminal event; the
    last transformer wins when a continuation splits the response.
    """
    for transformer in reversed(transformers):
        if transformer is None:
            continue
        get_body = getattr(transformer, "native_log_body", None)
        if not callable(get_body):
            continue
        try:
            body = get_body()
        except Exception:
            logger.debug("Failed to read native stream body", exc_info=True)
            continue
        if isinstance(body, dict) and body:
            return body
    return None


def accumulate_native_frame(transformer: Any, frame: Any) -> None:
    """Feed one native frame to a transformer's log accumulator. Best-effort."""
    accumulate = getattr(transformer, "accumulate_native_frame", None)
    if not callable(accumulate):
        return
    try:
        accumulate(frame)
    except Exception:
        logger.debug("Failed to accumulate native stream frame", exc_info=True)


def flush_pending_accumulation(transformers: list[Any]) -> None:
    """Flush content buffered by a stream that ended before its terminal event."""
    for transformer in transformers:
        flush = getattr(transformer, "flush_pending_accumulation", None)
        if not callable(flush):
            continue
        try:
            flush()
        except Exception:
            logger.debug("Failed to flush accumulated stream output", exc_info=True)


def collect_accumulated_output(transformers: list[Any]) -> list[Any]:
    """Concatenate the accumulated output blocks of the given transformers.

    A continuation splits one response across transformers; identical ones are
    visited once, and transformers without accumulated output are skipped.
    """
    blocks: list[Any] = []
    seen: set[int] = set()
    for transformer in transformers:
        if transformer is None or id(transformer) in seen:
            continue
        seen.add(id(transformer))
        get_output = getattr(transformer, "get_accumulated_output", None)
        if not callable(get_output):
            continue
        try:
            blocks.extend(get_output() or [])
        except Exception:
            logger.debug("Failed to read accumulated stream output", exc_info=True)
    return blocks


def collect_accumulated_choices(transformers: list[Any]) -> list[Any] | None:
    """Collect per-choice records across transformers, preserving real indices."""
    merged: dict[int, Any] = {}
    found = False
    seen: set[int] = set()
    for transformer in transformers:
        if transformer is None or id(transformer) in seen:
            continue
        seen.add(id(transformer))
        getter = getattr(transformer, "get_accumulated_choices", None)
        if not callable(getter):
            continue
        try:
            choices = getter() or []
        except Exception:
            logger.debug("Failed to read accumulated stream choices", exc_info=True)
            continue
        found = True
        for choice in choices:
            existing = merged.get(choice.index)
            if existing is None:
                merged[choice.index] = choice
            else:
                existing.output.extend(choice.output)
                if choice.finish_reason is not None:
                    existing.finish_reason = choice.finish_reason
                if choice.logprobs is not None:
                    existing.logprobs = choice.logprobs
                if choice.annotations:
                    existing.annotations = [*(existing.annotations or []), *choice.annotations]
    if not found:
        return None
    return [merged[index] for index in sorted(merged)]


def terminal_finish_reason(transformer: Any) -> str | None:
    """Read the terminal finish/stop reason off a streaming transformer, best-effort."""
    get_finish = getattr(transformer, "get_finish_reason", None)
    if not callable(get_finish):
        return None
    try:
        return get_finish()
    except Exception:
        logger.debug("Failed to read stream finish reason", exc_info=True)
        return None


def terminal_provider_info(transformer: Any) -> dict[str, Any] | None:
    """Read provider-specific terminal extras off a streaming transformer.

    Re-emitted into the reassembled body (``stop_sequence``, ``stop_details``,
    ``container``, ``diagnostics``) where the protocol formatter reads them.
    """
    get_provider_info = getattr(transformer, "get_terminal_provider_info", None)
    if not callable(get_provider_info):
        return None
    try:
        info = get_provider_info()
    except Exception:
        logger.debug("Failed to read terminal provider info", exc_info=True)
        return None
    return info if isinstance(info, dict) and info else None


def assemble_stream_response_body(
    context: EventContext,
    *,
    protocol_name: str | None,
    response_id: str,
    model: str,
    output: list[Any],
    finish_reason: str | None = None,
    provider_info: dict[str, Any] | None = None,
    choices: list[Any] | None = None,
) -> dict[str, Any] | None:
    """Format accumulated stream output as the protocol's non-streaming body.

    Returns ``None`` when the body cannot be reassembled (no content, unknown
    protocol), so the caller stores a marker instead. Never raises.
    """
    if (not output and not choices) or not protocol_name:
        return None
    try:
        from llm_proxy.models.internal import InternalResponse
        from llm_proxy.protocols.registry import get_protocol_serializer

        serializer = get_protocol_serializer(protocol_name)
        response = InternalResponse(
            id=response_id,
            model=model,
            output=output,
            usage=_usage_from_context(context),
            finish_reason=finish_reason,
            provider_info=provider_info or {},
            choices=choices or [],
        )
        return serializer.format_response(response)
    except Exception:
        logger.debug(
            "Failed to reassemble streaming response body for logging",
            extra={"protocol": protocol_name},
            exc_info=True,
        )
        return None


def _usage_from_context(context: EventContext) -> Any:
    """The usage record a reassembled body should carry (``None`` without data)."""
    if not context.has_token_data():
        return None
    return context.usage
