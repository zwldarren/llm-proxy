"""Stream prefetch: one read-ahead loop for both streaming tiers.

The proxy reads the leading stream items before committing to a provider, far
enough to see the first user-visible content and any in-band fallback signal
framed before it. The loop, stop rule, and finish-reason policy live here;
decoders own what one item means for their tier. An item carrying a fallback
signal is neither replayed nor counted as content (ADR-0024).
"""

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from llm_proxy.core.errors import (
    is_context_length_finish_reason,
    is_retryable_stream_finish_reason,
)
from llm_proxy.core.processing.strategies.chunk_parser import OpenAIStreamChunkParser
from llm_proxy.core.processing.stream_lifecycle import close_stream_quietly
from llm_proxy.streaming.sse_parse import iter_sse_data_events


@dataclass
class PrefetchResult:
    """What the read-ahead learned, plus the bytes it collected for replay."""

    first_chunks: list[str]
    stream_started: bool
    context_exceeded: bool
    context_exceeded_reason: str | None = None
    retryable_stream_finish_reason: str | None = None
    retryable_error: dict[str, Any] | None = None

    @classmethod
    def without_prefetch(cls) -> PrefetchResult:
        """The result for tiers the proxy does not prefetch (native passthrough).

        ``stream_started`` keeps a healthy stream from looking like the
        empty-stream case that triggers fallback.
        """
        return cls(first_chunks=[], stream_started=True, context_exceeded=False)


@dataclass(frozen=True)
class PrefetchSignal:
    """The fallback signals one stream item carries, one field per kind.

    Both kinds can be present; the caller owns the precedence.
    """

    context_exceeded_reason: str | None = None
    retryable_stream_finish_reason: str | None = None
    retryable_error: dict[str, Any] | None = None


@dataclass(frozen=True)
class DecodedItem:
    """One raw stream item, decoded for the read-ahead decision.

    ``payloads`` decide the loop; ``raw`` is what a verbatim tier replays.
    """

    payloads: tuple[Any, ...] = ()
    raw: Any = None


@dataclass(frozen=True)
class NativeEvent:
    """One SSE data event on a protocol-native stream, event name included."""

    event_type: str | None
    payload: dict[str, Any]


class PrefetchDecoder(Protocol):
    """Per-tier decoding for the read-ahead loop.

    ``render`` is called only for items without a fallback signal; ``None`` drops
    the item from the replay buffer.
    """

    def decode(self, item: Any) -> DecodedItem | None: ...

    def render(self, decoded: DecodedItem) -> str | None: ...


class PrefetchPolicyProtocol(Protocol):
    """The policy surface the read-ahead loop consumes."""

    def classify(self, payloads: Sequence[Any]) -> PrefetchSignal | None: ...

    def is_meaningful(self, payloads: Sequence[Any]) -> bool: ...


class PrefetchPolicy:
    """Reads one parsed payload: fallback signals and user-visible content.

    A context-length reason always counts; a retryable reason counts only on a
    choice with no output beyond its role, because a provider that already
    answered has nothing left to retry.
    """

    def __init__(self, chunk_parser: OpenAIStreamChunkParser) -> None:
        self._chunk_parser = chunk_parser

    def classify(self, payloads: Sequence[Any]) -> PrefetchSignal | None:
        """The signals these payloads carry, or ``None``. The last of each kind wins."""
        context_reason: str | None = None
        retryable_reason: str | None = None
        retryable_error: dict[str, Any] | None = None
        for payload in payloads:
            if not isinstance(payload, dict):
                continue
            # Provider JSON is unvalidated: skip a malformed chunk instead of
            # failing the whole attempt.
            choices = payload.get("choices")
            if not isinstance(choices, list):
                continue
            for choice in choices:
                if not isinstance(choice, dict):
                    continue
                finish_reason = choice.get("finish_reason")
                if is_context_length_finish_reason(finish_reason):
                    context_reason = finish_reason
                    break
                if is_retryable_stream_finish_reason(
                    finish_reason
                ) and not self._chunk_parser.choice_has_non_role_output(choice):
                    retryable_reason = finish_reason
                    error = payload.get("error")
                    if isinstance(error, dict):
                        retryable_error = dict(error)
                    break
        if context_reason is None and retryable_reason is None:
            return None
        return PrefetchSignal(
            context_exceeded_reason=context_reason,
            retryable_stream_finish_reason=retryable_reason,
            retryable_error=retryable_error,
        )

    def is_meaningful(self, payloads: Sequence[Any]) -> bool:
        """Whether any payload carries user-visible output."""
        return any(
            self._chunk_parser.chunk_has_meaningful_content(payload)
            for payload in payloads
            if isinstance(payload, dict)
        )


class ConvertedStreamDecoder:
    """The converted tier: chunks re-encoded for the client.

    ``render`` is the protocol transformer, which may drop an item by rendering
    nothing.
    """

    def __init__(self, chunk_parser: OpenAIStreamChunkParser, transformer: Any) -> None:
        self._chunk_parser = chunk_parser
        self._transformer = transformer

    def decode(self, item: Any) -> DecodedItem | None:
        if not isinstance(item, (str, dict)):
            return None
        parsed = self._chunk_parser.parse_chunk(item)
        return DecodedItem(payloads=(parsed,) if parsed is not None else (), raw=item)

    def render(self, decoded: DecodedItem) -> str | None:
        return self._transformer.transform(decoded.raw) or None


class NativeBlockDecoder:
    """The native tier: raw SSE blocks replayed verbatim."""

    def decode(self, item: Any) -> DecodedItem | None:
        if not isinstance(item, str):
            return None
        payloads = tuple(
            payload
            for _event_type, payload in iter_sse_data_events(item)
            if isinstance(payload, dict)
        )
        return DecodedItem(payloads=payloads, raw=item)

    def render(self, decoded: DecodedItem) -> str | None:
        return decoded.raw


class ProtocolNativeDecoder:
    """Protocol-native passthrough: SSE events paired with their event names.

    The protocol's own event names decide what a frame means; the raw block is
    still replayed byte for byte.
    """

    def __init__(self, protocol_name: str) -> None:
        self.protocol_name = protocol_name

    def decode(self, item: Any) -> DecodedItem | None:
        if not isinstance(item, str):
            return None
        events = tuple(
            NativeEvent(event_type, payload)
            for event_type, payload in iter_sse_data_events(item)
            if isinstance(payload, dict)
        )
        return DecodedItem(payloads=events, raw=item)

    def render(self, decoded: DecodedItem) -> str | None:
        return decoded.raw


#: The native tier's decoder is stateless, so one instance serves every request.
NATIVE_BLOCKS = NativeBlockDecoder()


def _event_name(event: NativeEvent) -> str | None:
    if event.event_type:
        return event.event_type
    payload_type = event.payload.get("type")
    return payload_type if isinstance(payload_type, str) else None


def _has_value(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return value != ""
    if isinstance(value, list | dict | tuple | set):
        return bool(value)
    return True


def _has_payload_fields(mapping: Any, *, ignored: frozenset[str] = frozenset()) -> bool:
    if not isinstance(mapping, dict):
        return _has_value(mapping)
    return any(
        _has_value(value) for key, value in mapping.items() if key not in ignored and key != "type"
    )


def _anthropic_error_reason(payload: dict[str, Any]) -> str:
    error = payload.get("error")
    if isinstance(error, dict):
        error_type = error.get("type")
        if isinstance(error_type, str) and error_type:
            return error_type
    return "error"


def _responses_error_reason(payload: dict[str, Any]) -> str:
    response = payload.get("response")
    for container in (payload, response):
        if not isinstance(container, dict):
            continue
        error = container.get("error")
        if isinstance(error, dict):
            for key in ("type", "code"):
                value = error.get(key)
                if isinstance(value, str) and value:
                    return value
        code = container.get("code")
        if isinstance(code, str) and code:
            return code
    return "error"


def _anthropic_context_reason(event_type: str | None, payload: dict[str, Any]) -> str | None:
    if event_type != "message_delta":
        return None
    delta = payload.get("delta")
    stop_reason = delta.get("stop_reason") if isinstance(delta, dict) else None
    return stop_reason if is_context_length_finish_reason(stop_reason) else None


def _responses_context_reason(payload: dict[str, Any]) -> str | None:
    response = payload.get("response")
    container = response if isinstance(response, dict) else payload
    details = container.get("incomplete_details")
    reason = details.get("reason") if isinstance(details, dict) else None
    return reason if is_context_length_finish_reason(reason) else None


def _anthropic_event_is_meaningful(event: NativeEvent) -> bool:
    event_type = _event_name(event)
    payload = event.payload
    if event_type == "content_block_delta":
        return _has_payload_fields(payload.get("delta"))
    if event_type == "content_block_start":
        return _has_payload_fields(payload.get("content_block"))
    return event_type in ("message_delta", "message_stop")


def _responses_event_is_meaningful(event: NativeEvent) -> bool:
    event_type = _event_name(event)
    if event_type is None:
        return False
    payload = event.payload
    if event_type in ("response.completed", "response.incomplete"):
        return True
    if event_type.endswith(".done"):
        return True
    if event_type.endswith(".delta"):
        return _has_value(payload.get("delta"))
    return False


class NativeProtocolPolicy:
    """Fallback signals and commit point for Anthropic/Responses native SSE."""

    def __init__(self, protocol_name: str) -> None:
        self._protocol_name = protocol_name

    def classify(self, payloads: Sequence[Any]) -> PrefetchSignal | None:
        context_reason: str | None = None
        retryable_reason: str | None = None
        for event in payloads:
            if not isinstance(event, NativeEvent):
                continue
            event_type = _event_name(event)
            payload = event.payload
            if self._protocol_name == "anthropic":
                if event_type == "error" or payload.get("type") == "error":
                    retryable_reason = _anthropic_error_reason(payload)
                    break
                reason = _anthropic_context_reason(event_type, payload)
                if reason is not None:
                    context_reason = reason
            else:
                if event_type in ("error", "response.failed") or payload.get("type") in (
                    "error",
                    "response.failed",
                ):
                    retryable_reason = _responses_error_reason(payload)
                    break
                reason = _responses_context_reason(payload)
                if reason is not None:
                    context_reason = reason
        if context_reason is None and retryable_reason is None:
            return None
        return PrefetchSignal(
            context_exceeded_reason=context_reason,
            retryable_stream_finish_reason=retryable_reason,
        )

    def is_meaningful(self, payloads: Sequence[Any]) -> bool:
        if self._protocol_name == "anthropic":
            return any(
                _anthropic_event_is_meaningful(event)
                for event in payloads
                if isinstance(event, NativeEvent)
            )
        return any(
            _responses_event_is_meaningful(event)
            for event in payloads
            if isinstance(event, NativeEvent)
        )


async def prefetch_stream(
    stream: AsyncIterator[Any],
    *,
    decoder: PrefetchDecoder,
    policy: PrefetchPolicyProtocol,
) -> PrefetchResult:
    """Read the leading items of *stream* until the attempt commits.

    Stops at the first meaningful item, the first fallback signal, or
    end-of-stream; an empty stream is the caller's fallback/error case.
    """
    first_chunks: list[str] = []
    stream_started = False
    # The signal that ended the read-ahead; set only when the loop stops on one.
    signal: PrefetchSignal | None = None

    try:
        async for item in stream:
            decoded = decoder.decode(item)
            if decoded is None:
                continue

            found = policy.classify(decoded.payloads)
            if found is not None:
                signal = found
                break

            rendered = decoder.render(decoded)
            if rendered is not None:
                first_chunks.append(rendered)
                if policy.is_meaningful(decoded.payloads):
                    stream_started = True
                    break
    except Exception:
        await close_stream_quietly(stream)
        raise

    return PrefetchResult(
        first_chunks=first_chunks,
        stream_started=stream_started,
        context_exceeded=signal is not None and signal.context_exceeded_reason is not None,
        context_exceeded_reason=signal.context_exceeded_reason if signal is not None else None,
        retryable_stream_finish_reason=(
            signal.retryable_stream_finish_reason if signal is not None else None
        ),
        retryable_error=signal.retryable_error if signal is not None else None,
    )
