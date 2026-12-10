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


@dataclass(frozen=True)
class DecodedItem:
    """One raw stream item, decoded for the read-ahead decision.

    ``payloads`` decide the loop; ``raw`` is what a verbatim tier replays.
    """

    payloads: tuple[dict[str, Any], ...] = ()
    raw: Any = None


class PrefetchDecoder(Protocol):
    """Per-tier decoding for the read-ahead loop.

    ``render`` is called only for items without a fallback signal; ``None`` drops
    the item from the replay buffer.
    """

    def decode(self, item: Any) -> DecodedItem | None: ...

    def render(self, decoded: DecodedItem) -> str | None: ...


class PrefetchPolicy:
    """Reads one parsed payload: fallback signals and user-visible content.

    A context-length reason always counts; a retryable reason counts only on a
    choice with no output beyond its role, because a provider that already
    answered has nothing left to retry.
    """

    def __init__(self, chunk_parser: OpenAIStreamChunkParser) -> None:
        self._chunk_parser = chunk_parser

    def classify(self, payloads: Sequence[dict[str, Any]]) -> PrefetchSignal | None:
        """The signals these payloads carry, or ``None``. The last of each kind wins."""
        context_reason: str | None = None
        retryable_reason: str | None = None
        for payload in payloads:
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
                    break
        if context_reason is None and retryable_reason is None:
            return None
        return PrefetchSignal(
            context_exceeded_reason=context_reason,
            retryable_stream_finish_reason=retryable_reason,
        )

    def is_meaningful(self, payloads: Sequence[dict[str, Any]]) -> bool:
        """Whether any payload carries user-visible output."""
        return any(self._chunk_parser.chunk_has_meaningful_content(payload) for payload in payloads)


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


#: The native tier's decoder is stateless, so one instance serves every request.
NATIVE_BLOCKS = NativeBlockDecoder()


async def prefetch_stream(
    stream: AsyncIterator[Any],
    *,
    decoder: PrefetchDecoder,
    policy: PrefetchPolicy,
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
    )
