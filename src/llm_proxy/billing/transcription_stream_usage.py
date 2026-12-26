"""Parse provider SSE chunks for transcription billing data."""

from typing import Any

from llm_proxy.observability.event_context import EventContext
from llm_proxy.serialization.usage import parse_usage as parse_wire_usage
from llm_proxy.streaming.sse_parse import iter_sse_data_events


class TranscriptionStreamUsageTracker:
    """Parse SSE chunks for OpenAI streaming transcription billing.

    Usage arrives in ``transcript.text.done`` events (``include[]=usage``) and
    is token-based (gpt-4o-transcribe) or duration-based (whisper).
    """

    def __init__(self) -> None:
        # The whole event, not just its usage block: the intake seam reads the
        # envelope (ADR-0025), and the audio dialect adapter owns where the
        # block sits inside it.
        self._payload: dict[str, Any] | None = None

    @property
    def captured_usage(self) -> dict[str, Any] | None:
        if self._payload is None:
            return None
        usage = self._payload.get("usage")
        return usage if isinstance(usage, dict) else None

    def observe(self, chunk: Any) -> None:
        if not isinstance(chunk, str):
            return
        for _event_type, data in iter_sse_data_events(chunk):
            if isinstance(data, dict) and isinstance(data.get("usage"), dict):
                self._payload = data

    def apply_to(self, ctx: EventContext) -> None:
        """Write the captured usage into an ``EventContext`` through the seam.

        The audio dialect adapter is the single parser of the shape (ADR-0025),
        so a streamed transcription bills the same as a non-streaming one.
        """
        if self._payload is None:
            return
        parsed = parse_wire_usage("audio", self._payload)
        if parsed is not None:
            ctx.update_usage(parsed)
