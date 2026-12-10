"""Base SSE formatting: ``data:``/``event:`` frames, done markers and error
frames. Anthropic extends it with its own events; OpenAI uses it directly with
``done_marker="[DONE]"``.
"""

from typing import Any

import orjson


class SSEBuilder:
    """Frames payloads for the SSE wire; subclasses add protocol-specific events."""

    def __init__(self, done_marker: str = "[DONE]"):
        self.done_marker = done_marker

    def _serialize_payload(self, payload: Any) -> str:
        """JSON-encode a payload; subclasses may override to use ``model_dump_json()``."""
        if isinstance(payload, str):
            return payload
        if hasattr(payload, "model_dump_json"):
            return payload.model_dump_json()
        return orjson.dumps(payload).decode()

    def data(self, payload: dict[str, Any] | str) -> str:
        data_str = self._serialize_payload(payload)
        return f"data: {data_str}\n\n"

    def event(self, event_type: str, payload: Any) -> str:
        data_str = self._serialize_payload(payload)
        return f"event: {event_type}\ndata: {data_str}\n\n"

    def done(self) -> str:
        return f"data: {self.done_marker}\n\n"

    def error(
        self,
        error_data: dict[str, Any],
        include_done: bool = True,
    ) -> str:
        """Wrap pre-formatted error data in SSE; ``include_done`` appends the done marker.

        Formatting the error payload itself is ErrorResponseBuilder's job, so
        error shapes stay consistent across surfaces.
        """
        result = self.data(error_data)
        if include_done:
            result += self.done()
        return result


# Default SSE builder instance
_default_builder = SSEBuilder()


def create_sse_error(
    error_data: dict[str, Any],
    include_done: bool = True,
) -> str:
    """Error frame built by the process-wide default builder."""
    return _default_builder.error(error_data=error_data, include_done=include_done)


__all__ = [
    "SSEBuilder",
    "create_sse_error",
]
