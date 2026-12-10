"""Audit log handler for database logging via the observation pipeline.

It owns only the capture that needs the live stream (arming the ``EventContext``
for streaming, buffering raw chunks when the operator asked for raw capture) and
hands finished requests to the intake verbs, which finalize the capture and emit
one observation to the database sinks (ADR-0020, ADR-0044).
"""

from typing import TYPE_CHECKING

from llm_proxy.observability.log_intake import (
    record_request_end,
    record_request_error,
    record_stream_end,
)
from llm_proxy.observability.tracing.handlers.base import TracingHandler

if TYPE_CHECKING:
    from llm_proxy.models import InternalRequest, InternalResponse
    from llm_proxy.observability.event_context import EventContext


class AuditLogHandler(TracingHandler):
    """Writes request logs to the database by driving the Log intake module.

    Respects the sampling decision recorded on the ``EventContext``; usage
    records are always written, independently of sampling.
    """

    provider_name = "audit_log"

    async def on_request_end(
        self,
        request: InternalRequest,
        response: InternalResponse,
        context: EventContext,
    ) -> None:
        if not self._enabled:
            return
        await record_request_end(request, response, context)

    async def on_error(
        self,
        request: InternalRequest,
        error: Exception,
        context: EventContext,
    ) -> None:
        """A streaming error is recorded by :meth:`on_stream_end`, which owns the
        stream's accumulated data.
        """
        if not self._enabled:
            return
        if context.is_streaming:
            return
        await record_request_error(request, error, context)

    async def on_stream_start(
        self,
        request: InternalRequest,
        context: EventContext,
    ) -> None:
        if not self._enabled:
            return
        context.is_streaming = True

    async def on_stream_chunk(
        self,
        request: InternalRequest,
        chunk: str,
        context: EventContext,
    ) -> None:
        if not self._enabled:
            return
        context.capture_streaming_chunk(chunk)

    async def on_stream_end(
        self,
        request: InternalRequest,
        context: EventContext,
        error: Exception | None = None,
    ) -> None:
        if not self._enabled:
            return
        await record_stream_end(request, context, error)
