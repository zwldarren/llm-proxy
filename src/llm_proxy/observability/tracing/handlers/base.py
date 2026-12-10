from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from llm_proxy.config.manager import DatabaseConfigManager
    from llm_proxy.models import InternalRequest, InternalResponse
    from llm_proxy.observability.event_context import EventContext


class TracingHandler:
    """Base class for request lifecycle tracing.

    Subclasses override any hook; every one defaults to a no-op. Lifecycle:
    ``on_request_start`` -> [processing] -> ``on_request_end`` | ``on_error``.
    """

    # Provider metadata — subclasses override these
    provider_name: str = ""
    required_settings: list[str] = []
    optional_settings: list[str] = []
    description: str | None = None
    field_metadata: list[dict[str, Any]] = []
    name: str = ""

    def __init__(self, enabled: bool = True) -> None:
        self._enabled = enabled

    @property
    def enabled(self) -> bool:
        return self._enabled

    @classmethod
    def validate_config(cls, settings: dict[str, Any]) -> bool:
        return all(settings.get(key) for key in cls.required_settings)

    @classmethod
    def create_handler(
        cls,
        settings: dict[str, Any],
        config_manager: DatabaseConfigManager | None = None,
    ) -> TracingHandler:
        """Default implementation returns a basic handler with enabled status.

        Subclasses override this to pass settings to ``__init__``.
        """
        return cls(enabled=True)

    async def on_request_start(
        self,
        request: InternalRequest,
        context: EventContext,
    ) -> None:
        """Called before processing a request."""
        pass

    async def on_request_end(
        self,
        request: InternalRequest,
        response: InternalResponse,
        context: EventContext,
    ) -> None:
        """Called after successfully processing a request."""
        pass

    async def on_error(
        self,
        request: InternalRequest,
        error: Exception,
        context: EventContext,
    ) -> None:
        """Called when an error occurs during request processing."""
        pass

    async def on_stream_start(
        self,
        request: InternalRequest,
        context: EventContext,
    ) -> None:
        """Called when a streaming response starts."""
        pass

    async def on_stream_chunk(
        self,
        request: InternalRequest,
        chunk: str,
        context: EventContext,
    ) -> None:
        """Called for each chunk in a streaming response."""
        pass

    async def on_stream_end(
        self,
        request: InternalRequest,
        context: EventContext,
        error: Exception | None = None,
    ) -> None:
        """Called when a streaming response ends."""
        pass

    async def shutdown(self) -> None:
        """Called during application shutdown to flush pending data and release resources.

        Subclasses override this to flush pending trace data to external services.
        """
        pass

    async def release(self) -> None:
        """Called when the handler is dropped from a live registry.

        Registries are rebuilt when the owning configuration changes. Unlike
        :meth:`shutdown` this is not process teardown: requests already in flight
        still hold this handler and must be able to finish recording, so a handler
        holding external resources flushes and keeps working. Default is a no-op.
        """
        pass

    def get_observation_id(self) -> str | None:
        """The current observation ID for trace correlation, or ``None``."""
        return None

    def get_trace_id(self) -> str | None:
        """The current trace ID for response header correlation, or ``None``."""
        return None

    def get_trace_header_name(self) -> str:
        """The response header that echoes the trace id (``x-trace-id`` by default)."""
        return "x-trace-id"
