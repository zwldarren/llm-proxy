"""The process-lifetime database fan-out: ``request_logs`` + ``usage_records``.

The two stores are two sinks of one observation, and this module owns their
composition and lifetime (ADR-0044). The bus is a process singleton rather than
a request-state service: its sinks hold no per-request state, and the intake
verbs run from places with no request object (middleware shutdown, background
judges, MCP calls). Its lifecycle is explicit: ``api/lifecycle.shutdown_services``
closes it, which is what reaches ``ObservationSink.close``.
"""

from threading import RLock

from llm_proxy.observability.observation.bus import ObservationBus
from llm_proxy.observability.observation.policy import SinkPolicy
from llm_proxy.observability.sinks.database_log import DatabaseLogSink
from llm_proxy.observability.sinks.database_usage import DatabaseUsageSink

_bus: ObservationBus | None = None
_lock = RLock()


def database_bus() -> ObservationBus:
    """The bus carrying the request-log and usage sinks (built on first use)."""
    global _bus
    with _lock:
        if _bus is None:
            bus = ObservationBus()
            # ``full`` here means "as much as the deployment allows": the bus
            # narrows it, and the store applies the body cap from live config.
            bus.register(DatabaseLogSink(), SinkPolicy(content="full"))
            # Accounting is never sampled and never needs content.
            bus.register(DatabaseUsageSink(), SinkPolicy(record=True, content="none"))
            _bus = bus
        return _bus


__all__ = ["database_bus"]
