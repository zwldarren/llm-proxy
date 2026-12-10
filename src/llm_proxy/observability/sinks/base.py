"""The sink interface: collect once, project by policy, emit once.

A sink does not observe the request lifecycle; it receives an already finished,
already policy-filtered :class:`RequestObservation`. What a sink may consume is
the policy it registered with, not a second capability descriptor that could
drift from it. A backend that needs live events (Langfuse, ``sinks/langfuse.py``)
keeps the request lifecycle and reads the same observation at its boundaries
instead of joining this bus (ADR-0044).
"""

from typing import Protocol, runtime_checkable

from llm_proxy.observability.observation.model import ObservationKind, RequestObservation


@runtime_checkable
class ObservationSink(Protocol):
    name: str
    kinds: frozenset[ObservationKind]

    async def emit(self, observation: RequestObservation) -> None: ...

    async def flush(self) -> None:
        """Flush anything buffered; called on config reload and shutdown."""
        ...

    async def close(self) -> None:
        """Release resources at process teardown."""
        ...


__all__ = ["ObservationSink"]
