from abc import ABC, abstractmethod
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any

from llm_proxy.core.processing.base import RequestContext
from llm_proxy.observability.event_context import EventContext


@dataclass
class PipelineState:
    """Mutable per-request working set, read and written by stages.

    Holds the parsed request, the live attempt (``adapter``, ``selection``), the
    raw body, and the terminal outcome (``response`` or ``error``). One instance
    per request, created in UnifiedProcessor. Stable services belong on
    :class:`RequestContext`; observability capture on ``event_context``.
    """

    raw_data: dict[str, Any]
    unified_request: Any
    req: Any
    strategy: Any
    trace_id: str
    event_context: EventContext
    exit_stack: AsyncExitStack = field(default_factory=AsyncExitStack)
    selection: Any = None
    adapter: Any = None
    response: Any = None
    error: Any = None
    # The pristine client body, captured before ParameterOverrideStage rebinds
    # ``raw_data``. Fallback re-applies each provider's own overrides from THIS
    # body, so a failed provider's overrides never leak into the next attempt
    # (ADR-0008).
    original_raw_data: dict[str, Any] | None = None

    @property
    def fallback_raw_data(self) -> dict[str, Any]:
        """Body to re-run from on fallback: pristine client body when captured, else current."""
        return self.original_raw_data if self.original_raw_data is not None else self.raw_data


class PipelineStage(ABC):
    @abstractmethod
    async def process(self, state: PipelineState, context: RequestContext) -> None:
        """Set ``state.response`` or ``state.error`` when the stage terminates the request."""
        ...


def is_native_responses_upstream(adapter: Any) -> bool:
    """Whether the selected adapter talks to a native OpenAI Responses API endpoint.

    Reads the adapter's ``is_native_responses_upstream`` predicate. The ``is True``
    identity check (not truthiness) keeps an undeclared attribute on a
    ``MagicMock``, which returns a truthy mock for any name, from reading as native.
    """
    return getattr(adapter, "is_native_responses_upstream", False) is True
