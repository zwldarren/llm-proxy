"""Provider wire stage: resolve the upstream dialect before the plan.

:func:`llm_proxy.core.conversion.plan_conversion` is synchronous, and on a
gateway that serves one model on several wires (the OpenCode lanes) the answer
comes from per-model catalog data, which is an asynchronous read. Resolving it
here, after provider selection and before the plan, keeps the plan from guessing
or reading a stale cache (ADR-0069). The stage lives in the per-provider stage
list, so a fallback re-runs it rather than inheriting the failed dialect.
"""

from inspect import isawaitable

from llm_proxy.core.processing.base import RequestContext
from llm_proxy.core.processing.stages.base import PipelineStage, PipelineState


class ProviderWireStage(PipelineStage):
    """Ask the selected adapter to resolve its per-model wire dialect."""

    async def process(self, state: PipelineState, context: RequestContext) -> None:
        if state.adapter is None:
            return
        # ``isawaitable`` rather than a bare ``await``: pipeline tests drive this
        # stage with bare ``MagicMock`` adapters, whose attribute access returns a
        # mock instead of a coroutine.
        pending = state.adapter.resolve_provider_wire(state.unified_request)
        if isawaitable(pending):
            await pending


__all__: list[str] = ["ProviderWireStage"]
