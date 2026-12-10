"""Provider wire stage: resolve the upstream dialect before the plan.

The conversion plan (:func:`llm_proxy.core.conversion.plan_conversion`) is
synchronous and decides whether the client's own wire may be reused. A
gateway that serves one model on several wires (the OpenCode lanes) can only
answer that question from per-model data, which is an asynchronous read (the
models.dev catalog). Resolving it here — in the pipeline, after provider
selection and before the plan — is what keeps the plan from having to guess
or from reading a stale/never-warmed cache.

The stage is part of
:func:`llm_proxy.core.processing.stages.composition.create_per_provider_stages`,
so a provider fallback re-runs it against the new provider instead of
inheriting the failed attempt's dialect.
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
        # mock instead of a coroutine. The contract lives on ``BaseAdapter``.
        pending = state.adapter.resolve_provider_wire(state.unified_request)
        if isawaitable(pending):
            await pending


__all__: list[str] = ["ProviderWireStage"]
