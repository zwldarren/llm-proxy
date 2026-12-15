"""Single composition owner for the per-provider stage pipeline.

The per-provider request-mutating stage order is defined once in
:func:`create_per_provider_stages` and consumed by both execution paths:
``UnifiedProcessor._stages`` splices it in, and the fallback re-parse re-runs
it (:func:`rerun_per_provider_stages`, ADR-0008), so a stage added there runs
on both. ``stages.fallback`` imports this module, never the reverse, which is
what keeps the former import cycle dissolved.
"""

from typing import TYPE_CHECKING, Any

from fastapi import Request

from llm_proxy.core.processing.base import RequestContext
from llm_proxy.core.processing.stages.base import PipelineStage, PipelineState
from llm_proxy.core.processing.stages.previous_response import (
    PreviousResponseResolutionStage,
)
from llm_proxy.core.processing.stages.provider_wire import ProviderWireStage
from llm_proxy.core.processing.stages.role_normalization import apply_role_normalization
from llm_proxy.core.processing.stages.tool_search import ToolSearchStage
from llm_proxy.core.processing.stages.web_search import WebSearchStage
from llm_proxy.core.request_facts import facts_for
from llm_proxy.observability.event_context import EventContext

if TYPE_CHECKING:
    from llm_proxy.core.adapter import BaseAdapter
    from llm_proxy.models import InternalRequest


def create_per_provider_stages() -> list[PipelineStage]:
    """The ordered per-provider request-mutating stages.

    The single source of truth for their order (ADR-0008). ProviderSelection and
    ParameterOverride are intentionally NOT part of this list: the fallback path
    handles each through its specialized route (``select_next_provider`` /
    ``_rebuild_fallback_request``).
    """
    return [
        # First: every later conversion-tier decision reads the dialect settled
        # here, and a fallback re-run re-resolves it for the new provider.
        ProviderWireStage(),
        PreviousResponseResolutionStage(),
        WebSearchStage(),
        ToolSearchStage(),
    ]


async def rerun_per_provider_stages(
    selection: Any,
    adapter: BaseAdapter,
    req: Request,
    new_request: InternalRequest,
    raw_data: dict[str, Any],
    context: RequestContext,
) -> None:
    """Re-run the per-provider request-mutating stages on a freshly parsed request.

    A fallback re-parse starts from the pristine client body, so these decisions
    (materialized conversation, web-search interception, discovered tools) must
    be recomputed for the newly selected provider instead of inheriting the
    failed provider's mutated request (ADR-0008).

    Raises:
        LLMProxyError: when the request is not viable for this provider (e.g. an
            unresolvable proxy-local ``previous_response_id`` on a non-native
            upstream). The caller skips to the next provider.
    """
    event_context = context.event_context
    if event_context is None:
        # Stand-in for paths without an EventContext: PipelineState requires one,
        # though the stages here never read it. Deliberately NOT written back to
        # ``context.event_context``, which keeps it away from request-end capture,
        # whose content policy resolves from these defaults (ADR-0044).
        event_context = EventContext(
            request_id=facts_for(req).request_id,
            trace_id="",
            model=None,
        )

    stage_state = PipelineState(
        raw_data=raw_data,
        unified_request=new_request,
        req=req,
        strategy=None,
        trace_id=event_context.trace_id,
        event_context=event_context,
        selection=selection,
        adapter=adapter,
    )
    # Role transformation is sticky across providers and the re-parse starts from
    # the pristine body, so re-apply it AFTER the composed stages:
    # PreviousResponseResolutionStage materializes stored conversations whose
    # items round-trip their original ``developer`` roles (ADR-0008).
    # Interception is per-provider: reset the shared flag so WebSearchStage
    # recomputes it for THIS provider.
    context.proxy_web_search_active = False
    for stage in create_per_provider_stages():
        await stage.process(stage_state, context)
    if context.orchestrator.state.role_transformed:
        apply_role_normalization(
            new_request,
            context.orchestrator.state.role_transform_target or "system",
        )
