"""Tool-search stage: make tools discovered via ``tool_search_output`` callable.

A native OpenAI Responses upstream runs ``tool_search`` server-side and keeps the
discovered definitions in its own context, so appending them as top-level tools
would change lazy-loading semantics (and namespace-typed specs are rejected
there). Every other provider only sees the bridged ``tool_search`` function
tool, so the definitions must be appended or the model can never call them. The
serializer parses them into ``_discovered_tools``; this stage decides.
"""

from llm_proxy.core.processing.base import RequestContext
from llm_proxy.core.processing.stages.base import (
    PipelineStage,
    PipelineState,
    is_native_responses_upstream,
)
from llm_proxy.observability.logger import get_logger

logger = get_logger(__name__)


class ToolSearchStage(PipelineStage):
    """Append ``tool_search``-discovered tools for non-native Responses providers.

    Runs after PreviousResponseResolutionStage, which may attach more discovered
    tools while replaying a stored turn.
    """

    async def process(self, state: PipelineState, context: RequestContext) -> None:
        request = state.unified_request
        if getattr(request, "_discovered_tools_materialized", False):
            return
        request._discovered_tools_materialized = True

        discovered = getattr(request, "_discovered_tools", None)
        if not discovered:
            return

        if is_native_responses_upstream(state.adapter):
            logger.debug(
                f"Skipping tool_search injection for native Responses upstream "
                f"({len(discovered)} discovered tools)"
            )
            return

        request.tools = [*(request.tools or []), *discovered]
        logger.debug(
            f"Injected {len(discovered)} tool_search-discovered tool(s) for provider "
            f"{getattr(state.selection, 'provider_name', None)!r}"
        )
