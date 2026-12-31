"""ProviderSelectionStage: the wire model recorded for logs on every path."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from llm_proxy.core.processing.base import RequestContext, ServiceDependencies
from llm_proxy.core.processing.stages.base import PipelineState
from llm_proxy.core.processing.stages.provider_selection import ProviderSelectionStage
from llm_proxy.core.provider_selector import ProviderSelectionResult
from llm_proxy.models import ConversationContext, InternalRequest
from llm_proxy.observability.event_context import EventContext
from llm_proxy.routing.types import RoutingDecision, Tier


def _selection(wire_model: str | None) -> ProviderSelectionResult:
    return ProviderSelectionResult(
        provider_name="Ollama",
        provider_config=MagicMock(),
        provider_model_name=wire_model,
        priority=1,
    )


async def _run_stage(
    *,
    routed: bool,
    wire_model: str | None,
    requested_model: str = "deepseek-v4.1-flash",
) -> tuple[PipelineState, RequestContext]:
    orchestrator = MagicMock()
    orchestrator.state.key_attempts = []
    orchestrator.select_next_provider.return_value = _selection(wire_model)
    context = RequestContext(
        orchestrator=orchestrator,
        services=ServiceDependencies(adapter_factory=AsyncMock(return_value=MagicMock())),
    )
    if routed:
        context.routing_decision = RoutingDecision(model="deepseek-v4.1-flash", tier=Tier.MEDIUM)
        context.requested_model = "auto"
        request = InternalRequest(model="auto", conversation=ConversationContext(messages=[]))
    else:
        request = InternalRequest(
            model=requested_model, conversation=ConversationContext(messages=[])
        )

    event_context = EventContext(request_id="req-1", trace_id="t-1", model=request.model)
    req = MagicMock()
    req.state = MagicMock()
    exit_stack = MagicMock()
    exit_stack.enter_async_context = AsyncMock()
    state = PipelineState(
        raw_data={},
        unified_request=request,
        req=req,
        strategy=MagicMock(),
        trace_id="t-1",
        event_context=event_context,
        exit_stack=exit_stack,
    )

    await ProviderSelectionStage().process(state, context)
    return state, context


@pytest.mark.asyncio
async def test_routed_request_records_the_mapping_wire_model():
    state, _ = await _run_stage(routed=True, wire_model="deepseek-v4.1-flash:1214")

    assert state.unified_request.model == "deepseek-v4.1-flash:1214"
    assert state.unified_request.user_facing_model == "auto"
    assert state.event_context.model == "auto"
    assert state.event_context.internal_model == "deepseek-v4.1-flash"
    assert state.event_context.provider_model_name == "deepseek-v4.1-flash:1214"


@pytest.mark.asyncio
async def test_routed_request_without_mapping_override_keeps_the_resolved_model():
    state, _ = await _run_stage(routed=True, wire_model=None)

    assert state.event_context.internal_model == "deepseek-v4.1-flash"
    assert state.event_context.provider_model_name == "deepseek-v4.1-flash"


@pytest.mark.asyncio
async def test_direct_request_records_the_mapping_wire_model():
    state, _ = await _run_stage(routed=False, wire_model="deepseek-v4.1-flash:1214")

    assert state.unified_request.model == "deepseek-v4.1-flash:1214"
    assert state.event_context.model == "deepseek-v4.1-flash"
    assert state.event_context.provider_model_name == "deepseek-v4.1-flash:1214"
