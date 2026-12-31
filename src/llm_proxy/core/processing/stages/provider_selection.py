from typing import Any

from llm_proxy.core.exceptions import ConfigurationError
from llm_proxy.core.processing.base import RequestContext
from llm_proxy.core.processing.stages.base import PipelineStage, PipelineState
from llm_proxy.core.request_facts import facts_for


class ProviderSelectionStage(PipelineStage):
    """Select a provider, create its adapter, and handle fallback re-selection."""

    async def process(self, state: PipelineState, context: RequestContext) -> None:
        selection = context.orchestrator.select_next_provider()
        if selection is None:
            raise ConfigurationError(
                f"No providers available for model '{state.unified_request.model}'"
            )

        adapter = await context.adapter_factory(state.req, selection)
        await state.exit_stack.enter_async_context(adapter)
        # Surface same-provider retries from this adapter's RetryPolicy into the
        # EventContext so they reach log_metadata and the logs page. No-op for
        # adapters without a RetryPolicy.
        if state.event_context is not None:
            adapter.set_retry_recorder(state.event_context.retry_attempts.append)

        facts = facts_for(state.req)
        state.unified_request.request_id = facts.request_id
        internal_model = state.unified_request.model
        facts.model = state.unified_request.model
        facts.provider = selection.provider_name
        facts.provider_type = getattr(adapter, "_adapter_type", None) or None

        state.event_context.provider = selection.provider_name
        state.event_context.provider_key_id = selection.api_key_id
        state.event_context.provider_key_label = selection.api_key_label
        state.event_context.key_attempts = context.orchestrator.state.key_attempts

        if context.routing_decision is not None:
            internal_model = context.routing_decision.model
            # The log model column keeps the original virtual name (e.g. ``fast``);
            # usage/cost tracking uses the resolved real model.
            state.event_context.model = context.requested_model
            facts.model = context.requested_model
            # The mapping's wire model below replaces this resolved name.
            state.event_context.provider_model_name = internal_model
        else:
            state.event_context.model = internal_model
        state.event_context.internal_model = internal_model

        # Single source of truth for the client-visible model name: the alias the
        # client requested, before the provider_model_name override below. Every
        # response echo point reads it (see InternalRequest.echo_model).
        state.unified_request.user_facing_model = state.event_context.model

        if context.routing_decision is not None:
            decision = context.routing_decision
            routing_meta: dict[str, Any] = {
                "complexity": float(getattr(decision, "complexity", 0.0) or 0.0),
                "confidence": float(getattr(decision, "confidence", 0.0) or 0.0),
                "reasoning": getattr(decision, "reasoning", None),
                "cost_estimate": float(getattr(decision, "cost_estimate", 0.0) or 0.0),
                "savings": float(getattr(decision, "savings", 0.0) or 0.0),
                "tier": str(getattr(decision, "tier", "unknown")),
                "requested_model": context.requested_model,
                "resolved_model": internal_model,
                # The conversation handle: turns sharing it form one conversation,
                # which is what makes outcome proxies computable from the log store
                # (ADR-0018).
                "conversation_key": getattr(decision, "conversation_key", None),
                # The judge consultation, when there was one: verdict, gate, cost.
                # Kept with the decision it may have changed, not in a separate row.
                "judge": getattr(decision, "judge", None),
            }
            if getattr(decision, "reasoning_effort", None):
                routing_meta["reasoning_effort"] = decision.reasoning_effort
            if context.verbose_routing_logs:
                routing_meta.update(
                    {
                        "candidate_scorecards": list(getattr(decision, "candidate_scorecards", [])),
                        "weights_used": dict(getattr(decision, "weights_used", {})),
                        "guardrail_notes": list(getattr(decision, "guardrail_notes", [])),
                        "signal_votes": dict(getattr(decision, "signal_votes", {})),
                    }
                )
            state.event_context.metadata["routing"] = routing_meta

        if selection.provider_model_name:
            state.unified_request.model = selection.provider_model_name
            state.event_context.provider_model_name = selection.provider_model_name

        state.selection = selection
        state.adapter = adapter

        if context.process_request is not None:
            state.unified_request = await context.process_request(
                state.unified_request, state.adapter
            )
