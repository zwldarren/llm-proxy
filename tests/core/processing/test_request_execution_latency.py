"""Regression tests for provider-latency observations during execution."""

from unittest.mock import AsyncMock, MagicMock

from llm_proxy.core.exceptions import ProviderError
from llm_proxy.core.processing.stages.request_execution import RetryExecutor
from llm_proxy.core.processing.strategies import StreamingResponseMarker


async def _execute(streaming: bool):
    result = StreamingResponseMarker(MagicMock(), MagicMock()) if streaming else MagicMock()
    state = MagicMock()
    state.strategy.execute = AsyncMock(return_value=result)
    state.event_context.latency_ms = 12.0
    context = MagicMock()
    context.web_search_interceptor = None
    context.orchestrator.pin_last_selected_provider = AsyncMock()
    executor = RetryExecutor(param_override_service=MagicMock())

    actual, error = await executor.execute(state, context)

    assert actual is result
    assert error is None
    return context


async def test_non_streaming_execution_records_total_latency():
    context = await _execute(streaming=False)

    context.orchestrator.record_last_success.assert_called_once_with(12.0)
    context.orchestrator.pin_last_selected_provider.assert_awaited_once()


async def test_streaming_marker_does_not_record_success_or_total_latency():
    context = await _execute(streaming=True)

    # The marker only hands the attempt to the streaming path; it has not
    # contacted the provider yet, so it must not settle the breaker or latency.
    context.orchestrator.record_last_success.assert_not_called()
    context.orchestrator.record_last_latency.assert_not_called()
    context.orchestrator.pin_last_selected_provider.assert_not_awaited()


async def test_terminal_failure_is_recorded_in_the_circuit_breaker():
    context = MagicMock()
    context.web_search_interceptor = None
    context.orchestrator.should_retry = MagicMock(return_value=False)
    state = MagicMock()
    state.strategy.execute = AsyncMock(
        side_effect=ProviderError(message="down", error_type="api_error", status_code=503)
    )
    executor = RetryExecutor(param_override_service=MagicMock())

    result, error = await executor.execute(state, context)

    assert result is None and error is not None
    context.orchestrator.record_last_failure.assert_called_once_with(503)
