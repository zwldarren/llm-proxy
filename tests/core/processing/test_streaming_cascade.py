"""Streaming cascade: pass-through when no target exists, clean 502 when a
closed stream cannot escalate."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from llm_proxy.config.types.auth import ProxyAuthConfig
from llm_proxy.config.types.main import ProxyConfig
from llm_proxy.config.types.model import ModelConfig, ModelProviderConfig
from llm_proxy.config.types.provider import ProviderConfig
from llm_proxy.config.types.server import ServerParams
from llm_proxy.config.types.smart_routing import RoutingCascadeConfig, SmartRoutingConfig
from llm_proxy.core.errors import get_error_handler
from llm_proxy.core.processing.base import RequestContext, ServiceDependencies
from llm_proxy.core.processing.stages.parameter_override import ParameterOverrideService
from llm_proxy.core.processing.strategies import StreamingResponseMarker
from llm_proxy.core.processing.streaming_processor import StreamingProcessor
from llm_proxy.observability.event_context import EventContext
from llm_proxy.protocols.openai.handler import openai_protocol
from llm_proxy.protocols.registry import get_protocol_serializer
from llm_proxy.routing.types import RoutingDecision, Tier
from llm_proxy.streaming.handler import StreamingHandler


def _model(wire: str, quality: str) -> ModelConfig:
    return ModelConfig(
        providers=[ModelProviderConfig(provider="p", priority=1, provider_model_name=wire)],
        quality_tier=quality,
        auto_eligible=True,
        input_cost_per_1m=1.0,
        output_cost_per_1m=1.0,
        supports_tools=True,
    )


def _config() -> ProxyConfig:
    config = ProxyConfig(
        server_params=ServerParams(auth=ProxyAuthConfig(jwt_secret="test-secret")),
        provider_configs={
            "p": ProviderConfig(
                name="p", type="openai-compatible", api_key="k", base_url="http://up.test/v1"
            )
        },
        models={
            "cheap": _model("cheap-wire", "economy"),
            "mid": _model("mid-wire", "balanced"),
            "premium": _model("premium-wire", "premium"),
        },
    )
    config.smart_routing = SmartRoutingConfig(
        enabled=True,
        cascade=RoutingCascadeConfig(enabled=True, streaming=True, max_escalations=1),
    )
    return config


class _ConfigManager:
    async def get_config(self):
        return _config()


class _Stream:
    def __init__(self, chunks):
        self._chunks = list(chunks)
        self.closed = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._chunks:
            return self._chunks.pop(0)
        raise StopAsyncIteration

    async def aclose(self):
        self.closed = True


def _bad_tool_chunk() -> dict:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "wire",
        "choices": [
            {
                "index": 0,
                "delta": {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "f", "arguments": "not json"},
                        }
                    ]
                },
                "finish_reason": "tool_calls",
            }
        ],
    }


def _processor() -> StreamingProcessor:
    return StreamingProcessor(
        protocol_endpoint=openai_protocol,
        streaming_handler=StreamingHandler(),
        error_handler=get_error_handler(),
        param_override_service=ParameterOverrideService(get_protocol_serializer("openai")),
    )


@pytest.mark.asyncio
async def test_streaming_cascade_without_target_passes_original_stream_through():
    stream = _Stream([_bad_tool_chunk()])
    adapter = MagicMock()
    adapter.provider_name = "p"
    adapter._adapter_type = "openai-compatible"
    adapter.supports_native_request = MagicMock(return_value=False)
    adapter.supports_native_streaming = MagicMock(return_value=False)
    adapter.native_streaming_veto = MagicMock(return_value=False)
    adapter.pop_stream_response_headers = MagicMock(return_value={})
    adapter.stream_chat_completion = AsyncMock(return_value=stream)

    raw = {"model": "auto", "messages": [{"role": "user", "content": "hello"}], "stream": True}
    request = get_protocol_serializer("openai").parse_request(raw)
    request.user_facing_model = "auto"
    tracing = MagicMock()
    tracing.on_stream_start = AsyncMock()
    tracing.on_stream_chunk = AsyncMock()
    tracing.on_stream_end = AsyncMock()
    tracing.on_error = AsyncMock()
    tracing.get_trace_id = MagicMock(return_value=None)
    context = RequestContext(
        orchestrator=MagicMock(circuit_breaker=None),
        services=ServiceDependencies(
            adapter_factory=AsyncMock(return_value=adapter),
            config_manager=_ConfigManager(),
            tracing_registry=tracing,
        ),
        protocol_name="openai",
        requested_model="auto",
        routing_decision=RoutingDecision(model="premium", tier=Tier.SIMPLE),
    )
    context.event_context = EventContext(
        request_id="r", trace_id="t", model="auto", internal_model="premium"
    )
    response = await _processor().process(
        StreamingResponseMarker(request, adapter),
        raw,
        MagicMock(),
        context,
        trace_id="t",
        event_context=context.event_context,
    )
    assert response.status_code == 200
    assert stream.closed is False
    chunks = []
    async for chunk in response.body_iterator:
        chunks.append(chunk)
    assert chunks


@pytest.mark.asyncio
async def test_streaming_cascade_failure_closes_stream_and_returns_502():
    stream = _Stream([_bad_tool_chunk()])
    adapter = MagicMock()
    adapter.provider_name = "p"
    adapter._adapter_type = "openai-compatible"
    adapter.supports_native_request = MagicMock(return_value=False)
    adapter.supports_native_streaming = MagicMock(return_value=False)
    adapter.native_streaming_veto = MagicMock(return_value=False)
    adapter.pop_stream_response_headers = MagicMock(return_value={})
    adapter.stream_chat_completion = AsyncMock(return_value=stream)

    raw = {"model": "auto", "messages": [{"role": "user", "content": "hello"}], "stream": True}
    request = get_protocol_serializer("openai").parse_request(raw)
    request.user_facing_model = "auto"
    tracing = MagicMock()
    tracing.on_stream_start = AsyncMock()
    tracing.on_stream_chunk = AsyncMock()
    tracing.on_stream_end = AsyncMock()
    tracing.on_error = AsyncMock()
    tracing.get_trace_id = MagicMock(return_value=None)
    context = RequestContext(
        orchestrator=MagicMock(circuit_breaker=None),
        services=ServiceDependencies(
            adapter_factory=AsyncMock(side_effect=RuntimeError("no target adapter")),
            config_manager=_ConfigManager(),
            tracing_registry=tracing,
        ),
        protocol_name="openai",
        requested_model="auto",
        routing_decision=RoutingDecision(model="cheap", tier=Tier.SIMPLE),
    )
    context.event_context = EventContext(
        request_id="r", trace_id="t", model="auto", internal_model="cheap"
    )
    response = await _processor().process(
        StreamingResponseMarker(request, adapter),
        raw,
        MagicMock(),
        context,
        trace_id="t",
        event_context=context.event_context,
    )
    assert response.status_code == 502
    assert stream.closed is True
