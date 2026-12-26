"""Regression tests for UnifiedProcessor streaming behavior."""

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from llm_proxy.config.types import LoggingConfig
from llm_proxy.config.types.provider import ProviderConfig
from llm_proxy.core.exceptions import ProviderError, WebSearchError
from llm_proxy.core.processing.base import RequestContext, ServiceDependencies
from llm_proxy.core.processing.strategies import StreamingResponseMarker
from llm_proxy.core.processing.unified import UnifiedProcessor
from llm_proxy.core.provider_selector import ProviderSelectionResult
from llm_proxy.core.request_facts import facts_for
from llm_proxy.models import (
    ConversationContext,
    FunctionTool,
    InternalRequest,
    Message,
    TextBlock,
)
from llm_proxy.observability.event_context import EventContext
from llm_proxy.protocols.anthropic.handler import anthropic_protocol
from llm_proxy.protocols.anthropic.schemas import MessagesRequest
from llm_proxy.protocols.openai.handler import openai_protocol
from llm_proxy.protocols.openai.schemas import ChatCompletionRequest
from llm_proxy.protocols.openresponses.handler import openresponses_protocol
from llm_proxy.streaming.transformer import PendingTerminalState, StreamingTransformer
from llm_proxy.web_search import WebSearchInterceptor
from llm_proxy.web_search.provider import SearchResult, WebSearchProvider, WebSearchResponse


class _TerminalFake(PendingTerminalState, StreamingTransformer):
    """Minimal transformer carrying pending terminal state, for merge tests
    driven entirely through the public terminal-state interface."""

    def transform(self, chunk):
        return None

    def finalize(self):
        return ""


class _FakeWebSearchProvider(WebSearchProvider):
    """Stub provider that returns deterministic results for tests."""

    async def search(self, query: str, config=None, **kwargs: Any) -> WebSearchResponse:
        return WebSearchResponse(
            results=[
                SearchResult(url=f"https://example.com?q={query}", title=f"R {query}", snippet="s")
            ],
            search_id="ws-test",
        )

    async def close(self) -> None:
        pass


class _FailingWebSearchProvider(WebSearchProvider):
    """Stub provider whose searches always fail, for error-path tests."""

    name = "ollama"

    async def search(self, query: str, config=None, **kwargs: Any) -> WebSearchResponse:
        raise WebSearchError(
            message="Ollama web search failed: 401",
            error_code="invalid_api_key",
            provider_name="ollama",
        )

    async def close(self) -> None:
        pass


def _build_unified_request() -> InternalRequest:
    return InternalRequest(
        model="glm-5",
        stream=True,
        conversation=ConversationContext(
            messages=[
                Message(
                    role="user",
                    content=[TextBlock(text="hello")],
                )
            ]
        ),
    )


def _build_mock_request() -> Any:
    req = MagicMock()
    req.state = MagicMock()
    facts_for(req).request_id = "req-123"
    facts_for(req).provider = "openai"
    req.url = MagicMock(path="/v1/chat/completions")
    req.method = "POST"
    req.headers = {}
    req.client = MagicMock(host="127.0.0.1")
    return req


def _build_tracing_registry() -> MagicMock:
    """Tracing registry mock with the async hooks the pipeline awaits."""
    registry = MagicMock()
    registry.on_request_start = AsyncMock()
    registry.on_error = AsyncMock()
    registry.on_stream_start = AsyncMock()
    registry.on_stream_chunk = AsyncMock()
    registry.on_stream_end = AsyncMock()
    registry.get_observation_id.return_value = None
    registry.get_trace_id.return_value = None
    return registry


async def _collect_stream_text(response: Any) -> str:
    chunks: list[str] = []
    async for chunk in response.body_iterator:
        if isinstance(chunk, bytes):
            chunks.append(chunk.decode())
        else:
            chunks.append(chunk)
    return "".join(chunks)


def _build_request_with_web_search() -> InternalRequest:
    return InternalRequest(
        model="glm-5",
        stream=True,
        conversation=ConversationContext(
            messages=[
                Message(
                    role="user", content=[TextBlock(text="search the web for quantum computing")]
                )
            ]
        ),
        tools=[FunctionTool(name="web_search", parameters={"type": "object"})],
        tool_choice=None,
    )


class TestWebSearchStage:
    """Verify WebSearchStage converts web_search tools for every protocol."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("protocol_name", ["anthropic", "openresponses", "openai"])
    async def test_web_search_stage_replaces_builtin_for_all_protocols(
        self, protocol_name: str
    ) -> None:
        from llm_proxy.core.processing.stages import PipelineState, WebSearchStage
        from llm_proxy.models.tools import OpenAIWebSearchTool

        interceptor = WebSearchInterceptor(_FakeWebSearchProvider())
        context = RequestContext(
            orchestrator=MagicMock(),
            services=ServiceDependencies(
                adapter_factory=AsyncMock(), web_search_interceptor=interceptor
            ),
            protocol_name=protocol_name,
        )
        state = PipelineState(
            raw_data={},
            unified_request=InternalRequest(
                model="glm-5",
                stream=True,
                conversation=ConversationContext(
                    messages=[Message(role="user", content=[TextBlock(text="hi")])]
                ),
                tools=[OpenAIWebSearchTool(name="web_search", type="web_search")],
            ),
            req=_build_mock_request(),
            strategy=MagicMock(),
            trace_id="t",
            event_context=MagicMock(),
            selection=ProviderSelectionResult(
                provider_name="ollama",
                provider_config=ProviderConfig(type="ollama"),
                provider_model_name="glm-5",
                priority=0,
            ),
        )

        await WebSearchStage().process(state, context)

        assert state.unified_request.tools is not None
        assert len(state.unified_request.tools) == 1
        assert isinstance(state.unified_request.tools[0], FunctionTool)
        assert state.unified_request.tools[0].name == "web_search"


class TestWebSearchStreaming:
    """Verify web search interception works across Anthropic and OpenResponses."""

    @pytest.mark.asyncio
    async def test_anthropic_streaming_emits_web_search_events(self) -> None:
        """Anthropic protocol should emit web_search_tool_result after provider tool call."""

        async def _provider_stream():
            yield {
                "id": "chatcmpl-ws",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "glm-5",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_ws_1",
                                    "function": {
                                        "name": "web_search",
                                        "arguments": '{"query": "quantum computing"}',
                                    },
                                }
                            ]
                        },
                    }
                ],
            }
            yield {
                "id": "chatcmpl-ws",
                "object": "chat.completion.chunk",
                "created": 2,
                "model": "glm-5",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
            }

        async def _continuation_stream():
            yield {
                "id": "chatcmpl-ws-cont",
                "object": "chat.completion.chunk",
                "created": 3,
                "model": "glm-5",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "Quantum computing is a rapidly evolving field."},
                    }
                ],
            }
            yield {
                "id": "chatcmpl-ws-cont",
                "object": "chat.completion.chunk",
                "created": 4,
                "model": "glm-5",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }

        adapter = MagicMock()
        adapter.supports_native_streaming = MagicMock(return_value=False)
        adapter.provider_name = "openai-compatible"
        adapter.stream_chat_completion = AsyncMock(
            side_effect=[_provider_stream(), _continuation_stream()]
        )

        orchestrator = MagicMock()
        orchestrator.should_retry.return_value = False
        orchestrator.select_next_provider.return_value = None
        orchestrator.needs_role_transform.return_value = False
        orchestrator.exhausted = False

        interceptor = WebSearchInterceptor(_FakeWebSearchProvider())
        context = RequestContext(
            orchestrator=orchestrator,
            services=ServiceDependencies(
                adapter_factory=AsyncMock(return_value=adapter),
                web_search_interceptor=interceptor,
            ),
            protocol_name="anthropic",
            proxy_web_search_active=True,
        )

        processor = UnifiedProcessor(protocol_endpoint=anthropic_protocol)
        streaming_marker = StreamingResponseMarker(_build_request_with_web_search(), adapter)
        response = await processor._streaming_processor.process(
            streaming_marker=streaming_marker,
            raw_request_data={"model": "glm-5", "stream": True},
            req=_build_mock_request(),
            context=context,
            trace_id="trace-ws-anthropic",
        )

        payload = await _collect_stream_text(response)
        assert '"type":"web_search_tool_result"' in payload
        assert '"web_search_requests":1' in payload
        assert "Quantum computing is a rapidly evolving field." in payload
        assert "event: message_delta" in payload

    @pytest.mark.asyncio
    async def test_openresponses_streaming_emits_web_search_call(self) -> None:
        """OpenResponses protocol should emit web_search_call output item and continue."""

        async def _provider_stream():
            yield {
                "id": "chatcmpl-ws-or",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "glm-5",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_ws_or_1",
                                    "function": {
                                        "name": "web_search",
                                        "arguments": '{"query": "quantum computing"}',
                                    },
                                }
                            ]
                        },
                    }
                ],
            }
            yield {
                "id": "chatcmpl-ws-or",
                "object": "chat.completion.chunk",
                "created": 2,
                "model": "glm-5",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
            }

        async def _continuation_stream():
            yield {
                "id": "chatcmpl-ws-or-cont",
                "object": "chat.completion.chunk",
                "created": 3,
                "model": "glm-5",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "Quantum computing is a rapidly evolving field."},
                    }
                ],
            }
            yield {
                "id": "chatcmpl-ws-or-cont",
                "object": "chat.completion.chunk",
                "created": 4,
                "model": "glm-5",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }

        adapter = MagicMock()
        adapter.supports_native_streaming = MagicMock(return_value=False)
        adapter.provider_name = "openai-compatible"
        adapter.stream_chat_completion = AsyncMock(
            side_effect=[_provider_stream(), _continuation_stream()]
        )

        orchestrator = MagicMock()
        orchestrator.should_retry.return_value = False
        orchestrator.select_next_provider.return_value = None
        orchestrator.needs_role_transform.return_value = False
        orchestrator.exhausted = False

        interceptor = WebSearchInterceptor(_FakeWebSearchProvider())
        context = RequestContext(
            orchestrator=orchestrator,
            services=ServiceDependencies(
                adapter_factory=AsyncMock(return_value=adapter),
                web_search_interceptor=interceptor,
            ),
            protocol_name="openresponses",
            proxy_web_search_active=True,
        )

        processor = UnifiedProcessor(protocol_endpoint=openresponses_protocol)
        streaming_marker = StreamingResponseMarker(_build_request_with_web_search(), adapter)
        response = await processor._streaming_processor.process(
            streaming_marker=streaming_marker,
            raw_request_data={"model": "glm-5", "stream": True},
            req=_build_mock_request(),
            context=context,
            trace_id="trace-ws-openresponses",
        )

        payload = await _collect_stream_text(response)
        assert '"type":"web_search_call"' in payload
        assert '"query":"quantum computing"' in payload
        assert "Quantum computing is a rapidly evolving field." in payload
        assert "response.completed" in payload

    @pytest.mark.asyncio
    async def test_openresponses_streaming_reports_web_search_failure(self) -> None:
        """A search the provider rejects must reach the client with its real reason.

        Regression: the transformer hardcoded ``error_code="unavailable"`` and
        ``error_message="Web search failed"``, so an invalid search API key was
        indistinguishable from any other failure at the client.
        """

        async def _provider_stream():
            yield {
                "id": "chatcmpl-ws-err",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "glm-5",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_ws_err",
                                    "function": {
                                        "name": "web_search",
                                        "arguments": '{"query": "quantum computing"}',
                                    },
                                }
                            ]
                        },
                    }
                ],
            }
            yield {
                "id": "chatcmpl-ws-err",
                "object": "chat.completion.chunk",
                "created": 2,
                "model": "glm-5",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
            }

        async def _continuation_stream():
            yield {
                "id": "chatcmpl-ws-err-cont",
                "object": "chat.completion.chunk",
                "created": 3,
                "model": "glm-5",
                "choices": [{"index": 0, "delta": {"content": "I could not search."}}],
            }
            yield {
                "id": "chatcmpl-ws-err-cont",
                "object": "chat.completion.chunk",
                "created": 4,
                "model": "glm-5",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }

        adapter = MagicMock()
        adapter.supports_native_streaming = MagicMock(return_value=False)
        adapter.provider_name = "openai-compatible"
        adapter.stream_chat_completion = AsyncMock(
            side_effect=[_provider_stream(), _continuation_stream()]
        )

        orchestrator = MagicMock()
        orchestrator.should_retry.return_value = False
        orchestrator.select_next_provider.return_value = None
        orchestrator.needs_role_transform.return_value = False
        orchestrator.exhausted = False

        interceptor = WebSearchInterceptor(_FailingWebSearchProvider())
        context = RequestContext(
            orchestrator=orchestrator,
            services=ServiceDependencies(
                adapter_factory=AsyncMock(return_value=adapter),
                web_search_interceptor=interceptor,
            ),
            protocol_name="openresponses",
            proxy_web_search_active=True,
        )

        processor = UnifiedProcessor(protocol_endpoint=openresponses_protocol)
        streaming_marker = StreamingResponseMarker(_build_request_with_web_search(), adapter)
        response = await processor._streaming_processor.process(
            streaming_marker=streaming_marker,
            raw_request_data={"model": "glm-5", "stream": True},
            req=_build_mock_request(),
            context=context,
            trace_id="trace-ws-openresponses-error",
        )

        payload = await _collect_stream_text(response)
        assert '"type":"web_search_call"' in payload
        assert '"query":"quantum computing"' in payload
        assert '"status":"failed"' in payload
        assert '"error_code":"invalid_api_key"' in payload
        assert '"error_message":"Ollama web search failed: 401"' in payload
        assert "I could not search." in payload

    @pytest.mark.asyncio
    async def test_openai_streaming_builtin_web_search_replaced(self) -> None:
        """Chat Completions protocol with web_search tool is replaced by a function tool.

        Unlike Anthropic/OpenResponses, the OpenAI Chat Completions transformer does
        not emit special web_search events; it streams the function_call back to the
        client, which is responsible for executing the tool. The proxy's job is to make
        sure the upstream provider never receives a native web_search tool.
        """

        async def _provider_stream():
            yield {
                "id": "chatcmpl-ws-cc",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "glm-5",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_ws_cc_1",
                                    "function": {
                                        "name": "web_search",
                                        "arguments": '{"query": "quantum computing"}',
                                    },
                                }
                            ]
                        },
                    }
                ],
            }
            yield {
                "id": "chatcmpl-ws-cc",
                "object": "chat.completion.chunk",
                "created": 2,
                "model": "glm-5",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
            }

        adapter = MagicMock()
        adapter.supports_native_streaming = MagicMock(return_value=False)
        adapter.provider_name = "openai-compatible"
        adapter.stream_chat_completion = AsyncMock(return_value=_provider_stream())

        orchestrator = MagicMock()
        orchestrator.should_retry.return_value = False
        orchestrator.select_next_provider.return_value = None
        orchestrator.needs_role_transform.return_value = False
        orchestrator.exhausted = False

        interceptor = WebSearchInterceptor(_FakeWebSearchProvider())
        context = RequestContext(
            orchestrator=orchestrator,
            services=ServiceDependencies(
                adapter_factory=AsyncMock(return_value=adapter),
                web_search_interceptor=interceptor,
            ),
            protocol_name="openai",
            proxy_web_search_active=True,
        )

        processor = UnifiedProcessor(protocol_endpoint=openai_protocol)
        streaming_marker = StreamingResponseMarker(_build_request_with_web_search(), adapter)
        response = await processor._streaming_processor.process(
            streaming_marker=streaming_marker,
            raw_request_data={"model": "glm-5", "stream": True},
            req=_build_mock_request(),
            context=context,
            trace_id="trace-ws-openai",
        )

        payload = await _collect_stream_text(response)
        assert '"name":"web_search"' in payload
        assert '"finish_reason":"tool_calls"' in payload
        assert "data: [DONE]" in payload

        # Verify the request sent to the provider had a plain function tool, not web_search builtin
        sent_request = adapter.stream_chat_completion.call_args_list[0].args[0]
        assert sent_request.tools is not None
        assert len(sent_request.tools) == 1
        assert isinstance(sent_request.tools[0], FunctionTool)
        assert sent_request.tools[0].name == "web_search"

    @pytest.mark.asyncio
    async def test_proxy_web_search_vetoes_native_passthrough(self) -> None:
        """Server-side web search pins the attempt to the converted path even
        when the adapter supports native openai streaming: the transformer
        must observe every chunk (tool-call interception and the accumulated
        output continuations are built from), which passthrough bypasses."""

        async def _provider_stream():
            yield {
                "id": "chatcmpl-ws-veto",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "glm-5",
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hi"}}],
            }
            yield {
                "id": "chatcmpl-ws-veto",
                "object": "chat.completion.chunk",
                "created": 2,
                "model": "glm-5",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield "[DONE]"

        adapter = MagicMock()
        adapter.supports_native_streaming = MagicMock(return_value=True)
        adapter.supports_native_request = MagicMock(return_value=False)
        adapter.native_streaming_veto = MagicMock(return_value=False)
        adapter.provider_name = "openai-compatible"
        adapter.stream_chat_completion = AsyncMock(return_value=_provider_stream())
        adapter.stream_chat_completion_native = AsyncMock()

        orchestrator = MagicMock()
        orchestrator.should_retry.return_value = False
        orchestrator.select_next_provider.return_value = None
        orchestrator.needs_role_transform.return_value = False
        orchestrator.exhausted = False

        interceptor = WebSearchInterceptor(_FakeWebSearchProvider())
        context = RequestContext(
            orchestrator=orchestrator,
            services=ServiceDependencies(
                adapter_factory=AsyncMock(return_value=adapter),
                web_search_interceptor=interceptor,
            ),
            protocol_name="openai",
            proxy_web_search_active=True,
        )

        processor = UnifiedProcessor(protocol_endpoint=openai_protocol)
        streaming_marker = StreamingResponseMarker(_build_request_with_web_search(), adapter)
        response = await processor._streaming_processor.process(
            streaming_marker=streaming_marker,
            raw_request_data={"model": "glm-5", "stream": True},
            req=_build_mock_request(),
            context=context,
            trace_id="trace-ws-veto",
        )
        await _collect_stream_text(response)

        adapter.stream_chat_completion.assert_called_once()
        adapter.stream_chat_completion_native.assert_not_called()

    @pytest.mark.asyncio
    async def test_client_web_search_function_tool_not_intercepted(self) -> None:
        """A client-defined function tool named 'web_search' must NOT be hijacked.

        When the proxy did NOT take over web search for the request
        (proxy_web_search_active is False), the streaming processor must leave a
        tool call named 'web_search' for the client to handle instead of running
        the proxy's own search engine and injecting web_search_tool_result blocks.
        """

        async def _provider_stream():
            yield {
                "id": "chatcmpl-ws-client",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "glm-5",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_ws_client_1",
                                    "function": {
                                        "name": "web_search",
                                        "arguments": '{"query": "quantum", "max_results": 5}',
                                    },
                                }
                            ]
                        },
                    }
                ],
            }
            yield {
                "id": "chatcmpl-ws-client",
                "object": "chat.completion.chunk",
                "created": 2,
                "model": "glm-5",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
            }

        adapter = MagicMock()
        adapter.supports_native_streaming = MagicMock(return_value=False)
        adapter.provider_name = "openai-compatible"
        adapter.stream_chat_completion = AsyncMock(return_value=_provider_stream())

        orchestrator = MagicMock()
        orchestrator.should_retry.return_value = False
        orchestrator.select_next_provider.return_value = None
        orchestrator.needs_role_transform.return_value = False
        orchestrator.exhausted = False

        interceptor = WebSearchInterceptor(_FakeWebSearchProvider())
        context = RequestContext(
            orchestrator=orchestrator,
            services=ServiceDependencies(
                adapter_factory=AsyncMock(return_value=adapter),
                web_search_interceptor=interceptor,
            ),
            protocol_name="anthropic",
            # Proxy web search is enabled globally, but the proxy did NOT take
            # over this request -- the client owns the 'web_search' tool.
            proxy_web_search_active=False,
        )

        processor = UnifiedProcessor(protocol_endpoint=anthropic_protocol)
        streaming_marker = StreamingResponseMarker(_build_request_with_web_search(), adapter)
        response = await processor._streaming_processor.process(
            streaming_marker=streaming_marker,
            raw_request_data={"model": "glm-5", "stream": True},
            req=_build_mock_request(),
            context=context,
            trace_id="trace-ws-client",
        )

        payload = await _collect_stream_text(response)
        # The client's tool call is emitted to the client...
        assert '"name":"web_search"' in payload
        # ...but the proxy must NOT inject its own web search results or usage.
        assert '"type":"web_search_tool_result"' not in payload
        assert '"web_search_requests"' not in payload


@pytest.mark.asyncio
async def test_streaming_prefetch_accepts_dict_chunks() -> None:
    """Dict chunks should start stream and not trigger empty-stream fallback."""

    async def _mock_stream():
        yield {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "glm-5",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "hello"},
                }
            ],
        }
        yield "[DONE]"

    adapter = MagicMock()
    adapter.supports_native_streaming = MagicMock(return_value=False)
    adapter.provider_name = "openai"
    adapter.stream_chat_completion = AsyncMock(return_value=_mock_stream())

    orchestrator = MagicMock()
    orchestrator.should_retry.return_value = False
    orchestrator.select_next_provider.return_value = None
    orchestrator.needs_role_transform.return_value = False
    orchestrator.exhausted = False

    context = RequestContext(
        orchestrator=orchestrator,
        services=ServiceDependencies(adapter_factory=AsyncMock(return_value=adapter)),
    )

    processor = UnifiedProcessor(protocol_endpoint=openai_protocol)
    unified_request = _build_unified_request()
    streaming_marker = StreamingResponseMarker(unified_request, adapter)
    response = await processor._streaming_processor.process(
        streaming_marker=streaming_marker,
        raw_request_data={"model": "glm-5", "stream": True},
        req=_build_mock_request(),
        context=context,
        trace_id="trace-1",
    )

    assert response.media_type == "text/event-stream"

    payload = await _collect_stream_text(response)
    assert '"content":"hello"' in payload
    assert "data: [DONE]" in payload

    orchestrator.should_retry.assert_not_called()


@pytest.mark.asyncio
async def test_streaming_prefetch_accepts_future_delta_fields() -> None:
    """Unknown future delta fields should still mark stream as started."""

    async def _mock_stream():
        yield {
            "id": "chatcmpl-2",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "glm-5",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "future_signal": {
                            "kind": "new_field",
                        }
                    },
                }
            ],
        }
        yield "[DONE]"

    adapter = MagicMock()
    adapter.supports_native_streaming = MagicMock(return_value=False)
    adapter.provider_name = "openai"
    adapter.stream_chat_completion = AsyncMock(return_value=_mock_stream())

    orchestrator = MagicMock()
    orchestrator.should_retry.return_value = False
    orchestrator.select_next_provider.return_value = None
    orchestrator.needs_role_transform.return_value = False
    orchestrator.exhausted = False

    context = RequestContext(
        orchestrator=orchestrator,
        services=ServiceDependencies(adapter_factory=AsyncMock(return_value=adapter)),
    )

    processor = UnifiedProcessor(protocol_endpoint=openai_protocol)
    unified_request = _build_unified_request()
    streaming_marker = StreamingResponseMarker(unified_request, adapter)
    response = await processor._streaming_processor.process(
        streaming_marker=streaming_marker,
        raw_request_data={"model": "glm-5", "stream": True},
        req=_build_mock_request(),
        context=context,
        trace_id="trace-2",
    )

    payload = await _collect_stream_text(response)
    assert "data: [DONE]" in payload

    orchestrator.should_retry.assert_not_called()


@pytest.mark.asyncio
async def test_streaming_prefetch_retries_retryable_finish_reason_before_output() -> None:
    """Retry with next provider when prefetch receives retryable finish_reason."""

    primary_stream_closed = False

    async def _primary_stream():
        nonlocal primary_stream_closed
        try:
            yield {
                "id": "chatcmpl-primary",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "glm-5",
                "choices": [{"index": 0, "delta": {"role": "assistant"}}],
            }
            yield {
                "id": "chatcmpl-primary",
                "object": "chat.completion.chunk",
                "created": 2,
                "model": "glm-5",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "network_error"}],
            }
        finally:
            primary_stream_closed = True

    async def _fallback_stream():
        yield {
            "id": "chatcmpl-fallback",
            "object": "chat.completion.chunk",
            "created": 3,
            "model": "glm-5",
            "choices": [{"index": 0, "delta": {"content": "hello from fallback"}}],
        }
        yield "[DONE]"

    primary_adapter = MagicMock()
    primary_adapter.supports_native_streaming = MagicMock(return_value=False)
    primary_adapter.provider_name = "primary"
    primary_adapter.close = AsyncMock()
    primary_adapter.stream_chat_completion = AsyncMock(return_value=_primary_stream())

    fallback_adapter = MagicMock()
    fallback_adapter.supports_native_streaming = MagicMock(return_value=False)
    fallback_adapter.provider_name = "fallback"
    fallback_adapter.close = AsyncMock()
    fallback_adapter.stream_chat_completion = AsyncMock(return_value=_fallback_stream())

    selection = MagicMock()
    selection.provider_name = "fallback"
    selection.provider_model_name = "glm-5"
    selection.parameter_overrides = {}

    orchestrator = MagicMock()
    orchestrator.should_retry.return_value = True
    orchestrator.select_next_provider.return_value = selection
    orchestrator.needs_role_transform.return_value = False
    orchestrator.exhausted = False

    adapter_factory = AsyncMock(return_value=fallback_adapter)
    context = RequestContext(
        orchestrator=orchestrator,
        services=ServiceDependencies(adapter_factory=adapter_factory),
    )

    req = _build_mock_request()
    processor = UnifiedProcessor(protocol_endpoint=openai_protocol)
    unified_request = _build_unified_request()
    streaming_marker = StreamingResponseMarker(unified_request, primary_adapter)
    response = await processor._streaming_processor.process(
        streaming_marker=streaming_marker,
        raw_request_data={"model": "glm-5", "stream": True},
        req=req,
        context=context,
        trace_id="trace-4",
    )

    payload = await _collect_stream_text(response)
    assert '"content":"hello from fallback"' in payload
    assert "data: [DONE]" in payload
    adapter_factory.assert_awaited_once()
    orchestrator.should_retry.assert_called_once()
    assert facts_for(req).provider == "fallback"
    assert primary_stream_closed is True


@pytest.mark.asyncio
async def test_native_anthropic_http_error_falls_back_before_commit() -> None:
    """An HTTP rejection on the native Anthropic tier is detected by prefetch,
    so the client only sees the healthy fallback provider's stream."""

    async def _primary_stream():
        raise ProviderError(
            message="The provider rejected this request",
            error_type="invalid_request_error",
            status_code=400,
            provider_name="primary",
        )
        yield ""  # pragma: no cover - marks this as a generator

    async def _fallback_stream():
        yield (
            "event: message_start\n"
            'data: {"type":"message_start","message":{"id":"msg_f","model":"glm-5"}}\n\n'
        )
        yield (
            "event: content_block_delta\n"
            'data: {"type":"content_block_delta","index":0,'
            '"delta":{"type":"text_delta","text":"fallback ok"}}\n\n'
        )
        yield (
            "event: message_delta\n"
            'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}\n\n'
        )
        yield 'event: message_stop\ndata: {"type":"message_stop"}\n\n'

    primary_adapter = MagicMock()
    primary_adapter.supports_native_streaming = MagicMock(return_value=True)
    primary_adapter.native_streaming_veto = MagicMock(return_value=False)
    primary_adapter.provider_name = "primary"
    primary_adapter.close = AsyncMock()
    primary_adapter.stream_chat_completion_native = AsyncMock(return_value=_primary_stream())

    fallback_adapter = MagicMock()
    fallback_adapter.supports_native_streaming = MagicMock(return_value=True)
    fallback_adapter.native_streaming_veto = MagicMock(return_value=False)
    fallback_adapter.provider_name = "fallback"
    fallback_adapter.close = AsyncMock()
    fallback_adapter.stream_chat_completion_native = AsyncMock(return_value=_fallback_stream())

    selection = MagicMock()
    selection.provider_name = "fallback"
    selection.provider_model_name = "glm-5"
    selection.parameter_overrides = {}

    orchestrator = MagicMock()
    orchestrator.should_retry.return_value = True
    orchestrator.select_next_provider.return_value = selection
    orchestrator.needs_role_transform.return_value = False
    orchestrator.exhausted = False

    adapter_factory = AsyncMock(return_value=fallback_adapter)
    context = RequestContext(
        orchestrator=orchestrator,
        services=ServiceDependencies(adapter_factory=adapter_factory),
        protocol_name="anthropic",
    )

    req = _build_mock_request()
    processor = UnifiedProcessor(protocol_endpoint=anthropic_protocol)
    response = await processor._streaming_processor.process(
        streaming_marker=StreamingResponseMarker(_build_unified_request(), primary_adapter),
        raw_request_data={"model": "glm-5", "stream": True},
        req=req,
        context=context,
        trace_id="trace-native-anthropic-fallback",
    )

    payload = await _collect_stream_text(response)
    assert "fallback ok" in payload
    assert "The provider rejected this request" not in payload
    adapter_factory.assert_awaited_once()
    orchestrator.should_retry.assert_called_once()
    assert facts_for(req).provider == "fallback"


@pytest.mark.asyncio
async def test_native_responses_in_band_failure_falls_back_before_commit() -> None:
    """A leading ``response.failed`` event on the native Responses tier falls
    back before any frame reaches the client."""

    async def _primary_stream():
        yield (
            "event: response.created\n"
            'data: {"type":"response.created","response":{"id":"resp_1"}}\n\n'
        )
        yield (
            "event: response.failed\n"
            'data: {"type":"response.failed","response":{"status":"failed",'
            '"error":{"code":"server_error","message":"boom"}}}\n\n'
        )

    async def _fallback_stream():
        yield (
            "event: response.created\n"
            'data: {"type":"response.created","response":{"id":"resp_2"}}\n\n'
        )
        yield (
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","output_index":0,"delta":"fallback ok"}\n\n'
        )
        yield (
            "event: response.completed\n"
            'data: {"type":"response.completed","response":{"id":"resp_2",'
            '"status":"completed","output":[]}}\n\n'
        )

    primary_adapter = MagicMock()
    primary_adapter.supports_native_streaming = MagicMock(return_value=True)
    primary_adapter.native_streaming_veto = MagicMock(return_value=False)
    primary_adapter.provider_name = "primary"
    primary_adapter.close = AsyncMock()
    primary_adapter.stream_chat_completion_native = AsyncMock(return_value=_primary_stream())

    fallback_adapter = MagicMock()
    fallback_adapter.supports_native_streaming = MagicMock(return_value=True)
    fallback_adapter.native_streaming_veto = MagicMock(return_value=False)
    fallback_adapter.provider_name = "fallback"
    fallback_adapter.close = AsyncMock()
    fallback_adapter.stream_chat_completion_native = AsyncMock(return_value=_fallback_stream())

    selection = MagicMock()
    selection.provider_name = "fallback"
    selection.provider_model_name = "glm-5"
    selection.parameter_overrides = {}

    orchestrator = MagicMock()
    orchestrator.should_retry.return_value = True
    orchestrator.select_next_provider.return_value = selection
    orchestrator.needs_role_transform.return_value = False
    orchestrator.exhausted = False

    context = RequestContext(
        orchestrator=orchestrator,
        services=ServiceDependencies(adapter_factory=AsyncMock(return_value=fallback_adapter)),
        protocol_name="openresponses",
    )

    req = _build_mock_request()
    processor = UnifiedProcessor(protocol_endpoint=openresponses_protocol)
    response = await processor._streaming_processor.process(
        streaming_marker=StreamingResponseMarker(_build_unified_request(), primary_adapter),
        raw_request_data={"model": "glm-5", "stream": True, "input": "hello"},
        req=req,
        context=context,
        trace_id="trace-native-responses-fallback",
    )

    payload = await _collect_stream_text(response)
    assert "fallback ok" in payload
    assert "response.failed" not in payload
    orchestrator.should_retry.assert_called_once()
    assert facts_for(req).provider == "fallback"


@pytest.mark.asyncio
async def test_streaming_setup_abort_uses_client_protocol_error_shape() -> None:
    """When no provider remains, the error body speaks the client's protocol."""

    async def _failing_stream():
        raise ProviderError(
            message="The provider rejected this request",
            error_type="invalid_request_error",
            status_code=400,
            provider_name="primary",
        )
        yield ""  # pragma: no cover - marks this as a generator

    adapter = MagicMock()
    adapter.supports_native_streaming = MagicMock(return_value=False)
    adapter.provider_name = "primary"
    adapter.close = AsyncMock()
    adapter.stream_chat_completion = AsyncMock(return_value=_failing_stream())

    orchestrator = MagicMock()
    orchestrator.should_retry.return_value = False
    orchestrator.select_next_provider.return_value = None
    orchestrator.needs_role_transform.return_value = False
    orchestrator.exhausted = False

    context = RequestContext(
        orchestrator=orchestrator,
        services=ServiceDependencies(adapter_factory=AsyncMock()),
        protocol_name="anthropic",
    )
    processor = UnifiedProcessor(protocol_endpoint=anthropic_protocol)
    response = await processor._streaming_processor.process(
        streaming_marker=StreamingResponseMarker(_build_unified_request(), adapter),
        raw_request_data={"model": "glm-5", "stream": True},
        req=_build_mock_request(),
        context=context,
        trace_id="trace-abort-shape",
    )

    body = response.body
    text = body.decode() if isinstance(body, bytes) else str(body)
    assert '"type":"error"' in text


@pytest.mark.asyncio
async def test_cancel_token_passed_to_stream_chat_completion() -> None:
    """The cancel_token must be passed to adapter.stream_chat_completion.

    This ensures the provider's inner streaming loop can detect the token
    and force-close the TCP connection, preventing FD racing on reconnect.
    """

    async def _mock_stream():
        yield {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "glm-5",
            "choices": [{"index": 0, "delta": {"content": "hello"}}],
        }
        yield "[DONE]"

    adapter = MagicMock()
    adapter.supports_native_streaming = MagicMock(return_value=False)
    adapter.provider_name = "openai"
    adapter.stream_chat_completion = AsyncMock(return_value=_mock_stream())

    orchestrator = MagicMock()
    orchestrator.should_retry.return_value = False
    orchestrator.select_next_provider.return_value = None
    orchestrator.needs_role_transform.return_value = False
    orchestrator.exhausted = False

    context = RequestContext(
        orchestrator=orchestrator,
        services=ServiceDependencies(adapter_factory=AsyncMock(return_value=adapter)),
    )

    processor = UnifiedProcessor(protocol_endpoint=openai_protocol)
    unified_request = _build_unified_request()
    streaming_marker = StreamingResponseMarker(unified_request, adapter)
    response = await processor._streaming_processor.process(
        streaming_marker=streaming_marker,
        raw_request_data={"model": "glm-5", "stream": True},
        req=_build_mock_request(),
        context=context,
        trace_id="trace-cancel-token",
    )

    payload = await _collect_stream_text(response)
    assert "data: [DONE]" in payload

    call_args = adapter.stream_chat_completion.call_args
    assert call_args is not None, "stream_chat_completion should have been called"
    cancel_token = call_args.kwargs.get("cancel_token")
    assert cancel_token is not None, "cancel_token kwarg must be passed to stream_chat_completion"
    assert isinstance(cancel_token, asyncio.Event), (
        f"cancel_token must be an asyncio.Event, got {type(cancel_token).__name__}"
    )
    assert cancel_token.is_set() is False, "cancel_token should not be set during normal streaming"


@pytest.mark.asyncio
async def test_normal_streaming_completes_without_cancel_token_interference() -> None:
    """Streaming must complete normally when client stays connected.

    Control test: when the client's receive channel never reports a
    disconnect, the full stream (including [DONE]) must be delivered and
    cancel_token must remain unset.
    """
    captured_cancel_token: asyncio.Event | None = None

    async def _capture_and_stream(*args: Any, **kwargs: Any):
        nonlocal captured_cancel_token
        captured_cancel_token = kwargs.get("cancel_token")
        for i in range(3):
            yield {
                "id": f"chatcmpl-{i}",
                "object": "chat.completion.chunk",
                "created": i,
                "model": "glm-5",
                "choices": [{"index": 0, "delta": {"content": f"chunk{i}"}}],
            }
        yield "[DONE]"

    adapter = MagicMock()
    adapter.supports_native_streaming = MagicMock(return_value=False)
    adapter.provider_name = "openai"
    adapter.stream_chat_completion = AsyncMock(side_effect=_capture_and_stream)

    orchestrator = MagicMock()
    orchestrator.should_retry.return_value = False
    orchestrator.select_next_provider.return_value = None
    orchestrator.needs_role_transform.return_value = False
    orchestrator.exhausted = False

    context = RequestContext(
        orchestrator=orchestrator,
        services=ServiceDependencies(adapter_factory=AsyncMock(return_value=adapter)),
    )

    processor = UnifiedProcessor(protocol_endpoint=openai_protocol)
    unified_request = _build_unified_request()
    streaming_marker = StreamingResponseMarker(unified_request, adapter)

    async def _receive_connected():
        # A live connection: no message ever arrives (checks time out).
        await asyncio.sleep(30)
        return {"type": "http.request", "more_body": False}

    req = _build_mock_request()
    req._receive = _receive_connected
    response = await processor._streaming_processor.process(
        streaming_marker=streaming_marker,
        raw_request_data={"model": "glm-5", "stream": True},
        req=req,
        context=context,
        trace_id="trace-normal",
    )

    payload = await _collect_stream_text(response)
    assert "data: [DONE]" in payload, (
        "full stream should complete normally when client stays connected"
    )
    assert captured_cancel_token is not None
    assert captured_cancel_token.is_set() is False, (
        "cancel_token should not be set during normal streaming"
    )


class TestModelEchoConsistency:
    """The client-requested alias must be echoed consistently across the
    streaming, native passthrough, and web-search continuation paths."""

    @staticmethod
    async def _run_pipeline(protocol_endpoint, selection, adapter, request_model, monkeypatch):
        """Run the real pipeline for a streaming request; returns the SSE text."""
        orchestrator = MagicMock()
        orchestrator.should_retry.return_value = False
        orchestrator.select_next_provider.return_value = selection
        orchestrator.needs_role_transform.return_value = False
        orchestrator.exhausted = False

        context = RequestContext(
            orchestrator=orchestrator,
            services=ServiceDependencies(
                adapter_factory=AsyncMock(return_value=adapter),
                tracing_registry=_build_tracing_registry(),
            ),
        )

        monkeypatch.setattr(
            "llm_proxy.core.processing.unified.load_logging_config",
            lambda: LoggingConfig(log_input_output=True),
        )

        processor = UnifiedProcessor(protocol_endpoint=protocol_endpoint)
        response = await processor.process(request_model, _build_mock_request(), context)
        return await _collect_stream_text(response)

    @pytest.mark.asyncio
    async def test_stream_chunks_echo_user_facing_alias(self, monkeypatch) -> None:
        """Streaming chunks must echo the client-requested alias, not the
        resolved provider model name — through the real pipeline with a
        model mapping (fast -> gpt-4o-mini)."""

        async def _provider_stream():
            yield {
                "id": "chatcmpl-1",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": "hi"},
                        "finish_reason": None,
                    }
                ],
            }
            yield {
                "id": "chatcmpl-1",
                "object": "chat.completion.chunk",
                "created": 2,
                "model": "gpt-4o-mini",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield "[DONE]"

        selection = ProviderSelectionResult(
            provider_name="openai",
            provider_config=ProviderConfig(type="openai", api_key="test-key"),
            provider_model_name="gpt-4o-mini",
            priority=1,
        )

        adapter = MagicMock()
        adapter.supports_native_streaming = MagicMock(return_value=False)
        adapter.provider_name = "openai"
        adapter.stream_chat_completion = AsyncMock(return_value=_provider_stream())

        request_model = ChatCompletionRequest(
            model="fast",
            messages=[{"role": "user", "content": "hello", "id": "user-1"}],
            stream=True,
        )
        payload = await self._run_pipeline(
            openai_protocol, selection, adapter, request_model, monkeypatch
        )

        assert '"model":"fast"' in payload
        assert '"model":"gpt-4o-mini"' not in payload

    @pytest.mark.asyncio
    async def test_native_streaming_injects_user_facing_alias(self, monkeypatch) -> None:
        """Native anthropic streaming must inject the client-requested alias
        (not the resolved provider model name) into message_start — through
        the real pipeline with a model mapping (fast -> claude-3-5-sonnet)."""

        async def _mock_native_stream(*args: Any, **kwargs: Any):
            yield (
                "event: message_start\n"
                'data: {"type":"message_start","message":'
                '{"id":"msg_123","model":"claude-3-5-sonnet-20241022"}}\n\n'
            )
            yield 'event: content_block_delta\ndata: {"delta":"hello"}\n\n'

        selection = ProviderSelectionResult(
            provider_name="anthropic",
            provider_config=ProviderConfig(type="anthropic", api_key="test-key"),
            provider_model_name="claude-3-5-sonnet-20241022",
            priority=1,
        )

        adapter = MagicMock()
        adapter.supports_native_streaming = MagicMock(return_value=True)
        adapter.native_streaming_veto = MagicMock(return_value=False)
        adapter.provider_name = "anthropic"
        adapter.stream_chat_completion_native = AsyncMock(return_value=_mock_native_stream())

        request_model = MessagesRequest(
            model="fast",
            max_tokens=100,
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
        payload = await self._run_pipeline(
            anthropic_protocol, selection, adapter, request_model, monkeypatch
        )

        assert "claude-3-5-sonnet-20241022" not in payload, (
            "provider's internal model name should be masked"
        )
        assert 'model":"fast"' in payload, (
            "client-requested alias must be injected into message_start"
        )

    @pytest.mark.asyncio
    async def test_web_search_continuation_echoes_user_facing_alias(self) -> None:
        """Web search continuation chunks must echo the same alias as the
        main stream."""

        async def _provider_stream():
            yield {
                "id": "chatcmpl-ws",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "glm-5",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_ws_1",
                                    "function": {
                                        "name": "web_search",
                                        "arguments": '{"query": "quantum computing"}',
                                    },
                                }
                            ]
                        },
                    }
                ],
            }
            yield {
                "id": "chatcmpl-ws",
                "object": "chat.completion.chunk",
                "created": 2,
                "model": "glm-5",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
            }

        async def _continuation_stream():
            yield {
                "id": "chatcmpl-ws-cont",
                "object": "chat.completion.chunk",
                "created": 3,
                "model": "glm-5",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "Quantum computing is a rapidly evolving field."},
                    }
                ],
            }
            yield {
                "id": "chatcmpl-ws-cont",
                "object": "chat.completion.chunk",
                "created": 4,
                "model": "glm-5",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }

        adapter = MagicMock()
        adapter.supports_native_streaming = MagicMock(return_value=False)
        adapter.provider_name = "openai-compatible"
        adapter.stream_chat_completion = AsyncMock(
            side_effect=[_provider_stream(), _continuation_stream()]
        )

        orchestrator = MagicMock()
        orchestrator.should_retry.return_value = False
        orchestrator.select_next_provider.return_value = None
        orchestrator.needs_role_transform.return_value = False
        orchestrator.exhausted = False

        interceptor = WebSearchInterceptor(_FakeWebSearchProvider())
        context = RequestContext(
            orchestrator=orchestrator,
            services=ServiceDependencies(
                adapter_factory=AsyncMock(return_value=adapter),
                web_search_interceptor=interceptor,
            ),
            protocol_name="anthropic",
            proxy_web_search_active=True,
        )

        processor = UnifiedProcessor(protocol_endpoint=anthropic_protocol)
        unified_request = _build_request_with_web_search()
        unified_request.model = "glm-5"
        unified_request.user_facing_model = "fast"
        streaming_marker = StreamingResponseMarker(unified_request, adapter)
        response = await processor._streaming_processor.process(
            streaming_marker=streaming_marker,
            raw_request_data={"model": "fast", "stream": True},
            req=_build_mock_request(),
            context=context,
            trace_id="trace-ws-alias",
            event_context=EventContext(
                request_id="req-123", trace_id="trace-ws-alias", model="fast"
            ),
        )

        payload = await _collect_stream_text(response)
        assert "Quantum computing is a rapidly evolving field." in payload
        assert '"model":"fast"' in payload
        assert '"model":"glm-5"' not in payload

    def test_parameter_override_service_preserves_user_facing_model(self) -> None:
        """apply() must carry the client-requested alias across the re-parse
        (fallback path)."""
        from llm_proxy.core.processing.stages.parameter_override import (
            ParameterOverrideService,
        )
        from llm_proxy.protocols.registry import get_protocol_serializer

        serializer = get_protocol_serializer("openai")
        service = ParameterOverrideService(serializer)
        request = _build_unified_request()
        request.model = "gpt-4o-mini"
        request.user_facing_model = "fast"
        raw = {
            "model": "fast",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        }
        _, new_request = service.apply(
            raw_data=raw,
            unified_request=request,
            parameter_overrides={"max_tokens": 100},
            provider_model_name="gpt-4o-mini",
            request_id="req-1",
        )
        assert new_request.user_facing_model == "fast"
        assert new_request.model == "gpt-4o-mini"

    @pytest.mark.asyncio
    async def test_setup_fallback_provider_preserves_user_facing_model(self) -> None:
        """setup_fallback_provider must keep the client-requested alias on
        the fallback request — both the in-place branch (no overrides) and
        the re-parsed branch (with overrides)."""
        from llm_proxy.core.processing.stages.fallback import setup_fallback_provider
        from llm_proxy.core.processing.stages.parameter_override import (
            ParameterOverrideService,
        )
        from llm_proxy.protocols.registry import get_protocol_serializer

        serializer = get_protocol_serializer("openai")
        service = ParameterOverrideService(serializer)
        context = RequestContext(
            orchestrator=MagicMock(),
            services=ServiceDependencies(adapter_factory=AsyncMock(return_value=MagicMock())),
        )
        req = _build_mock_request()
        raw = {
            "model": "fast",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        }

        for overrides in (None, {"max_tokens": 100}):
            selection = ProviderSelectionResult(
                provider_name="openai",
                provider_config=ProviderConfig(type="openai", api_key="test-key"),
                provider_model_name="gpt-4o-mini",
                priority=1,
                parameter_overrides=overrides,
            )
            unified_request = _build_unified_request()
            unified_request.model = "glm-5"
            unified_request.user_facing_model = "fast"
            _, new_request = await setup_fallback_provider(
                selection,
                req,
                unified_request,
                raw,
                context,
                service,
            )
            assert new_request.user_facing_model == "fast"
            assert new_request.model == "gpt-4o-mini"


@pytest.mark.asyncio
async def test_setup_fallback_provider_applies_overrides_to_pristine_body() -> None:
    """Regression: a failed provider's parameter overrides must not leak into
    the fallback attempt — overrides are applied to the pristine client body."""
    from llm_proxy.core.processing.stages.fallback import setup_fallback_provider
    from llm_proxy.core.processing.stages.parameter_override import (
        ParameterOverrideService,
    )
    from llm_proxy.protocols.registry import get_protocol_serializer

    serializer = get_protocol_serializer("openai")
    service = ParameterOverrideService(serializer)
    context = RequestContext(
        orchestrator=MagicMock(),
        services=ServiceDependencies(adapter_factory=AsyncMock(return_value=MagicMock())),
    )
    req = _build_mock_request()
    pristine_raw = {
        "model": "fast",
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0.2,
        "stream": True,
    }

    # The failed provider's attempt: its overrides raised temperature and
    # injected a provider-specific key.
    _failed_raw, failed_request = service.apply(
        raw_data=pristine_raw,
        unified_request=_build_unified_request(),
        parameter_overrides={"temperature": 1.0, "x_provider1_flag": True},
        provider_model_name="provider-1-model",
        request_id="req-1",
    )
    assert failed_request.params is not None
    assert failed_request.params.temperature == 1.0

    selection = ProviderSelectionResult(
        provider_name="provider-2",
        provider_config=ProviderConfig(type="openai", api_key="test-key"),
        provider_model_name="gpt-4o-mini",
        priority=2,
        parameter_overrides={"max_tokens": 64},
    )
    result = await setup_fallback_provider(
        selection, req, failed_request, pristine_raw, context, service
    )
    assert result is not None
    _, new_request = result

    # The fallback provider's own overrides apply...
    assert new_request.params is not None
    assert new_request.params.max_tokens == 64
    # ...the pristine client value survives (not the failed provider's 1.0)...
    assert new_request.params.temperature == 0.2
    # ...and the failed provider's injected key neither persists nor stays
    # exempt from field-policy stripping.
    assert "x_provider1_flag" not in (new_request.extra or {})
    assert new_request._override_injected_keys == {"max_tokens"}


@pytest.mark.asyncio
async def test_setup_fallback_provider_skips_provider_rejecting_stage_rerun() -> None:
    """When the per-provider stage re-run rejects the request (e.g. an
    unresolvable proxy-local previous_response_id on a non-native upstream),
    the selector advances to the next provider instead of aborting."""
    from llm_proxy.core.processing.stages.fallback import setup_fallback_provider
    from llm_proxy.core.processing.stages.parameter_override import (
        ParameterOverrideService,
    )
    from llm_proxy.protocols.registry import get_protocol_serializer

    serializer = get_protocol_serializer("openai")
    service = ParameterOverrideService(serializer)

    bad_selection = ProviderSelectionResult(
        provider_name="bad",
        provider_config=ProviderConfig(type="openai", api_key="test-key"),
        provider_model_name="gpt-4o-mini",
        priority=1,
        parameter_overrides=None,
    )
    good_selection = ProviderSelectionResult(
        provider_name="good",
        provider_config=ProviderConfig(type="openai", api_key="test-key"),
        provider_model_name="gpt-4o",
        priority=2,
        parameter_overrides=None,
    )
    orchestrator = MagicMock()
    orchestrator.select_next_provider.side_effect = [good_selection, None]

    bad_adapter = MagicMock()
    bad_adapter.provider_name = "bad"
    bad_adapter.close = AsyncMock()
    # Non-native upstream: cannot resolve a proxy-local previous_response_id.
    bad_adapter.is_native_responses_upstream = False
    good_adapter = MagicMock()
    good_adapter.provider_name = "good"
    good_adapter.close = AsyncMock()
    # Native Responses upstream: forwards the id server-side, no rejection.
    good_adapter.is_native_responses_upstream = True
    context = RequestContext(
        orchestrator=orchestrator,
        services=ServiceDependencies(
            adapter_factory=AsyncMock(side_effect=[bad_adapter, good_adapter])
        ),
    )
    req = _build_mock_request()
    # previous_response_id with no response store and a non-native upstream
    # makes PreviousResponseResolutionStage reject the request.
    raw = {
        "model": "fast",
        "messages": [{"role": "user", "content": "hi"}],
        "previous_response_id": "resp_proxy_local",
        "stream": True,
    }

    result = await setup_fallback_provider(
        bad_selection, req, _build_unified_request(), raw, context, service
    )

    assert result is not None
    adapter, new_request = result
    assert adapter is good_adapter
    assert new_request.model == "gpt-4o"


def test_merge_transformer_usage_sums_independent_calls() -> None:
    """Web-search continuation turns are independent billed upstream calls,
    so usage must be summed, not maxed.

    Built through the public terminal-state interface (capture verbs +
    ``merge_continuation_usage``); no private-field probes.
    """
    from llm_proxy.core.processing.web_search_streaming import merge_continuation_usage

    original = _TerminalFake()
    original.capture_usage(
        {
            "input_tokens": 100,
            "output_tokens": 20,
            "cache_read_input_tokens": 50,
        }
    )
    continuation = _TerminalFake()
    continuation.capture_stop_reason("end_turn")
    continuation.capture_usage(
        {
            "input_tokens": 150,
            "output_tokens": 30,
            "cache_read_input_tokens": 10,
        }
    )

    merge_continuation_usage(original, continuation)

    assert continuation._pending_usage == {
        "input_tokens": 250,
        "output_tokens": 50,
        "cache_read_input_tokens": 60,
    }
    # The continuation keeps its own stop_reason; the original has none.
    assert continuation._pending_stop_reason == "end_turn"
    assert original._pending_stop_reason is None


def test_merge_terminal_state_adopts_absent_stop_reason_and_usage() -> None:
    """The public merge verb: stop_reason adopted only when absent, usage
    summed when both sides have one."""
    original = _TerminalFake()
    original.capture_stop_reason("max_tokens")
    original.capture_usage({"input_tokens": 10, "output_tokens": 5})
    continuation = _TerminalFake()

    continuation.merge_terminal_state(original)

    assert continuation._pending_stop_reason == "max_tokens"
    assert continuation._pending_usage == {"input_tokens": 10, "output_tokens": 5}
    assert continuation._has_pending_usage is True
    # Merging again into an already-populated continuation keeps its own
    # stop_reason and sums usage.
    original.capture_usage({"input_tokens": 1, "output_tokens": 1})
    continuation.merge_terminal_state(original)
    assert continuation._pending_stop_reason == "max_tokens"
    assert continuation._pending_usage == {"input_tokens": 11, "output_tokens": 6}


class TestDisconnectIntervalGating:
    """The disconnect poll must run on chunk 1 and every interval-th chunk.

    Drives a fake of ``check_client_disconnected`` (the production primitive)
    rather than ``Request.is_disconnected``, which production never calls.
    """

    @pytest.mark.asyncio
    async def test_check_disconnect_gates_on_interval(self, monkeypatch) -> None:
        from llm_proxy.core.processing import stream_lifecycle
        from llm_proxy.streaming import handler as streaming_handler

        fake_check = AsyncMock(return_value=False)
        monkeypatch.setattr(streaming_handler, "check_client_disconnected", fake_check)

        req = _build_mock_request()

        # Chunk 1 is always checked; interval boundaries (10, 20) are checked;
        # other chunks are skipped.
        for chunk_count in (1, 2, 3, 9, 10, 11, 20, 21):
            result = await stream_lifecycle.check_client_disconnect(req, chunk_count, interval=10)
            assert result is False
        assert fake_check.await_count == 3, (
            f"expected checks on chunks 1, 10, 20, got {fake_check.await_count}"
        )

    @pytest.mark.asyncio
    async def test_check_disconnect_reports_without_signalling(self, monkeypatch) -> None:
        """The poll reports only; stopping the provider belongs to the verdict.

        Signalling the cancel token here would let a provider read loop break
        cleanly before ``StreamLifecycle`` decides whether the close cost the
        client output, forging the pump exhaustion that verdict reads.
        """
        from llm_proxy.core.processing import stream_lifecycle
        from llm_proxy.streaming import handler as streaming_handler

        fake_check = AsyncMock(return_value=True)
        monkeypatch.setattr(streaming_handler, "check_client_disconnected", fake_check)

        req = _build_mock_request()

        assert await stream_lifecycle.check_client_disconnect(req, 1, interval=10) is True
        assert fake_check.await_count == 1


def _sse_payloads(payload: str, event: str) -> list[dict]:
    """Parse the payloads of one named SSE event out of a rendered stream."""
    import json

    out = []
    for frame in payload.split("\n\n"):
        name = None
        data = None
        for line in frame.split("\n"):
            if line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:"):
                data = line[5:].strip()
        if name == event and data:
            out.append(json.loads(data))
    return out


class TestAnthropicConvertedStreamWire:
    """End-to-end wire shape of the converted Anthropic streaming tier."""

    @pytest.mark.asyncio
    async def test_converted_stream_mints_msg_id_and_reports_prompt_estimate(self) -> None:
        """``message_start`` carries a ``msg_`` id and a real prompt count.

        The proxy mints the stream id itself, so it uses the client protocol's
        prefix; and because the upstream's prompt count only lands in the
        terminal ``message_delta``, the protocol's own estimate fills
        ``message_start.usage`` instead of a zero.
        """

        async def _provider_stream():
            yield {
                "id": "chatcmpl-x",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "glm-5",
                "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": None}],
            }
            yield {
                "id": "chatcmpl-x",
                "object": "chat.completion.chunk",
                "created": 2,
                "model": "glm-5",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 7,
                    "total_tokens": 127,
                    "prompt_tokens_details": {"cached_tokens": 20},
                    "completion_tokens_details": {"reasoning_tokens": 3},
                },
            }

        adapter = MagicMock()
        adapter.supports_native_streaming = MagicMock(return_value=False)
        adapter.provider_name = "openai-compatible"
        adapter.stream_chat_completion = AsyncMock(return_value=_provider_stream())

        orchestrator = MagicMock()
        orchestrator.should_retry.return_value = False
        orchestrator.select_next_provider.return_value = None
        orchestrator.needs_role_transform.return_value = False
        orchestrator.exhausted = False

        context = RequestContext(
            orchestrator=orchestrator,
            services=ServiceDependencies(adapter_factory=AsyncMock(return_value=adapter)),
            protocol_name="anthropic",
        )

        raw_request_data = {
            "model": "glm-5",
            "max_tokens": 64,
            "stream": True,
            "system": "You are terse.",
            "messages": [{"role": "user", "content": "hello there"}],
        }
        processor = UnifiedProcessor(protocol_endpoint=anthropic_protocol)
        streaming_marker = StreamingResponseMarker(_build_unified_request(), adapter)
        response = await processor._streaming_processor.process(
            streaming_marker=streaming_marker,
            raw_request_data=raw_request_data,
            req=_build_mock_request(),
            context=context,
            trace_id="trace-converted-anthropic",
        )

        payload = await _collect_stream_text(response)

        start = _sse_payloads(payload, "message_start")[0]["message"]
        assert start["id"].startswith("msg_")
        assert start["usage"]["input_tokens"] == anthropic_protocol.estimate_input_tokens(
            raw_request_data
        )
        assert start["usage"]["input_tokens"] > 0

        # Official MessageDeltaUsage shape: no OpenAI-dialect members.
        delta_usage = _sse_payloads(payload, "message_delta")[-1]["usage"]
        assert set(delta_usage) <= {
            "input_tokens",
            "output_tokens",
            "cache_creation_input_tokens",
            "cache_read_input_tokens",
            "output_tokens_details",
            "server_tool_use",
        }
        assert delta_usage["cache_read_input_tokens"] == 20
        assert delta_usage["input_tokens"] == 100
