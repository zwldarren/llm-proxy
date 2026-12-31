"""Standalone tests for the web-search continuation loop.

The continuation subsystem lives behind WebSearchStreamProcessor's interface;
these tests cross exactly that seam with minimal fakes — no StreamingProcessor,
no protocol endpoint, no SSE plumbing.
"""

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from llm_proxy.core.processing.web_search_streaming import (
    ContinuationState,
    WebSearchStreamProcessor,
)
from llm_proxy.models import (
    ConversationContext,
    InternalRequest,
    InternalResponse,
    Message,
    ServerToolUseBlock,
    TextBlock,
    ToolUseBlock,
    Usage,
)
from llm_proxy.web_search.counter import SearchCounter


class _FakeTransformer:
    """Minimal transformer satisfying the continuation seam's contract.

    Implements the public block-cursor interface with Anthropic semantics
    (``block_cursor()`` is the next free block index; emitted result blocks
    don't advance it); ``created`` records every instance (original +
    continuations) for index assertions.
    """

    created: list = []

    #: The seam's capability declaration: this fake stands in for a protocol
    #: transformer that carries web-search continuations.
    supports_web_search_continuation = True

    def __init__(self, request_id: str = "resp-1", start_index: int = 0, **_kwargs: Any):
        self.response_id = request_id
        self.start_index = start_index
        self._output: list[Any] = []
        self._current_block_index = start_index
        self.result_indices: list[int] = []
        # Transformers whose usage record was folded into this one (the
        # web-search continuation's independent billed calls).
        self.absorbed: list[Any] = []
        _FakeTransformer.created.append(self)

    @classmethod
    def continuation(cls, **kwargs: Any) -> _FakeTransformer:
        return cls(**kwargs)

    def block_cursor(self) -> int:
        return self._current_block_index

    def continuation_start_index(self, result_count: int, fallback: int) -> int:
        return self._current_block_index + result_count

    def get_accumulated_output(self) -> list[Any]:
        return self._output

    def supersede(self, index: int, block: Any) -> None:
        # The seam's substitution verb (ADR-0031): this fake owns its list.
        self._output[index] = block

    def absorb_usage_record(self, other: Any) -> None:
        self.absorbed.append(other)

    def transform(self, chunk: Any) -> str | None:
        # A content chunk: append text and emit one frame.
        delta = chunk["choices"][0]["delta"]
        if delta.get("content"):
            self._output.append(TextBlock(text=delta["content"]))
            self._current_block_index += 1
        for tc in delta.get("tool_calls") or []:
            self._output.append(ToolUseBlock(id=tc["id"], name=tc["function"]["name"], input={}))
            self._current_block_index += 1
        return "data: {}\n\n"

    def web_search_result_block(self, index: int, *_args: Any, **_kwargs: Any) -> str:
        self.result_indices.append(index)
        return "event: content_block_start\ndata: {}\n\n"

    def usage_delta(self, usage: dict[str, Any]) -> str:  # noqa: ARG002
        """Declared for the seam; this fake's tests do not assert usage frames."""
        return ""

    def adopt_continuation_state(self, previous: Any) -> None:  # noqa: ARG002
        """Declared for the seam; this fake tracks no cross-hop state."""


def _fake_interceptor() -> MagicMock:
    result_block = MagicMock()
    result_block.is_error = False
    result_block.content = "search results text"

    exec_result = MagicMock()
    exec_result.result_block = result_block
    exec_result.web_search_count = 1

    interceptor = MagicMock()
    interceptor.execute_search = AsyncMock(return_value=exec_result)
    interceptor.decode_search_results = MagicMock(return_value="decoded results")
    return interceptor


def _fake_adapter() -> MagicMock:
    async def _stream(_request: Any, cancel_token: Any = None):
        yield {"choices": [{"delta": {"content": "final answer"}}]}

    adapter = MagicMock()
    adapter.stream_chat_completion = AsyncMock(
        side_effect=lambda req, cancel_token=None: _stream(req)
    )
    return adapter


def _request() -> InternalRequest:
    return InternalRequest(
        model="glm-5",
        conversation=ConversationContext(
            messages=[Message(role="user", content=[TextBlock(text="hi")])]
        ),
        stream=True,
    )


@pytest.mark.asyncio
async def test_generate_continuation_runs_one_round_and_carries_state() -> None:
    processor = WebSearchStreamProcessor()
    transformer = _FakeTransformer()
    transformer._output.append(ToolUseBlock(id="tu_1", name="web_search", input={"query": "news"}))
    transformer._current_block_index = 1
    state = ContinuationState(transformer=transformer, stream_request=_request())

    tracing = MagicMock()
    tracing.on_stream_chunk = AsyncMock()
    adapter = _fake_adapter()

    chunks = [
        chunk
        async for chunk in processor.generate_continuation(
            state,
            web_search_interceptor=_fake_interceptor(),
            web_search_tool_config=None,
            current_adapter=adapter,
            tracing_registry=tracing,
            event_context=None,
            cancel_token=None,
        )
    ]

    # One web-search event frame + one continuation content frame.
    assert len(chunks) == 2
    # State carried back: one continuation round, swapped transformer and request.
    assert state.depth == 1
    assert state.transformer is not transformer
    assert state.stream_request is not None
    # The continuation request carries the assistant tool call + tool result.
    adapter_request = adapter.stream_chat_completion.call_args.args[0]
    roles = [m.role for m in adapter_request.conversation.messages]
    assert roles == ["user", "assistant", "tool"]


@pytest.mark.asyncio
async def test_generate_continuation_no_search_blocks_is_noop() -> None:
    processor = WebSearchStreamProcessor()
    transformer = _FakeTransformer()
    transformer._output.append(TextBlock(text="plain answer, no tools"))
    state = ContinuationState(transformer=transformer, stream_request=_request())

    tracing = MagicMock()
    tracing.on_stream_chunk = AsyncMock()
    adapter = _fake_adapter()

    chunks = [
        chunk
        async for chunk in processor.generate_continuation(
            state,
            web_search_interceptor=_fake_interceptor(),
            web_search_tool_config=None,
            current_adapter=adapter,
            tracing_registry=tracing,
            event_context=None,
            cancel_token=None,
        )
    ]

    assert chunks == []
    assert state.depth == 0
    assert state.transformer is transformer
    adapter.stream_chat_completion.assert_not_called()


@pytest.mark.asyncio
async def test_generate_continuation_multi_turn_keeps_absolute_indices() -> None:
    """Multi-turn web search must keep content-block/item indices absolute.

    Each continuation transformer starts with an empty accumulated output, so
    ``len(accumulated)`` is relative to its own start index. The start index
    of each new continuation — and the indices of the web-search result
    blocks — must be derived from the transformer's absolute cursor,
    otherwise later turns collide with earlier turns' block indices in the
    SSE stream.
    """
    _FakeTransformer.created.clear()
    processor = WebSearchStreamProcessor()
    transformer = _FakeTransformer()
    transformer._output.append(ToolUseBlock(id="tu_1", name="web_search", input={"query": "news"}))
    transformer._current_block_index = 1
    state = ContinuationState(transformer=transformer, stream_request=_request())

    tracing = MagicMock()
    tracing.on_stream_chunk = AsyncMock()

    streams = [
        # First continuation: text, then another web_search call.
        [
            {"choices": [{"delta": {"content": "here is what I found"}}]},
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "id": "tu_2",
                                    "function": {"name": "web_search", "arguments": ""},
                                }
                            ]
                        }
                    }
                ]
            },
        ],
        # Second continuation: final text only.
        [{"choices": [{"delta": {"content": "final answer"}}]}],
    ]

    async def _stream(_request: Any, cancel_token: Any = None):
        for chunk in streams.pop(0):
            yield chunk

    adapter = MagicMock()
    adapter.stream_chat_completion = AsyncMock(side_effect=_stream)

    chunks = [
        chunk
        async for chunk in processor.generate_continuation(
            state,
            web_search_interceptor=_fake_interceptor(),
            web_search_tool_config=None,
            current_adapter=adapter,
            tracing_registry=tracing,
            event_context=None,
            cancel_token=None,
        )
    ]

    # 1 ws-result frame (turn 1) + 2 frames (cont 1) + 1 ws-result frame
    # (cont 1) + 1 frame (cont 2).
    assert len(chunks) == 5
    assert state.depth == 2
    created = _FakeTransformer.created
    # Absolute start indices: turn 1 output (1 block) + 1 ws result = 2;
    # turn 2 output (2 blocks) + 1 ws result = 5.
    assert [t.start_index for t in created] == [0, 2, 5]
    # Turn 2's web-search result block lands after turn 2's own blocks
    # (absolute index 4), not at a relative index that collides with turn 1's
    # result block (index 1).
    assert created[1].result_indices == [4]
    assert created[2].result_indices == []


@pytest.mark.asyncio
async def test_generate_continuation_absorbs_every_hop_into_the_billing_transformer() -> None:
    """Each continuation hop's canonical record is folded into the transformer
    the lifecycle reads for usage.

    The hop transformers are discarded as the loop advances, and the client's
    usage block (the summed pending dict) is not what billing reads. Without
    the absorb, a continued turn was billed for its first call only.
    """
    _FakeTransformer.created.clear()
    processor = WebSearchStreamProcessor()
    transformer = _FakeTransformer()
    transformer._output.append(ToolUseBlock(id="tu_1", name="web_search", input={"query": "news"}))
    transformer._current_block_index = 1
    state = ContinuationState(transformer=transformer, stream_request=_request())

    streams = [
        [
            {"choices": [{"delta": {"content": "here is what I found"}}]},
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "id": "tu_2",
                                    "function": {"name": "web_search", "arguments": ""},
                                }
                            ]
                        }
                    }
                ]
            },
        ],
        [{"choices": [{"delta": {"content": "final answer"}}]}],
    ]

    async def _stream(_request: Any, cancel_token: Any = None):
        for chunk in streams.pop(0):
            yield chunk

    adapter = MagicMock()
    adapter.stream_chat_completion = AsyncMock(side_effect=_stream)
    tracing = MagicMock()
    tracing.on_stream_chunk = AsyncMock()

    _ = [
        chunk
        async for chunk in processor.generate_continuation(
            state,
            web_search_interceptor=_fake_interceptor(),
            web_search_tool_config=None,
            current_adapter=adapter,
            tracing_registry=tracing,
            event_context=None,
            cancel_token=None,
        )
    ]

    assert state.depth == 2
    # Both hops were folded into the transformer the caller keeps reading; no
    # hop's record is lost with its discarded transformer.
    assert transformer.absorbed == _FakeTransformer.created[1:]


def test_build_continuation_request_relaxes_required_tool_choice_and_can_drop_search_tool() -> None:
    """A forced tool_choice would keep the continuation on web_search; the
    final closure hop also drops the search tool itself."""
    from llm_proxy.models.tools import FunctionTool, ToolChoice

    processor = WebSearchStreamProcessor()
    request = InternalRequest(
        model="glm-5",
        conversation=ConversationContext(
            messages=[Message(role="user", content=[TextBlock(text="hi")])]
        ),
        tools=[
            FunctionTool(name="web_search", parameters={}),
            FunctionTool(name="other", parameters={}),
        ],
        tool_choice=ToolChoice(mode="required"),
        stream=True,
    )

    continuation = processor.build_continuation_request(request, [], [], _fake_interceptor())
    assert isinstance(continuation.tool_choice, ToolChoice)
    assert continuation.tool_choice.mode == "auto"
    assert any(getattr(tool, "name", None) == "web_search" for tool in continuation.tools or [])

    closure = processor.build_continuation_request(
        request, [], [], _fake_interceptor(), include_web_search_tool=False
    )
    assert [tool.name for tool in closure.tools or []] == ["other"]

    # With search results present on the closure hop, a wrap-up instruction
    # prevents models from emitting another web_search call after tools drop.
    fake_result = SimpleNamespace(
        result_block=SimpleNamespace(is_error=False, content=[{"url": "https://example.com"}])
    )
    closure_with_results = processor.build_continuation_request(
        request,
        [],
        [(ServerToolUseBlock(id="ws_1", name="web_search", input={"query": "q"}), fake_result)],
        _fake_interceptor(),
        include_web_search_tool=False,
    )
    last_msg = closure_with_results.conversation.messages[-1]
    assert last_msg.role == "user"
    assert "web search limit" in last_msg.content[0].text.lower()


@pytest.mark.asyncio
async def test_generate_continuation_caps_depth_with_searchless_final_answer() -> None:
    """At MAX_CONTINUATION_DEPTH a still-searching model gets one final hop
    without the search tool, so the stream terminates with an answer."""
    from llm_proxy.core.processing.web_search_streaming import MAX_CONTINUATION_DEPTH
    from llm_proxy.models.tools import FunctionTool, ToolChoice

    _FakeTransformer.created.clear()
    processor = WebSearchStreamProcessor()
    transformer = _FakeTransformer()
    transformer._output.append(ToolUseBlock(id="tu_1", name="web_search", input={"query": "news"}))
    transformer._current_block_index = 1
    request = InternalRequest(
        model="glm-5",
        conversation=ConversationContext(
            messages=[Message(role="user", content=[TextBlock(text="news")])]
        ),
        tools=[FunctionTool(name="web_search", parameters={})],
        tool_choice=ToolChoice(mode="required"),
        stream=True,
    )
    state = ContinuationState(transformer=transformer, stream_request=request)

    calls = 0

    async def _stream(_request: Any, cancel_token: Any = None):
        nonlocal calls
        calls += 1
        if calls <= MAX_CONTINUATION_DEPTH:
            yield {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "id": f"tu_{calls + 1}",
                                    "function": {"name": "web_search", "arguments": ""},
                                }
                            ]
                        }
                    }
                ]
            }
        else:
            yield {"choices": [{"delta": {"content": "final answer"}}]}

    adapter = MagicMock()
    adapter.stream_chat_completion = AsyncMock(side_effect=_stream)
    tracing = MagicMock()
    tracing.on_stream_chunk = AsyncMock()

    _ = [
        chunk
        async for chunk in processor.generate_continuation(
            state,
            web_search_interceptor=_fake_interceptor(),
            web_search_tool_config=None,
            current_adapter=adapter,
            tracing_registry=tracing,
            event_context=None,
            cancel_token=None,
        )
    ]

    # MAX_CONTINUATION_DEPTH search hops plus the searchless closure hop.
    assert calls == MAX_CONTINUATION_DEPTH + 1
    assert state.depth == MAX_CONTINUATION_DEPTH + 1
    requests = [call.args[0] for call in adapter.stream_chat_completion.call_args_list]
    assert any(getattr(tool, "name", None) == "web_search" for tool in requests[0].tools or [])
    assert requests[-1].tools is None
    assert requests[0].tool_choice.mode == "auto"
    assert state.transformer.get_accumulated_output() == [TextBlock(text="final answer")]


# ── Non-streaming continuation (RetryExecutor._continue_web_search) ──────


def _make_retry_executor() -> Any:
    """Build a RetryExecutor with a mocked parameter-override service."""
    from llm_proxy.core.processing.stages.parameter_override import (
        ParameterOverrideService,
    )
    from llm_proxy.core.processing.stages.request_execution import RetryExecutor

    service = ParameterOverrideService(serializer=MagicMock())
    return RetryExecutor(param_override_service=service)


def _make_state() -> Any:
    from llm_proxy.observability.event_context import EventContext

    state = MagicMock()
    state.trace_id = "trace-1"
    state.event_context = EventContext(
        request_id="req-1", trace_id="trace-1", model="gemini-3.1-flash-lite"
    )
    return state


def _make_context(interceptor: Any) -> Any:
    context = MagicMock()
    context.web_search_interceptor = interceptor
    context.web_search_tool_config = None
    return context


def _make_interceptor() -> Any:
    """Interceptor whose first injection returns one search pair and whose
    follow-up injection returns none."""
    result_block = MagicMock()
    result_block.is_error = False
    result_block.content = "search results text"

    exec_result = MagicMock()
    exec_result.result_block = result_block
    exec_result.web_search_count = 1

    interceptor = MagicMock()
    interceptor.decode_search_results = MagicMock(return_value="decoded results")

    async def _inject(response: Any, **kwargs: Any) -> Any:
        if response.output and any(isinstance(b, ServerToolUseBlock) for b in response.output):
            # First round: the model called web_search; return the pair.
            return response, [(response.output[0], exec_result)]
        # Follow-up rounds: no more web_search calls.
        return response, []

    interceptor.inject_results_into_response = AsyncMock(side_effect=_inject)
    return interceptor


def _make_adapter(final_text: str = "The capital of France is Paris.") -> Any:
    async def _chat(request: Any) -> Any:
        return InternalResponse(
            id="resp_cont",
            model=request.model,
            output=[TextBlock(text=final_text)],
            usage=Usage(input_tokens=100, output_tokens=10, total_tokens=110),
        )

    adapter = MagicMock()
    adapter.chat_completion = AsyncMock(side_effect=_chat)
    return adapter


@pytest.mark.asyncio
async def test_continue_web_search_replaces_raw_blocks_with_final_answer() -> None:
    """Non-streaming web search must re-call the provider with the injected
    results and return the model's final answer instead of the raw
    server_tool_use/web_search_result blocks."""

    executor = _make_retry_executor()
    interceptor = _make_interceptor()
    adapter = _make_adapter()
    state = _make_state()
    context = _make_context(interceptor)

    original = InternalRequest(
        model="gemini-3.1-flash-lite",
        conversation=ConversationContext(
            messages=[Message(role="user", content=[TextBlock(text="Search for X")])]
        ),
    )
    response = InternalResponse(
        id="resp_1",
        model="gemini-3.1-flash-lite",
        output=[ServerToolUseBlock(id="call_1", name="web_search", input={"query": "X"})],
        usage=Usage(input_tokens=50, output_tokens=5, total_tokens=55),
    )

    # The caller (RetryExecutor.execute) records the first round's count
    # before handing off to the continuation loop.
    state.event_context.web_search_requests = 1

    result = await executor._continue_web_search(
        response=response,
        search_results=[(response.output[0], MagicMock())],
        original_request=original,
        adapter=adapter,
        context=context,
        state=state,
        counter=SearchCounter(),
    )

    # The final response is the continuation's answer, not the raw blocks.
    assert result.output == [TextBlock(text="The capital of France is Paris.")]
    # The continuation request carried the assistant tool call + tool result.
    cont_request = adapter.chat_completion.call_args.args[0]
    roles = [m.role for m in cont_request.conversation.messages]
    assert roles == ["user", "assistant", "tool"]
    # Usage from both upstream calls is summed.
    assert result.usage is not None
    assert result.usage.input_tokens == 150
    assert result.usage.output_tokens == 15
    assert result.usage.total_tokens == 165
    # Web search count is reported on the final response.
    assert result.provider_info["server_tool_use"]["web_search_requests"] == 1
    assert state.event_context.web_search_requests == 1


@pytest.mark.asyncio
async def test_continue_web_search_caps_depth_with_searchless_final_answer() -> None:
    """Non-streaming continuation stops at the cap with one searchless answer call."""
    from llm_proxy.core.processing.web_search_streaming import MAX_CONTINUATION_DEPTH
    from llm_proxy.models.tools import FunctionTool, ToolChoice

    executor = _make_retry_executor()
    interceptor = _make_interceptor()
    state = _make_state()
    context = _make_context(interceptor)
    original = InternalRequest(
        model="glm-5",
        conversation=ConversationContext(
            messages=[Message(role="user", content=[TextBlock(text="Search for X")])]
        ),
        tools=[FunctionTool(name="web_search", parameters={})],
        tool_choice=ToolChoice(mode="required"),
    )

    calls = 0

    async def _chat(request: Any) -> Any:
        nonlocal calls
        calls += 1
        if request.tools is None:
            return InternalResponse(
                id="final",
                model=request.model,
                output=[TextBlock(text="final answer")],
                usage=Usage(input_tokens=100, output_tokens=10, total_tokens=110),
            )
        return InternalResponse(
            id=f"resp_{calls}",
            model=request.model,
            output=[ServerToolUseBlock(id="call_1", name="web_search", input={"query": "X"})],
            usage=Usage(input_tokens=100, output_tokens=10, total_tokens=110),
        )

    adapter = MagicMock()
    adapter.chat_completion = AsyncMock(side_effect=_chat)
    response = InternalResponse(
        id="resp_0",
        model="glm-5",
        output=[ServerToolUseBlock(id="call_0", name="web_search", input={"query": "X"})],
        usage=Usage(input_tokens=50, output_tokens=5, total_tokens=55),
    )

    result = await executor._continue_web_search(
        response=response,
        search_results=[(response.output[0], MagicMock())],
        original_request=original,
        adapter=adapter,
        context=context,
        state=state,
        counter=SearchCounter(),
    )

    assert result.output == [TextBlock(text="final answer")]
    assert calls == MAX_CONTINUATION_DEPTH + 1
    assert adapter.chat_completion.call_args.args[0].tools is None
    assert adapter.chat_completion.call_args.args[0].tool_choice.mode == "auto"
    assert result.usage is not None
    assert result.usage.input_tokens == 50 + calls * 100


@pytest.mark.asyncio
async def test_continue_web_search_noop_without_search_results() -> None:
    """No continuation when the model produced a plain answer."""

    executor = _make_retry_executor()
    interceptor = _make_interceptor()
    adapter = _make_adapter()
    state = _make_state()
    context = _make_context(interceptor)

    original = InternalRequest(
        model="gemini-3.1-flash-lite",
        conversation=ConversationContext(
            messages=[Message(role="user", content=[TextBlock(text="hi")])]
        ),
    )
    response = InternalResponse(
        id="resp_1",
        model="gemini-3.1-flash-lite",
        output=[TextBlock(text="plain answer")],
        usage=Usage(input_tokens=10, output_tokens=5, total_tokens=15),
    )

    result = await executor._continue_web_search(
        response=response,
        search_results=[],
        original_request=original,
        adapter=adapter,
        context=context,
        state=state,
        counter=SearchCounter(),
    )

    assert result is response
    adapter.chat_completion.assert_not_called()


@pytest.mark.asyncio
async def test_generate_continuation_enforces_max_uses_across_hops() -> None:
    """``max_uses`` limits total searches across all continuation hops, not per hop."""
    from llm_proxy.web_search.interceptor import WebSearchInterceptor
    from llm_proxy.web_search.provider import SearchResult, WebSearchResponse, WebSearchToolConfig

    class _CountingProvider:
        name = "deepseek"

        def __init__(self) -> None:
            self.queries: list[str] = []

        async def search(self, query: str, config: WebSearchToolConfig | None = None, **kwargs):
            self.queries.append(query)
            return WebSearchResponse(
                results=[SearchResult(url="https://example.com", title="Ex", snippet="s")],
                search_id="ws_1",
            )

        async def close(self) -> None:
            pass

    provider = _CountingProvider()
    interceptor = WebSearchInterceptor(provider)  # type: ignore[arg-type]
    processor = WebSearchStreamProcessor()
    transformer = _FakeTransformer()
    transformer._output.append(ToolUseBlock(id="tu_1", name="web_search", input={"query": "q1"}))
    transformer._current_block_index = 1
    state = ContinuationState(transformer=transformer, stream_request=_request())

    streams = [
        [
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "id": "tu_2",
                                    "function": {
                                        "name": "web_search",
                                        "arguments": '{"query":"q2"}',
                                    },
                                }
                            ]
                        }
                    }
                ]
            }
        ],
        [{"choices": [{"delta": {"content": "done"}}]}],
    ]

    # Fake transformer reads arguments from tool_call dict; patch transform to capture query.
    orig_transform = _FakeTransformer.transform

    def _transform_with_args(self_t, chunk):
        delta = chunk["choices"][0]["delta"]
        for tc in delta.get("tool_calls") or []:
            import orjson

            raw_args = tc["function"].get("arguments")
            args = orjson.loads(raw_args) if raw_args else {}
            self_t._output.append(
                ToolUseBlock(id=tc["id"], name=tc["function"]["name"], input=args)
            )
            self_t._current_block_index += 1
            return "data: {}\n\n"
        return orig_transform(self_t, chunk)

    async def _stream(_request: Any, cancel_token: Any = None):
        for chunk in streams.pop(0):
            yield chunk

    adapter = MagicMock()
    adapter.stream_chat_completion = AsyncMock(side_effect=_stream)
    tracing = MagicMock()
    tracing.on_stream_chunk = AsyncMock()

    from unittest.mock import patch

    with patch.object(_FakeTransformer, "transform", _transform_with_args):
        _ = [
            chunk
            async for chunk in processor.generate_continuation(
                state,
                web_search_interceptor=interceptor,
                web_search_tool_config=WebSearchToolConfig(max_uses=1),
                current_adapter=adapter,
                tracing_registry=tracing,
                event_context=None,
                cancel_token=None,
            )
        ]

    # Second hop's search hit max_uses=1 and did not call provider.search again.
    assert provider.queries == ["q1"]


@pytest.mark.asyncio
async def test_web_search_interception_preserves_thought_signature_metadata() -> None:
    """XCU-04: superseding a Gemini web_search call keeps its signature and origin."""
    processor = WebSearchStreamProcessor()
    transformer = _FakeTransformer()
    transformer._output.append(
        ToolUseBlock(
            id="tu_sig",
            name="web_search",
            input={"query": "news"},
            extra={"thought_signature": "SIG_GEMINI_REAL_123"},
            thought_signature_origin="gemini",
        )
    )
    transformer._current_block_index = 1
    interceptor = _fake_interceptor()

    events, results, count = await processor.process_streaming_web_search(
        transformer, interceptor, None
    )

    assert events
    assert count == 1
    superseded = transformer.get_accumulated_output()[0]
    assert isinstance(superseded, ServerToolUseBlock)
    assert superseded.extra == {"thought_signature": "SIG_GEMINI_REAL_123"}
    assert superseded.thought_signature_origin == "gemini"

    continuation = WebSearchStreamProcessor.build_continuation_request(
        _request(), transformer.get_accumulated_output(), results, interceptor
    )
    assistant = continuation.conversation.messages[-2]
    assert assistant.role == "assistant"
    tool_use = assistant.content[0]
    assert tool_use.extra == {"thought_signature": "SIG_GEMINI_REAL_123"}
    assert tool_use.thought_signature_origin == "gemini"
