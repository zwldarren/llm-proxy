"""Web search continuation subsystem for streaming responses.

Detects web search tool calls in a stream, executes the searches, emits the
result SSE events, and builds the follow-up requests of a multi-turn search
(ADR-0007).
"""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any

from llm_proxy.core.adapter import BaseAdapter
from llm_proxy.core.context import RequestUserContext
from llm_proxy.core.utils import quiet_aclose, server_tool_id
from llm_proxy.models import (
    InternalRequest,
    Message,
    RedactedThinkingBlock,
    ServerToolUseBlock,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from llm_proxy.models.conversation import ConversationContext
from llm_proxy.observability.event_context import EventContext
from llm_proxy.observability.logger import get_logger
from llm_proxy.web_search.counter import SearchCounter

logger = get_logger(__name__)

MAX_CONTINUATION_DEPTH = 5


def _normalize_tool_name(name: str) -> str:
    """Normalize a tool name for case/separator-insensitive comparison."""
    return name.lower().replace("_", "").replace("-", "")


def _absolute_block_cursor(transformer: Any) -> int | None:
    """The transformer's absolute block/item cursor, or None when it has none.

    Reads the public ``block_cursor()`` verb; per-protocol cursor position
    semantics are resolved by ``continuation_start_index`` (ADR-0007). Fakes
    without the verb report no cursor.
    """
    getter = getattr(transformer, "block_cursor", None)
    if callable(getter):
        return getter()
    return None


def _is_web_search_tool(tool: Any) -> bool:
    """Whether a declared tool definition is the proxy-intercepted web search tool."""
    from llm_proxy.models.tools.core import is_web_search_tool_name, is_web_search_tool_type

    if isinstance(tool, dict):
        if is_web_search_tool_type(tool.get("type")):
            return True
        function = tool.get("function")
        name = tool.get("name") or (function.get("name") if isinstance(function, dict) else None)
        return is_web_search_tool_name(name)
    if is_web_search_tool_type(getattr(tool, "type", None)):
        return True
    return is_web_search_tool_name(getattr(tool, "name", None))


def _relax_web_search_tool_choice(tool_choice: Any, *, had_web_search: bool) -> Any:
    """Relax a tool choice that would force the model to call web_search again.

    After the results are injected the continuation turn must be able to answer.
    A ``required``/``any`` choice would keep the model on the search tool
    forever, and a choice naming web search would pin it.
    """
    from llm_proxy.models.tools.core import (
        ToolChoice,
        ToolChoiceCustom,
        ToolChoiceFunction,
        ToolChoiceHosted,
        ToolChoiceNamed,
        is_web_search_tool_name,
        is_web_search_tool_type,
    )

    if tool_choice is None:
        return None
    if isinstance(tool_choice, ToolChoice):
        if (had_web_search and tool_choice.mode in ("required", "any")) or is_web_search_tool_name(
            tool_choice.name
        ):
            return ToolChoice(
                mode="auto",
                disable_parallel_tool_use=tool_choice.disable_parallel_tool_use,
            )
        return tool_choice
    if isinstance(tool_choice, (ToolChoiceFunction, ToolChoiceCustom, ToolChoiceNamed)):
        if is_web_search_tool_name(tool_choice.name):
            return ToolChoice(mode="auto")
        return tool_choice
    if isinstance(tool_choice, ToolChoiceHosted) and (
        is_web_search_tool_type(tool_choice.type) or is_web_search_tool_name(tool_choice.name)
    ):
        return ToolChoice(mode="auto")
    return tool_choice


class WebSearchStreamProcessor:
    """Result processing, continuation request building, and the continuation loop."""

    async def process_streaming_web_search(
        self,
        transformer: Any,
        web_search_interceptor: Any,
        web_search_tool_config: Any,
        user: RequestUserContext | None = None,
        counter: SearchCounter | None = None,
    ) -> tuple[str | None, list[tuple[ServerToolUseBlock, Any]], int]:
        """Execute the web search calls found in the transformer's accumulated output.

        Emits only ``web_search_tool_result`` blocks and the ``message_delta``
        usage: the provider stream's own tool_use blocks already serve as the
        tool-call indicator. A transformer that does not declare
        ``supports_web_search_continuation`` cannot be continued, so no search
        runs at all.

        *user* carries the request identity by argument because this runs in the
        response task, not the pipeline task, so request ContextVars do not
        reach it (see the Langfuse handler's ``_RequestState``).
        """
        accumulated_output = transformer.get_accumulated_output()
        if not accumulated_output:
            return None, [], 0

        web_search_blocks: list[tuple[int, ToolUseBlock | ServerToolUseBlock]] = []
        for idx, block in enumerate(accumulated_output):
            is_ws = isinstance(block, (ToolUseBlock, ServerToolUseBlock))
            if is_ws and _normalize_tool_name(block.name) == "websearch":
                web_search_blocks.append((idx, block))

        if not web_search_blocks:
            return None, [], 0

        if not getattr(transformer, "supports_web_search_continuation", False):
            logger.warning(
                f"Streaming web search not supported for transformer {type(transformer).__name__}"
            )
            return None, [], 0

        # Result blocks are emitted at explicit content-block/item indices.
        # ``len(accumulated_output)`` is only absolute for the original
        # transformer: a continuation starts empty, so its length is relative.
        # Starting from the cursor keeps indices collision-free across turns.
        block_cursor = _absolute_block_cursor(transformer)
        current_index = block_cursor if block_cursor is not None else len(accumulated_output)
        total_search_count = 0
        events = []
        search_results: list[tuple[ServerToolUseBlock, Any]] = []
        if counter is None:
            counter = SearchCounter()

        for idx, tool_use in web_search_blocks:
            server_tool_use = ServerToolUseBlock(
                id=server_tool_id(tool_use.id),
                name=tool_use.name,
                input=tool_use.input,
                extra=dict(tool_use.extra),
                thought_signature_origin=tool_use.thought_signature_origin,
            )

            result = await web_search_interceptor.execute_search(
                server_tool_use,
                web_search_tool_config,
                counter=counter,
                user=user,
            )

            query = tool_use.input.get("query", "") if isinstance(tool_use.input, dict) else ""

            if result.result_block.is_error:
                # Pass the interceptor's error payload through untouched: the
                # protocol transformers own its wire shape.
                events.append(
                    transformer.web_search_result_block(
                        current_index,
                        server_tool_use.id,
                        [result.result_block.content],
                        is_error=True,
                        query=query,
                        error_message=result.error_message,
                    )
                )
            else:
                events.append(
                    transformer.web_search_result_block(
                        current_index,
                        server_tool_use.id,
                        result.result_block.content,
                        is_error=False,
                        query=query,
                    )
                )
                total_search_count += result.web_search_count
            current_index += 1

            if isinstance(accumulated_output[idx], ToolUseBlock):
                # The substitution goes through the typed ``supersede`` verb so
                # the reassembled log body sees the ServerToolUseBlock too
                # (ADR-0031).
                transformer.supersede(idx, server_tool_use)

            search_results.append((server_tool_use, result))

        if total_search_count > 0:
            usage = {
                "output_tokens": 0,
                "server_tool_use": {"web_search_requests": total_search_count},
            }
            events.append(transformer.usage_delta(usage))

        return (
            "".join(events) if events else None,
            search_results,
            total_search_count,
        )

    @staticmethod
    def build_continuation_request(
        original_request: InternalRequest,
        accumulated_output: list[Any],
        search_results: list[tuple[ServerToolUseBlock, Any]],
        web_search_interceptor: Any,
        *,
        stream: bool = True,
        include_web_search_tool: bool = True,
    ) -> InternalRequest:
        """Build the follow-up request carrying the searches and their results.

        *stream* is False on the non-streaming path, where the follow-up call
        must return a complete response (ADR-0007). ``include_web_search_tool``
        False drops the search tool for the final answer-only hop after the
        continuation cap.
        """
        new_messages = list(original_request.conversation.messages)

        # Only web_search calls: other tool calls belong to the client and have
        # no tool results here, which strict providers (e.g. DeepSeek) reject.
        assistant_content: list[Any] = []
        for block in accumulated_output:
            if isinstance(block, (TextBlock, ThinkingBlock, RedactedThinkingBlock)):
                # The reasoning that produced the search belongs in the
                # continuation turn: Anthropic requires the block back, DeepSeek
                # and Kimi answer 400 without one. The admission seam drops it for
                # a target that cannot take it (``reasoning_admission``).
                assistant_content.append(block)
            elif (
                isinstance(block, (ServerToolUseBlock, ToolUseBlock))
                and _normalize_tool_name(block.name) == "websearch"
            ):
                if isinstance(block, ServerToolUseBlock):
                    # Keep ``extra`` (a Gemini ``thought_signature`` and the
                    # upstream's action) so the signed call replays intact.
                    assistant_content.append(
                        ToolUseBlock(
                            id=block.id,
                            name=block.name,
                            input=block.input,
                            extra=dict(block.extra),
                            thought_signature_origin=block.thought_signature_origin,
                        )
                    )
                else:
                    assistant_content.append(block)

        if assistant_content:
            new_messages.append(Message(role="assistant", content=assistant_content))

        # Results ride the canonical ``role="tool"`` representation, which
        # serializers map to their wire format; a ``role="user"`` message would
        # be dropped by those that only look for tool results on "tool".
        for server_tool_use, exec_result in search_results:
            if exec_result.result_block.is_error:
                decoded = exec_result.result_block.content
                new_messages.append(
                    Message(
                        role="tool",
                        content=[
                            ToolResultBlock(
                                tool_use_id=server_tool_use.id,
                                content=decoded,
                                is_error=True,
                            )
                        ],
                    )
                )
            else:
                decoded = web_search_interceptor.decode_search_results(exec_result.result_block)
                new_messages.append(
                    Message(
                        role="tool",
                        content=[
                            ToolResultBlock(
                                tool_use_id=server_tool_use.id,
                                content=decoded,
                                is_error=False,
                            )
                        ],
                    )
                )

        new_conversation = ConversationContext(
            system_messages=list(original_request.conversation.system_messages),
            messages=new_messages,
        )

        tools = original_request.tools
        had_web_search = any(_is_web_search_tool(tool) for tool in tools or ())
        if not include_web_search_tool:
            tools = [tool for tool in tools or () if not _is_web_search_tool(tool)] or None
            if search_results:
                # Some providers (e.g. DeepSeek) keep emitting web_search calls
                # even after tools are removed when prior turns are all tool
                # calls; tell the model the search budget is exhausted.
                new_messages.append(
                    Message(
                        role="user",
                        content=[
                            TextBlock(
                                text=(
                                    "You have reached the web search limit for this turn. "
                                    "Do not call web_search again. Answer the user's question "
                                    "now using the search results already provided."
                                )
                            )
                        ],
                    )
                )
        # Once the results are injected, relax a tool_choice that forced
        # web_search to "auto" so the continuation turn answers instead of looping.
        continuation_tool_choice = _relax_web_search_tool_choice(
            original_request.tool_choice, had_web_search=had_web_search
        )

        return InternalRequest(
            model=original_request.model,
            conversation=new_conversation,
            tools=tools,
            tool_choice=continuation_tool_choice,
            params=original_request.params,
            stream=stream,
            stream_options=original_request.stream_options,
            metadata=original_request.metadata,
            extra=original_request.extra,
            user_facing_model=original_request.user_facing_model,
            tenant_id=original_request.tenant_id,
        )

    @staticmethod
    def needs_continuation(
        accumulated_output: list[Any],
    ) -> bool:
        """Whether the model ended its turn waiting for search results.

        True when web_search calls are present and no non-empty text block
        follows the last one.
        """
        last_ws_idx = -1
        for idx, block in enumerate(accumulated_output):
            is_ws = isinstance(block, (ToolUseBlock, ServerToolUseBlock))
            if is_ws and _normalize_tool_name(block.name) == "websearch":
                last_ws_idx = idx

        if last_ws_idx < 0:
            return False

        for block in accumulated_output[last_ws_idx + 1 :]:
            if isinstance(block, TextBlock) and block.text.strip():
                return False

        return True

    async def generate_continuation(
        self,
        state: ContinuationState,
        *,
        web_search_interceptor: Any,
        web_search_tool_config: Any,
        current_adapter: BaseAdapter,
        tracing_registry: Any,
        event_context: EventContext | None,
        cancel_token: asyncio.Event | None,
        proxy_web_search_active: bool = False,
    ) -> AsyncGenerator[str]:
        """Yield SSE chunks from web search processing and continuations.

        While the model keeps ending its turn on search calls, inject the
        results and re-call the provider through a fresh continuation
        transformer. Mutates *state* in place so the caller can finalize with
        the transformer, depth, and stream request that actually ended the stream.
        """
        # The transformer the caller reads usage from after the stream ends:
        # every hop's record is folded into it, because the hop's own transformer
        # is discarded when the next one takes over.
        billing_transformer = state.transformer
        user = (
            RequestUserContext.from_event_context(event_context)
            if event_context is not None
            else None
        )
        counter = SearchCounter()
        (
            ws_events,
            ws_results,
            total_search_count,
        ) = await self.process_streaming_web_search(
            state.transformer,
            web_search_interceptor,
            web_search_tool_config,
            user=user,
            counter=counter,
        )
        if ws_events:
            await tracing_registry.on_stream_chunk(state.stream_request, ws_events, event_context)
            yield ws_events

        if total_search_count > 0 and event_context is not None:
            event_context.web_search_requests = total_search_count

        state.depth = 0

        while ws_results and state.depth < MAX_CONTINUATION_DEPTH:
            accumulated = state.transformer.get_accumulated_output()
            if not self.needs_continuation(accumulated):
                break

            continuation_req = self.build_continuation_request(
                original_request=state.stream_request,
                accumulated_output=accumulated,
                search_results=ws_results,
                web_search_interceptor=web_search_interceptor,
            )
            state.stream_request = continuation_req

            continuation_stream = await current_adapter.stream_chat_completion(
                continuation_req, cancel_token=cancel_token
            )

            # Absolute start index for the next continuation transformer: each
            # one starts with an empty accumulated output, so its length is
            # relative. The cursor tracks the absolute position, and
            # ``continuation_start_index`` resolves the protocol-specific
            # semantics (ADR-0007).
            next_index = state.transformer.continuation_start_index(
                len(ws_results), fallback=len(accumulated) + len(ws_results)
            )
            cont_cls = type(state.transformer)
            cont_kwargs = dict(
                # Echo the client-requested alias so continuation chunks agree
                # with the main stream; the upstream call uses the resolved model.
                model=state.stream_request.echo_model,
                request_id=state.transformer.response_id,
                start_index=next_index,
                # The same logical request: intercept web search on the same
                # terms as the original hop.
                intercept_web_search=proxy_web_search_active,
            )
            cont_transformer = cont_cls.continuation(**cont_kwargs)
            # Hops are separate objects: hand the previous one's cross-turn state
            # over explicitly (protocols that carry none inherit a no-op).
            cont_transformer.adopt_continuation_state(state.transformer)

            try:
                async for chunk in continuation_stream:
                    if not isinstance(chunk, (str, dict)):
                        continue
                    if cancel_token and cancel_token.is_set():
                        break
                    transformed = cont_transformer.transform(chunk)
                    if transformed:
                        await tracing_registry.on_stream_chunk(
                            state.stream_request, transformed, event_context
                        )
                        yield transformed

                (
                    ws_events,
                    ws_results,
                    ws_search_count,
                ) = await self.process_streaming_web_search(
                    cont_transformer,
                    web_search_interceptor,
                    web_search_tool_config,
                    user=user,
                    counter=counter,
                )
                if ws_events:
                    await tracing_registry.on_stream_chunk(
                        state.stream_request, ws_events, event_context
                    )
                    yield ws_events

                if ws_search_count > 0 and event_context is not None:
                    current_count = event_context.web_search_requests or 0
                    event_context.web_search_requests = current_count + ws_search_count

                # The hop is an independent billed upstream call (ADR-0007), so
                # its record adds to the turn's usage on the pinned transformer,
                # not on this hop's, which is discarded below.
                absorb = getattr(billing_transformer, "absorb_usage_record", None)
                if callable(absorb):
                    absorb(cont_transformer)

                state.transformers.append(cont_transformer)
                state.transformer = cont_transformer
                state.depth += 1
            finally:
                with suppress(Exception, asyncio.CancelledError):
                    await asyncio.shield(quiet_aclose(continuation_stream))

        # The depth cap leaves a search call whose results are already injected
        # but no answer: run one final hop without the search tool so the model
        # writes the answer and the wire gets a terminal completed event.
        if (
            state.depth >= MAX_CONTINUATION_DEPTH
            and ws_results
            and self.needs_continuation(state.transformer.get_accumulated_output())
        ):
            closure_req = self.build_continuation_request(
                original_request=state.stream_request,
                accumulated_output=state.transformer.get_accumulated_output(),
                search_results=ws_results,
                web_search_interceptor=web_search_interceptor,
                include_web_search_tool=False,
            )
            state.stream_request = closure_req
            closure_stream = await current_adapter.stream_chat_completion(
                closure_req, cancel_token=cancel_token
            )
            next_index = state.transformer.continuation_start_index(
                len(ws_results),
                fallback=len(state.transformer.get_accumulated_output()) + len(ws_results),
            )
            cont_cls = type(state.transformer)
            cont_transformer = cont_cls.continuation(
                model=closure_req.echo_model,
                request_id=state.transformer.response_id,
                start_index=next_index,
                # No search tool is offered, so a stray web_search call must not
                # arm another continuation and leave the stream unterminated.
                intercept_web_search=False,
            )
            cont_transformer.adopt_continuation_state(state.transformer)
            try:
                async for chunk in closure_stream:
                    if not isinstance(chunk, (str, dict)):
                        continue
                    if cancel_token and cancel_token.is_set():
                        break
                    transformed = cont_transformer.transform(chunk)
                    if transformed:
                        await tracing_registry.on_stream_chunk(
                            closure_req, transformed, event_context
                        )
                        yield transformed

                absorb = getattr(billing_transformer, "absorb_usage_record", None)
                if callable(absorb):
                    absorb(cont_transformer)

                state.transformers.append(cont_transformer)
                state.transformer = cont_transformer
                state.depth += 1
            finally:
                with suppress(Exception, asyncio.CancelledError):
                    await asyncio.shield(quiet_aclose(closure_stream))


@dataclass
class ContinuationState:
    """Hand-off record between the streaming processor and the continuation loop.

    The loop may replace the transformer and the stream request; this object
    carries those mutations back so finalize and the usage merge see them. Every
    hop transformer is kept in arrival order so the client-wire usage merge, the
    logged body and the reasoning cache cover multi-round continuations too.
    """

    transformer: Any
    stream_request: Any
    depth: int = 0
    transformers: list[Any] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.transformers:
            self.transformers = [self.transformer]
        elif not any(t is self.transformer for t in self.transformers):
            self.transformers.append(self.transformer)


def merge_continuation_usage(original: Any, continuation: Any) -> None:
    """Merge pending stop_reason and client-wire usage into the continuation.

    Delegates to the continuation transformer's public ``merge_terminal_state``
    verb (ADR-0007); fakes without it are skipped. The canonical usage record is
    not merged here: each hop's record is absorbed by the billing transformer
    where the hop is consumed, so summing it again would double-count the
    independent calls.
    """
    merge = getattr(continuation, "merge_terminal_state", None)
    if callable(merge):
        merge(original)
