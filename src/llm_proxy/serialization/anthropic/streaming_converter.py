"""Anthropic provider-side streaming chunk converter: SSE events to canonical
OpenAI ``chat.completion.chunk`` dicts.

The counterpart of the protocol-side ``AnthropicStreamingTransformer``, which
converts canonical chunks back to Anthropic SSE wire format.
"""

import time
from typing import Any

import orjson

from llm_proxy.core.exceptions import ProviderError
from llm_proxy.models.finish_reasons import ANTHROPIC_TO_OPENAI
from llm_proxy.models.types import Usage
from llm_proxy.serialization.anthropic import ANTHROPIC_USAGE_EXTENSION_KEYS
from llm_proxy.serialization.content_parsers import REDACTED_THINKING_TEXT
from llm_proxy.serialization.usage import UsageAccumulator
from llm_proxy.streaming.transformer import (
    PendingTerminalState,
    StreamingTransformer,
)


def _make_openai_chunk(
    response_id: str,
    model: str,
    created_at: int,
    **kwargs: Any,
) -> dict[str, Any]:
    """Build a canonical OpenAI ``chat.completion.chunk`` dict.

    ``created_at`` is captured once per stream so every chunk shares the same
    ``created`` value, as OpenAI's convention requires.
    """
    chunk: dict[str, Any] = {
        "id": response_id,
        "object": "chat.completion.chunk",
        "created": created_at,
        "model": model,
    }
    chunk.update(kwargs)
    return chunk


def _map_stop_reason(anthropic_reason: str) -> str:
    """Map an Anthropic ``stop_reason`` to an OpenAI ``finish_reason``."""
    return ANTHROPIC_TO_OPENAI.get(anthropic_reason, anthropic_reason)


class AnthropicChunkConverter(PendingTerminalState, StreamingTransformer):
    """Convert Anthropic SSE events to canonical OpenAI chunk dicts.

    The adapter reads the HTTP stream and frames SSE; this converter owns only
    the event → chunk mapping.
    """

    def __init__(
        self,
        model: str = "",
        request_id: str | None = None,
        issuer: str = "",
    ) -> None:
        super().__init__(
            model=model,
            request_id=request_id,
            issuer=issuer,
        )
        self._response_id: str = request_id or ""
        self._model: str = model
        # Fixed per-stream timestamp so all chunks share the same ``created``.
        self._created_at: int = int(time.time())
        self._tool_call_index: int = 0
        self._current_tool_index: int = 0
        # Pending terminal state (stop_reason, stop_sequence, stop_details,
        # container, usage) is owned by ``PendingTerminalState``: captured in
        # ``_handle_message_delta``, flushed in ``_build_final_chunk``. Set once
        # the final chunk is out; ``_pending_usage`` is kept so ``get_usage()``
        # still works after the stream ends.
        self._final_chunk_emitted: bool = False
        # The canonical parse of the events handed to this converter (ADR-0025),
        # which is what ``get_usage()`` reports; ``_pending_usage`` above is the
        # chunk usage emitted to the client.
        self._usage = UsageAccumulator("anthropic")
        self._input_tokens: int = 0
        self._output_tokens: int = 0
        self._cache_read_input_tokens: int = 0
        self._cache_creation_input_tokens: int = 0
        # Thinking signature, buffered from content_block_start to content_block_stop.
        self._thinking_signature_buffer: str = ""
        # A compaction block arrives whole (on-demand) or streams through
        # ``compaction_delta`` (threshold); buffering until ``content_block_stop``
        # keeps the canonical channel complete.
        self._pending_compaction: dict[str, Any] | None = None
        # Per content-block index metadata so content_block_stop can emit the
        # block boundary and, for a no-argument tool call, an explicit ``{}``.
        self._block_types: dict[int, str] = {}
        self._block_tool_index: dict[int, int] = {}
        self._tool_arguments_seen: dict[int, bool] = {}

    def convert_chunk(self, chunk: dict[str, Any]) -> dict[str, Any] | None:
        """Convert one parsed Anthropic SSE event to an OpenAI chunk dict, or
        ``None`` for events with no client-visible output.
        """
        event_type = chunk.get("type", "")
        # Observe every event before dispatch: an event carrying usage may produce
        # no client-visible chunk, and the accounting is the provider's.
        self._usage.observe(chunk)
        handler = _EVENT_HANDLERS.get(event_type)
        if handler is not None:
            return handler(self, chunk)
        return None

    def _own_usage(self) -> Usage | None:
        """The turn's usage, from the anthropic dialect adapter (ADR-0025): the
        input count includes the cache counters, and thinking tokens come through
        ``output_tokens_details``.
        """
        return self._usage.result()

    def _handle_message_start(self, event: dict[str, Any]) -> dict[str, Any] | None:
        """message_start: extract model, usage; emit initial role chunk."""
        msg = event.get("message", {})
        self._response_id = msg.get("id", self._response_id)
        usage = msg.get("usage", {})
        self._input_tokens = usage.get("input_tokens", 0) or 0
        self._output_tokens = usage.get("output_tokens", 0) or 0
        self._cache_read_input_tokens = usage.get("cache_read_input_tokens") or 0
        self._cache_creation_input_tokens = usage.get("cache_creation_input_tokens") or 0

        chunk = _make_openai_chunk(
            self._response_id,
            self._model,
            self._created_at,
            choices=[
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": ""},
                    "finish_reason": None,
                }
            ],
        )
        initial_usage = self._chunk_usage(usage)
        if initial_usage:
            chunk["usage"] = initial_usage
        # Cache-diagnostics beta: ``diagnostics`` travels with ``message_start``,
        # so forward it for the protocol transformer to replay.
        diagnostics = msg.get("diagnostics")
        if diagnostics is not None:
            chunk["diagnostics"] = diagnostics
        return chunk

    def _handle_content_block_start(self, event: dict[str, Any]) -> dict[str, Any] | None:
        """content_block_start: emit placeholder chunk for new content block."""
        block = event.get("content_block", {})
        block_type = block.get("type", "")
        event_index = event.get("index")
        if isinstance(event_index, int):
            self._block_types[event_index] = block_type

        if block_type == "text":
            return _make_openai_chunk(
                self._response_id,
                self._model,
                self._created_at,
                choices=[
                    {
                        "index": 0,
                        "delta": {"content": ""},
                        "finish_reason": None,
                    }
                ],
            )

        if block_type == "thinking":
            self._thinking_signature_buffer = ""
            return None  # No client-visible chunk; we accumulate deltas.

        if block_type == "redacted_thinking":
            self._thinking_signature_buffer = ""
            delta: dict[str, Any] = {
                "reasoning_content": REDACTED_THINKING_TEXT,
                "reasoning_is_redacted": True,
            }
            # "[redacted]" is display only: clients must echo the real ``data``
            # back verbatim for the block to validate.
            redacted_data = block.get("data")
            if redacted_data:
                delta["encrypted_content"] = redacted_data
                delta["signature_origin"] = self.issuer or None
            return _make_openai_chunk(
                self._response_id,
                self._model,
                self._created_at,
                choices=[
                    {
                        "index": 0,
                        "delta": delta,
                        "finish_reason": None,
                    }
                ],
            )

        if block_type in ("tool_use", "server_tool_use"):
            tool_id = block.get("id", "")
            tool_name = block.get("name", "")
            self._current_tool_index = self._tool_call_index
            self._tool_call_index += 1
            if isinstance(event_index, int):
                self._block_tool_index[event_index] = self._current_tool_index
            initial_input = block.get("input")
            initial_arguments = (
                orjson.dumps(initial_input).decode()
                if isinstance(initial_input, dict) and initial_input
                else ""
            )
            self._tool_arguments_seen[self._current_tool_index] = bool(initial_arguments)
            tool_call: dict[str, Any] = {
                "index": self._current_tool_index,
                "id": tool_id,
                "type": "function",
                "function": {
                    "name": tool_name,
                    "arguments": initial_arguments,
                },
            }
            if block_type == "server_tool_use":
                # Marker the protocol transformer reads to re-emit a
                # ``server_tool_use`` block instead of a plain ``tool_use``.
                tool_call["server_tool_use"] = True
            if block.get("caller") is not None:
                tool_call["caller"] = block["caller"]
            if block.get("toolset_name"):
                tool_call["toolset_name"] = block["toolset_name"]
            return _make_openai_chunk(
                self._response_id,
                self._model,
                self._created_at,
                choices=[
                    {
                        "index": 0,
                        "delta": {"tool_calls": [tool_call]},
                        "finish_reason": None,
                    }
                ],
            )

        if block_type == "compaction":
            # Buffer; the complete block is emitted on content_block_stop.
            self._pending_compaction = dict(block)
            return None

        # Any other block type (web_search_tool_result, container_upload ...) is
        # forwarded losslessly in a ``raw_content_block`` slot so native-shaped
        # providers can replay it; other transformers ignore the key.
        return _make_openai_chunk(
            self._response_id,
            self._model,
            self._created_at,
            choices=[
                {
                    "index": 0,
                    "delta": {"raw_content_block": block},
                    "finish_reason": None,
                }
            ],
        )

    def _handle_content_block_delta(self, event: dict[str, Any]) -> dict[str, Any] | None:
        delta = event.get("delta", {})
        delta_type = delta.get("type", "")

        if delta_type == "text_delta":
            text = delta.get("text", "")
            return _make_openai_chunk(
                self._response_id,
                self._model,
                self._created_at,
                choices=[
                    {
                        "index": 0,
                        "delta": {"content": text},
                        "finish_reason": None,
                    }
                ],
            )

        if delta_type == "thinking_delta":
            text = delta.get("thinking", "")
            thinking_delta: dict[str, Any] = {
                "reasoning_content": text,
                "_thinking_delta": True,
            }
            estimated = delta.get("estimated_tokens")
            if estimated is not None:
                # thinking-token-count beta: the protocol transformer re-emits it.
                thinking_delta["reasoning_estimated_tokens"] = estimated
            return _make_openai_chunk(
                self._response_id,
                self._model,
                self._created_at,
                choices=[
                    {
                        "index": 0,
                        "delta": thinking_delta,
                        "finish_reason": None,
                    }
                ],
            )

        if delta_type == "signature_delta":
            sig = delta.get("signature", "")
            self._thinking_signature_buffer += sig
            return None  # Accumulate; emitted on content_block_stop.

        if delta_type == "input_json_delta":
            partial = delta.get("partial_json", "")
            if partial:
                self._tool_arguments_seen[self._current_tool_index] = True
            return _make_openai_chunk(
                self._response_id,
                self._model,
                self._created_at,
                choices=[
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": self._current_tool_index,
                                    "id": None,
                                    "function": {"arguments": partial},
                                }
                            ],
                        },
                        "finish_reason": None,
                    }
                ],
            )

        if delta_type == "compaction_delta":
            if self._pending_compaction is not None:
                for key in ("content", "encrypted_content"):
                    if key in delta:
                        self._pending_compaction[key] = delta[key]
            return None

        if delta_type == "citations_delta":
            # Lossless citation passthrough (attached to the current text block).
            citation = delta.get("citation")
            return _make_openai_chunk(
                self._response_id,
                self._model,
                self._created_at,
                choices=[
                    {
                        "index": 0,
                        "delta": {"citations": citation},
                        "finish_reason": None,
                    }
                ],
            )

        return None

    def _flush_pending_compaction(self) -> dict[str, Any] | None:
        """The buffered compaction block as a ``raw_content_block`` chunk, if any.

        It is withheld on ``content_block_start`` and released on
        ``content_block_stop``, so every stop path shares this flush.
        """
        block = self._pending_compaction
        if block is None:
            return None
        self._pending_compaction = None
        return _make_openai_chunk(
            self._response_id,
            self._model,
            self._created_at,
            choices=[
                {
                    "index": 0,
                    "delta": {"raw_content_block": block},
                    "finish_reason": None,
                }
            ],
        )

    def _handle_content_block_stop(self, event: dict[str, Any]) -> dict[str, Any] | None:
        """content_block_stop: flush a signature, a no-arg tool's ``{}``, and boundary."""
        compaction = self._flush_pending_compaction()
        if compaction is not None:
            return compaction
        event_index = event.get("index")
        block_type = self._block_types.pop(event_index, "") if isinstance(event_index, int) else ""
        sig = self._thinking_signature_buffer
        self._thinking_signature_buffer = ""

        delta: dict[str, Any] = {}
        if sig:
            delta["reasoning_signature"] = sig
            delta["signature_origin"] = self.issuer or None
        if block_type in ("tool_use", "server_tool_use") and isinstance(event_index, int):
            tool_index = self._block_tool_index.pop(event_index, None)
            if tool_index is not None and not self._tool_arguments_seen.pop(tool_index, False):
                # A complete call with no argument fragments needs an explicit
                # empty object for Chat clients, which parse accumulated JSON.
                return _make_openai_chunk(
                    self._response_id,
                    self._model,
                    self._created_at,
                    choices=[
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": tool_index,
                                        "id": None,
                                        "function": {"arguments": "{}"},
                                    }
                                ],
                                "_content_block_end": block_type,
                            },
                            "finish_reason": None,
                        }
                    ],
                )
        if block_type:
            delta["_content_block_end"] = block_type
        if not delta:
            return None
        return _make_openai_chunk(
            self._response_id,
            self._model,
            self._created_at,
            choices=[
                {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": None,
                }
            ],
        )

    def _handle_message_delta(self, event: dict[str, Any]) -> dict[str, Any] | None:
        """message_delta: capture stop_reason/stop_sequence/usage; emits nothing."""
        delta = event.get("delta", {})
        stop_reason = delta.get("stop_reason")
        if stop_reason:
            self.capture_stop_reason(_map_stop_reason(stop_reason))
        self.capture_stop_sequence(delta.get("stop_sequence"))
        self.capture_stop_details(delta.get("stop_details"))
        # Container info (code execution) rides the canonical channel like
        # stop_details, for the protocol transformer to replay.
        self.capture_container(delta.get("container"))
        # Server-side auto mode returns ``safeguard_results`` inside the final
        # delta, which some servers mirror at the event top level: capture both.
        safeguard_results = delta.get("safeguard_results")
        if safeguard_results is None:
            safeguard_results = event.get("safeguard_results")
        self.capture_safeguard_results(safeguard_results)

        usage = event.get("usage", {})
        if usage:
            # Some compatible servers report prompt accounting in the terminal
            # delta too. Counters are cumulative, so a lower or absent value must
            # not erase what was already observed.
            if usage.get("input_tokens") is not None:
                self._input_tokens = max(self._input_tokens, usage.get("input_tokens") or 0)
            if usage.get("cache_read_input_tokens") is not None:
                self._cache_read_input_tokens = max(
                    self._cache_read_input_tokens, usage.get("cache_read_input_tokens") or 0
                )
            if usage.get("cache_creation_input_tokens") is not None:
                self._cache_creation_input_tokens = max(
                    self._cache_creation_input_tokens,
                    usage.get("cache_creation_input_tokens") or 0,
                )
            if usage.get("output_tokens") is not None:
                self._output_tokens = usage.get("output_tokens") or 0
            terminal_usage = {
                **usage,
                "input_tokens": self._input_tokens,
                "cache_read_input_tokens": self._cache_read_input_tokens,
                "cache_creation_input_tokens": self._cache_creation_input_tokens,
                "output_tokens": self._output_tokens,
            }
            pending_usage = self._chunk_usage(terminal_usage)
            if pending_usage:
                self.capture_usage(pending_usage)
        return None  # State-only event; chunk emitted on message_stop.

    def _chunk_usage(self, usage: dict[str, Any]) -> dict[str, Any] | None:
        """Anthropic usage event -> canonical Chat usage chunk payload."""
        if not usage:
            return None
        raw_input = usage.get("input_tokens")
        cache_read = usage.get("cache_read_input_tokens")
        cache_write = usage.get("cache_creation_input_tokens")
        output_tokens = usage.get("output_tokens")
        if all(value is None for value in (raw_input, cache_read, cache_write, output_tokens)):
            return None
        exclusive_input = raw_input or 0
        total_input = exclusive_input + (cache_read or 0) + (cache_write or 0)
        output = output_tokens or 0
        pending_usage: dict[str, Any] = {
            "prompt_tokens": total_input,
            "completion_tokens": output,
            "total_tokens": total_input + output,
        }
        if cache_read is not None:
            pending_usage["cache_read_input_tokens"] = cache_read
        if cache_write is not None:
            pending_usage["cache_creation_input_tokens"] = cache_write
        if usage.get("cache_creation") is not None:
            pending_usage["cache_creation"] = usage["cache_creation"]
        if usage.get("inference_geo") is not None:
            pending_usage["inference_geo"] = usage["inference_geo"]
        server_tool_use = usage.get("server_tool_use")
        if server_tool_use is not None:
            pending_usage["server_tool_use"] = server_tool_use
        for key in ANTHROPIC_USAGE_EXTENSION_KEYS:
            if usage.get(key) is not None:
                pending_usage[key] = usage[key]
        prompt_details: dict[str, Any] = {}
        if cache_read:
            prompt_details["cached_tokens"] = cache_read
        if cache_write:
            prompt_details["cache_write_tokens"] = cache_write
        if prompt_details:
            pending_usage["prompt_tokens_details"] = prompt_details
        output_details = usage.get("output_tokens_details")
        thinking_tokens = (
            output_details.get("thinking_tokens") if isinstance(output_details, dict) else None
        )
        if thinking_tokens is not None:
            pending_usage["completion_tokens_details"] = {"reasoning_tokens": thinking_tokens}
        return pending_usage

    def _handle_error(self, event: dict[str, Any]) -> dict[str, Any] | None:
        """error: raise ``ProviderError`` so the streaming pipeline surfaces the
        real failure and its Anthropic error type instead of truncating silently.
        """
        error = event.get("error", {})
        error_type = error.get("type") or "api_error"
        message = error.get("message") or "Upstream error event in stream"
        raise ProviderError(message=message, error_type=error_type, provider_name="anthropic")

    def _build_final_chunk(self) -> dict[str, Any] | None:
        """Build the final chunk from the pending stop fields and usage."""
        if self._final_chunk_emitted:
            return None
        choice: dict[str, Any] = {"index": 0, "delta": {}}
        if self._pending_stop_reason:
            choice["finish_reason"] = self._pending_stop_reason
            self._pending_stop_reason = None
        # Anthropic-native terminal fields preserved for the wire format.
        if self._pending_stop_sequence is not None:
            choice["stop_sequence"] = self._pending_stop_sequence
            self._pending_stop_sequence = None
        if self._pending_stop_details is not None:
            choice["stop_details"] = self._pending_stop_details
            self._pending_stop_details = None
        if self._pending_container is not None:
            # Container info survives to the protocol transformer; emit even
            # without stop_reason/usage so it is never silently dropped.
            choice["container"] = self._pending_container
            self._pending_container = None
        if self._pending_safeguard_results is not None:
            # Auto-mode classifier results ride the same channel as
            # container/stop_details, and the transformer replays them.
            choice["safeguard_results"] = self._pending_safeguard_results
            self._pending_safeguard_results = None
        chunk_data: dict[str, Any] = {"choices": [choice]}
        if self._pending_usage:
            chunk_data["usage"] = self._pending_usage
        if (
            not choice.get("finish_reason")
            and "container" not in choice
            and "safeguard_results" not in choice
            and not chunk_data.get("usage")
        ):
            return None
        # Keep ``_pending_usage`` for post-stream ``get_usage()`` calls.
        self._final_chunk_emitted = True
        return _make_openai_chunk(self._response_id, self._model, self._created_at, **chunk_data)

    def _handle_message_stop(self, event: dict[str, Any]) -> dict[str, Any] | None:
        """message_stop: emit the final chunk with finish_reason and usage."""
        chunk = self._build_final_chunk()
        if chunk is None:
            chunk = _make_openai_chunk(
                self._response_id,
                self._model,
                self._created_at,
                choices=[],
            )
        chunk["_stream_terminal"] = True
        return chunk

    def _handle_ping(self, event: dict[str, Any]) -> dict[str, Any] | None:
        return None

    def transform(self, chunk: str | dict[str, Any]) -> str | None:
        """Protocol-side transform, present only to satisfy the ABC; the protocol
        side is ``AnthropicStreamingTransformer``.
        """
        raise NotImplementedError(
            "AnthropicChunkConverter is a provider-side converter. "
            "Use AnthropicStreamingTransformer for protocol-side SSE formatting."
        )

    def finalize(self) -> str:
        """Stream end marker, present only to satisfy the ABC. The adapter yields
        ``[DONE]`` directly, so this fallback is never called.
        """
        return "[DONE]"

    def finalize_chunks(self) -> list[dict[str, Any]]:
        """Return any pending chunks on premature stream end (no message_stop)."""
        chunks: list[dict[str, Any]] = []
        compaction = self._flush_pending_compaction()
        if compaction is not None:
            chunks.append(compaction)
        chunk = self._build_final_chunk()
        if chunk:
            chunks.append(chunk)
        return chunks


# Event handler dispatch table (faster than a chain of if/elif).
_EVENT_HANDLERS: frozendict[str, Any] = frozendict(
    {
        "message_start": AnthropicChunkConverter._handle_message_start,
        "content_block_start": AnthropicChunkConverter._handle_content_block_start,
        "content_block_delta": AnthropicChunkConverter._handle_content_block_delta,
        "content_block_stop": AnthropicChunkConverter._handle_content_block_stop,
        "message_delta": AnthropicChunkConverter._handle_message_delta,
        "message_stop": AnthropicChunkConverter._handle_message_stop,
        "ping": AnthropicChunkConverter._handle_ping,
        "error": AnthropicChunkConverter._handle_error,
    }
)
