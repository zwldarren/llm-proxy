"""OpenAI Responses provider-side streaming chunk converter.

Maps OpenAI Responses API SSE events to canonical ``chat.completion.chunk``
dicts; the adapter owns reading the HTTP stream and framing SSE events.
"""

import time
from dataclasses import dataclass
from typing import Any

from llm_proxy.models.types import Usage
from llm_proxy.observability.logger import get_logger
from llm_proxy.serialization.responses_toolkit import (
    extract_summary_text,
    generate_item_id,
)
from llm_proxy.serialization.usage import UsageAccumulator
from llm_proxy.streaming.transformer import StreamingTransformer

logger = get_logger(__name__)


@dataclass
class _ReasoningItemState:
    """State for one Responses reasoning output item.

    Keyed by item id so an interleaved stream (reasoning -> tool call ->
    reasoning) keeps each item's payload and emit-once flags separate.
    """

    encrypted: str | None = None
    encrypted_emitted: bool = False
    text_emitted: bool = False


class OpenAIResponsesChunkConverter(StreamingTransformer):
    """Convert OpenAI Responses API SSE events to canonical OpenAI chunk dicts.

    ``convert_chunk`` receives each parsed SSE ``data:`` payload with the SSE
    event type in ``event_type``; ``finalize_chunks`` flushes pending chunks
    after the stream ends.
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
        self._response_id: str = ""
        self._model: str = model
        self._created_at: int = 0
        self._status: str = "in_progress"
        self._current_item_id: str = ""
        self._current_item_type: str = ""
        self._tool_calls: list[dict[str, Any]] = []
        self._active_tool_calls: dict[str, dict[str, Any]] = {}
        self._input_tokens: int = 0
        self._output_tokens: int = 0
        self._reasoning_tokens: int = 0
        self._cached_tokens: int = 0
        self._cache_write_tokens: int = 0
        self._cache_write_long_tokens: int = 0
        self._audio_input_tokens: int = 0
        self._audio_output_tokens: int = 0
        # What the proxy bills from: the canonical parse of the same events
        # (ADR-0025). The token counters above stay as this converter's state
        # for the canonical chunk it emits to the client.
        self._usage = UsageAccumulator("responses")
        # Per-reasoning-item state keyed by item id (``encrypted_content`` plus
        # emit-once flags). Interleaved multi-item streams keep each blob
        # attached to the item that produced it; a single pending slot would
        # overwrite an unconsumed blob or attach it to a later item.
        self._reasoning_items: dict[str, _ReasoningItemState] = {}
        # Last reasoning item represented on the canonical stream. A change is an
        # item boundary, including when no text/tool delta separated the items.
        self._last_reasoning_item_id: str | None = None
        # Encrypted blobs already put on the wire, deduped by value: an upstream
        # can repeat one payload across items or after a state-key migration.
        self._emitted_reasoning_encrypted: set[str] = set()
        self._final_chunks: list[dict[str, Any]] = []

    def convert_chunk(self, chunk: dict[str, Any]) -> dict[str, Any] | None:
        """Convert one parsed SSE event (``event_type`` + data) to a chunk dict, or None."""
        event_type = chunk.get("event_type")
        if not event_type:
            return None

        # Observe every event before dispatch: an event carries usage even when
        # it produces no client-visible chunk, and the accounting is the
        # provider's, not the client's.
        self._usage.observe(chunk)

        handler = _RESPONSES_EVENT_HANDLERS.get(event_type)
        if handler is not None:
            return handler(self, chunk)
        return None

    def finalize_chunks(self) -> list[dict[str, Any]]:
        """Return any pending chunks after the stream ends.

        Must be called after the SSE stream is exhausted.
        """
        chunks = list(self._final_chunks)
        self._final_chunks.clear()
        return chunks

    def _build_usage_details(
        self,
    ) -> tuple[dict[str, int | dict[str, int]] | None, dict[str, int] | None]:
        prompt_details: dict[str, int | dict[str, int]] | None = None
        if self._cached_tokens or self._cache_write_tokens or self._audio_input_tokens:
            prompt_details = {}
            if self._cached_tokens:
                prompt_details["cached_tokens"] = self._cached_tokens
            if self._cache_write_tokens:
                prompt_details["cache_write_tokens"] = self._cache_write_tokens
            if self._cache_write_long_tokens:
                prompt_details["cache_write_tokens_details"] = {
                    "ttl_12h_tokens": self._cache_write_long_tokens
                }
            if self._audio_input_tokens:
                prompt_details["audio_tokens"] = self._audio_input_tokens
        completion_details: dict[str, int] | None = None
        if self._audio_output_tokens or self._reasoning_tokens:
            completion_details = {}
            if self._audio_output_tokens:
                completion_details["audio_tokens"] = self._audio_output_tokens
            if self._reasoning_tokens:
                completion_details["reasoning_tokens"] = self._reasoning_tokens
        return prompt_details, completion_details

    def _own_usage(self) -> Usage | None:
        """Accumulated usage for the canonical chunks this converter emits.

        The events' usage itself is extracted by the responses dialect adapter
        (ADR-0025), which also counts ``web_search_call`` items the stream
        announces: a native search is billable even on a no-token turn.
        """
        return self._usage.result()

    def transform(self, chunk: str | dict[str, Any]) -> str | None:  # noqa: ARG002
        """Not used on the provider side; exists to satisfy the ``StreamingTransformer`` ABC."""
        raise NotImplementedError("OpenAIResponsesChunkConverter is a provider-side converter.")

    def finalize(self) -> str:
        """Stream end marker; the adapter yields ``[DONE]`` directly, so this
        ABC-required fallback is never called in the provider-side role."""
        return "[DONE]"

    def _make_content_chunk(self, delta: str) -> dict[str, Any]:
        return {
            "id": self._response_id or "chatcmpl-proxy",
            "object": "chat.completion.chunk",
            "created": self._created_at or time.time_ns() // 1_000_000_000,
            "model": self._model,
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": delta},
                    "finish_reason": None,
                }
            ],
        }

    def _resolve_tool_call(self, data: dict[str, Any]) -> dict[str, Any] | None:
        item_id = data.get("item_id")
        if item_id and item_id in self._active_tool_calls:
            return self._active_tool_calls[item_id]
        if self._active_tool_calls:
            return next(reversed(self._active_tool_calls.values()))
        return None

    def _handle_response_created(self, data: dict[str, Any]) -> dict[str, Any] | None:
        response = data.get("response")
        if not isinstance(response, dict):
            response = {}
        self._response_id = response.get("id", "")
        self._created_at = response.get("created_at", time.time_ns() // 1_000_000_000)
        self._model = response.get("model", self._model)
        self._status = "in_progress"
        return None  # No client-visible chunk

    def _handle_output_item_added(self, data: dict[str, Any]) -> dict[str, Any] | None:
        item = data.get("item")
        if not isinstance(item, dict):
            item = {}
        self._current_item_id = item.get("id", generate_item_id())
        self._current_item_type = item.get("type", "message")

        if self._current_item_type == "message":
            pass
        elif self._current_item_type == "function_call":
            self._active_tool_calls[self._current_item_id] = {
                "id": self._current_item_id,
                "call_id": item.get("call_id", ""),
                "name": item.get("name", ""),
                "arguments": "",
            }
        elif self._current_item_type == "reasoning":
            state = self._reasoning_item_state(self._current_item_id)
            encrypted = item.get("encrypted_content")
            if isinstance(encrypted, str) and encrypted:
                state.encrypted = encrypted
        # A ``web_search_call`` item needs no tracking: it emits no client-visible
        # chunk, and the billable count belongs to the intake seam (ADR-0025).
        return None

    def _handle_text_delta(self, data: dict[str, Any]) -> dict[str, Any] | None:
        delta = data.get("delta", "")
        if not delta:
            return None
        return self._make_content_chunk(delta)

    def _handle_text_done(self, _data: dict[str, Any]) -> dict[str, Any] | None:
        return None

    def _handle_annotation_added(self, data: dict[str, Any]) -> dict[str, Any] | None:
        """Forward the annotation on the delta's ``annotations`` array.

        The canonical Chat chunk has no annotation field; the OpenResponses
        streaming transformer reads the key and re-emits the annotation event;
        other protocols ignore it.
        """
        annotation = data.get("annotation")
        if not isinstance(annotation, dict):
            return None
        return {
            "id": self._response_id or "chatcmpl-proxy",
            "object": "chat.completion.chunk",
            "created": self._created_at or time.time_ns() // 1_000_000_000,
            "model": self._model,
            "choices": [
                {
                    "index": 0,
                    "delta": {"annotations": [annotation]},
                    "finish_reason": None,
                }
            ],
        }

    def _reasoning_item_state(self, item_id: str | None) -> _ReasoningItemState:
        iid = item_id or self._current_item_id
        state = self._reasoning_items.get(iid)
        if state is None:
            state = _ReasoningItemState()
            self._reasoning_items[iid] = state
        return state

    def _resolve_reasoning_item_state(self, item_id: str) -> _ReasoningItemState:
        """Item state at completion time, migrating stale keys.

        A reasoning delta may arrive without an ``item_id`` (or without a
        preceding ``output_item.added``), leaving state under a stale key;
        reasoning items process strictly in order, so the most recently created
        state belongs to the item now completing.
        """
        state = self._reasoning_items.get(item_id)
        if state is None and self._reasoning_items:
            stale_id, state = self._reasoning_items.popitem()
            self._reasoning_items[item_id] = state
        if state is None:
            state = _ReasoningItemState()
            self._reasoning_items[item_id] = state
        return state

    def _take_unemitted_encrypted(self, state: _ReasoningItemState) -> str | None:
        """The item's encrypted blob if not yet emitted.

        Deduped globally by value so a repeated payload (same blob on two items,
        or re-seen after a state-key migration) reaches the client once.
        """
        encrypted = state.encrypted
        if not encrypted or state.encrypted_emitted:
            return None
        if encrypted in self._emitted_reasoning_encrypted:
            state.encrypted_emitted = True
            return None
        state.encrypted_emitted = True
        self._emitted_reasoning_encrypted.add(encrypted)
        return encrypted

    def _mark_reasoning_item_delta(self, chunk: dict[str, Any], item_id: str | None) -> None:
        if not item_id:
            return
        if self._last_reasoning_item_id not in (None, item_id):
            chunk["_reasoning_close"] = True
        self._last_reasoning_item_id = item_id

    def _reasoning_chunk(self, text: str, item_id: str | None = None) -> dict[str, Any]:
        """Chunk carrying a reasoning delta, with the item's ``encrypted_content``
        attached when known but not yet emitted."""
        reasoning_delta: dict[str, Any] = {"reasoning_content": text}
        state = self._reasoning_item_state(item_id)
        state.text_emitted = True
        encrypted = self._take_unemitted_encrypted(state)
        if encrypted:
            reasoning_delta["encrypted_content"] = encrypted
            reasoning_delta["signature_origin"] = self.issuer or None
        self._mark_reasoning_item_delta(reasoning_delta, item_id or self._current_item_id)

        return {
            "id": self._response_id or "chatcmpl-proxy",
            "object": "chat.completion.chunk",
            "created": self._created_at or time.time_ns() // 1_000_000_000,
            "model": self._model,
            "choices": [
                {
                    "index": 0,
                    "delta": reasoning_delta,
                    "finish_reason": None,
                }
            ],
        }

    def _handle_reasoning_delta(self, data: dict[str, Any]) -> dict[str, Any] | None:
        delta_text = data.get("delta", "")
        if not delta_text:
            return None
        return self._reasoning_chunk(delta_text, data.get("item_id"))

    def _handle_reasoning_done(self, _data: dict[str, Any]) -> dict[str, Any] | None:
        return None

    def _handle_output_item_done(self, data: dict[str, Any]) -> dict[str, Any] | None:
        """Reasoning-summary fallback for reasoning items.

        Some upstreams emit only the completed item without per-token deltas:
        surface its ``summary`` text, and emit ``encrypted_content`` when not
        yet attached to a delta (encrypted-only reasoning would otherwise never
        reach the wire).
        """
        item = data.get("item", {})
        if not isinstance(item, dict) or item.get("type") != "reasoning":
            return None

        item_id = item.get("id") or data.get("item_id") or self._current_item_id
        state = self._resolve_reasoning_item_state(item_id)
        encrypted = item.get("encrypted_content")
        if isinstance(encrypted, str) and encrypted and not state.encrypted:
            state.encrypted = encrypted

        if not state.text_emitted:
            text = extract_summary_text(item.get("summary", []))
            if text:
                return self._reasoning_chunk(text, item_id)

        pending_encrypted = self._take_unemitted_encrypted(state)
        if pending_encrypted:
            chunk = {
                "id": self._response_id or "chatcmpl-proxy",
                "object": "chat.completion.chunk",
                "created": self._created_at or time.time_ns() // 1_000_000_000,
                "model": self._model,
                "encrypted_content": pending_encrypted,
                "signature_origin": self.issuer or None,
            }
            self._mark_reasoning_item_delta(chunk, item_id)
            return chunk
        return None

    def _handle_refusal_delta(self, data: dict[str, Any]) -> dict[str, Any] | None:
        delta = data.get("delta", "")
        if not delta:
            return None
        return {
            "id": self._response_id or "chatcmpl-proxy",
            "object": "chat.completion.chunk",
            "created": self._created_at or time.time_ns() // 1_000_000_000,
            "model": self._model,
            "choices": [
                {
                    "index": 0,
                    "delta": {"refusal": delta},
                    "finish_reason": None,
                }
            ],
        }

    def _handle_refusal_done(self, _data: dict[str, Any]) -> dict[str, Any] | None:
        return None

    def _handle_function_call_delta(self, data: dict[str, Any]) -> dict[str, Any] | None:
        delta = data.get("delta", "")
        if not delta:
            return None
        tool_call = self._resolve_tool_call(data)
        if not tool_call:
            return None
        parts = tool_call.setdefault("_arguments_parts", [])
        if isinstance(parts, list):
            parts.append(delta)
        return None  # Accumulate; emitted on function_call_arguments.done

    def _handle_function_call_done(self, data: dict[str, Any]) -> dict[str, Any] | None:
        tool_call = self._resolve_tool_call(data)
        if not tool_call:
            return None

        item_id = tool_call["id"]
        self._active_tool_calls.pop(item_id, None)

        finalized = tool_call.copy()
        args_parts = finalized.pop("_arguments_parts", [])
        finalized["arguments"] = "".join(args_parts) if isinstance(args_parts, list) else ""
        self._tool_calls.append(finalized)

        return {
            "id": self._response_id or "chatcmpl-proxy",
            "object": "chat.completion.chunk",
            "created": self._created_at or time.time_ns() // 1_000_000_000,
            "model": self._model,
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": len(self._tool_calls) - 1,
                                "id": tool_call["call_id"],
                                "type": "function",
                                "function": {
                                    "name": tool_call["name"],
                                    "arguments": finalized["arguments"],
                                },
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ],
        }

    def _handle_response_finished(self, data: dict[str, Any]) -> dict[str, Any] | None:
        response = data.get("response")
        if not isinstance(response, dict):
            response = {}
        self._status = response.get("status", "completed")

        usage = response.get("usage")
        if not isinstance(usage, dict):
            usage = {}
        if usage:
            self._input_tokens = usage.get("input_tokens", 0) or 0
            self._output_tokens = usage.get("output_tokens", 0) or 0
            input_details = usage.get("input_tokens_details")
            if isinstance(input_details, dict):
                self._cached_tokens = input_details.get("cached_tokens", 0) or 0
                self._cache_write_tokens = input_details.get("cache_write_tokens", 0) or 0
                cache_write_details = input_details.get("cache_write_tokens_details")
                write_long = (
                    cache_write_details.get("ttl_12h_tokens", 0) or 0
                    if isinstance(cache_write_details, dict)
                    else 0
                )
                self._cache_write_long_tokens = min(write_long, self._cache_write_tokens)
                self._audio_input_tokens = input_details.get("audio_tokens", 0) or 0
            output_details = usage.get("output_tokens_details")
            if isinstance(output_details, dict):
                self._reasoning_tokens = output_details.get("reasoning_tokens", 0) or 0
                self._audio_output_tokens = output_details.get("audio_tokens", 0) or 0

        finish_reason = "stop"
        if self._status == "completed":
            finish_reason = "stop" if not self._tool_calls else "tool_calls"
        elif self._status == "incomplete":
            finish_reason = "length"
        elif self._status == "failed":
            finish_reason = "error"

        # Best-effort: encrypted_content from the final reasoning items, one
        # chunk per item, skipping payloads already emitted on deltas or at item
        # completion. Emitted regardless of terminal status so interrupted
        # streams still hand the client the reasoning state produced so far.
        for item in response.get("output") or []:
            if not isinstance(item, dict) or item.get("type") != "reasoning":
                continue
            encrypted = item.get("encrypted_content")
            if not isinstance(encrypted, str) or not encrypted:
                continue
            state = self._reasoning_items.get(item.get("id", ""))
            if state is not None:
                if not state.encrypted:
                    state.encrypted = encrypted
                blob = self._take_unemitted_encrypted(state)
            elif encrypted in self._emitted_reasoning_encrypted:
                # No state for this id (delta carried none): fall back to the
                # global value set so a repeated blob is not re-emitted.
                blob = None
            else:
                self._emitted_reasoning_encrypted.add(encrypted)
                blob = encrypted
            if blob is None:
                continue
            enc_chunk = {
                "id": self._response_id or "chatcmpl-proxy",
                "object": "chat.completion.chunk",
                "created": self._created_at or time.time_ns() // 1_000_000_000,
                "model": self._model,
                "encrypted_content": blob,
                "signature_origin": self.issuer or None,
            }
            self._mark_reasoning_item_delta(enc_chunk, item.get("id"))
            self._final_chunks.append(enc_chunk)

        chunk: dict[str, Any] = {
            "id": self._response_id or "chatcmpl-proxy",
            "object": "chat.completion.chunk",
            "created": self._created_at or time.time_ns() // 1_000_000_000,
            "model": self._model,
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": finish_reason,
                }
            ],
        }

        if usage:
            chunk_usage: dict[str, Any] = {
                "prompt_tokens": self._input_tokens,
                "completion_tokens": self._output_tokens,
                "total_tokens": self._input_tokens + self._output_tokens,
            }
            prompt_details, completion_details = self._build_usage_details()
            if prompt_details:
                chunk_usage["prompt_tokens_details"] = prompt_details
            if completion_details:
                chunk_usage["completion_tokens_details"] = completion_details
            chunk["usage"] = chunk_usage

        self._final_chunks.append(chunk)
        return None  # Chunks queued in _final_chunks; adapter flushes them.

    def _handle_error(self, data: dict[str, Any]) -> dict[str, Any] | None:
        error = data.get("error", {})
        return {
            "error": {
                "type": error.get("type", "api_error"),
                "code": error.get("code"),
                "message": error.get("message", "An error occurred"),
                "param": error.get("param"),
            }
        }


_RESPONSES_EVENT_HANDLERS: frozendict[str, Any] = frozendict(
    {
        "response.created": OpenAIResponsesChunkConverter._handle_response_created,
        "response.output_item.added": (OpenAIResponsesChunkConverter._handle_output_item_added),
        "response.output_text.delta": OpenAIResponsesChunkConverter._handle_text_delta,
        "response.output_text.done": OpenAIResponsesChunkConverter._handle_text_done,
        "response.output_text.annotation.added": (
            OpenAIResponsesChunkConverter._handle_annotation_added
        ),
        "response.reasoning.delta": (OpenAIResponsesChunkConverter._handle_reasoning_delta),
        "response.reasoning_text.delta": (OpenAIResponsesChunkConverter._handle_reasoning_delta),
        "response.reasoning_summary_text.delta": (
            OpenAIResponsesChunkConverter._handle_reasoning_delta
        ),
        "response.reasoning.done": (OpenAIResponsesChunkConverter._handle_reasoning_done),
        "response.reasoning_text.done": (OpenAIResponsesChunkConverter._handle_reasoning_done),
        "response.reasoning_summary_text.done": (
            OpenAIResponsesChunkConverter._handle_reasoning_done
        ),
        "response.reasoning_summary_part.added": (
            OpenAIResponsesChunkConverter._handle_reasoning_done
        ),
        "response.reasoning_summary_part.done": (
            OpenAIResponsesChunkConverter._handle_reasoning_done
        ),
        "response.output_item.done": OpenAIResponsesChunkConverter._handle_output_item_done,
        "response.refusal.delta": (OpenAIResponsesChunkConverter._handle_refusal_delta),
        "response.refusal.done": OpenAIResponsesChunkConverter._handle_refusal_done,
        "response.function_call_arguments.delta": (
            OpenAIResponsesChunkConverter._handle_function_call_delta
        ),
        "response.function_call_arguments.done": (
            OpenAIResponsesChunkConverter._handle_function_call_done
        ),
        "response.completed": (OpenAIResponsesChunkConverter._handle_response_finished),
        "response.failed": OpenAIResponsesChunkConverter._handle_response_finished,
        "response.incomplete": OpenAIResponsesChunkConverter._handle_response_finished,
        "error": OpenAIResponsesChunkConverter._handle_error,
    }
)
