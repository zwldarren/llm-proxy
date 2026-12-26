"""OpenAI Responses provider-side streaming chunk converter.

Maps OpenAI Responses API SSE events to canonical ``chat.completion.chunk``
dicts; the adapter owns reading the HTTP stream and framing SSE events.
"""

import time
from dataclasses import dataclass
from typing import Any

import orjson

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
    encrypted_confirmed: bool = False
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
        self._current_message_phase: str | None = None
        self._tool_calls: list[dict[str, Any]] = []
        self._active_tool_calls: dict[str, dict[str, Any]] = {}
        self._active_custom_calls: dict[str, dict[str, Any]] = {}
        self._active_tool_search_calls: dict[str, dict[str, Any]] = {}
        self._logprobs_emitted: bool = False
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
        if item_id:
            return self._active_tool_calls.get(item_id)
        output_index = data.get("output_index")
        if isinstance(output_index, int):
            for record in self._active_tool_calls.values():
                if record.get("output_index") == output_index:
                    return record
        if self._active_tool_calls:
            return next(reversed(self._active_tool_calls.values()))
        return None

    def _resolve_custom_call(self, data: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
        item_id = data.get("item_id")
        if item_id:
            record = self._active_custom_calls.get(item_id)
            return (item_id, record) if record is not None else None
        output_index = data.get("output_index")
        if isinstance(output_index, int):
            for key, record in self._active_custom_calls.items():
                if record.get("output_index") == output_index:
                    return key, record
        if self._active_custom_calls:
            key = next(reversed(self._active_custom_calls))
            return key, self._active_custom_calls[key]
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
        phase = item.get("phase")
        self._current_message_phase = (
            phase
            if self._current_item_type == "message" and phase in ("commentary", "final_answer")
            else None
        )

        if self._current_item_type == "message":
            pass
        elif self._current_item_type == "function_call":
            self._active_tool_calls[self._current_item_id] = {
                "id": self._current_item_id,
                "call_id": item.get("call_id", ""),
                "name": item.get("name", ""),
                "arguments": "",
                "output_index": data.get("output_index"),
            }
        elif self._current_item_type == "custom_tool_call":
            parts: list[str] = []
            initial = item.get("input")
            if isinstance(initial, str) and initial:
                parts.append(initial)
            self._active_custom_calls[self._current_item_id] = {
                "id": self._current_item_id,
                "call_id": item.get("call_id", "") or self._current_item_id,
                "name": item.get("name", ""),
                "input_parts": parts,
                "output_index": data.get("output_index"),
            }
        elif self._current_item_type == "tool_search_call":
            self._active_tool_search_calls[self._current_item_id] = {
                "id": self._current_item_id,
                "call_id": item.get("call_id"),
                "arguments": item.get("arguments")
                if isinstance(item.get("arguments"), dict)
                else {},
                "output_index": data.get("output_index"),
                "execution": item.get("execution"),
                "status": item.get("status"),
            }
        elif self._current_item_type == "reasoning":
            state = self._reasoning_item_state(self._current_item_id)
            encrypted = item.get("encrypted_content")
            if isinstance(encrypted, str) and encrypted and not state.encrypted_confirmed:
                # Added may carry an incomplete blob; done/final is authoritative.
                state.encrypted = encrypted
        # A ``web_search_call`` item needs no tracking: it emits no client-visible
        # chunk, and the billable count belongs to the intake seam (ADR-0025).
        return None

    @staticmethod
    def _canonical_stream_logprobs(raw: Any) -> dict[str, Any] | None:
        def token_dict(entry: dict[str, Any], *, include_top: bool) -> dict[str, Any]:
            top_raw = entry.get("top_logprobs")
            result: dict[str, Any] = {
                "token": entry.get("token", ""),
                "logprob": entry.get("logprob", 0.0),
                "bytes": entry.get("bytes") if isinstance(entry.get("bytes"), list) else None,
            }
            if include_top:
                result["top_logprobs"] = [
                    token_dict(item, include_top=False)
                    for item in (top_raw if isinstance(top_raw, list) else [])
                    if isinstance(item, dict)
                ]
            return result

        if isinstance(raw, dict):
            content_raw = raw.get("content")
            refusal_raw = raw.get("refusal")
            return {
                "content": (
                    [
                        token_dict(item, include_top=True)
                        for item in content_raw
                        if isinstance(item, dict)
                    ]
                    if isinstance(content_raw, list)
                    else None
                ),
                "refusal": (
                    [
                        token_dict(item, include_top=True)
                        for item in refusal_raw
                        if isinstance(item, dict)
                    ]
                    if isinstance(refusal_raw, list)
                    else None
                ),
            }
        if isinstance(raw, list):
            return {
                "content": [
                    token_dict(item, include_top=True) for item in raw if isinstance(item, dict)
                ]
                or None,
                "refusal": None,
            }
        return None

    def _attach_logprobs(self, chunk: dict[str, Any], raw: Any) -> dict[str, Any]:
        shaped = self._canonical_stream_logprobs(raw)
        if shaped is not None:
            chunk["choices"][0]["logprobs"] = shaped
            self._logprobs_emitted = True
        return chunk

    def _handle_text_delta(self, data: dict[str, Any]) -> dict[str, Any] | None:
        delta = data.get("delta", "")
        if not delta:
            return None
        chunk = self._make_content_chunk(delta)
        if self._current_message_phase:
            chunk["choices"][0]["delta"]["phase"] = self._current_message_phase
        if "logprobs" in data:
            self._attach_logprobs(chunk, data.get("logprobs"))
        return chunk

    def _handle_text_done(self, data: dict[str, Any]) -> dict[str, Any] | None:
        if self._logprobs_emitted or "logprobs" not in data:
            return None
        chunk = self._make_content_chunk("")
        chunk["choices"][0]["delta"] = {}
        self._attach_logprobs(chunk, data.get("logprobs"))
        return chunk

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
        if not state.encrypted_confirmed or not encrypted or state.encrypted_emitted:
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

    def _reasoning_chunk(
        self, text: str, item_id: str | None = None, *, is_summary: bool = False
    ) -> dict[str, Any]:
        """Chunk carrying a reasoning delta, with the item's ``encrypted_content``
        attached when known but not yet emitted."""
        reasoning_delta: dict[str, Any] = {"reasoning_content": text}
        if is_summary:
            reasoning_delta["_reasoning_summary"] = True
        state = self._reasoning_item_state(item_id)
        state.text_emitted = True
        encrypted = self._take_unemitted_encrypted(state) if state.encrypted_confirmed else None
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

    def _handle_reasoning_summary_delta(self, data: dict[str, Any]) -> dict[str, Any] | None:
        delta_text = data.get("delta", "")
        if not delta_text:
            return None
        return self._reasoning_chunk(delta_text, data.get("item_id"), is_summary=True)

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
        if isinstance(item, dict) and item.get("type") == "tool_search_call":
            item_id = item.get("id") or data.get("item_id") or self._current_item_id
            record = self._active_tool_search_calls.pop(item_id, None)
            if record is None:
                record = {
                    "id": item_id,
                    "call_id": item.get("call_id"),
                    "arguments": item.get("arguments")
                    if isinstance(item.get("arguments"), dict)
                    else {},
                    "output_index": data.get("output_index"),
                    "execution": item.get("execution"),
                    "status": item.get("status"),
                }
            else:
                if "call_id" in item:
                    record["call_id"] = item.get("call_id")
                if isinstance(item.get("arguments"), dict):
                    record["arguments"] = item["arguments"]
                if item.get("execution") is not None:
                    record["execution"] = item.get("execution")
                if item.get("status") is not None:
                    record["status"] = item.get("status")
            self._tool_calls.append(
                {
                    "id": record.get("id", ""),
                    "item_id": record.get("id", ""),
                    "call_id": record.get("call_id"),
                    "name": "tool_search",
                    "arguments": orjson.dumps(record.get("arguments") or {}).decode(),
                    "variant": "tool_search",
                    "execution": record.get("execution"),
                    "status": record.get("status"),
                }
            )
            return self._make_tool_call_chunk(self._tool_calls[-1], len(self._tool_calls) - 1)
        if isinstance(item, dict) and item.get("type") == "custom_tool_call":
            item_id = item.get("id") or data.get("item_id") or self._current_item_id
            record = self._active_custom_calls.get(item_id)
            if record is None:
                return None
            return self._finish_custom_call(item_id, record, override=item.get("input"))
        if not isinstance(item, dict) or item.get("type") != "reasoning":
            return None

        item_id = item.get("id") or data.get("item_id") or self._current_item_id
        state = self._resolve_reasoning_item_state(item_id)
        encrypted = item.get("encrypted_content")
        if isinstance(encrypted, str) and encrypted:
            if state.encrypted and state.encrypted != encrypted:
                self._emitted_reasoning_encrypted.discard(state.encrypted)
                state.encrypted_emitted = False
            state.encrypted = encrypted
            state.encrypted_confirmed = True

        if not state.text_emitted:
            text = extract_summary_text(item.get("summary", []))
            if text:
                return self._reasoning_chunk(text, item_id, is_summary=True)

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
        delta_payload: dict[str, Any] = {"refusal": delta}
        if self._current_message_phase:
            delta_payload["phase"] = self._current_message_phase
        return {
            "id": self._response_id or "chatcmpl-proxy",
            "object": "chat.completion.chunk",
            "created": self._created_at or time.time_ns() // 1_000_000_000,
            "model": self._model,
            "choices": [
                {
                    "index": 0,
                    "delta": delta_payload,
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
        final_args = data.get("arguments")
        if isinstance(final_args, str):
            finalized["arguments"] = final_args
        else:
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

    def _make_tool_call_chunk(self, record: dict[str, Any], index: int) -> dict[str, Any]:
        variant = record.get("variant", "function")
        call_id = record.get("call_id")
        if variant == "tool_search":
            # A server-executed tool_search has no client call_id; preserve the
            # explicit null rather than substituting the item id.
            chunk_id: str | None = call_id if isinstance(call_id, str) else None
        else:
            chunk_id = call_id or record.get("id", "")
        call_entry: dict[str, Any] = {
            "index": index,
            "id": chunk_id,
            "type": "function",
            "function": {
                "name": record.get("name", ""),
                "arguments": record.get("arguments", ""),
            },
        }
        if variant == "custom":
            call_entry["type"] = "custom"
            call_entry["custom"] = {
                "name": record.get("name", ""),
                "input": record.get("arguments", ""),
            }
        if record.get("item_id") or record.get("id"):
            call_entry["item_id"] = record.get("item_id") or record.get("id")
        if record.get("execution"):
            call_entry["execution"] = record["execution"]
        if record.get("status"):
            call_entry["status"] = record["status"]
        return {
            "id": self._response_id or "chatcmpl-proxy",
            "object": "chat.completion.chunk",
            "created": self._created_at or time.time_ns() // 1_000_000_000,
            "model": self._model,
            "choices": [
                {
                    "index": 0,
                    "delta": {"tool_calls": [call_entry]},
                    "finish_reason": None,
                }
            ],
        }

    def _finish_custom_call(
        self, key: str, record: dict[str, Any], *, override: Any = None
    ) -> dict[str, Any]:
        self._active_custom_calls.pop(key, None)
        if isinstance(override, str):
            input_text = override
        else:
            input_text = "".join(
                part for part in record.get("input_parts", []) if isinstance(part, str)
            )
        finalized = {
            "id": record.get("id", ""),
            "call_id": record.get("call_id", ""),
            "name": record.get("name", ""),
            "arguments": input_text,
            "variant": "custom",
        }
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
                                "id": record.get("call_id") or record.get("id", ""),
                                "type": "custom",
                                "custom": {
                                    "name": record.get("name", ""),
                                    "input": input_text,
                                },
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ],
        }

    def _handle_custom_call_delta(self, data: dict[str, Any]) -> dict[str, Any] | None:
        resolved = self._resolve_custom_call(data)
        if resolved is None:
            return None
        _key, record = resolved
        delta = data.get("delta")
        if isinstance(delta, str) and delta:
            parts = record.setdefault("input_parts", [])
            if isinstance(parts, list):
                parts.append(delta)
        elif isinstance(data.get("input"), str):
            record.setdefault("input_parts", []).append(data["input"])
        return None

    def _handle_custom_call_done(self, data: dict[str, Any]) -> dict[str, Any] | None:
        resolved = self._resolve_custom_call(data)
        if resolved is None:
            return None
        key, record = resolved
        override = data.get("input")
        if not isinstance(override, str) and isinstance(data.get("arguments"), str):
            override = data["arguments"]
        return self._finish_custom_call(key, record, override=override)

    def _resolve_tool_search(self, data: dict[str, Any]) -> dict[str, Any] | None:
        item_id = data.get("item_id")
        if item_id:
            return self._active_tool_search_calls.get(item_id)
        if self._active_tool_search_calls:
            return next(reversed(self._active_tool_search_calls.values()))
        return None

    def _handle_tool_search_call_delta(self, data: dict[str, Any]) -> dict[str, Any] | None:
        self._resolve_tool_search(data)
        return None

    def _handle_tool_search_call_done(self, data: dict[str, Any]) -> dict[str, Any] | None:
        record = self._resolve_tool_search(data)
        if record is not None:
            args = data.get("arguments")
            if isinstance(args, dict):
                record["arguments"] = args
        return None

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
        incomplete_reason: str | None = None
        if self._status == "completed":
            finish_reason = "stop" if not self._tool_calls else "tool_calls"
        elif self._status == "incomplete":
            details = response.get("incomplete_details")
            incomplete_reason = details.get("reason") if isinstance(details, dict) else None
            finish_reason = "content_filter" if incomplete_reason == "content_filter" else "length"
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
                if state.encrypted != encrypted:
                    self._emitted_reasoning_encrypted.discard(state.encrypted or "")
                    state.encrypted_emitted = False
                    state.encrypted = encrypted
                state.encrypted_confirmed = True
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

        for key in list(self._active_custom_calls):
            record = self._active_custom_calls.get(key)
            if record is not None:
                self._final_chunks.append(self._finish_custom_call(key, record))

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
        if incomplete_reason:
            chunk["incomplete_reason"] = incomplete_reason
        service_tier = response.get("service_tier")
        if isinstance(service_tier, str) and service_tier:
            chunk["service_tier"] = service_tier
        if finish_reason == "error":
            upstream_error = response.get("error")
            if isinstance(upstream_error, dict):
                chunk["error"] = dict(upstream_error)
            else:
                chunk["error"] = {
                    "message": "Provider returned a failed response.",
                    "type": "api_error",
                    "param": None,
                    "code": "provider_error",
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
        nested = data.get("error")
        error = nested if isinstance(nested, dict) else {}
        # Responses ``error`` events use a flat top-level shape; the nested form
        # appears on some compatible upstreams. Read both, nested taking priority.
        source = error if error else data
        error_type = source.get("type") or data.get("type") or "api_error"
        if not isinstance(error_type, str) or error_type == "error":
            error_type = "api_error"
        code = source.get("code")
        param = source.get("param")
        message = source.get("message") or "An error occurred"
        return {
            "error": {
                "type": error_type,
                "code": code if isinstance(code, str) or code is None else str(code),
                "message": message if isinstance(message, str) else str(message),
                "param": param if isinstance(param, str) else None,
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
            OpenAIResponsesChunkConverter._handle_reasoning_summary_delta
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
        "response.custom_tool_call_input.delta": (
            OpenAIResponsesChunkConverter._handle_custom_call_delta
        ),
        "response.custom_tool_call_input.done": (
            OpenAIResponsesChunkConverter._handle_custom_call_done
        ),
        "response.custom_tool_call_arguments.delta": (
            OpenAIResponsesChunkConverter._handle_custom_call_delta
        ),
        "response.custom_tool_call_arguments.done": (
            OpenAIResponsesChunkConverter._handle_custom_call_done
        ),
        "response.tool_search_call_arguments.delta": (
            OpenAIResponsesChunkConverter._handle_tool_search_call_delta
        ),
        "response.tool_search_call_arguments.done": (
            OpenAIResponsesChunkConverter._handle_tool_search_call_done
        ),
        "response.completed": (OpenAIResponsesChunkConverter._handle_response_finished),
        "response.failed": OpenAIResponsesChunkConverter._handle_response_finished,
        "response.incomplete": OpenAIResponsesChunkConverter._handle_response_finished,
        "error": OpenAIResponsesChunkConverter._handle_error,
    }
)
