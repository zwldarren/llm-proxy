"""Event factory for OpenResponses streaming: one builder per SSE event, each
incrementing the shared sequence number."""

import time
from collections.abc import Mapping
from typing import Any

import orjson

from llm_proxy.core.reasoning_cache import try_cache_reasoning_from_responses_output
from llm_proxy.core.reasoning_credentials import tag_credential
from llm_proxy.observability.logger import get_logger
from llm_proxy.protocols.openresponses.usage_payload import build_usage_payload

logger = get_logger(__name__)


def _create_output_text_part(
    text: str, annotations: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Create a schema-complete OpenResponses output_text content part."""
    return {
        "type": "output_text",
        "text": text,
        "annotations": list(annotations) if annotations else [],
        "logprobs": [],
    }


def _create_summary_text_part(text: str) -> dict[str, Any]:
    """Create a schema-complete summary_text content part."""
    return {
        "type": "summary_text",
        "text": text,
    }


def _create_reasoning_text_part(text: str) -> dict[str, Any]:
    """Create a reasoning_text content part (the carrier DeepSeek reads)."""
    return {
        "type": "reasoning_text",
        "text": text,
    }


def _reasoning_credential(state: Any, item_index: int) -> tuple[str | None, str | None]:
    """``(payload, issuer)`` for a reasoning item: captured blob, else signature.

    Per-item attribution wins. A blob captured after its item opened is attributed on
    first use, oldest first, so interleaved multi-item streams keep each blob on the
    item that produced it. Otherwise an Anthropic thinking signature is bridged into
    ``encrypted_content``, the only Responses field that round-trips it. The issuer
    rides along so the emitted value can carry its provenance tag."""
    encrypted = state.reasoning_encrypted_contents.get(item_index)
    if encrypted:
        return encrypted, state.reasoning_encrypted_origins.get(item_index)
    if state.pending_reasoning_encrypted:
        encrypted, origin = state.pending_reasoning_encrypted.pop(0)
        state.reasoning_encrypted_contents[item_index] = encrypted
        if origin:
            state.reasoning_encrypted_origins[item_index] = origin
        return encrypted, origin
    signature = state.reasoning_signatures.get(item_index)
    if signature:
        return signature, state.reasoning_signature_origins.get(item_index)
    return None, None


def _reasoning_encrypted_content(state: Any, item_index: int) -> str | None:
    """Encrypted content for a reasoning item: captured payload, else signature fallback."""
    payload, _origin = _reasoning_credential(state, item_index)
    return payload


def _build_openresponses_response(
    *,
    response_id: str,
    created_at: int,
    status: str,
    model: str,
    output: list[dict[str, Any]],
    input_tokens: int,
    output_tokens: int,
    completed_at: int | None = None,
    incomplete_details: dict[str, Any] | None = None,
    reasoning: dict[str, Any] | None = None,
    cached_tokens: int = 0,
    cache_write_tokens: int = 0,
    cache_write_long_tokens: int = 0,
    reasoning_tokens: int = 0,
    input_details: Mapping[str, Any] | None = None,
    output_details: Mapping[str, Any] | None = None,
    usage_none: bool = False,
    error: dict[str, Any] | None = None,
    store: bool = False,
    # Optional (nullable) on the official ``Response`` type, but the non-streaming
    # formatter always emits the key and the parity test compares the two bodies' key
    # sets (test_openresponses_streaming_parity.py).
    access_programs: Any | None = None,
    previous_response_id: str | None = None,
    instructions: str | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = "auto",
    truncation: str = "disabled",
    parallel_tool_calls: bool = True,
    text: Any | None = None,
    top_p: float = 1.0,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
    top_logprobs: int = 0,
    temperature: float = 1.0,
    max_output_tokens: int | None = None,
    max_tool_calls: int | None = None,
    background: bool = False,
    service_tier: str = "default",
    metadata: dict[str, str] | None = None,
    safety_identifier: str | None = None,
    prompt_cache_key: str | None = None,
) -> dict[str, Any]:
    """Build a schema-complete OpenResponses response payload for streaming completion."""
    if usage_none:
        usage: dict[str, Any] | None = None
    else:
        usage = build_usage_payload(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
            cache_write_tokens=cache_write_tokens,
            cache_write_long_tokens=cache_write_long_tokens,
            reasoning_tokens=reasoning_tokens,
            input_details=input_details,
            output_details=output_details,
        )
    return {
        "id": response_id,
        "object": "response",
        "created_at": created_at,
        "completed_at": completed_at,
        "status": status,
        "model": model,
        "previous_response_id": previous_response_id,
        "instructions": instructions,
        "output": output,
        "error": error,
        "tools": tools or [],
        "tool_choice": tool_choice,
        "truncation": truncation,
        "parallel_tool_calls": parallel_tool_calls,
        "text": text or {"format": {"type": "text"}},
        "top_p": top_p,
        "presence_penalty": presence_penalty,
        "frequency_penalty": frequency_penalty,
        "top_logprobs": top_logprobs,
        "temperature": temperature,
        "reasoning": reasoning,
        "usage": usage,
        "max_output_tokens": max_output_tokens,
        "max_tool_calls": max_tool_calls,
        "store": store,
        "access_programs": access_programs,
        "background": background,
        "service_tier": service_tier,
        "metadata": metadata or {},
        "safety_identifier": safety_identifier,
        "prompt_cache_key": prompt_cache_key,
        "incomplete_details": incomplete_details,
    }


class StreamingEventFactory:
    """Build schema-conformant OpenResponses SSE events, one sequence number each."""

    def __init__(
        self,
        state: Any,  # OpenResponsesStreamingState - avoids circular import
        response_id: str,
        model: str,
    ) -> None:
        self.state = state
        self.response_id = response_id
        self.model = model

    def _echo_kwargs(self) -> dict[str, Any]:
        """Request-field echo for response snapshots, mirroring the non-streaming formatter."""
        s = self.state
        return {
            "previous_response_id": getattr(s, "previous_response_id", None),
            "instructions": getattr(s, "instructions", None),
            "tools": getattr(s, "raw_tools", None),
            "tool_choice": (
                s.tool_choice if getattr(s, "tool_choice", None) is not None else "auto"
            ),
            "truncation": getattr(s, "truncation", None) or "disabled",
            "parallel_tool_calls": (
                True if getattr(s, "parallel_tool_calls", None) is None else s.parallel_tool_calls
            ),
            "text": getattr(s, "text", None),
            "top_p": s.top_p if getattr(s, "top_p", None) is not None else 1.0,
            "presence_penalty": (
                s.presence_penalty if getattr(s, "presence_penalty", None) is not None else 0.0
            ),
            "frequency_penalty": (
                s.frequency_penalty if getattr(s, "frequency_penalty", None) is not None else 0.0
            ),
            "top_logprobs": getattr(s, "top_logprobs", None) or 0,
            "temperature": s.temperature if getattr(s, "temperature", None) is not None else 1.0,
            "max_output_tokens": getattr(s, "max_output_tokens", None),
            "max_tool_calls": getattr(s, "max_tool_calls", None),
            "background": bool(getattr(s, "background", None)),
            "service_tier": getattr(s, "service_tier", None) or "default",
            "metadata": getattr(s, "metadata", None),
            "safety_identifier": getattr(s, "safety_identifier", None),
            "prompt_cache_key": getattr(s, "prompt_cache_key", None),
        }

    def _restore_name_and_namespace(self, name: str) -> tuple[str, str | None]:
        """Restore a tool's short name and namespace from the namespace mapping.

        Accepts the flattened definition name or the short name models often echo."""
        from llm_proxy.serialization.responses_toolkit.namespace import (
            restore_tool_name,
        )

        return restore_tool_name(self.state.namespace_map, name)

    def _set_call_name(self, item: dict[str, Any], name: str) -> None:
        """Set a call item's name, restoring the namespace when flattened."""
        restored_name, namespace = self._restore_name_and_namespace(name)
        item["name"] = restored_name
        if namespace:
            item["namespace"] = namespace

    def _set_tool_call_args(self, item: dict[str, Any], item_index: int) -> None:
        """Set tool-call-specific arguments on an item from accumulated state."""
        item_type = item.get("type")
        args = self.state.accumulated_tool_args.get(item_index, "")
        if item_type == "custom_tool_call":
            from llm_proxy.protocols.openresponses.serializer import (
                unwrap_custom_tool_arguments,
            )

            item["input"] = unwrap_custom_tool_arguments(args)
        elif item_type == "tool_search_call":
            item["execution"] = self.state.tool_call_executions.get(item_index, "client")
            if item_index in self.state.tool_call_statuses:
                item["status"] = self.state.tool_call_statuses[item_index]
            try:
                item["arguments"] = orjson.loads(args) if args else {}
            except orjson.JSONDecodeError:
                item["arguments"] = {}
        else:
            item["arguments"] = args

    def _create_sse_event(self, event_type: str, data: dict[str, Any]) -> str:
        """Emit one SSE frame, incrementing the sequence number.

        Spec: the ``event:`` field MUST match the ``type`` in the body."""
        self.state.sequence_number += 1
        data["sequence_number"] = self.state.sequence_number
        data_str = orjson.dumps(data).decode()
        # Spec: the event field MUST match the type in the event body.
        return f"event: {event_type}\ndata: {data_str}\n\n"

    def _create_response_created_event(self) -> str:
        data = {
            "type": "response.created",
            "response": _build_openresponses_response(
                response_id=self.response_id,
                created_at=self.state.created_at,
                completed_at=None,
                status="in_progress",
                model=self.model,
                output=[],
                input_tokens=0,
                output_tokens=0,
                reasoning=self.state.reasoning,
                usage_none=True,
                store=self.state.store,
                **self._echo_kwargs(),
            ),
        }
        return self._create_sse_event("response.created", data)

    def _create_response_in_progress_event(self) -> str:
        data = {
            "type": "response.in_progress",
            "response": _build_openresponses_response(
                response_id=self.response_id,
                created_at=self.state.created_at,
                completed_at=None,
                status="in_progress",
                model=self.model,
                output=[],
                input_tokens=self.state.input_tokens,
                output_tokens=self.state.output_tokens,
                reasoning=self.state.reasoning,
                usage_none=True,
                store=self.state.store,
                **self._echo_kwargs(),
            ),
        }
        return self._create_sse_event("response.in_progress", data)

    def _create_output_item_added_event(
        self,
        item_id: str,
        item_type: str,
        call_id: str | None = None,
        name: str | None = None,
        thought_signature: str | None = None,
        action: dict[str, Any] | None = None,
        item_index: int | None = None,
    ) -> str:
        """Create response.output_item.added.

        ``item_index`` is explicit for parallel tool calls and falls back to
        ``current_item_index``."""
        item: dict[str, Any] = {
            "id": item_id,
            "type": item_type,
        }

        include_call_id = item_type in (
            "function_call",
            "tool_search_call",
            "custom_tool_call",
        ) and (bool(call_id) or item_type == "tool_search_call")
        if include_call_id:
            item["call_id"] = call_id
            item["status"] = "in_progress"
            if item_type == "function_call":
                item["arguments"] = ""
            elif item_type == "tool_search_call":
                idx = item_index if item_index is not None else self.state.current_item_index
                item["execution"] = self.state.tool_call_executions.get(idx, "client")
                item["arguments"] = {}
            elif item_type == "custom_tool_call":
                item["input"] = ""
            if name and item_type != "tool_search_call":
                self._set_call_name(item, name)
            if thought_signature:
                origin_index = (
                    item_index if item_index is not None else self.state.current_item_index
                )
                item["thought_signature"] = tag_credential(
                    self.state.tool_call_thought_signature_origins.get(origin_index),
                    thought_signature,
                )
        elif item_type == "message":
            item["status"] = "in_progress"
            item["role"] = "assistant"
            item["content"] = []
            item["phase"] = (
                self.state.pending_items.get(
                    item_index if item_index is not None else self.state.current_item_index, {}
                ).get("phase")
                or "final_answer"
            )
        elif item_type == "reasoning":
            item["status"] = "in_progress"
            item["content"] = []
            item["summary"] = []
            if self.state.pending_reasoning_encrypted:
                # The blob arrived with (or just before) this item's first
                # reasoning delta: attribute the oldest unattributed blob.
                blob, blob_origin = self.state.pending_reasoning_encrypted.pop(0)
                self.state.reasoning_encrypted_contents[self.state.current_item_index] = blob
                if blob_origin:
                    self.state.reasoning_encrypted_origins[self.state.current_item_index] = (
                        blob_origin
                    )
        elif item_type == "web_search_call":
            item["status"] = "completed"
            if action:
                item["action"] = action
        elif item_type == "output_audio":
            # ``ResponseOutputAudio`` has neither ``id`` nor ``status``: the spec's
            # message content cannot hold audio, so it is a standalone item.
            item.pop("id")
            item["data"] = ""
            item["transcript"] = ""

        output_index = item_index if item_index is not None else self.state.current_item_index
        data = {
            "type": "response.output_item.added",
            "output_index": output_index,
            "item": item,
        }
        return self._create_sse_event("response.output_item.added", data)

    @staticmethod
    def _build_content_part(
        content_type: str,
        text: str = "",
        annotations: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Create a schema-complete content part dict for the given type."""
        part: dict[str, Any] = {"type": content_type}
        if content_type == "output_text":
            part["annotations"] = list(annotations) if annotations else []
            part["logprobs"] = []
            part["text"] = text
        elif content_type == "refusal":
            part["refusal"] = text
        elif content_type == "reasoning_text":
            part["text"] = text
            part["annotations"] = []
            part["logprobs"] = []
        return part

    def _create_content_part_added_event(
        self,
        item_index: int,
        content_index: int,
        content_type: str,
        item_id: str | None = None,
    ) -> str:
        part = self._build_content_part(content_type)

        data: dict[str, Any] = {
            "type": "response.content_part.added",
            "output_index": item_index,
            "content_index": content_index,
            "part": part,
        }
        if item_id:
            data["item_id"] = item_id
        return self._create_sse_event("response.content_part.added", data)

    def _create_output_text_delta_event(
        self,
        item_index: int,
        content_index: int,
        text: str,
        item_id: str | None = None,
    ) -> str:
        data: dict[str, Any] = {
            "type": "response.output_text.delta",
            "output_index": item_index,
            "content_index": content_index,
            "delta": text,
            "logprobs": [],
        }
        if item_id:
            data["item_id"] = item_id
        return self._create_sse_event("response.output_text.delta", data)

    def _create_reasoning_summary_part_added_event(
        self,
        item_index: int,
        summary_index: int,
        item_id: str | None = None,
    ) -> str:
        data: dict[str, Any] = {
            "type": "response.reasoning_summary_part.added",
            "output_index": item_index,
            "summary_index": summary_index,
            "part": _create_summary_text_part(""),
        }
        if item_id:
            data["item_id"] = item_id
        return self._create_sse_event("response.reasoning_summary_part.added", data)

    def _create_reasoning_summary_text_delta_event(
        self,
        item_index: int,
        summary_index: int,
        text: str,
        item_id: str | None = None,
    ) -> str:
        data: dict[str, Any] = {
            "type": "response.reasoning_summary_text.delta",
            "output_index": item_index,
            "summary_index": summary_index,
            "delta": text,
        }
        if item_id:
            data["item_id"] = item_id
        return self._create_sse_event("response.reasoning_summary_text.delta", data)

    def _create_reasoning_summary_text_done_event(
        self,
        item_index: int,
        summary_index: int,
        text: str,
        item_id: str | None = None,
    ) -> str:
        data: dict[str, Any] = {
            "type": "response.reasoning_summary_text.done",
            "output_index": item_index,
            "summary_index": summary_index,
            "text": text,
        }
        if item_id:
            data["item_id"] = item_id
        return self._create_sse_event("response.reasoning_summary_text.done", data)

    def _create_reasoning_summary_part_done_event(
        self,
        item_index: int,
        summary_index: int,
        text: str,
        item_id: str | None = None,
    ) -> str:
        data: dict[str, Any] = {
            "type": "response.reasoning_summary_part.done",
            "output_index": item_index,
            "summary_index": summary_index,
            "part": _create_summary_text_part(text),
        }
        if item_id:
            data["item_id"] = item_id
        return self._create_sse_event("response.reasoning_summary_part.done", data)

    def _create_function_call_arguments_delta_event(
        self,
        item_index: int,
        text: str,
        item_id: str | None = None,
    ) -> str:
        data: dict[str, Any] = {
            "type": "response.function_call_arguments.delta",
            "output_index": item_index,
            "delta": text,
        }
        if item_id:
            data["item_id"] = item_id
        return self._create_sse_event("response.function_call_arguments.delta", data)

    def _create_function_call_arguments_done_event(
        self,
        item_index: int,
        arguments: str,
        item_id: str | None = None,
    ) -> str:
        data: dict[str, Any] = {
            "type": "response.function_call_arguments.done",
            "output_index": item_index,
            "arguments": arguments,
        }
        if item_id:
            data["item_id"] = item_id
        return self._create_sse_event("response.function_call_arguments.done", data)

    def _create_custom_tool_call_input_delta_event(
        self,
        item_index: int,
        text: str,
        item_id: str | None = None,
    ) -> str:
        data: dict[str, Any] = {
            "type": "response.custom_tool_call_input.delta",
            "output_index": item_index,
            "delta": text,
        }
        if item_id:
            data["item_id"] = item_id
        return self._create_sse_event("response.custom_tool_call_input.delta", data)

    def _create_custom_tool_call_input_done_event(
        self,
        item_index: int,
        input_text: str,
        item_id: str | None = None,
    ) -> str:
        data: dict[str, Any] = {
            "type": "response.custom_tool_call_input.done",
            "output_index": item_index,
            "input": input_text,
        }
        if item_id:
            data["item_id"] = item_id
        return self._create_sse_event("response.custom_tool_call_input.done", data)

    def _create_refusal_delta_event(
        self,
        item_index: int,
        content_index: int,
        text: str,
        item_id: str | None = None,
    ) -> str:
        data: dict[str, Any] = {
            "type": "response.refusal.delta",
            "output_index": item_index,
            "content_index": content_index,
            "delta": text,
        }
        if item_id:
            data["item_id"] = item_id
        return self._create_sse_event("response.refusal.delta", data)

    def _create_refusal_done_event(
        self,
        item_index: int,
        content_index: int,
        text: str,
        item_id: str | None = None,
    ) -> str:
        data: dict[str, Any] = {
            "type": "response.refusal.done",
            "output_index": item_index,
            "content_index": content_index,
            "refusal": text,
        }
        if item_id:
            data["item_id"] = item_id
        return self._create_sse_event("response.refusal.done", data)

    def _create_audio_delta_event(self, delta: str) -> str:
        """Create ``response.audio.delta`` for one base64 audio chunk.

        The event carries no item reference in the spec: audio is its own output
        item (``output_audio``), announced once by ``output_item.added``.
        """
        return self._create_sse_event(
            "response.audio.delta",
            {"type": "response.audio.delta", "response_id": self.response_id, "delta": delta},
        )

    def _create_audio_done_event(self) -> str:
        return self._create_sse_event(
            "response.audio.done",
            {"type": "response.audio.done", "response_id": self.response_id},
        )

    def _create_audio_transcript_delta_event(self, delta: str) -> str:
        return self._create_sse_event(
            "response.audio.transcript.delta",
            {
                "type": "response.audio.transcript.delta",
                "response_id": self.response_id,
                "delta": delta,
            },
        )

    def _create_audio_transcript_done_event(self) -> str:
        return self._create_sse_event(
            "response.audio.transcript.done",
            {"type": "response.audio.transcript.done", "response_id": self.response_id},
        )

    def _create_output_text_done_event(
        self,
        item_index: int,
        content_index: int,
        text: str,
        item_id: str | None = None,
    ) -> str:
        data: dict[str, Any] = {
            "type": "response.output_text.done",
            "output_index": item_index,
            "content_index": content_index,
            "text": text,
            "logprobs": [],
        }
        if item_id:
            data["item_id"] = item_id
        return self._create_sse_event("response.output_text.done", data)

    def _create_content_done_event(
        self,
        item_index: int,
        content_index: int,
        text: str,
        item_id: str | None = None,
        content_type: str = "output_text",
        item_type: str = "message",
    ) -> str:
        """Dispatch to refusal.done, reasoning_summary_text.done or output_text.done."""
        if content_type == "refusal":
            return self._create_refusal_done_event(
                item_index=item_index,
                content_index=content_index,
                text=text,
                item_id=item_id,
            )
        if item_type == "reasoning":
            return self._create_reasoning_summary_text_done_event(
                item_index=item_index,
                summary_index=0,
                text=text,
                item_id=item_id,
            )
        return self._create_output_text_done_event(
            item_index=item_index,
            content_index=content_index,
            text=text,
            item_id=item_id,
        )

    def _create_content_part_done_event(
        self,
        item_index: int,
        content_index: int,
        item_id: str | None = None,
        content_type: str = "output_text",
        text: str = "",
        annotations: list[dict[str, Any]] | None = None,
    ) -> str:
        """Create response.content_part.done; ``annotations`` apply to output_text parts."""
        part = self._build_content_part(content_type, text, annotations)

        data: dict[str, Any] = {
            "type": "response.content_part.done",
            "output_index": item_index,
            "content_index": content_index,
            "part": part,
        }
        if item_id:
            data["item_id"] = item_id
        return self._create_sse_event("response.content_part.done", data)

    def _create_annotation_added_event(
        self,
        item_index: int,
        content_index: int,
        annotation_index: int,
        annotation: dict[str, Any],
        item_id: str,
    ) -> str:
        """Create response.output_text.annotation.added for the text part streaming now.

        Mirrors the upstream Responses event so the converted path matches native
        passthrough. ``item_id`` is always present: the official schema requires it."""
        data: dict[str, Any] = {
            "type": "response.output_text.annotation.added",
            "item_id": item_id,
            "output_index": item_index,
            "content_index": content_index,
            "annotation_index": annotation_index,
            "annotation": annotation,
        }
        return self._create_sse_event("response.output_text.annotation.added", data)

    def _create_output_item_done_event(
        self,
        item_id: str,
        item_index: int,
        item_type: str,
        status: str = "completed",
        content_type: str = "output_text",
        text: str = "",
        annotations: list[dict[str, Any]] | None = None,
    ) -> str:
        """Create response.output_item.done, filling the item shape for its type.

        ``annotations`` apply to the output_text part of a message item."""
        if item_type == "output_audio":
            data = {
                "type": "response.output_item.done",
                "output_index": item_index,
                "item": self._audio_item(item_index),
            }
            return self._create_sse_event("response.output_item.done", data)

        item: dict[str, Any] = {
            "id": item_id,
            "type": item_type,
            "status": status,
        }

        if item_type == "message":
            item["role"] = "assistant"
            item["content"] = []
            item["phase"] = (
                self.state.pending_items.get(item_index, {}).get("phase") or "final_answer"
            )
            if text:
                item["content"].append(self._build_content_part(content_type, text, annotations))
        elif item_type == "reasoning":
            # Plaintext rides both carriers: ``summary`` (OpenAI) and
            # ``content``/``reasoning_text`` (DeepSeek reads only that shape).
            item["content"] = [_create_reasoning_text_part(text)] if text else []
            item["summary"] = []
            if text:
                item["summary"].append(_create_summary_text_part(text))
            encrypted, encrypted_origin = _reasoning_credential(self.state, item_index)
            if encrypted:
                item["encrypted_content"] = tag_credential(encrypted_origin, encrypted)
        elif item_type in ("custom_tool_call", "function_call", "tool_search_call"):
            self._set_tool_call_args(item, item_index)
            if item_type == "tool_search_call":
                if item_index in self.state.tool_search_call_ids:
                    item["call_id"] = self.state.tool_search_call_ids[item_index]
            elif item_index in self.state.tool_call_ids:
                item["call_id"] = self.state.tool_call_ids[item_index]
            if item_type != "tool_search_call" and item_index in self.state.tool_call_names:
                name = self.state.tool_call_names[item_index]
                self._set_call_name(item, name)
            if item_index in self.state.tool_call_thought_signatures:
                item["thought_signature"] = tag_credential(
                    self.state.tool_call_thought_signature_origins.get(item_index),
                    self.state.tool_call_thought_signatures[item_index],
                )
        elif item_type == "web_search_call":
            pending = self.state.pending_items.get(item_index, {})
            action = pending.get("action")
            if action:
                item["action"] = action

        data = {
            "type": "response.output_item.done",
            "output_index": item_index,
            "item": item,
        }
        return self._create_sse_event("response.output_item.done", data)

    def _audio_item(self, item_index: int) -> dict[str, Any]:
        """The spec's ``ResponseOutputAudio`` item, from the accumulated chunks."""
        bucket = self.state.accumulated_audio.get(item_index, {})
        return {
            "type": "output_audio",
            "data": bucket.get("data", ""),
            "transcript": bucket.get("transcript", ""),
        }

    def _create_response_completed_event(
        self,
        status: str = "completed",
        input_tokens: int = 0,
        output_tokens: int = 0,
        incomplete_reason: str | None = None,
    ) -> str:
        """Create response.completed (``incomplete_reason`` only when incomplete)."""
        incomplete_details = (
            {"reason": incomplete_reason}
            if status == "incomplete" and incomplete_reason is not None
            else None
        )
        response_payload = _build_openresponses_response(
            response_id=self.response_id,
            created_at=self.state.created_at,
            completed_at=int(time.time()),
            status=status,
            model=self.model,
            output=self._build_final_output(),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            incomplete_details=incomplete_details,
            reasoning=self.state.reasoning,
            cached_tokens=self.state.cached_tokens,
            cache_write_tokens=self.state.cache_write_tokens,
            cache_write_long_tokens=self.state.cache_write_long_tokens,
            reasoning_tokens=self.state.reasoning_tokens,
            input_details=self.state.input_details,
            output_details=self.state.output_details,
            store=self.state.store,
            **self._echo_kwargs(),
        )
        # Keep the completed snapshot so the streaming processor can persist it
        # (store=true) for follow-up previous_response_id continuations and
        # GET /v1/responses/{id}.
        self.state.final_response_payload = response_payload
        data = {
            "type": "response.completed",
            "response": response_payload,
        }
        return self._create_sse_event("response.completed", data)

    def _create_response_failed_event(
        self,
        error_code: str = "server_error",
        error_message: str = "An error occurred during response generation",
        input_tokens: int = 0,
        output_tokens: int = 0,
        *,
        error_type: str | None = None,
        error_param: str | None = None,
    ) -> str:
        """Create the spec's streaming error pair: ``error`` then ``response.failed``."""
        error_payload = {
            "type": error_type or error_code,
            "code": error_code,
            "message": error_message,
            "param": error_param,
        }
        # Error event (spec ErrorStreamingEvent).
        error_event = self._create_sse_event("error", {"type": "error", "error": error_payload})
        # response.failed event with the failed snapshot (spec
        # ResponseFailedStreamingEvent; the error lives in response.error).
        failed_event = self._create_sse_event(
            "response.failed",
            {
                "type": "response.failed",
                "response": _build_openresponses_response(
                    response_id=self.response_id,
                    created_at=self.state.created_at,
                    completed_at=int(time.time()),
                    status="failed",
                    model=self.model,
                    output=self._build_final_output(),
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    reasoning=self.state.reasoning,
                    usage_none=True,
                    store=self.state.store,
                    error={
                        "type": error_type or error_code,
                        "code": error_code,
                        "message": error_message,
                        "param": error_param,
                    },
                    **self._echo_kwargs(),
                ),
            },
        )
        return error_event + failed_event

    def _create_response_incomplete_event(
        self,
        input_tokens: int = 0,
        output_tokens: int = 0,
        reason: str = "max_output_tokens",
    ) -> str:
        """Create response.incomplete; ``reason`` is ``max_output_tokens`` or ``content_filter``."""
        output = self._build_final_output()
        # Spec: an item ending in a terminal incomplete state MUST be the last one
        # emitted, and the response MUST be incomplete. ``format_response`` applies the
        # same rule, and the snapshot must agree with it. ``output_audio`` carries no
        # status field, so it takes no terminal marking.
        if output and "status" in output[-1]:
            output[-1]["status"] = "incomplete"
        response_payload = _build_openresponses_response(
            response_id=self.response_id,
            created_at=self.state.created_at,
            completed_at=int(time.time()),
            status="incomplete",
            model=self.model,
            output=output,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            incomplete_details={"reason": reason},
            reasoning=self.state.reasoning,
            cached_tokens=self.state.cached_tokens,
            cache_write_tokens=self.state.cache_write_tokens,
            cache_write_long_tokens=self.state.cache_write_long_tokens,
            reasoning_tokens=self.state.reasoning_tokens,
            input_details=self.state.input_details,
            output_details=self.state.output_details,
            store=self.state.store,
            **self._echo_kwargs(),
        )
        # Keep the incomplete snapshot persistable, mirroring the completed path.
        self.state.final_response_payload = response_payload
        data = {
            "type": "response.incomplete",
            "response": response_payload,
        }
        return self._create_sse_event("response.incomplete", data)

    def _build_final_output(self) -> list[dict[str, Any]]:
        """Build the final response output array from accumulated streaming state."""
        logger.debug(
            f"Streaming._build_final_output called: response_id={self.response_id}, "
            f"pending_items={len(self.state.pending_items)}"
        )
        output: list[dict[str, Any]] = []
        combined_indices = sorted(
            {*self.state.pending_items.keys(), *self.state.adopted_output_items.keys()}
        )
        for item_index in combined_indices:
            if (
                item_index in self.state.adopted_output_items
                and item_index not in self.state.pending_items
            ):
                output.append(dict(self.state.adopted_output_items[item_index]))
                continue
            item = self.state.pending_items[item_index]
            item_id = item["id"]
            item_type = item["type"]

            if item_type == "output_audio":
                output.append(self._audio_item(item_index))
                continue

            if item_type in ("custom_tool_call", "function_call", "tool_search_call"):
                if item_type == "tool_search_call":
                    call_id_value = self.state.tool_search_call_ids.get(item_index)
                else:
                    call_id_value = self.state.tool_call_ids.get(item_index, item_id)
                call_item: dict[str, Any] = {
                    "type": item_type,
                    "id": item_id,
                    "call_id": call_id_value,
                    "status": self.state.tool_call_statuses.get(item_index, "completed"),
                }
                if item_type != "tool_search_call":
                    self._set_call_name(call_item, self.state.tool_call_names.get(item_index, ""))
                self._set_tool_call_args(call_item, item_index)
                if item_index in self.state.tool_call_thought_signatures:
                    call_item["thought_signature"] = tag_credential(
                        self.state.tool_call_thought_signature_origins.get(item_index),
                        self.state.tool_call_thought_signatures[item_index],
                    )
                output.append(call_item)
                continue

            if item_type == "web_search_call":
                ws_item: dict[str, Any] = {
                    "type": "web_search_call",
                    "id": item_id,
                    "status": item.get("status", "completed"),
                }
                action = item.get("action")
                if action:
                    ws_item["action"] = action
                output.append(ws_item)
                continue

            content_index = self.state.current_content_index.get(item_index, 0)
            key = (item_index, content_index)
            text = self.state.accumulated_text.get(key, "")
            content_type = self.state.content_types.get(key, "output_text")

            if item_type == "reasoning":
                summary_explicit = self.state.reasoning_summary_text.get((item_index, 0), "")
                reasoning_item: dict[str, Any] = {
                    "type": "reasoning",
                    "id": item_id,
                    "status": "completed",
                    "content": [_create_reasoning_text_part(text)] if text else [],
                    "summary": [],
                }
                if summary_explicit:
                    reasoning_item["summary"].append(_create_summary_text_part(summary_explicit))
                elif text:
                    reasoning_item["summary"].append(_create_summary_text_part(text))
                encrypted, encrypted_origin = _reasoning_credential(self.state, item_index)
                if encrypted:
                    reasoning_item["encrypted_content"] = tag_credential(
                        encrypted_origin, encrypted
                    )
                output.append(reasoning_item)
                continue

            content: list[dict[str, Any]] = []
            if text:
                if content_type == "refusal":
                    content.append({"type": "refusal", "refusal": text})
                else:
                    content.append(
                        _create_output_text_part(text, self.state.accumulated_annotations.get(key))
                    )

            output.append(
                {
                    "type": "message",
                    "id": item_id,
                    "status": "completed",
                    "role": "assistant",
                    "content": content,
                    "phase": item.get("phase") or "final_answer",
                }
            )

        # Cache reasoning keyed by call_id for next-turn restoration.
        # Best-effort: a cache write failure must never fail the stream.
        try_cache_reasoning_from_responses_output(
            output,
            self.response_id,
            logger_prefix="Streaming",
            tenant=getattr(self.state, "tenant_id", None),
        )
        return output
