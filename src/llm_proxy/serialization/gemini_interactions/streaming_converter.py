"""Interactions API streaming converter (provider chunks -> unified).

The Interactions API streams typed SSE events instead of candidate chunks:

``interaction.created`` → (``step.start`` → ``step.delta``* → ``step.stop``)+
→ ``interaction.completed``

This transformer maps that event timeline onto the canonical OpenAI
``chat.completion.chunk`` format:

- ``step.delta`` text → ``delta.content``
- ``step.delta`` thought_summary / thought → ``delta.reasoning_content``
  (signature captured from ``thought_signature`` deltas)
- ``step.delta`` arguments → incremental ``delta.tool_calls`` (argument
  fragments, matching OpenAI's streaming tool-call shape)
- ``step.delta`` audio / image → ``delta.audio`` / markdown image content;
  ``document`` / ``video`` deltas degrade to a readable placeholder (the chat
  wire has no media field for them), and an image delivered by ``uri`` becomes
  markdown too.
- built-in tool steps (``google_search_call`` …) are captured while they stream
  so the stateless history can replay them next turn.
- ``interaction.requires_action`` / ``interaction.completed`` → finish_reason
  (``tool_calls`` / ``stop`` / ``length``) + usage; ``requires_continuation``
  maps to ``length`` because the proxy does not chain Long Decode hops.
- failed/cancelled status → ProviderError (error propagation)
"""

import logging
import time
from typing import Any

import orjson
from orjson import JSONDecodeError

from llm_proxy.core.exceptions import ProviderError
from llm_proxy.models import CustomToolUseBlock, ToolUseBlock
from llm_proxy.models.types import Usage
from llm_proxy.serialization.gemini_interactions.annotations import (
    content_annotations_to_openai,
)
from llm_proxy.serialization.gemini_interactions.code_execution import (
    format_code_execution_call,
    format_code_execution_result,
)
from llm_proxy.serialization.gemini_interactions.finish_reason import (
    FAILED_STATUSES,
    STATUS_TO_FINISH_REASON,
    interaction_error_message,
)
from llm_proxy.serialization.gemini_interactions.tool_steps import (
    is_replayable_step,
    merge_step_delta,
    replay_step,
)
from llm_proxy.serialization.gemini_interactions.usage import (
    interactions_billable_token_counts,
    interactions_normalize_usage,
    interactions_web_search_requests,
)
from llm_proxy.streaming.accumulation import SegmentAccumulator, SegmentPolicy
from llm_proxy.streaming.transformer import StreamingTransformer

logger = logging.getLogger(__name__)


class InteractionsStreamingTransformer(StreamingTransformer):
    """Transforms Interactions SSE events to OpenAI SSE chunk dicts."""

    def __init__(
        self,
        model: str = "",
        request_id: str | None = None,
    ):
        super().__init__(model=model, request_id=request_id)
        self._created = time.time_ns() // 1_000_000_000
        self._chunk_index = 0
        self._interaction_id: str | None = None
        self._text_buffer: str = ""
        self._reasoning_buffer: str = ""
        self._reasoning_signature: str | None = None
        # Tool call state per step index: {"id", "name", "arguments", "emitted"}
        self._tool_calls: dict[int, dict[str, Any]] = {}
        # Built-in tool steps: assembled from step.start/delta/stop, then handed
        # to the next function_call (tool context circulation replay) and keyed
        # by that call's id for the accumulated blocks.
        self._builtin_steps_pending: list[dict[str, Any]] = []
        self._open_builtin_steps: dict[int, dict[str, Any]] = {}
        self._tool_steps_by_call: dict[str, list[dict[str, Any]]] = {}
        # The segment engine assembles the canonical blocks (ADR-0031): the
        # whole turn buffers and materializes once, audio → thinking → text →
        # tools, at the terminal chunk. The canonical chunks this converter
        # emits feed it directly.
        self._segments = SegmentAccumulator(
            SegmentPolicy(
                whole_turn_close_order=("media", "reasoning", "text", "refusal", "tool"),
            )
        )
        # web search requests seen as google_search_call steps
        self._web_search_requests: int = 0
        self._usage: Usage | None = None
        self._finished = False
        self._continuation_warned = False

    def transform(self, chunk: str | dict[str, Any]) -> str | None:
        """Transform a raw SSE payload to an OpenAI SSE chunk string.

        Mirrors the legacy Gemini converter: accepts either a pre-parsed
        event dict or a JSON string; events with no client-visible output
        return None.
        """
        if isinstance(chunk, dict):
            converted = self.convert_chunk(chunk)
        else:
            if not chunk or not chunk.strip():
                return None
            try:
                data = orjson.loads(chunk)
            except JSONDecodeError:
                return None
            converted = self.convert_chunk(data)
        if converted is None:
            return None
        return self._make_chunk(converted)

    # ------------------------------------------------------------------
    # Event dispatch
    # ------------------------------------------------------------------

    def convert_chunk(self, chunk: dict[str, Any]) -> dict[str, Any] | None:
        """Convert a parsed Interactions SSE event dict to an OpenAI chunk dict.

        Returns None for events that produce no client-visible output
        (interaction.created, step.start without content, …).
        """
        if not isinstance(chunk, dict):
            return None

        event_type = chunk.get("type") or chunk.get("event_type")

        if event_type == "error":
            error = chunk.get("error") or {}
            raise ProviderError(
                message=error.get("message") or "Gemini interaction stream error",
                error_type="api_error",
                status_code=502,
                provider_name="gemini-interactions",
                original_error=chunk,
            )

        if event_type == "interaction.created":
            interaction = chunk.get("interaction")
            if isinstance(interaction, dict):
                self._interaction_id = interaction.get("id")
            return None

        if event_type in ("interaction.in_progress", "interaction.status_update"):
            status = chunk.get("status")
            if status in FAILED_STATUSES:
                self._raise_status_error(status, chunk)
            if status in STATUS_TO_FINISH_REASON:
                # Terminal status on a status_update event. The migration
                # guide ends tool-call streams at requires_action (no
                # interaction.completed follows); the API reference models
                # the same states as status_update statuses. Emit the finish
                # chunk for either shape; _finished guards against double
                # emission when interaction.completed follows.
                if status == "requires_continuation":
                    self._warn_requires_continuation()
                return self._finish_chunk(self._terminal_finish_reason(status), usage=None)
            return None

        if event_type == "interaction.requires_action":
            return self._finish_chunk("tool_calls", usage=None)

        if event_type == "interaction.completed":
            interaction = chunk.get("interaction") or {}
            status = interaction.get("status") or chunk.get("status")
            if status in FAILED_STATUSES:
                self._raise_status_error(status, chunk)
            if status == "requires_continuation":
                self._warn_requires_continuation()
            finish = self._terminal_finish_reason(status)
            usage = interaction.get("usage")
            if self._finished:
                # A status_update already emitted the finish chunk. The usage
                # still has to reach the client: the record below is what the
                # proxy bills, but a client reading usage off the wire (Codex
                # reads ``response.completed.usage``) would otherwise see none.
                # Emit it as the OpenAI trailing usage chunk — empty choices,
                # usage-only — which every protocol transformer folds into its
                # own terminal event without opening a second finish.
                if isinstance(usage, dict):
                    self._usage = self._usage_to_record(usage)
                    return self._usage_only_chunk(usage)
                return None
            return self._finish_chunk(finish, usage=usage)

        if event_type == "step.start":
            return self._on_step_start(chunk)

        if event_type == "step.delta":
            return self._on_step_delta(chunk)

        if event_type == "step.stop":
            return self._on_step_stop(chunk)

        return None

    def _warn_requires_continuation(self) -> None:
        """Long Decode needs a follow-up hop the proxy does not chain."""
        if self._continuation_warned:
            return
        self._continuation_warned = True
        logger.warning(
            "Gemini interaction stream ended with status=requires_continuation: "
            "Long Decode needs a follow-up request with continuation_token, which "
            "the proxy does not chain; reporting finish_reason=length"
        )

    def _raise_status_error(self, status: str, event: dict[str, Any]) -> None:
        # The Interaction resource carries failure details in ``error``
        # (singular); ``errors`` is accepted as a defensive fallback. The
        # interaction-level error wins over the event-level one.
        interaction = event.get("interaction") or {}
        message = interaction_error_message(interaction) or interaction_error_message(event)
        raise ProviderError(
            message=message or f"Gemini interaction ended with status={status!r}",
            error_type="api_error",
            status_code=502,
            provider_name="gemini-interactions",
            original_error=event,
        )

    # ------------------------------------------------------------------
    # Step handlers
    # ------------------------------------------------------------------

    def _on_step_start(self, event: dict[str, Any]) -> dict[str, Any] | None:
        step = event.get("step") or {}
        if not isinstance(step, dict):
            return None
        step_type = step.get("type")
        self._capture_builtin_start(event, step)

        if step_type == "model_output":
            # The step.start event may carry initial content (the May-2026
            # breaking-changes guide shows model_output steps with content);
            # seed the text buffer so it is not lost when no text deltas
            # follow.
            seed = self._text_seed(step.get("content") or [])
            if seed:
                self._text_buffer += seed
                return self._make_openai_chunk({"content": seed})
            return None

        if step_type == "function_call":
            index = event.get("index", len(self._tool_calls))
            raw_args = step.get("arguments")
            if isinstance(raw_args, dict):
                initial_args = orjson.dumps(raw_args).decode()
            elif isinstance(raw_args, str):
                initial_args = raw_args
            else:
                initial_args = ""
            call_id = step.get("id") or f"call_{index}"
            # Tool context circulation: the built-in steps that preceded this
            # call are replayed before it next turn; key them by call id so the
            # accumulated block carries the same cache entry the request
            # builder reads.
            if self._builtin_steps_pending:
                self._tool_steps_by_call[call_id] = list(self._builtin_steps_pending)
                self._builtin_steps_pending.clear()
            self._tool_calls[index] = {
                "id": call_id,
                "name": step.get("name", ""),
                "arguments": initial_args,
                "emitted": False,
                # Snapshot the signature of the most recent thought step so
                # each call replays with the signature that preceded it (a
                # turn may interleave several thought/function_call pairs).
                "signature": self._reasoning_signature,
            }
            return None

        if step_type == "thought":
            # A thought step may already carry its (partial) summary in the
            # step object; seed the reasoning buffer so the text is not lost
            # when no thought_summary deltas follow.
            self._reasoning_buffer = ""
            signature = step.get("signature")
            if signature:
                self._reasoning_signature = signature
            seed = self._text_seed(step.get("summary") or [])
            return self._emit_reasoning(seed) if seed else None

        if step_type == "google_search_call":
            self._web_search_requests += 1
            return None

        if step_type == "code_execution_call":
            code_text = format_code_execution_call(step.get("arguments"))
            if code_text:
                self._text_buffer += code_text
                return self._make_openai_chunk({"content": code_text})
            return None

        if step_type == "code_execution_result":
            result_text = format_code_execution_result(
                step.get("result"), is_error=bool(step.get("is_error"))
            )
            if result_text:
                self._text_buffer += result_text
                return self._make_openai_chunk({"content": result_text})
            return None

        return None

    @staticmethod
    def _text_seed(content: Any) -> str:
        """Join the text pieces of a Content array (step.start seeding)."""
        return "".join(
            c.get("text", "")
            for c in content or []
            if isinstance(c, dict) and c.get("type") == "text" and c.get("text")
        )

    @staticmethod
    def _image_markdown(delta: dict[str, Any]) -> str | None:
        """Render an image delta as markdown (inline data or a URI)."""
        data = delta.get("data") or ""
        if data:
            mime_type = delta.get("mime_type") or delta.get("mimeType") or "image/png"
            return f"![image](data:{mime_type};base64,{data})"
        uri = delta.get("uri") or ""
        if uri:
            return f"![image]({uri})"
        return None

    def _capture_builtin_start(self, event: dict[str, Any], step: dict[str, Any]) -> None:
        """Start assembling a built-in tool step for stateless replay."""
        if not is_replayable_step(step):
            return
        index = event.get("index")
        if not isinstance(index, int):
            return
        self._open_builtin_steps[index] = dict(step)

    def _capture_builtin_delta(self, event: dict[str, Any], delta: dict[str, Any]) -> None:
        """Merge a streamed built-in-step delta into its in-progress step."""
        index = event.get("index")
        if not isinstance(index, int):
            return
        step = self._open_builtin_steps.get(index)
        if step is None:
            if not is_replayable_step(delta):
                return
            step = {"type": delta["type"]}
            self._open_builtin_steps[index] = step
        merge_step_delta(step, delta)

    def _finalize_builtin_step(self, event: dict[str, Any]) -> None:
        """Move a completed built-in step into the pending replay list."""
        index = event.get("index")
        if not isinstance(index, int):
            return
        step = self._open_builtin_steps.pop(index, None)
        if step is None:
            return
        replayed = replay_step(step)
        if replayed is not None:
            self._builtin_steps_pending.append(replayed)

    def _on_step_delta(self, event: dict[str, Any]) -> dict[str, Any] | None:
        delta = event.get("delta")
        if not isinstance(delta, dict):
            return None
        delta_type = delta.get("type")
        self._capture_builtin_delta(event, delta)

        if delta_type == "text":
            text = delta.get("text") or ""
            if not text:
                return None
            self._text_buffer += text
            return self._make_openai_chunk({"content": text})

        if delta_type in ("thought", "thought_summary"):
            if delta_type == "thought_summary":
                content = delta.get("content")
                if isinstance(content, dict):
                    text = content.get("text") or ""
                else:
                    text = delta.get("text") or ""
            else:
                text = delta.get("text") or ""
            return self._emit_reasoning(text) if text else None

        if delta_type == "thought_signature":
            signature = delta.get("signature") or delta.get("thought_signature")
            if signature:
                # Track the most recent signature: a turn may contain several
                # thought steps, and each function_call must replay with the
                # signature of the thought step that preceded it.
                self._reasoning_signature = signature
            return None

        if delta_type in ("arguments", "arguments_delta"):
            return self._emit_arguments_delta(event, delta)

        if delta_type == "audio":
            data = delta.get("data") or ""
            if not data:
                return None
            audio_id = self.response_id or self._interaction_id or "0"
            mime_type = delta.get("mime_type") or delta.get("mimeType") or ""
            # The engine stamps the logged AudioBlock with the inline MIME type
            # (ADR-0031); it is not part of the Chat Completions audio delta, so
            # it is fed separately from the client payload.
            self._segments.feed(
                {
                    "audio": {
                        "id": f"audio_{audio_id}",
                        "data": data,
                        "mime_type": mime_type or None,
                    },
                }
            )
            return self._make_openai_chunk(
                {
                    "audio": {
                        "id": f"audio_{audio_id}",
                        "data": data,
                    }
                },
                feed_segments=False,
            )

        if delta_type == "image":
            markdown = self._image_markdown(delta)
            if markdown is None:
                return None
            self._text_buffer += markdown
            return self._make_openai_chunk({"content": markdown})

        if delta_type in ("document", "video"):
            # The Chat Completions wire has no media field for these; surface a
            # readable placeholder instead of dropping the generated media.
            mime_type = delta.get("mime_type") or delta.get("mimeType") or "unknown"
            placeholder = f"[{'Document' if delta_type == 'document' else 'Video'}: {mime_type}]"
            self._text_buffer += placeholder
            return self._make_openai_chunk({"content": placeholder})

        if delta_type == "text_annotation_delta":
            # Annotations reference the accumulated text; emit them as-is.
            annotations = delta.get("annotations") or []
            if not annotations:
                return None
            converted = content_annotations_to_openai(annotations, self._text_buffer)
            if not converted:
                return None
            return self._make_openai_chunk({"annotations": converted})

        if delta_type == "code_execution_call":
            code_text = format_code_execution_call(delta.get("arguments") or delta)
            if code_text:
                self._text_buffer += code_text
                return self._make_openai_chunk({"content": code_text})
            return None

        if delta_type == "code_execution_result":
            result_text = format_code_execution_result(
                delta.get("result"), is_error=bool(delta.get("is_error"))
            )
            if result_text:
                self._text_buffer += result_text
                return self._make_openai_chunk({"content": result_text})
            return None

        return None

    def _emit_reasoning(self, text: str) -> dict[str, Any] | None:
        """Emit a reasoning delta.

        ``thought``/``thought_summary`` deltas carry incremental text (like
        ``text`` deltas). A cumulative snapshot shape (the whole summary so
        far, supersets of what we buffered) is handled defensively: only the
        new tail is emitted. Genuine increments are appended verbatim.
        """
        buffer = self._reasoning_buffer
        if text.startswith(buffer):
            if len(text) == len(buffer):
                return None
            tail = text[len(buffer) :]
            self._reasoning_buffer = text
            return self._make_openai_chunk({"reasoning_content": tail})
        # Not a cumulative snapshot: an incremental fragment — append it.
        self._reasoning_buffer = buffer + text
        return self._make_openai_chunk({"reasoning_content": text})

    def _emit_arguments_delta(
        self, event: dict[str, Any], delta: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Emit an incremental tool-call arguments fragment."""
        index = event.get("index")
        if index is None:
            return None
        call = self._tool_calls.get(index)
        if call is None:
            # arguments delta without a recorded step.start — create the call.
            call = {"id": f"call_{index}", "name": "", "arguments": "", "emitted": False}
            self._tool_calls[index] = call

        # Interactions streams arguments as partial JSON fragments that "must
        # be accumulated across deltas" (breaking-changes guide); a cumulative
        # snapshot shape is handled defensively for older revisions.
        partial = delta.get("partial_arguments")
        if partial is None:
            partial = delta.get("arguments")
        if not isinstance(partial, str):
            partial = str(partial or "")

        previous = call["arguments"]
        assert isinstance(previous, str)  # always a str: initialized and updated below
        if previous and partial.startswith(previous) and len(partial) > len(previous):
            # Cumulative snapshot: emit only the newly appended tail.
            tail = partial[len(previous) :]
            call["arguments"] = partial
        else:
            # Fragment: append to the accumulated arguments.
            tail = partial
            call["arguments"] = previous + partial

        if not tail:
            return None

        tool_delta: dict[str, Any] = {"index": index}
        if not call["emitted"]:
            call["emitted"] = True
            tool_delta["id"] = call["id"]
            tool_delta["type"] = "function"
            tool_delta["function"] = {"name": call["name"], "arguments": tail}
            # Surface the thought signature so a stateless client can echo it
            # back (the adapter cache only covers same-process continuations).
            if call.get("signature"):
                tool_delta["thought_signature"] = call["signature"]
        else:
            tool_delta["function"] = {"arguments": tail}
        return self._make_openai_chunk({"tool_calls": [tool_delta]})

    def _on_step_stop(self, event: dict[str, Any]) -> dict[str, Any] | None:
        """Handle step completion; flush tool calls that had no deltas."""
        self._finalize_builtin_step(event)
        index = event.get("index")
        if index is None:
            return None
        call = self._tool_calls.get(index)
        if call is None:
            return None
        if call["emitted"]:
            return None
        # No arguments deltas arrived; emit the (possibly empty) call once.
        call["emitted"] = True
        arguments = call["arguments"] or "{}"
        tool_call: dict[str, Any] = {
            "index": index,
            "id": call["id"],
            "type": "function",
            "function": {"name": call["name"], "arguments": arguments},
        }
        if call.get("signature"):
            tool_call["thought_signature"] = call["signature"]
        return self._make_openai_chunk({"tool_calls": [tool_call]})

    # ------------------------------------------------------------------
    # Finish / usage / accumulation
    # ------------------------------------------------------------------

    def _terminal_finish_reason(self, status: str | None) -> str:
        """Map a terminal interaction status to an OpenAI finish reason.

        The live streaming API reports ``status: "completed"`` even for
        interactions whose only output is a function_call step (the
        non-streaming API reports ``requires_action`` for the same response).
        When tool calls were accumulated, the finish reason must be
        ``tool_calls`` regardless of the reported status. Statuses that mean
        the turn was cut short (``incomplete`` / ``budget_exceeded`` /
        ``requires_continuation``) win over that override, mirroring the
        non-streaming parser.
        """
        if status in ("incomplete", "budget_exceeded", "requires_continuation"):
            return "length"
        if self._tool_calls:
            return "tool_calls"
        return STATUS_TO_FINISH_REASON.get(status or "", "stop")

    def _finish_chunk(
        self,
        finish_reason: str,
        *,
        usage: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        """Emit the terminal chunk: finish_reason (+ usage when present)."""
        if self._finished:
            return None
        self._finished = True

        chunk = self._make_openai_chunk({}, finish_reason=finish_reason)

        if isinstance(usage, dict):
            chunk["usage"] = self._usage_to_openai(usage)
            self._usage = self._usage_to_record(usage)

        # The turn's last thought signature snaps onto the (single) reasoning
        # lane here: the engine concatenates signature fragments per lane, and
        # the Interactions dialect's per-step signatures are distinct values,
        # not fragments of one — last-wins is what the old machine's block
        # carried (each function_call already replays its own preceding
        # signature via the tool path).
        if self._reasoning_signature:
            self._segments.feed(
                {
                    "reasoning_signature": self._reasoning_signature,
                    # The signature is Gemini-issued: stamp the origin so the
                    # Gemini history builder replays it and the Anthropic
                    # builder withholds it (ADR-0031).
                    "signature_origin": "gemini",
                }
            )
        self._segments.finish()
        return chunk

    def _usage_to_record(self, usage: dict[str, Any]) -> Usage:
        """Map an Interactions usage dict onto the canonical usage record."""
        search_requests = interactions_web_search_requests(usage)
        prompt_tokens, completion_tokens = interactions_billable_token_counts(
            usage, has_search_grounding=search_requests > 0
        )
        web_search = search_requests or self._web_search_requests
        total = usage.get("total_tokens")
        # Cached tokens go ONLY into cache_read_input_tokens: setting
        # prompt_tokens_details too would make billing apply the
        # cache-rate adjustment twice for the same tokens.
        return Usage(
            input_tokens=prompt_tokens,
            output_tokens=completion_tokens,
            total_tokens=total if total is not None else prompt_tokens + completion_tokens,
            cache_read_input_tokens=usage.get("total_cached_tokens") or None,
            reasoning_tokens=usage.get("total_thought_tokens") or None,
            web_search_requests=web_search or None,
        )

    def _usage_to_openai(self, usage: dict[str, Any]) -> dict[str, Any]:
        usage = interactions_normalize_usage(usage)
        has_search = interactions_web_search_requests(usage) > 0
        prompt_tokens, completion_tokens = interactions_billable_token_counts(
            usage, has_search_grounding=has_search
        )
        openai_usage: dict[str, Any] = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }
        if usage.get("total_cached_tokens") is not None:
            openai_usage["cache_read_input_tokens"] = usage["total_cached_tokens"]
        if usage.get("total_thought_tokens") is not None:
            openai_usage["reasoning_tokens"] = usage["total_thought_tokens"]
        total = usage.get("total_tokens")
        openai_usage["total_tokens"] = (
            total if total is not None else prompt_tokens + completion_tokens
        )
        return openai_usage

    def _usage_only_chunk(self, usage: dict[str, Any]) -> dict[str, Any]:
        """The OpenAI trailing usage chunk: no choices, usage only.

        Chat Completions upstreams send exactly this shape after the chunk that
        carries ``finish_reason``; emitting it keeps a late-arriving bill on the
        client wire instead of only on the canonical usage record.
        """
        chunk: dict[str, Any] = {
            "id": self.response_id or f"chatcmpl-{self._chunk_index}",
            "object": "chat.completion.chunk",
            "created": self._created,
            "model": self.model,
            "choices": [],
            "usage": self._usage_to_openai(usage),
        }
        self._chunk_index += 1
        return chunk

    def _make_openai_chunk(
        self,
        delta: dict[str, Any],
        finish_reason: str | None = None,
        *,
        feed_segments: bool = True,
    ) -> dict[str, Any]:
        # The engine assembles the canonical blocks from the same canonical
        # delta the client path emits (ADR-0031); the whole-turn policy keeps
        # every kind in one lane until the terminal chunk. Media deltas that
        # carry engine-only bookkeeping (audio's inline MIME type) feed the
        # engine separately and pass ``feed_segments=False`` here.
        if delta and feed_segments:
            self._segments.feed(delta)
        chunk: dict[str, Any] = {
            "id": self.response_id or f"chatcmpl-{self._chunk_index}",
            "object": "chat.completion.chunk",
            "created": self._created,
            "model": self.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        self._chunk_index += 1
        return chunk

    def finalize(self) -> str:
        """Generate stream end marker."""
        # A stream cut off before its terminal event never ran ``_finish_chunk``:
        # feed the last thought signature here too, or the truncated turn's
        # ThinkingBlock loses it (the old ``_finalize_accumulation`` path kept
        # it on the ``not self._finished`` branch).
        if not self._finished and self._reasoning_signature:
            self._segments.feed(
                {
                    "reasoning_signature": self._reasoning_signature,
                    "signature_origin": "gemini",
                }
            )
        self._segments.finish()
        return "data: [DONE]\n\n"

    def get_accumulated_output(self) -> list:
        """The canonical blocks, from the segment engine (ADR-0031).

        Tool calls that were preceded by built-in tool steps carry those steps
        in ``extra["gemini_tool_parts"]`` so the adapter's tool-context cache
        and the request builder can replay them on the next turn.
        """
        blocks = self._segments.blocks()
        for block in blocks:
            if isinstance(block, (ToolUseBlock, CustomToolUseBlock)) and block.id:
                builtin_steps = self._tool_steps_by_call.get(block.id)
                if builtin_steps and not block.extra.get("gemini_tool_parts"):
                    block.extra["gemini_tool_parts"] = list(builtin_steps)
        return blocks

    def _own_usage(self) -> Usage | None:
        """Return accumulated usage from the interactions stream."""
        if self._usage is not None:
            return self._usage
        if self._web_search_requests > 0:
            return Usage(web_search_requests=self._web_search_requests)
        return None
