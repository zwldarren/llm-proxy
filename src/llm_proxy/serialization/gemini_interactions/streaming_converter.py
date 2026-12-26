"""Streaming converter for the Interactions API (provider events → unified).

Maps the typed SSE timeline (``interaction.created``, step.start → step.delta* →
step.stop, ``interaction.completed``) onto OpenAI ``chat.completion.chunk``:
text/thought deltas, argument fragments as incremental ``tool_calls``, audio and
media to ``delta.audio``/markdown, and built-in tool steps captured for stateless
replay. Terminal statuses become finish reasons (``requires_continuation`` →
``length``); failed or cancelled raise ``ProviderError``.
"""

import logging
import time
from typing import Any

import orjson
from orjson import JSONDecodeError

from llm_proxy.core.exceptions import ProviderError
from llm_proxy.core.reasoning_credentials import GEMINI_ISSUER
from llm_proxy.models import CustomToolUseBlock, ToolUseBlock
from llm_proxy.models.types import Usage
from llm_proxy.serialization._shared_degradation import media_type_placeholder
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
    google_search_request_count,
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
    def __init__(
        self,
        model: str = "",
        request_id: str | None = None,
        issuer: str = "",
    ):
        super().__init__(model=model, request_id=request_id, issuer=issuer)
        self._created = time.time_ns() // 1_000_000_000
        self._chunk_index = 0
        self._interaction_id: str | None = None
        self._text_buffer: str = ""
        self._reasoning_buffer: str = ""
        self._reasoning_signature: str | None = None
        # Tool call state per step index: {"id", "name", "arguments", "emitted"}
        self._tool_calls: dict[int, dict[str, Any]] = {}
        # Built-in tool steps: assembled from step.start/delta/stop, then handed to
        # the next function_call (tool context circulation) and keyed by its id.
        self._builtin_steps_pending: list[dict[str, Any]] = []
        self._open_builtin_steps: dict[int, dict[str, Any]] = {}
        self._tool_steps_by_call: dict[str, list[dict[str, Any]]] = {}
        # The segment engine assembles the canonical blocks (ADR-0031): the whole
        # turn buffers and materializes once, audio → thinking → text → tools, at
        # the terminal chunk. The canonical chunks feed it directly.
        self._segments = SegmentAccumulator(
            SegmentPolicy(
                whole_turn_close_order=("media", "reasoning", "text", "refusal", "tool"),
            )
        )
        # Live google_search_call steps (by index); finalized or open, they feed
        # the fallback search count when the usage block omits grounding_tool_count.
        self._search_call_steps: list[dict[str, Any]] = []
        self._usage: Usage | None = None
        self._finished = False
        self._continuation_warned = False

    def transform(self, chunk: str | dict[str, Any]) -> str | None:
        """Transform a raw SSE payload, or a pre-parsed event dict, to an OpenAI
        chunk string; events with no client-visible output return ``None``.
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

    def convert_chunk(self, chunk: dict[str, Any]) -> dict[str, Any] | None:
        """Convert a parsed SSE event dict to an OpenAI chunk dict, or ``None`` for
        events with no client-visible output.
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
            interaction = chunk.get("interaction")
            nested = interaction if isinstance(interaction, dict) else {}
            usage = chunk.get("usage") if isinstance(chunk.get("usage"), dict) else None
            if usage is None and isinstance(nested.get("usage"), dict):
                usage = nested["usage"]
            continuation_token = chunk.get("continuation_token") or nested.get("continuation_token")
            if usage is not None:
                self._usage = self._usage_to_record(usage)
            if status in STATUS_TO_FINISH_REASON:
                # Terminal status on a status_update event: the migration guide
                # ends tool-call streams at requires_action, the reference models
                # the same states as status_update statuses, so either shape emits
                # the finish chunk (``_finished`` guards a double emission).
                if status == "requires_continuation":
                    self._warn_requires_continuation()
                return self._finish_chunk(
                    self._terminal_finish_reason(status),
                    usage=usage,
                    continuation_token=(
                        continuation_token if isinstance(continuation_token, str) else None
                    ),
                )
            return None

        if event_type == "interaction.requires_action":
            interaction = chunk.get("interaction")
            nested = interaction if isinstance(interaction, dict) else {}
            usage = chunk.get("usage") if isinstance(chunk.get("usage"), dict) else None
            continuation_token = chunk.get("continuation_token") or nested.get("continuation_token")
            return self._finish_chunk(
                "tool_calls",
                usage=usage,
                continuation_token=(
                    continuation_token if isinstance(continuation_token, str) else None
                ),
            )

        if event_type == "interaction.completed":
            interaction = chunk.get("interaction") or {}
            status = interaction.get("status") or chunk.get("status")
            if status in FAILED_STATUSES:
                self._raise_status_error(status, chunk)
            if status == "requires_continuation":
                self._warn_requires_continuation()
            finish = self._terminal_finish_reason(status)
            usage = interaction.get("usage")
            continuation_token = interaction.get("continuation_token") or chunk.get(
                "continuation_token"
            )
            if self._finished:
                # A status_update already emitted the finish chunk, but clients
                # reading usage off the wire (Codex reads
                # ``response.completed.usage``) still need it. Emit the OpenAI
                # trailing usage chunk, which the protocol transformers fold into
                # their terminal event without opening a second finish.
                if isinstance(usage, dict):
                    self._usage = self._usage_to_record(usage)
                    trailing = self._usage_only_chunk(usage)
                    if isinstance(continuation_token, str) and continuation_token:
                        trailing["continuation_token"] = continuation_token
                    return trailing
                return None
            return self._finish_chunk(
                finish,
                usage=usage,
                continuation_token=(
                    continuation_token if isinstance(continuation_token, str) else None
                ),
            )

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
        # The interaction-level error wins over the event-level one.
        interaction = event.get("interaction") or {}
        message = interaction_error_message(interaction) or interaction_error_message(event)
        raise ProviderError(
            message=message or f"Gemini interaction ended with status={status!r}",
            error_type="api_error",
            status_code=502,
            provider_name="gemini-interactions",
            original_error=event,
        )

    def _on_step_start(self, event: dict[str, Any]) -> dict[str, Any] | None:
        step = event.get("step") or {}
        if not isinstance(step, dict):
            return None
        step_type = step.get("type")
        self._capture_builtin_start(event, step)

        if step_type == "model_output":
            # step.start may carry initial content, so seed the text buffer rather
            # than losing it when no text deltas follow.
            seed = self._text_seed(step.get("content") or [])
            if seed:
                self._text_buffer += seed
                return self._make_openai_chunk({"content": seed})
            return None

        if step_type == "function_call":
            index = event.get("index", len(self._tool_calls))
            raw_args = step.get("arguments")
            if isinstance(raw_args, dict):
                # Empty object is the streaming placeholder; deltas supply the JSON.
                initial_args = orjson.dumps(raw_args).decode() if raw_args else ""
            elif isinstance(raw_args, str):
                initial_args = raw_args
            else:
                initial_args = ""
            call_id = step.get("id") or f"call_{index}"
            tool_index = len(self._tool_calls)
            # Tool context circulation: the built-in steps that preceded this call
            # replay before it next turn, keyed by call id so the accumulated block
            # carries the entry the request builder reads.
            if self._builtin_steps_pending:
                self._tool_steps_by_call[call_id] = list(self._builtin_steps_pending)
                self._builtin_steps_pending.clear()
            self._tool_calls[index] = {
                "id": call_id,
                "name": step.get("name", ""),
                "arguments": initial_args,
                "emitted": False,
                "tool_index": tool_index,
                # Snapshot the latest thought signature: a turn may interleave
                # several thought/function_call pairs, and each call replays with
                # the signature that preceded it. A signature on the call step
                # itself wins over the preceding thought step's.
                "signature": step.get("signature")
                or step.get("thought_signature")
                or self._reasoning_signature,
            }
            return None

        if step_type == "thought":
            # A thought step may carry its partial summary; seed the reasoning
            # buffer so it is not lost when no thought_summary deltas follow.
            self._reasoning_buffer = ""
            signature = step.get("signature")
            if signature:
                self._reasoning_signature = signature
            seed = self._text_seed(step.get("summary") or [])
            return self._emit_reasoning(seed) if seed else None

        if step_type == "google_search_call":
            index = event.get("index")
            tracked = self._open_builtin_steps.get(index) if isinstance(index, int) else None
            if tracked is None:
                tracked = dict(step)
            self._search_call_steps.append(tracked)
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
        return "".join(
            c.get("text", "")
            for c in content or []
            if isinstance(c, dict) and c.get("type") == "text" and c.get("text")
        )

    @staticmethod
    def _image_url(delta: dict[str, Any]) -> str | None:
        """The image's URL: inline data as a data URI, else the provider's URI."""
        data = delta.get("data") or ""
        if data:
            mime_type = delta.get("mime_type") or delta.get("mimeType") or "image/png"
            return f"data:{mime_type};base64,{data}"
        uri = delta.get("uri") or ""
        return uri or None

    def _capture_builtin_start(self, event: dict[str, Any], step: dict[str, Any]) -> None:
        if not is_replayable_step(step):
            return
        index = event.get("index")
        if not isinstance(index, int):
            return
        self._open_builtin_steps[index] = dict(step)

    def _capture_builtin_delta(self, event: dict[str, Any], delta: dict[str, Any]) -> None:
        index = event.get("index")
        if not isinstance(index, int):
            return
        step = self._open_builtin_steps.get(index)
        created = step is None
        if step is None:
            if not is_replayable_step(delta):
                return
            step = {"type": delta["type"]}
            self._open_builtin_steps[index] = step
        merge_step_delta(step, delta)
        if created and step.get("type") == "google_search_call":
            self._search_call_steps.append(step)

    def _step_search_requests(self) -> int:
        """Search count implied by the streamed ``google_search_call`` steps."""
        return google_search_request_count(self._search_call_steps)

    def _finalize_builtin_step(self, event: dict[str, Any]) -> None:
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
                # Track the latest signature: each function_call replays with the
                # signature of the thought step that preceded it.
                self._reasoning_signature = signature
                index = event.get("index")
                if isinstance(index, int) and index in self._tool_calls:
                    self._tool_calls[index]["signature"] = signature
            return None

        if delta_type in ("arguments", "arguments_delta"):
            return self._emit_arguments_delta(event, delta)

        if delta_type == "audio":
            data = delta.get("data") or ""
            if not data:
                return None
            audio_id = self.response_id or self._interaction_id or "0"
            mime_type = delta.get("mime_type") or delta.get("mimeType") or ""
            # ``mime_type`` reaches the segment engine's AudioBlock (ADR-0031) and the
            # protocols that render a placeholder; the Chat wire has no such field and
            # drops it at its own boundary (ADR-0071).
            return self._make_openai_chunk(
                {
                    "audio": {
                        "id": f"audio_{audio_id}",
                        "data": data,
                        "mime_type": mime_type or None,
                    }
                }
            )

        if delta_type == "image":
            url = self._image_url(delta)
            if url is None:
                return None
            # The Chat wire has no output image field and the segment engine needs the
            # part itself, so it rides the delta for each protocol to render at its own
            # boundary: markdown on Chat, a placeholder elsewhere (ADR-0071).
            return self._make_openai_chunk(
                {"images": [{"type": "image_url", "image_url": {"url": url}}]}
            )

        if delta_type in ("document", "video"):
            # The proxy emits no media part for these on any wire; a readable
            # placeholder keeps the generated media visible instead of dropped.
            mime_type = delta.get("mime_type") or delta.get("mimeType") or None
            placeholder = media_type_placeholder(
                "Document" if delta_type == "document" else "Video", mime_type
            )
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

        ``thought``/``thought_summary`` deltas usually carry increments, but a
        cumulative snapshot (a superset of what was buffered) is handled
        defensively: only the new tail is emitted.
        """
        buffer = self._reasoning_buffer
        if text.startswith(buffer):
            if len(text) == len(buffer):
                return None
            tail = text[len(buffer) :]
            self._reasoning_buffer = text
            return self._make_openai_chunk({"reasoning_content": tail})
        # Not a cumulative snapshot: an incremental fragment, appended as is.
        self._reasoning_buffer = buffer + text
        return self._make_openai_chunk({"reasoning_content": text})

    def _emit_arguments_delta(
        self, event: dict[str, Any], delta: dict[str, Any]
    ) -> dict[str, Any] | None:
        index = event.get("index")
        if index is None:
            return None
        call = self._tool_calls.get(index)
        if call is None:
            # arguments delta without a recorded step.start — create the call.
            call = {
                "id": f"call_{index}",
                "name": "",
                "arguments": "",
                "emitted": False,
                "tool_index": len(self._tool_calls),
            }
            self._tool_calls[index] = call

        # Arguments stream as partial JSON fragments that must be accumulated across
        # deltas; the cumulative snapshot shape is handled defensively.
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
            tail = partial
            call["arguments"] = previous + partial

        if not tail:
            return None

        tool_delta: dict[str, Any] = {"index": call.get("tool_index", index)}
        if not call["emitted"]:
            call["emitted"] = True
            tool_delta["id"] = call["id"]
            tool_delta["type"] = "function"
            tool_delta["function"] = {"name": call["name"], "arguments": tail}
            # Surface the thought signature so a stateless client can echo it
            # back (the adapter cache only covers same-process continuations).
            if call.get("signature"):
                tool_delta["thought_signature"] = call["signature"]
                tool_delta["thought_signature_origin"] = GEMINI_ISSUER
        else:
            tool_delta["function"] = {"arguments": tail}
        return self._make_openai_chunk({"tool_calls": [tool_delta]})

    def _on_step_stop(self, event: dict[str, Any]) -> dict[str, Any] | None:
        """Handle step completion, flushing tool calls that had no deltas."""
        self._finalize_builtin_step(event)
        usage = event.get("usage")
        if isinstance(usage, dict):
            self._usage = self._usage_to_record(usage)
        index = event.get("index")
        if index is None:
            return None
        call = self._tool_calls.get(index)
        if call is None:
            return None
        if call["emitted"]:
            return None
        # No arguments deltas arrived; emit the (possibly empty) call once.
        tool_call = self._finalize_tool_call(index, call)
        return self._make_openai_chunk({"tool_calls": [tool_call]})

    @staticmethod
    def _finalize_tool_call(index: int, call: dict[str, Any]) -> dict[str, Any]:
        call["emitted"] = True
        arguments = call["arguments"] or "{}"
        tool_call: dict[str, Any] = {
            "index": call.get("tool_index", index),
            "id": call["id"],
            "type": "function",
            "function": {"name": call["name"], "arguments": arguments},
        }
        if call.get("signature"):
            tool_call["thought_signature"] = call["signature"]
            tool_call["thought_signature_origin"] = GEMINI_ISSUER
        return tool_call

    def _flush_unemitted_tool_calls(self) -> list[dict[str, Any]]:
        return [
            self._finalize_tool_call(index, call)
            for index, call in self._tool_calls.items()
            if not call.get("emitted")
        ]

    def _terminal_finish_reason(self, status: str | None) -> str:
        """Map a terminal interaction status to an OpenAI finish reason.

        Streaming reports ``completed`` even when the only output is a
        function_call step, so accumulated tool calls force ``tool_calls``.
        Statuses that mean the turn was cut short win over that override,
        mirroring the non-streaming parser.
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
        continuation_token: str | None = None,
    ) -> dict[str, Any] | None:
        """Emit the terminal chunk: finish_reason (+ usage when present)."""
        if self._finished:
            return None
        self._finished = True

        flushed = self._flush_unemitted_tool_calls()
        delta: dict[str, Any] = {"tool_calls": flushed} if flushed else {}
        chunk = self._make_openai_chunk(delta, finish_reason=finish_reason)

        if continuation_token:
            chunk["continuation_token"] = continuation_token

        if isinstance(usage, dict):
            chunk["usage"] = self._usage_to_openai(usage)
            self._usage = self._usage_to_record(usage)

        # The turn's last thought signature snaps onto the single reasoning lane:
        # the engine concatenates signature fragments, and these per-step
        # signatures are distinct values rather than fragments, so last-wins holds
        # (each function_call replays its own via the tool path).
        if self._reasoning_signature:
            self._segments.feed(
                {
                    "reasoning_signature": self._reasoning_signature,
                    # The signature is Gemini-issued: stamp the origin so the
                    # Gemini history builder replays it and the Anthropic
                    # builder withholds it (ADR-0031).
                    "signature_origin": GEMINI_ISSUER,
                }
            )
        self._segments.finish()
        return chunk

    def _usage_to_record(self, usage: dict[str, Any]) -> Usage:
        search_requests = interactions_web_search_requests(usage)
        web_search = max(search_requests, self._step_search_requests())
        prompt_tokens, completion_tokens = interactions_billable_token_counts(
            usage, has_search_grounding=web_search > 0
        )
        total = usage.get("total_tokens")
        # Cached tokens go ONLY into cache_read_input_tokens: setting
        # prompt_tokens_details too would apply the cache-rate adjustment twice.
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
        has_search = max(interactions_web_search_requests(usage), self._step_search_requests()) > 0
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
        """The OpenAI trailing usage chunk: no choices, usage only. Chat Completions
        upstreams send it after the ``finish_reason`` chunk, which keeps a
        late-arriving bill on the client wire.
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
        # The engine assembles the canonical blocks from the same delta the client
        # path emits (ADR-0031); the whole-turn policy keeps every kind in one lane
        # until the terminal chunk. Media deltas carrying engine-only bookkeeping
        # feed it separately and pass ``feed_segments=False``.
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
        """Generate the OpenAI-style ``data: [DONE]`` stream termination."""
        # A stream cut off before its terminal event never ran ``_finish_chunk``:
        # feed the last thought signature here too, or the truncated turn's
        # ThinkingBlock loses it.
        if not self._finished and self._reasoning_signature:
            self._segments.feed(
                {
                    "reasoning_signature": self._reasoning_signature,
                    "signature_origin": GEMINI_ISSUER,
                }
            )
        self._segments.finish()
        return "data: [DONE]\n\n"

    def get_accumulated_output(self) -> list:
        """The canonical blocks, from the segment engine (ADR-0031).

        Tool calls preceded by built-in tool steps carry them in
        ``extra["gemini_tool_parts"]`` for the adapter's cache to replay.
        """
        blocks = self._segments.blocks()
        for block in blocks:
            if isinstance(block, (ToolUseBlock, CustomToolUseBlock)) and block.id:
                builtin_steps = self._tool_steps_by_call.get(block.id)
                if builtin_steps and not block.extra.get("gemini_tool_parts"):
                    block.extra["gemini_tool_parts"] = list(builtin_steps)
        return blocks

    def _own_usage(self) -> Usage | None:
        if self._usage is not None:
            return self._usage
        step_requests = self._step_search_requests()
        if step_requests > 0:
            return Usage(web_search_requests=step_requests)
        return None
