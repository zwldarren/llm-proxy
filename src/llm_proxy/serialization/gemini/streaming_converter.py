import time
from typing import Any

import orjson
from orjson import JSONDecodeError

from llm_proxy.models import TextBlock
from llm_proxy.models.finish_reasons import map_finish_reason
from llm_proxy.models.types import Usage
from llm_proxy.serialization.gemini.annotations import extract_gemini_annotations
from llm_proxy.serialization.gemini.code_execution import extract_code_execution_text
from llm_proxy.serialization.usage import UsageAccumulator
from llm_proxy.streaming.accumulation import SegmentAccumulator, SegmentPolicy
from llm_proxy.streaming.transformer import StreamingTransformer


class GeminiStreamingTransformer(StreamingTransformer):
    """Convert Gemini SSE chunks to OpenAI ``chat.completion.chunk`` format."""

    def __init__(
        self,
        model: str = "",
        request_id: str | None = None,
    ):
        super().__init__(
            model=model,
            request_id=request_id,
        )
        self._created = time.time_ns() // 1_000_000_000
        self._chunk_index = 0
        self._text_buffer: str = ""
        self._tool_calls_buffer: list[dict[str, Any]] = []
        self._reasoning_signature_buffer: str = ""
        self._reasoning_signature_emitted: bool = False
        # Tool-call indices already emitted. Gemini numbers ``functionCall`` parts
        # per chunk, while the canonical dialect needs a turn-global identity, so
        # the local index is offset by everything emitted before.
        self._tool_call_seq: int = 0
        # The turn's usage, through the intake seam (ADR-0025). The counters arrive
        # in a candidate-less chunk that says nothing about search grounding, so
        # every observation is told what the turn has seen (``turn=``).
        self._usage = UsageAccumulator("gemini")
        # Whether an earlier chunk announced native Google Search grounding: the
        # seam states it for the chunk that carries it, so this carries the fact
        # forward to the usage-only chunk that follows (see ``_own_usage``).
        self._grounding_seen: bool = False
        # The segment engine assembles the canonical blocks (ADR-0031): the whole
        # turn buffers and materializes once, audio → thinking → text → tools, at
        # the terminal chunk. The canonical chunks feed it directly.
        self._segments = SegmentAccumulator(
            SegmentPolicy(
                whole_turn_close_order=("media", "reasoning", "text", "refusal", "tool"),
            )
        )
        # A thoughtSignature delivered on a text part (Gemini 3/4 put one on the
        # last part). Stamped on the assembled TextBlock for history replay.
        self._text_signature: str | None = None
        # Built-in tool invocations (``toolCall``/``toolResponse`` parts) that
        # preceded a function call, keyed by its id, replayed verbatim next turn.
        # ``_pending_tool_parts`` holds the ones seen since the last such call.
        self._tool_context: dict[str, list[dict[str, Any]]] = {}
        self._pending_tool_parts: list[dict[str, Any]] = []

    def transform(self, chunk: str | dict[str, Any]) -> str | None:
        if isinstance(chunk, dict):
            return self.transform_chunk(chunk)

        if not chunk or not chunk.strip():
            return None

        try:
            data = orjson.loads(chunk)
        except JSONDecodeError:
            return None

        return self.transform_chunk(data)

    def transform_chunk(self, data: dict[str, Any]) -> str | None:
        if "error" in data:
            return self._make_chunk({"error": data["error"]})

        openai_chunk = self.convert_chunk(data)
        if openai_chunk is None:
            return None

        return self._make_chunk(openai_chunk)

    def convert_chunk(self, chunk: dict[str, Any]) -> dict[str, Any] | None:
        # A chunk without candidates is not noise: candidates are absent when the
        # prompt was blocked (``promptFeedback.blockReason``), and trailing chunks
        # carry only ``usageMetadata``. Both must reach the client.
        candidates = chunk.get("candidates", [])
        candidate = candidates[0] if candidates else {}
        content = candidate.get("content", {})
        parts = content.get("parts", [])

        delta: dict[str, Any] = {}
        finish_reason = None

        gemini_finish = candidate.get("finishReason")
        if gemini_finish:
            finish_reason = map_finish_reason(gemini_finish, "gemini", "openai")

        text_parts = []
        tool_calls: list[dict[str, Any]] = []
        reasoning_parts: list[str] = []
        image_parts: list[dict[str, Any]] = []
        audio_parts: list[str] = []
        audio_mime: str = ""

        for part in parts:
            match part:
                case {"thought": True, "text": str(text)}:
                    reasoning_parts.append(text)
                    sig = part.get("thoughtSignature") or part.get("thought_signature")
                    if sig and not self._reasoning_signature_buffer:
                        self._reasoning_signature_buffer = sig
                case {"text": str(text)}:
                    text_parts.append(text)
                    sig = part.get("thoughtSignature") or part.get("thought_signature")
                    if sig:
                        self._text_signature = sig
                case {"toolCall": _} | {"toolResponse": _}:
                    self._pending_tool_parts.append(part)
                case {"inlineData": inline} if str(
                    inline.get("mime_type") or inline.get("mimeType") or ""
                ).startswith("audio/"):
                    mime_type = inline.get("mime_type") or inline.get("mimeType") or ""
                    data = inline.get("data", "")
                    if data:
                        audio_parts.append(data)
                        audio_mime = mime_type
                case {"inlineData": inline}:
                    mime_type = inline.get("mime_type") or inline.get("mimeType") or "image/png"
                    data = inline.get("data", "")
                    image_parts.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime_type};base64,{data}"},
                        }
                    )
                case {"executableCode": _} | {"codeExecutionResult": _}:
                    text = extract_code_execution_text(part)
                    if text:
                        text_parts.append(text)
                case {"functionCall": func_call}:
                    # FunctionCall.id is the correlation id the client echoes back
                    # in FunctionResponse; the synthetic one is only a fallback.
                    call_id = func_call.get("id") or f"call_{self._chunk_index}_{len(tool_calls)}"
                    if self._pending_tool_parts:
                        self._tool_context[call_id] = list(self._pending_tool_parts)
                        self._pending_tool_parts.clear()
                    tool_calls.append(
                        {
                            "index": self._tool_call_seq + len(tool_calls),
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": func_call.get("name", ""),
                                "arguments": orjson.dumps(func_call.get("args", {})).decode(),
                            },
                            "thought_signature": part.get("thoughtSignature")
                            or part.get("thought_signature"),
                        }
                    )
                case _:
                    pass

        text = "".join(text_parts)
        if text_parts:
            delta["content"] = text
            self._text_buffer += text

        # Gemini's startIndex/endIndex are absolute offsets into the full response
        # text, so citations resolve against the accumulated buffer, not the delta
        # (whose length is too short when endIndex is absent).
        annotations = extract_gemini_annotations(candidate, self._text_buffer)
        if annotations:
            delta["annotations"] = annotations

        if reasoning_parts:
            delta["reasoning_content"] = "".join(reasoning_parts)

        # A thought part's ``thoughtSignature`` is integrity data the client must
        # echo back, surfaced as the canonical ``reasoning_signature`` delta (the
        # Anthropic transformer replays it as a ``signature_delta``) and emitted
        # once. Known limitation: several thought parts without an intervening
        # tool call keep only the first signature, because the turn accumulates
        # into one reasoning block and downstream transformers concatenate the
        # deltas (Anthropic's semantics), so a distinct signature per part would
        # corrupt them.
        if self._reasoning_signature_buffer and not self._reasoning_signature_emitted:
            delta["reasoning_signature"] = self._reasoning_signature_buffer
            # Gemini-issued: the origin rides the signature so the block keeps it
            # (ADR-0031); without it the Gemini builder drops it and the Anthropic
            # one replays it as its own.
            delta["signature_origin"] = "gemini"
            self._reasoning_signature_emitted = True

        if tool_calls:
            delta["tool_calls"] = tool_calls
            self._tool_calls_buffer.extend(tool_calls)

        if audio_parts:
            # OpenAI audio delta shape: {id, data, transcript?, expires_at?}
            delta["audio"] = {
                "id": f"audio_{self.response_id or self._chunk_index}",
                "data": "".join(audio_parts),
                # Engine bookkeeping: the segment engine stamps this on the logged
                # AudioBlock, which otherwise hardcodes ``audio/wav`` (ADR-0031).
                # Popped before the client wire.
                "mime_type": audio_mime or None,
            }

        if image_parts:
            # Degrade images to markdown: OpenAI chat-completions streaming has no
            # image_url in assistant delta content.
            markdown_images = []
            for img in image_parts:
                url = img.get("image_url", {}).get("url", "")
                if url:
                    markdown_images.append(f"![image]({url})")
            if markdown_images:
                existing_content = delta.get("content", "")
                if existing_content:
                    delta["content"] = existing_content + "\n" + "\n".join(markdown_images)
                else:
                    delta["content"] = "\n".join(markdown_images)
                if self._text_buffer:
                    self._text_buffer += "\n" + "\n".join(markdown_images)
                else:
                    self._text_buffer += "\n".join(markdown_images)
        # The engine assembles the canonical blocks from the same delta the client
        # path emits (ADR-0031); the whole-turn policy keeps every kind in one lane
        # until the terminal chunk.
        self._tool_call_seq += len(tool_calls)
        if delta:
            self._segments.feed(delta)
            # Engine bookkeeping rides the same delta but is not OpenAI chunk
            # dialect: ``signature_origin`` steers the block's origin and
            # ``audio.mime_type`` the logged AudioBlock. Drop both.
            delta.pop("signature_origin", None)
            audio = delta.get("audio")
            if isinstance(audio, dict):
                audio.pop("mime_type", None)
        if (
            not delta
            and not finish_reason
            and "promptFeedback" not in chunk
            and "usageMetadata" not in chunk
        ):
            # Usage-only trailing chunks still carry the bill, and prompt-blocked
            # chunks must reach the client through the promptFeedback passthrough.
            return None

        if not finish_reason and isinstance(chunk.get("promptFeedback"), dict):
            # The prompt (not the response) was blocked and no candidates will
            # follow; an explicit content_filter finish keeps clients from
            # reading the empty stream as a normal end.
            finish_reason = "content_filter"
        # Gemini ends function-call turns with STOP; promote to the OpenAI
        # convention when tool calls were seen in this chunk or earlier ones.
        if finish_reason == "stop" and (tool_calls or self._tool_calls_buffer):
            finish_reason = "tool_calls"

        openai_chunk: dict[str, Any] = {
            "id": self.response_id or f"chatcmpl-{self._chunk_index}",
            "object": "chat.completion.chunk",
            "created": self._created,
            "model": self.model,
            "choices": [
                {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": finish_reason,
                }
            ],
        }

        safety_ratings = candidate.get("safetyRatings")
        if isinstance(safety_ratings, list) and safety_ratings:
            openai_chunk["safety_ratings"] = safety_ratings

        # Long decode: the turn stopped at the per-request cap (``CONTINUATION``)
        # and the candidate carries the token that resumes it. A stream has no
        # response object, so it rides the chunk; the OpenAI transformer forwards
        # unknown chunk fields verbatim, which is how a streaming client learns
        # the truncated turn is resumable.
        if candidate.get("continuationToken"):
            openai_chunk["continuation_token"] = candidate["continuationToken"]

        # Observe every chunk: the seam parses the counters when the chunk carries
        # them and the grounding fact either way, so a stream that never sends a
        # ``usageMetadata`` chunk still bills the searches it announced.
        self._usage.observe(chunk, turn={"search_grounded": self._grounding_seen})
        observed = self._usage.result()
        if observed is not None and observed.web_search_requests:
            # The seam's count, not a local tally: it is the distinct non-empty
            # queries across every candidate, which is what Google bills.
            self._grounding_seen = True
        if chunk.get("usageMetadata"):
            # Emit the record's usage in the OpenAI dialect the client reads, so
            # the wire and the bill agree (ADR-0009 keeps the shape here).
            record = observed
            if record is not None:
                emitted: dict[str, Any] = {
                    "prompt_tokens": record.input_tokens,
                    "completion_tokens": record.output_tokens,
                }
                # Canonical keys only: billing and logging read
                # ``cache_read_input_tokens``/``reasoning_tokens`` through the
                # protocol transformer's get_usage, not the Gemini-flavored names.
                if record.cache_read_input_tokens is not None:
                    emitted["cache_read_input_tokens"] = record.cache_read_input_tokens
                if record.reasoning_tokens is not None:
                    emitted["reasoning_tokens"] = record.reasoning_tokens
                emitted["total_tokens"] = record.total_tokens
                openai_chunk["usage"] = emitted

        if "promptFeedback" in chunk:
            openai_chunk["prompt_feedback"] = chunk["promptFeedback"]

        if finish_reason:
            self._segments.finish()

        self._chunk_index += 1
        return openai_chunk

    def get_accumulated_output(self) -> list:
        """The canonical blocks, from the segment engine (ADR-0031)."""
        blocks = self._segments.blocks()
        if self._text_signature:
            # The signature rides the turn's last text part; stamp the assembled
            # TextBlock so the request builder can replay it in place.
            for block in reversed(blocks):
                if isinstance(block, TextBlock) and not block.signature:
                    block.signature = self._text_signature
                    block.signature_origin = "gemini"
                    break
        return blocks

    def get_tool_context(self) -> dict[str, list[dict[str, Any]]]:
        """Built-in tool parts keyed by the function call they preceded, so the
        next turn can return them verbatim. The adapter caches them.
        """
        return dict(self._tool_context)

    def finalize(self) -> str:
        """Generate the OpenAI-style ``data: [DONE]`` stream termination."""
        # A stream cut off before its terminal chunk still logs what it sent.
        self._segments.finish()
        return "data: [DONE]\n\n"

    def _own_usage(self) -> Usage | None:
        """The canonical usage record, or ``None`` when the stream reported none."""
        # Every chunk has been observed, so the record already carries the seam's
        # search count (distinct non-empty queries across all candidates) even if
        # no ``usageMetadata`` chunk ever arrived.
        return self._usage.result()
