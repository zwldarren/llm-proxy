"""OpenAI SSE wire for canonical ``chat.completion.chunk`` payloads.

Protocol-side transformer; provider-side chunk converters live in
``serialization/<family>/streaming_converter.py``.
"""

import secrets
import string
import time
from typing import Any

import orjson
from orjson import JSONDecodeError

from llm_proxy.core.exceptions import ProviderError
from llm_proxy.core.reasoning_credentials import GEMINI_ISSUER, tag_credential
from llm_proxy.models.content_blocks import ContentBlock
from llm_proxy.models.finish_reasons import to_openai_finish_reason
from llm_proxy.models.internal import ChoiceData
from llm_proxy.serialization._shared_degradation import image_url_from_part
from llm_proxy.serialization.openai.annotations import (
    annotation_visible_link,
    normalize_chat_annotation,
)
from llm_proxy.serialization.usage import UsageAccumulator
from llm_proxy.streaming.accumulation import SegmentAccumulator
from llm_proxy.streaming.sse_parse import iter_sse_data_events
from llm_proxy.streaming.transformer import StreamingTransformer

# ``_``-prefixed keys are proxy-internal and stripped at every level the
# transformer traverses (chunk, choice, delta, tool call, usage); pass-through
# structures are not walked because only the proxy introduces them. Everything
# else reaches the client verbatim: only load-bearing transforms run.
_INTERNAL_KEY_PREFIX = "_"


def _strip_internal_keys(mapping: dict[str, Any]) -> dict[str, Any]:
    """Drop proxy-internal (``_``-prefixed) keys and ``None`` values."""
    return {
        key: value
        for key, value in mapping.items()
        if value is not None and not key.startswith(_INTERNAL_KEY_PREFIX)
    }


# Envelope fields present on every chunk: a chunk reduced to only these carries
# nothing the client can act on and is skipped.
_CHUNK_ENVELOPE_FIELDS = frozenset(
    {"id", "object", "created", "model", "system_fingerprint", "service_tier"}
)
_REASONING_CARRIER_FIELDS = frozenset({"encrypted_content", "signature_origin", "_reasoning_close"})


def _random_obfuscation() -> str:
    return "".join(secrets.choice(string.ascii_letters + string.digits) for _ in range(32))


class OpenAIStreamingTransformer(StreamingTransformer):
    """Transform canonical chunks to OpenAI SSE frames."""

    # Native frames carry the same ``choices[].delta`` payloads the canonical path
    # accumulates, so the native tier can log a reassembled body too.
    native_frame_accumulation = True

    # Chat participates in the continuation but renders neither result blocks nor
    # a usage delta: results reach the client through the continuation request
    # and ``finalize`` already reports the accumulated usage.
    supports_web_search_continuation = True

    def __init__(
        self,
        model: str = "",
        request_id: str | None = None,
        include_obfuscation: bool | None = None,
        intercept_web_search: bool = False,
        include_usage: bool = False,
    ):
        super().__init__(
            model=model,
            request_id=request_id,
        )
        self._pending_usage: dict[str, Any] | None = None
        # Canonical parse of the provider's usage frames (ADR-0025). The verbatim
        # copy above is served to the client; this one is what billing reads.
        self._usage = UsageAccumulator("chat")
        self._emitted_usage_chunk: bool = False
        self._include_usage: bool = include_usage
        self._defer_usage_chunk: bool = intercept_web_search
        # Segment engine for the canonical blocks (ADR-0031); multi-choice
        # streams keep one accumulator per real choice index.
        self._segments = SegmentAccumulator()
        self._choice_segments: dict[int, SegmentAccumulator] = {0: self._segments}
        self._seen_choice_indices: set[int] = set()
        self._choice_finish_reasons: dict[int, str] = {}
        self._include_obfuscation: bool | None = include_obfuscation
        self._finish_reason: str | None = None
        self._system_fingerprint: str | None = None
        self._service_tier: str | None = None
        self._stream_id: str | None = None
        self._stream_created: int | None = None

    def get_finish_reason(self) -> str | None:
        """Return the primary choice's terminal finish_reason, if any."""
        if self._seen_choice_indices:
            return self._choice_finish_reasons.get(min(self._seen_choice_indices))
        return self._finish_reason

    def _segments_for_index(self, index: int) -> SegmentAccumulator:
        segments = self._choice_segments.get(index)
        if segments is None:
            segments = SegmentAccumulator()
            self._choice_segments[index] = segments
        return segments

    def get_terminal_provider_info(self) -> dict[str, Any] | None:
        """Envelope fields for the reassembled log body.

        Mirrors the non-streamed response's ``provider_info`` so both log the
        same fields; read before ``finalize`` flushes the terminal state.
        """
        info: dict[str, Any] = {}
        if self._system_fingerprint:
            info["system_fingerprint"] = self._system_fingerprint
        if self._service_tier:
            info["service_tier"] = self._service_tier
        return info or None

    def accumulate_native_frame(self, frame: str | dict[str, Any]) -> None:
        """Feed one native frame to the bookkeeping :meth:`transform` does as a side effect.

        Native-passthrough requests forward upstream frames verbatim, so that
        path never runs; feeding them here lets the log store a reassembled body
        instead of raw SSE text. Accepts one SSE frame (possibly several data
        lines) or a parsed chunk dict.
        """
        if isinstance(frame, dict):
            self._accumulate_from_chunk(frame)
            return
        if not isinstance(frame, str):
            return
        for _event_type, payload in iter_sse_data_events(frame):
            if isinstance(payload, dict):
                self._accumulate_from_chunk(payload)

    def flush_pending_accumulation(self) -> None:
        """Finalize buffered content when a native stream ends early."""
        for segments in self._choice_segments.values():
            segments.finish()

    def adopt_continuation_state(self, previous: Any) -> None:
        """Carry client stream options and stream identity across hops."""
        for attr in (
            "_include_usage",
            "_include_obfuscation",
            "_stream_id",
            "_stream_created",
        ):
            if hasattr(previous, attr):
                setattr(self, attr, getattr(previous, attr))

    @classmethod
    def continuation(
        cls,
        model: str,
        request_id: str,
        start_index: int,
        *,
        intercept_web_search: bool = True,
        include_usage: bool = False,
        include_obfuscation: bool | None = None,
    ) -> OpenAIStreamingTransformer:
        """Create a transformer that continues an existing stream."""
        return cls(
            model=model,
            request_id=request_id,
            intercept_web_search=intercept_web_search,
            include_usage=include_usage,
            include_obfuscation=include_obfuscation,
        )

    def transform(self, chunk: str | dict) -> str | None:
        """Transform a chunk to an SSE frame, or None when it should be filtered.

        Unknown provider fields (e.g. OpenRouter's ``reasoning_details``) pass
        through verbatim; only ``_``-prefixed keys and nulls are stripped.
        """
        if isinstance(chunk, dict):
            normalized = self._normalize_chunk(chunk)
            if normalized is None:
                return None
            return f"data: {orjson.dumps(normalized).decode()}\n\n"

        # Pre-encoded SSE from adapters such as the OpenAI Responses provider.
        if isinstance(chunk, str):
            chunk = chunk.strip()
            if not chunk or chunk == "[DONE]":
                return None
            if chunk.startswith("data:"):
                payload = chunk[5:].strip()
                if payload == "[DONE]":
                    return None
                try:
                    data = orjson.loads(payload)
                    return self.transform(data)
                except JSONDecodeError:
                    return None
            return None

        return None

    @staticmethod
    def _raise_stream_error(chunk: dict[str, Any]) -> None:
        error = chunk.get("error")
        error = error if isinstance(error, dict) else {}
        message = error.get("message")
        if not isinstance(message, str) or not message:
            message = "Upstream stream failed."
        error_type = error.get("type")
        if not isinstance(error_type, str) or not error_type:
            error_type = "api_error"
        param = error.get("param") if isinstance(error.get("param"), str) else None
        raw_code = error.get("code")
        code = raw_code if isinstance(raw_code, str) else None
        raise ProviderError(
            message=message,
            error_type=error_type,
            param=param,
            code=code,
            status_code=502,
            provider_name="openai",
            original_error=dict(error) if error else None,
        )

    def _normalize_chunk(self, chunk: dict | None) -> dict | None:
        """Normalize a parsed chunk for the wire, passing unknown fields through."""
        if chunk is None or not isinstance(chunk, dict):
            return None
        if isinstance(chunk.get("error"), dict) or chunk.get("error"):
            self._raise_stream_error(chunk)
        for raw_choice in chunk.get("choices") or []:
            if isinstance(raw_choice, dict) and raw_choice.get("finish_reason") == "error":
                self._raise_stream_error(chunk)

        result = _strip_internal_keys(chunk)
        result.pop("choices", None)
        result.pop("usage", None)
        result.pop("error", None)

        if self.model:
            result["model"] = self.model

        if "choices" in chunk and chunk["choices"] is not None:
            normalized_choices = []
            for choice in chunk["choices"]:
                normalized_choice = self._normalize_choice(choice)
                if normalized_choice is not None:
                    normalized_choices.append(normalized_choice)
            if normalized_choices:
                result["choices"] = normalized_choices

        has_choices = bool(result.get("choices"))
        if chunk.get("usage") is not None:
            normalized_usage = self._normalize_usage(chunk["usage"])
            if normalized_usage:
                self._pending_usage = normalized_usage
                self._usage.observe(chunk)
        if has_choices and self._include_usage:
            result["usage"] = None

        self._accumulate_from_chunk(chunk)

        deliverable_extra = any(
            key not in _CHUNK_ENVELOPE_FIELDS
            and key not in _REASONING_CARRIER_FIELDS
            and key not in ("choices", "usage", "obfuscation")
            for key in result
        )
        if not has_choices and not deliverable_extra:
            # Pure usage / encrypted-only / envelope-only frames are internal.
            return None

        self._apply_obfuscation(result)
        if self._stream_id is None and isinstance(result.get("id"), str) and result["id"]:
            self._stream_id = result["id"]
        if (
            self._stream_created is None
            and isinstance(result.get("created"), int)
            and not isinstance(result.get("created"), bool)
        ):
            self._stream_created = result["created"]
        return result if result else None

    def _apply_obfuscation(self, result: dict[str, Any]) -> None:
        if self._include_obfuscation is False:
            result.pop("obfuscation", None)
        elif "obfuscation" not in result:
            result["obfuscation"] = _random_obfuscation()

    def _accumulate_from_chunk(self, original_chunk: dict | None) -> None:
        """Feed one canonical chunk's segments to the accumulators."""
        if not original_chunk:
            return

        fingerprint = original_chunk.get("system_fingerprint")
        if fingerprint and self._system_fingerprint is None:
            self._system_fingerprint = fingerprint
        service_tier = original_chunk.get("service_tier")
        if service_tier and self._service_tier is None:
            self._service_tier = service_tier

        encrypted = original_chunk.get("encrypted_content")
        if isinstance(encrypted, str) and encrypted:
            self._segments.feed(
                {
                    "encrypted_content": encrypted,
                    "signature_origin": original_chunk.get("signature_origin"),
                    "_reasoning_close": original_chunk.get("_reasoning_close"),
                }
            )

        choices = original_chunk.get("choices", [])
        if not choices:
            return

        for choice in choices:
            if not isinstance(choice, dict):
                continue

            delta = choice.get("delta", {})
            finish_reason = choice.get("finish_reason")
            if not isinstance(delta, dict):
                continue
            raw_index = choice.get("index", 0)
            choice_index = (
                raw_index if isinstance(raw_index, int) and not isinstance(raw_index, bool) else 0
            )
            self._seen_choice_indices.add(choice_index)
            segments = self._segments_for_index(choice_index)
            segments.feed(delta)

            if finish_reason:
                self._choice_finish_reasons[choice_index] = finish_reason
                self._finish_reason = finish_reason
                segments.finish()

    def get_accumulated_output(self) -> list[ContentBlock]:
        """The primary choice's assembled canonical blocks (ADR-0031)."""
        if self._seen_choice_indices:
            primary = min(self._seen_choice_indices)
            return self._choice_segments[primary].blocks()
        return self._segments.blocks()

    def get_accumulated_choices(self) -> list[ChoiceData]:
        """Every choice's assembled blocks and terminal finish reason."""
        indices = sorted(self._seen_choice_indices or {0})
        return [
            ChoiceData(
                index=index,
                output=self._segments_for_index(index).blocks(),
                finish_reason=self._choice_finish_reasons.get(index),
            )
            for index in indices
        ]

    def supersede(self, index: int, block: ContentBlock) -> None:
        """Replace a closed block in the primary choice's engine list."""
        self._segments.supersede(index, block)

    def _normalize_choice(self, choice: dict) -> dict | None:
        if choice is None or not isinstance(choice, dict):
            return None
        result = _strip_internal_keys(choice)
        result.pop("delta", None)

        # Canonical extras (Anthropic ``compaction``/``stop_sequence``, the
        # internal ``context_length`` sentinel) are not in the OpenAI enum and are
        # clamped here; legal values, including legacy ``function_call``, pass.
        if "finish_reason" in result:
            result["finish_reason"] = to_openai_finish_reason(result["finish_reason"])

        if "delta" in choice and choice["delta"] is not None:
            normalized_delta = self._normalize_delta(choice["delta"])
            if normalized_delta:
                result["delta"] = normalized_delta
            elif "finish_reason" in choice:
                result["delta"] = {}

        return result if result else None

    def _normalize_delta(self, delta: dict) -> dict:
        """Normalize a delta: unknown fields pass through, tool calls and obfuscation handled."""
        result = _strip_internal_keys(delta)
        self._normalize_media(result)
        tool_calls = result.get("tool_calls")
        if isinstance(tool_calls, list):
            normalized_tool_calls = []
            for tc in tool_calls:
                if isinstance(tc, dict):
                    normalized_tc = self._normalize_tool_call(tc)
                    if normalized_tc:
                        normalized_tool_calls.append(normalized_tc)
                else:
                    normalized_tool_calls.append(tc)
            if normalized_tool_calls:
                result["tool_calls"] = normalized_tool_calls
            else:
                del result["tool_calls"]
        raw_annotations = result.get("annotations")
        citations = result.pop("citations", None)
        annotation_items: list[Any] = []
        if isinstance(raw_annotations, list):
            annotation_items.extend(raw_annotations)
        if isinstance(citations, dict):
            annotation_items.append(citations)
        elif isinstance(citations, list):
            annotation_items.extend(citations)
        elif citations is not None:
            annotation_items.append(citations)
        if annotation_items:
            normalized_annotations: list[dict[str, Any]] = []
            links: list[str] = []
            for annotation in annotation_items:
                normalized = normalize_chat_annotation(annotation)
                if normalized is not None:
                    normalized_annotations.append(normalized)
                else:
                    link = annotation_visible_link(annotation)
                    if link is not None:
                        links.append(link)
            if normalized_annotations:
                result["annotations"] = normalized_annotations
            else:
                result.pop("annotations", None)
            if links:
                link_text = " ".join(links)
                existing = result.get("content")
                result["content"] = f"{existing} {link_text}" if existing else link_text
        return result

    def _normalize_media(self, result: dict) -> None:
        """Render streamed images as markdown and drop the engine-only media fields.

        Chat has no output image part, so ``![image](…)`` in the content delta is what a
        client can display; the ``images`` array itself is a proxy-canonical part (or an
        OpenRouter extension) and is not part of the Chat delta, so it does not ride the
        wire. ``audio.mime_type`` names the media type for the segment engine and the
        protocols that carry audio natively (ADR-0071), and has no Chat field.
        """
        images = result.pop("images", None)
        audio = result.get("audio")
        if isinstance(audio, dict):
            # ``mime_type`` tells the engine which media type the audio carries; the
            # Chat audio delta has no such field.
            trimmed = {
                key: value
                for key, value in _strip_internal_keys(audio).items()
                if key != "mime_type"
            }
            if trimmed:
                result["audio"] = trimmed
            else:
                del result["audio"]
        if not isinstance(images, list):
            return
        markdown = []
        for part in images:
            url = image_url_from_part(part) if isinstance(part, dict) else None
            if url:
                markdown.append(f"![image]({url})")
        if not markdown:
            return
        joined = "\n".join(markdown)
        existing = result.get("content")
        result["content"] = f"{existing}\n{joined}" if existing else joined

    def _normalize_tool_call(self, tool_call: dict) -> dict | None:
        """Normalize a tool call, passing unknown fields through.

        Custom tool calls (a Responses concept) become function calls, because Chat clients
        reject ``type: "custom"``. Freeform ``custom.input`` fragments map onto
        ``function.arguments``; function-typed calls without a ``function`` payload are invalid
        mid-stream and dropped."""
        if tool_call.get("type") == "custom" or "custom" in tool_call:
            custom = tool_call.get("custom") or {}
            function = dict(tool_call.get("function") or {})
            if custom.get("name"):
                function["name"] = custom["name"]
            if custom.get("input"):
                function["arguments"] = custom["input"]
            tool_call = {k: v for k, v in tool_call.items() if k != "custom"}
            tool_call["type"] = "function"
            tool_call["function"] = function

        origin = tool_call.get("thought_signature_origin")
        signature = tool_call.get("thought_signature")
        result = _strip_internal_keys(tool_call)
        result.pop("thought_signature_origin", None)
        if isinstance(signature, str) and signature and isinstance(origin, str) and origin:
            result["thought_signature"] = tag_credential(origin, signature)
            if origin == GEMINI_ISSUER:
                result["extra_content"] = {"google": {"thought_signature": signature}}
        if isinstance(result.get("function"), dict):
            function = _strip_internal_keys(result["function"])
            if function:
                result["function"] = function
            else:
                del result["function"]
        return result if result else None

    def _normalize_usage(self, usage: dict) -> dict:
        """Normalize a usage object to the OpenAI dialect, passing unknown fields through.

        Flat canonical cache/reasoning aliases (Anthropic/Gemini/SGLang) fold into
        ``prompt_tokens_details``/``completion_tokens_details`` just like the
        non-streaming formatter, so clients read the official Chat shape. Provider
        cost fields and ``server_tool_use`` flow through untouched; billing reads
        known keys.
        """
        result = _strip_internal_keys(usage)
        # Anthropic-native usage extensions consumed by the Anthropic wire do
        # not belong on a Chat Completions client's usage object.
        result.pop("cache_creation", None)
        result.pop("inference_geo", None)
        prompt_details = result.get("prompt_tokens_details")
        prompt_details = (
            _strip_internal_keys(prompt_details) if isinstance(prompt_details, dict) else {}
        )
        if prompt_details.get("cached_tokens") is None:
            cached = result.pop("cache_read_input_tokens", None)
            if cached is None:
                cached = result.pop("prompt_cache_hit_tokens", None)
            elif "prompt_cache_hit_tokens" in result:
                result.pop("prompt_cache_hit_tokens", None)
            if cached:
                prompt_details["cached_tokens"] = cached
        else:
            result.pop("cache_read_input_tokens", None)
            result.pop("prompt_cache_hit_tokens", None)
        if prompt_details.get("cache_write_tokens") is None:
            cache_write = result.pop("cache_creation_input_tokens", None)
            if cache_write:
                prompt_details["cache_write_tokens"] = cache_write
        else:
            result.pop("cache_creation_input_tokens", None)
        if prompt_details:
            result["prompt_tokens_details"] = prompt_details
        else:
            result.pop("prompt_tokens_details", None)

        completion_details = result.get("completion_tokens_details")
        completion_details = (
            _strip_internal_keys(completion_details) if isinstance(completion_details, dict) else {}
        )
        if completion_details.get("reasoning_tokens") is None:
            reasoning = result.pop("reasoning_tokens", None)
            if reasoning:
                completion_details["reasoning_tokens"] = reasoning
        else:
            result.pop("reasoning_tokens", None)
        if completion_details:
            result["completion_tokens_details"] = completion_details
        else:
            result.pop("completion_tokens_details", None)
        return result

    def _make_chunk(self, data: dict[str, Any]) -> str:
        chunk: dict[str, Any] = {
            "id": self._stream_id or self.response_id,
            "object": "chat.completion.chunk",
            "created": self._stream_created or time.time_ns() // 1_000_000_000,
            "model": self.model,
            **data,
        }
        self._apply_obfuscation(chunk)
        return f"data: {orjson.dumps(chunk).decode()}\n\n"

    def finalize(self) -> str:
        for segments in self._choice_segments.values():
            segments.finish()
        chunks: list[str] = []
        if (
            self._include_usage
            and self._pending_usage is not None
            and not self._emitted_usage_chunk
        ):
            chunks.append(self._make_chunk({"choices": [], "usage": self._pending_usage}))
            self._emitted_usage_chunk = True
        chunks.append("data: [DONE]\n\n")
        return "".join(chunks)

    def web_search_result_block(
        self,
        index: int,
        tool_use_id: str,
        results: list[dict[str, Any]] | str,
        is_error: bool = False,
        query: str = "",
        error_message: str | None = None,
    ) -> str:
        """Emit nothing: the continuation consumes the results and sends them upstream.

        Chat clients see only the model's text response to the continuation
        request, so no intermediate SSE chunk is emitted.
        """
        return ""

    def usage_delta(self, usage: dict[str, Any]) -> str:  # noqa: ARG002
        """Emit nothing: :meth:`finalize` already reports usage across continuation turns."""
        return ""
