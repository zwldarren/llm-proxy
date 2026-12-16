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

from llm_proxy.models.content_blocks import ContentBlock
from llm_proxy.models.finish_reasons import to_openai_finish_reason
from llm_proxy.models.types import Usage
from llm_proxy.serialization._shared_degradation import image_url_from_part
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
        # Segment engine for the canonical blocks (ADR-0031), on the default Chat
        # policy (parallel tool lanes, no cursor, structural classification). Its
        # events are ignored: this wire derives nothing from the decisions.
        self._segments = SegmentAccumulator()
        self._include_obfuscation: bool | None = include_obfuscation
        self._finish_reason: str | None = None
        self._system_fingerprint: str | None = None
        self._service_tier: str | None = None

    def get_finish_reason(self) -> str | None:
        """Return the finish_reason seen on the terminal chunk, if any."""
        return self._finish_reason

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
        """Finalize buffered content when a native stream ends early.

        A native stream with no terminal ``finish_reason`` (client abort,
        upstream cut) would otherwise log nothing; ``finalize`` does this on
        the converted path, which native streams skip.
        """
        self._segments.finish()

    @classmethod
    def continuation(
        cls,
        model: str,
        request_id: str,
        start_index: int,
        *,
        intercept_web_search: bool = True,
    ) -> OpenAIStreamingTransformer:
        """Create a transformer that continues an existing stream.

        Chat chunks are self-contained (each carries id/object/created/model), so
        a fresh instance suffices. ``start_index`` and ``intercept_web_search``
        are accepted for interface compatibility with the continuation seam.
        """
        return cls(model=model, request_id=request_id)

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

    def _normalize_chunk(self, chunk: dict | None) -> dict | None:
        """Normalize a parsed chunk for the wire, passing unknown fields through."""
        if chunk is None or not isinstance(chunk, dict):
            return None

        result = _strip_internal_keys(chunk)
        # choices/usage need per-level normalization; re-added below.
        result.pop("choices", None)
        result.pop("usage", None)

        # Alias the provider-specific model to the user-facing name.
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
            elif "usage" in chunk:
                # Usage-only chunk: keep the empty choices array, as canonical.
                result["choices"] = []

        has_choices = bool(result.get("choices"))
        if "usage" in chunk and chunk["usage"] is not None:
            normalized_usage = self._normalize_usage(chunk["usage"])
            if normalized_usage:
                self._pending_usage = normalized_usage
                # Billing reads the original chunk, not the client-normalized copy.
                self._usage.observe(chunk)
                if not has_choices:
                    result["usage"] = normalized_usage
                    self._emitted_usage_chunk = True

        # Accumulation for tracing reads the original chunk, never the wire copy.
        self._accumulate_from_chunk(chunk)

        # Any field beyond the standard envelope (provider extensions,
        # encrypted_content) is deliverable content; envelope-only chunks are
        # skipped.
        has_content = (
            result.get("choices")
            or "usage" in result
            or any(key not in _CHUNK_ENVELOPE_FIELDS for key in result)
        )
        if not has_content:
            return None

        return result if result else None

    def _accumulate_from_chunk(self, original_chunk: dict | None) -> None:
        """Feed one canonical chunk's segments to the accumulator.

        Envelope facts and the terminal ``finish_reason`` stay here; they are
        chunk knowledge, not assembly. The Responses bridge's top-level
        ``encrypted_content`` feeds as a synthetic delta, held for the next
        reasoning segment instead of opening an empty one (ADR-0031).
        """
        if not original_chunk:
            return

        # For the reassembled log body: the formatter reads these from
        # provider_info, which reassembly has no response to fill, so the values
        # seen on the chunk envelope supply them. First non-empty wins.
        fingerprint = original_chunk.get("system_fingerprint")
        if fingerprint and self._system_fingerprint is None:
            self._system_fingerprint = fingerprint
        service_tier = original_chunk.get("service_tier")
        if service_tier and self._service_tier is None:
            self._service_tier = service_tier

        # The Responses provider sends encrypted reasoning state either as a
        # top-level field (response.completed fallback) or inside a delta; either
        # way it must survive to the reasoning segment it belongs to.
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

            self._segments.feed(delta)

            if finish_reason:
                # Kept for the log body: the formatter would otherwise default to
                # "stop" even for a truncated (``length``) stream.
                self._finish_reason = finish_reason
                self._segments.finish()

    def get_accumulated_output(self) -> list[ContentBlock]:
        """The assembled canonical blocks, from the segment engine (ADR-0031)."""
        return self._segments.blocks()

    def supersede(self, index: int, block: ContentBlock) -> None:
        """Replace a closed block in the engine's list (ADR-0031).

        Used for web-search interception's ``ToolUseBlock → ServerToolUseBlock``
        substitution.
        """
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
        # Obfuscation mitigates timing-based inference, which only applies to
        # content/reasoning deltas; structured fields have little variance.
        if self._include_obfuscation and (result.get("content") or result.get("reasoning_content")):
            length = secrets.randbelow(5) + 2  # 2..6 inclusive
            result["obfuscation"] = "".join(
                secrets.choice(string.ascii_letters + string.digits) for _ in range(length)
            )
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

        tool_type = tool_call.get("type", "function")
        result = _strip_internal_keys(tool_call)
        if isinstance(result.get("function"), dict):
            function = _strip_internal_keys(result["function"])
            if function:
                result["function"] = function
            else:
                del result["function"]

        if tool_type == "function" and "function" not in result:
            return None

        return result if result else None

    def _normalize_usage(self, usage: dict) -> dict:
        """Normalize a usage object, passing unknown fields through.

        Provider cost fields (OpenRouter ``cost``, NanoGPT ``nanogpt_cost``) and
        ``server_tool_use`` flow through untouched; billing reads known keys.
        """
        result = _strip_internal_keys(usage)
        for details_key in ("prompt_tokens_details", "completion_tokens_details"):
            details = result.get(details_key)
            if isinstance(details, dict):
                normalized_details = _strip_internal_keys(details)
                if normalized_details:
                    result[details_key] = normalized_details
                else:
                    del result[details_key]
        return result

    def _make_chunk(self, data: dict[str, Any]) -> str:
        chunk = {
            "id": self.response_id,
            "object": "chat.completion.chunk",
            "created": time.time_ns() // 1_000_000_000,
            "model": self.model,
            **data,
        }
        return f"data: {orjson.dumps(chunk).decode()}\n\n"

    def finalize(self) -> str:
        # Flush every non-empty lane, media included: gating on the text,
        # reasoning and tool buffers alone lost image-only or audio-only turns
        # from the reassembled log (ADR-0031).
        self._segments.finish()
        chunks: list[str] = []
        if self._pending_usage is not None and not self._emitted_usage_chunk:
            chunks.append(self._make_chunk({"choices": [], "usage": self._pending_usage}))
        chunks.append("data: [DONE]\n\n")
        return "".join(chunks)

    def _own_usage(self) -> Usage | None:
        """The turn's canonical usage record, from the shared intake accumulator.

        The seam parses provider frames (ADR-0025), so the dialect decisions (cache
        alias lift, DeepSeek fold, cost precedence) live in the chat adapter.
        """
        return self._usage.result()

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
