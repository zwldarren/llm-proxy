import time
from collections.abc import Mapping
from typing import Any

from llm_proxy.core.utils import image_media_type_from_base64
from llm_proxy.models.types import Usage
from llm_proxy.serialization.ollama.metrics import extract_ollama_metrics
from llm_proxy.serialization.ollama.tool_utils import convert_logprobs, normalize_tool_calls
from llm_proxy.serialization.usage import UsageAccumulator
from llm_proxy.serialization.usage import parse_usage as parse_wire_usage
from llm_proxy.streaming.transformer import StreamingTransformer

# Mapped through ``Mapping`` — the ``frozendict`` stub's parameterized ``get``
# overloads reject ``key=None`` lookups at the call site below (ty).
_DONE_REASON_MAP: Mapping[str, str] = frozendict(
    {
        "length": "length",
        "tool_calls": "tool_calls",
    }
)


class OllamaStreamingMixin:
    def _normalize_tool_calls(
        self,
        tool_calls: Any,
        *,
        include_index: bool,
        created_at: str | None = None,
    ) -> list[dict[str, Any]] | None:
        return normalize_tool_calls(tool_calls, include_index=include_index, created_at=created_at)

    def convert_logprobs(self, ollama_logprobs: list[Any] | None) -> dict[str, Any] | None:
        return convert_logprobs(ollama_logprobs)

    def convert_native_chunk(self, chunk: dict[str, Any]) -> dict[str, Any]:
        """Convert a provider-native chunk to the OpenAI streaming format."""
        raw_message = chunk.get("message")
        message = raw_message if isinstance(raw_message, dict) else {}
        content = message.get("content", "")
        thinking = message.get("thinking", "")

        delta: dict[str, Any] = {}
        if content:
            delta["content"] = content
        if thinking:
            delta["reasoning_content"] = thinking
        if message.get("role"):
            delta["role"] = message["role"]
        images = _normalize_images(message.get("images"))
        if images:
            delta["images"] = images

        if message.get("tool_calls"):
            normalized_tool_calls = self._normalize_tool_calls(
                message.get("tool_calls"),
                include_index=True,
                created_at=chunk.get("created_at"),
            )
            if normalized_tool_calls:
                delta["tool_calls"] = normalized_tool_calls

        finish_reason = None
        if chunk.get("done"):
            finish_reason = _DONE_REASON_MAP.get(chunk.get("done_reason"), "stop")
        # Ollama ends a function-call turn with done_reason "stop"; promote to the
        # OpenAI convention when this chunk carries the calls. When they arrived
        # earlier (``done: true`` comes in a separate terminal chunk),
        # OllamaChunkConverter promotes after the fact.
        if finish_reason == "stop" and delta.get("tool_calls"):
            finish_reason = "tool_calls"

        openai_chunk: dict[str, Any] = {
            # Stable per-stream id: ``created_at`` is an ISO timestamp whose
            # colons and dots would leak into the id; the fixed epoch keeps it
            # clean and identical across chunks.
            "id": f"chatcmpl-{getattr(self, '_created_at', None) or int(time.time())}",
            "object": "chat.completion.chunk",
            "created": getattr(self, "_created_at", None) or int(time.time()),
            "model": chunk.get("model", ""),
            "choices": [
                {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": finish_reason,
                }
            ],
        }

        if chunk.get("done"):
            # Emit the chunk's usage in the OpenAI dialect: the amounts come from
            # the intake seam, which owns the counter defaults and the cache clamp
            # (ADR-0025); emission stays here (ADR-0009).
            parsed = parse_wire_usage("ollama", chunk)
            if parsed is not None:
                usage: dict[str, Any] = {
                    "prompt_tokens": parsed.input_tokens,
                    "completion_tokens": parsed.output_tokens,
                    "total_tokens": parsed.total_tokens,
                }
                # Cache-read tokens are a subset of prompt_tokens, never added to
                # it. Both dialects are emitted: the flat key feeds billing, the
                # details object is what protocol transformers fold into usage.
                cached_tokens = parsed.cache_read_input_tokens
                if cached_tokens is not None:
                    usage["cache_read_input_tokens"] = cached_tokens
                    if cached_tokens:
                        usage["prompt_tokens_details"] = {"cached_tokens": cached_tokens}
                # Ollama native duration metrics (nanoseconds), for observability.
                duration_metrics = extract_ollama_metrics(chunk)
                if duration_metrics:
                    usage["ollama_metrics"] = duration_metrics
                openai_chunk["usage"] = usage

        if chunk.get("logprobs"):
            converted = self.convert_logprobs(chunk.get("logprobs"))
            if converted:
                openai_chunk["choices"][0]["logprobs"] = converted

        return openai_chunk


class OllamaChunkConverter(OllamaStreamingMixin, StreamingTransformer):
    """Convert Ollama native streaming chunks to canonical OpenAI chunk dicts,
    wrapping ``OllamaStreamingMixin.convert_native_chunk()`` in the
    ``StreamingTransformer`` shape the adapter expects.
    """

    def __init__(
        self,
        model: str = "",
        request_id: str | None = None,
    ) -> None:
        super().__init__(
            model=model,
            request_id=request_id,
        )
        self._tool_call_index: int = 0
        # Tool calls arrive in an earlier chunk than ``done: true``, so the
        # terminal reason cannot be decided from the terminal chunk alone.
        self._saw_tool_calls: bool = False
        # Fixed per-stream timestamp so all chunks share the same ``created``.
        self._created_at: int = int(time.time())
        # Only the first delta carries ``role``, but Ollama repeats it on every
        # chunk, so track the first and strip the rest.
        self._role_sent: bool = False
        # Usage comes from the terminal ``done`` chunk, through the intake seam so
        # billing does not depend on the protocol transformer seeing it.
        self._usage = UsageAccumulator("ollama")
        self._terminal_sent: bool = False
        self._saw_delta: bool = False
        self._last_model: str = model

    def convert_chunk(self, chunk: dict[str, Any]) -> dict[str, Any]:
        """Convert one Ollama JSON-line chunk to a canonical OpenAI chunk,
        overriding tool-call indices with sequential values.
        """
        openai_chunk = self.convert_native_chunk(chunk)
        if isinstance(chunk.get("model"), str) and chunk["model"]:
            self._last_model = chunk["model"]
        if chunk.get("done"):
            self._terminal_sent = True

        # Observe the provider's own payload: the seam merges counters
        # cumulatively, so a chunk reporting nothing cannot withdraw a later one.
        self._usage.observe(chunk)

        # Override tool call indices with sequential values (Ollama can emit
        # duplicate indices across chunks, which breaks the protocol transformer).
        choices = openai_chunk.get("choices", [])
        if choices:
            delta = choices[0].get("delta", {})
            if delta:
                self._saw_delta = True

            # Keep ``role`` only on the first delta; Ollama emits it on every
            # chunk, but the OpenAI wire convention is role-once.
            if "role" in delta:
                if self._role_sent:
                    delta.pop("role")
                else:
                    self._role_sent = True

            tool_calls = delta.get("tool_calls")
            if tool_calls:
                self._saw_tool_calls = True
                for call in tool_calls:
                    call["index"] = self._tool_call_index
                    self._tool_call_index += 1

        # Promote the terminal reason once any tool call was seen: a spec-strict
        # agent client keys its loop on finish_reason and would otherwise stop
        # without executing the call.
        if choices and self._saw_tool_calls:
            choice = choices[0]
            if choice.get("finish_reason") == "stop":
                choice["finish_reason"] = "tool_calls"

        return openai_chunk

    def finalize_chunks(self) -> list[dict[str, Any]]:
        """Close a stream that ended without a ``done: true`` chunk."""
        if self._terminal_sent or not self._saw_delta:
            return []
        self._terminal_sent = True
        return [
            {
                "id": f"chatcmpl-{self._created_at}",
                "object": "chat.completion.chunk",
                "created": self._created_at,
                "model": self._last_model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {},
                        "finish_reason": "tool_calls" if self._saw_tool_calls else "stop",
                    }
                ],
            }
        ]

    def _own_usage(self) -> Usage | None:
        return self._usage.result()

    def transform(self, chunk: str | dict[str, Any]) -> str | None:
        """Protocol-side transform, present only to satisfy the ABC."""
        raise NotImplementedError("OllamaChunkConverter is a provider-side converter.")

    def finalize(self) -> str:
        """Stream end marker, present only to satisfy the ABC. The adapter yields
        ``[DONE]`` directly, so this fallback is never called.
        """
        return "[DONE]"


def _normalize_images(images: Any) -> list[dict[str, Any]]:
    """Wrap Ollama's raw base64 strings as canonical ``image_url`` parts."""
    if not isinstance(images, list):
        return []
    parts: list[dict[str, Any]] = []
    for item in images:
        if isinstance(item, dict):
            parts.append(item)
        elif isinstance(item, str) and item:
            if item[:5].lower() == "data:":
                url = item
            else:
                media_type = image_media_type_from_base64(item)
                url = f"data:{media_type};base64,{item}"
            parts.append({"type": "image_url", "image_url": {"url": url}})
    return parts
