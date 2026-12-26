"""Cohere v2 chat SSE events -> canonical ``chat.completion.chunk`` dicts.

Cohere streams named events (``message-start``, ``content-start``/``-delta``/
``-end``, ``tool-plan-delta``, ``tool-call-start``/``-delta``/``-end``,
``citation-start``/``-end``, ``message-end``), each carrying its payload under
``delta``, and never sends ``[DONE]``: the stream ends after ``message-end``. So the
converter owns two translations: the event vocabulary becomes an OpenAI delta, and
the terminal event becomes the chunk carrying ``finish_reason`` plus usage. Citation
events are normalized onto the canonical citations channel.
"""

import time
from typing import Any

from llm_proxy.core.exceptions import ProviderError

# The stream and the non-streaming body must agree on a turn's finish reason, so
# both read the parser's single table.
from llm_proxy.providers.cohere.response_parser import (
    COHERE_TO_OPENAI_FINISH_REASONS,
    cohere_logprobs_wire,
    normalize_cohere_citation,
)
from llm_proxy.serialization.usage import UsageAccumulator
from llm_proxy.serialization.usage import parse_usage as parse_wire_usage
from llm_proxy.streaming.transformer import StreamingTransformer


class CohereChunkConverter(StreamingTransformer):
    def __init__(self, model: str = "", request_id: str | None = None) -> None:
        super().__init__(model=model, request_id=request_id)
        # One timestamp/id per stream: every chunk of a turn shares them.
        self._created_at: int = int(time.time())
        self._stream_id: str = request_id or f"chatcmpl-{self._created_at}"
        self._role_sent: bool = False
        self._terminal_sent: bool = False
        self._tool_index_map: dict[int, int] = {}
        self._next_tool_index: int = 0
        self._last_tool_index: int | None = None
        self._last_reasoning_source: str | None = None
        # Usage is reported once, on ``message-end``; the intake seam owns the parse
        # so billing never depends on the protocol transformer.
        self._usage = UsageAccumulator("cohere")

    def convert_chunk(self, chunk: dict[str, Any]) -> dict[str, Any] | None:
        """Convert one Cohere stream event into a canonical chunk.

        Returns ``None`` for events that carry no client-visible delta (content,
        tool-call and citation delimiters).
        """
        if not isinstance(chunk, dict):
            return None
        self._usage.observe(chunk)
        event_type = chunk.get("type")

        match event_type:
            case "message-start":
                event_id = chunk.get("id")
                if isinstance(event_id, str) and event_id:
                    self._stream_id = event_id
                return self._delta_chunk({"role": "assistant", "content": ""})

            case "content-start" | "content-delta":
                return self._content_chunk(chunk)

            case "tool-plan-delta":
                # Cohere reports its pre-call plan as its own token stream: the model's
                # reasoning about which call to make, so it rides the canonical
                # reasoning channel beside ``thinking``.
                plan = _nested(chunk, "delta", "message").get("tool_plan")
                if isinstance(plan, str) and plan:
                    prefix = "\n" if self._last_reasoning_source == "thinking" else ""
                    self._last_reasoning_source = "tool_plan"
                    return self._delta_chunk({"reasoning_content": prefix + plan})
                return None

            case "tool-call-start":
                calls = _nested(chunk, "delta", "message").get("tool_calls")
                call = _first(calls)
                if call is None:
                    return None
                function = call.get("function") or {}
                return self._delta_chunk(
                    {
                        "tool_calls": [
                            {
                                "index": self._start_tool_index(chunk),
                                "id": call.get("id") or "",
                                "type": call.get("type") or "function",
                                "function": {
                                    "name": function.get("name") or "",
                                    "arguments": function.get("arguments") or "",
                                },
                            }
                        ]
                    }
                )

            case "tool-call-delta":
                call = _first(_nested(chunk, "delta", "message").get("tool_calls"))
                if call is None:
                    return None
                fragments = (call.get("function") or {}).get("arguments") or ""
                fragment = _first(fragments) if isinstance(fragments, list) else fragments
                if not isinstance(fragment, str) or not fragment:
                    return None
                return self._delta_chunk(
                    {
                        "tool_calls": [
                            {
                                "index": self._delta_tool_index(chunk),
                                "function": {"arguments": fragment},
                            }
                        ]
                    }
                )

            case "citation-start":
                raw = _nested(chunk, "delta", "message").get("citations")
                items = raw if isinstance(raw, list) else [raw] if raw is not None else []
                normalized = [
                    item
                    for citation in items
                    if (item := normalize_cohere_citation(citation)) is not None
                ]
                if not normalized:
                    return None
                return self._delta_chunk(
                    {"citations": normalized[0] if len(normalized) == 1 else normalized}
                )

            case "message-end":
                return self._terminal_chunk(chunk)

            case _:
                # content-end / tool-call-end / citation-end and any future
                # delimiter carry no delta.
                return None

    def _content_chunk(self, chunk: dict[str, Any]) -> dict[str, Any] | None:
        content = _nested(chunk, "delta", "message", "content")
        text = content.get("text") if isinstance(content, dict) else None
        thinking = content.get("thinking") if isinstance(content, dict) else None
        delta: dict[str, Any] = {}
        if isinstance(thinking, str) and thinking:
            delta["reasoning_content"] = thinking
            self._last_reasoning_source = "thinking"
        if isinstance(text, str) and text:
            delta["content"] = text
            self._last_reasoning_source = None
        logprobs = cohere_logprobs_wire(chunk.get("logprobs"))
        if not delta and logprobs is None:
            return None
        out = self._delta_chunk(delta)
        if logprobs is not None:
            out["choices"][0]["logprobs"] = logprobs
        return out

    def finalize_chunks(self) -> list[dict[str, Any]]:
        """Close a stream that ended without its ``message-end`` event.

        An upstream cut or a proxy-side cancel leaves the turn without a
        ``finish_reason``, and a spec-strict client would wait forever.
        """
        if self._terminal_sent or not self._role_sent:
            return []
        return [self._terminal_chunk({})]

    def _own_usage(self):
        """The turn's canonical usage record, as reported by ``message-end``."""
        return self._usage.result()

    def _delta_chunk(self, delta: dict[str, Any]) -> dict[str, Any]:
        self._role_sent = True
        return {
            "id": self._stream_id,
            "object": "chat.completion.chunk",
            "created": self._created_at,
            "model": self.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        }

    def _terminal_chunk(self, event: dict[str, Any]) -> dict[str, Any]:
        """Build the chunk carrying ``finish_reason`` and the turn's usage."""
        self._terminal_sent = True
        raw_delta = event.get("delta")
        delta: dict[str, Any] = raw_delta if isinstance(raw_delta, dict) else {}
        error = delta.get("error")
        if isinstance(error, str) and error:
            # v2 reports a generation failure on the terminal event; surfacing it as
            # a truncated "stop" would hand the client a silently broken answer.
            raise ProviderError(
                message=error,
                error_type="api_error",
                status_code=500,
                provider_name="cohere",
            )

        raw_reason = delta.get("finish_reason")
        if raw_reason == "ERROR":
            raise ProviderError(
                message="Cohere generation failed with finish_reason ERROR.",
                error_type="api_error",
                status_code=500,
                provider_name="cohere",
            )
        chunk: dict[str, Any] = {
            "id": self._stream_id,
            "object": "chat.completion.chunk",
            "created": self._created_at,
            "model": self.model,
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": COHERE_TO_OPENAI_FINISH_REASONS.get(raw_reason or "", "stop"),
                }
            ],
        }
        usage = _openai_usage(event)
        if usage is not None:
            chunk["usage"] = usage
        return chunk

    @staticmethod
    def _raw_event_index(event: dict[str, Any]) -> int | None:
        index = event.get("index")
        if isinstance(index, int) and not isinstance(index, bool):
            return index
        return None

    def _start_tool_index(self, event: dict[str, Any]) -> int:
        raw = self._raw_event_index(event)
        assigned = self._next_tool_index
        self._next_tool_index += 1
        if raw is not None:
            self._tool_index_map[raw] = assigned
        self._last_tool_index = assigned
        return assigned

    def _delta_tool_index(self, event: dict[str, Any]) -> int:
        raw = self._raw_event_index(event)
        if raw is not None and raw in self._tool_index_map:
            return self._tool_index_map[raw]
        if self._last_tool_index is not None:
            return self._last_tool_index
        return self._start_tool_index(event)

    def transform(self, chunk: str | dict[str, Any]) -> str | None:
        """Protocol-side transform — unused for provider-side conversion."""
        raise NotImplementedError("CohereChunkConverter is a provider-side converter.")

    def finalize(self) -> str:
        """Stream end marker — the adapter emits ``[DONE]`` itself."""
        return "[DONE]"


def _nested(payload: Any, *keys: str) -> dict[str, Any]:
    """Walk nested dicts, returning ``{}`` as soon as a level is not a dict."""
    current = payload
    for key in keys:
        if not isinstance(current, dict):
            return {}
        current = current.get(key)
    return current if isinstance(current, dict) else {}


def _first(value: Any) -> dict[str, Any] | None:
    """Cohere sends single-element lists and bare objects interchangeably."""
    if isinstance(value, list):
        value = value[0] if value else None
    return value if isinstance(value, dict) else None


def _openai_usage(event: dict[str, Any]) -> dict[str, Any] | None:
    """The terminal event's usage, in the OpenAI dialect the chunk carries.

    Cohere reports ``usage.tokens.{input_tokens, output_tokens}`` plus a cache-hit
    count. Cache-read tokens are a subset of the prompt count, so they ride their own
    key instead of being added to it.
    """
    parsed = parse_wire_usage("cohere", event)
    if parsed is None:
        return None
    usage: dict[str, Any] = {
        "prompt_tokens": parsed.input_tokens,
        "completion_tokens": parsed.output_tokens,
        "total_tokens": parsed.total_tokens,
    }
    cached_tokens = parsed.cache_read_input_tokens
    if cached_tokens is not None:
        usage["cache_read_input_tokens"] = cached_tokens
        if cached_tokens:
            usage["prompt_tokens_details"] = {"cached_tokens": cached_tokens}
    return usage


__all__ = ["CohereChunkConverter"]
