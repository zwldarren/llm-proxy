"""Ollama tool-call and logprob normalization, shared as standalone functions by
the streaming mixin and the response parser mixin.
"""

import secrets
from typing import Any, cast

import orjson

from llm_proxy.models.types import TokenLogprob


def normalize_tool_calls(
    tool_calls: Any,
    *,
    include_index: bool,
    created_at: str | None = None,
) -> list[dict[str, Any]] | None:
    """Normalize Ollama tool calls to the OpenAI shape, or ``None`` when empty.

    ``include_index`` adds ``index``; ids missing upstream get a fresh
    protocol-safe unique id.
    """
    if not isinstance(tool_calls, list) or not tool_calls:
        return None

    normalized: list[dict[str, Any]] = []
    for position, raw_call in enumerate(tool_calls):
        if not isinstance(raw_call, dict):
            continue

        call_dict = cast(dict[str, Any], raw_call)
        fn_raw = call_dict.get("function")
        fn: dict[str, Any] = fn_raw if isinstance(fn_raw, dict) else {}

        name = fn.get("name")
        if not isinstance(name, str) or not name:
            continue

        raw_index = call_dict.get("index")
        if raw_index is None:
            raw_index = fn.get("index")
        index: int
        if isinstance(raw_index, int) and not isinstance(raw_index, bool):
            index = raw_index
        elif isinstance(raw_index, str) and raw_index.isdigit():
            index = int(raw_index)
        else:
            index = position

        raw_args = fn.get("arguments")
        if isinstance(raw_args, (dict, list)):
            args_str = orjson.dumps(raw_args).decode()
        elif raw_args is None:
            args_str = "{}"
        elif isinstance(raw_args, str):
            args_str = raw_args if raw_args.strip() else "{}"
        else:
            args_str = orjson.dumps(raw_args).decode() if raw_args is not None else "{}"

        raw_id = call_dict.get("id")
        call_id = str(raw_id).strip() if isinstance(raw_id, str) else ""
        if not call_id:
            call_id = f"call_{secrets.token_hex(12)}"

        call_type = call_dict.get("type")
        if not isinstance(call_type, str) or not call_type:
            call_type = "function"

        out_call: dict[str, Any] = {
            "id": call_id,
            "type": call_type,
            "function": {"name": name, "arguments": args_str},
        }
        if include_index:
            out_call["index"] = index

        normalized.append(out_call)

    return normalized or None


def _normalize_logprob_entry(item: dict[str, Any]) -> TokenLogprob:
    """Normalize one raw Ollama logprob entry to a ``TokenLogprob``."""
    top_logprobs: list[TokenLogprob] = []
    if isinstance(item.get("top_logprobs"), list):
        for t in item["top_logprobs"]:
            if isinstance(t, dict):
                top_logprobs.append(
                    TokenLogprob(
                        token=t.get("token", ""),
                        logprob=t.get("logprob", 0.0),
                        bytes=t.get("bytes"),
                    )
                )
    return TokenLogprob(
        token=item.get("token", ""),
        logprob=item.get("logprob", 0.0),
        bytes=item.get("bytes"),
        top_logprobs=top_logprobs or None,
    )


def normalize_logprob_entries(ollama_logprobs: list[Any] | None) -> list[TokenLogprob]:
    """Normalize raw Ollama logprob entries to typed ``TokenLogprob`` models.

    Single source of truth for entry normalization: ``convert_logprobs``
    serializes these to the OpenAI wire dict and the parser consumes them.
    """
    if not ollama_logprobs or not isinstance(ollama_logprobs, list):
        return []
    return [_normalize_logprob_entry(item) for item in ollama_logprobs if isinstance(item, dict)]


def _logprob_to_wire(entry: TokenLogprob) -> dict[str, Any]:
    """Serialize a typed ``TokenLogprob`` to the OpenAI wire dict shape."""
    wire: dict[str, Any] = {"token": entry.token, "logprob": entry.logprob}
    if entry.bytes is not None:
        wire["bytes"] = entry.bytes
    if entry.top_logprobs:
        wire["top_logprobs"] = [_logprob_to_wire(t) for t in entry.top_logprobs]
    return wire


def convert_logprobs(ollama_logprobs: list[Any] | None) -> dict[str, Any] | None:
    """Convert Ollama logprobs to OpenAI's ``{"content": [...]}`` wire shape."""
    entries = normalize_logprob_entries(ollama_logprobs)
    return {"content": [_logprob_to_wire(e) for e in entries]} if entries else None
