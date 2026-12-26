"""Helpers for preserving tool-call argument strings across wire dialects.

Chat Completions and Responses carry function arguments as an opaque JSON
string that may be truncated or invalid. Keeping that raw string on the block
lets string protocols forward it unchanged, while object-only protocols can
fail with a clear conversion error instead of silently turning it into ``{}``.
"""

import json
from typing import Any

import orjson

from llm_proxy.core.exceptions import ProviderError

RAW_ARGUMENTS_KEY = "raw_arguments"


def parse_wire_tool_arguments(args: Any) -> tuple[dict[str, Any], str | None]:
    """Parse a wire argument string into ``(object, raw_string)``.

    The original string is always returned so same-dialect re-emission stays
    byte-identical. Parsing uses stdlib ``json`` so large integer values do not
    lose precision to ``orjson``'s float conversion.
    """
    if args is None:
        return {}, None
    if isinstance(args, dict):
        return args, None
    if not isinstance(args, str):
        return {}, str(args)
    if args.strip() == "":
        return {}, args
    try:
        parsed = json.loads(args)
    except ValueError, TypeError:
        return {}, args
    if isinstance(parsed, dict):
        return parsed, args
    return {}, args


def parse_tool_arguments_or_raw(args: Any) -> dict[str, Any]:
    """Decode wire argument text to an object, preserving malformed values.

    Malformed or non-object JSON is wrapped as ``{"_raw": value}`` so the call's
    id and name still reach the client.
    """
    if isinstance(args, dict):
        return args
    if not isinstance(args, str) or not args.strip():
        return {}
    try:
        parsed = json.loads(args)
    except ValueError, TypeError:
        return {"_raw": args}
    return parsed if isinstance(parsed, dict) else {"_raw": parsed}


def is_valid_non_object_json(raw: str) -> bool:
    """Whether *raw* parses as valid JSON whose value is not an object."""
    if not raw.strip():
        return False
    try:
        parsed = json.loads(raw)
    except ValueError, TypeError:
        return False
    return not isinstance(parsed, dict)


def tool_arguments_json(block: Any, *, canonical: bool = True) -> str:
    """The argument string to emit for a string-argument wire."""
    raw = getattr(block, "extra", {}).get(RAW_ARGUMENTS_KEY)
    if isinstance(raw, str):
        return raw
    value = getattr(block, "input", {})
    if canonical:
        from llm_proxy.serialization._canonical_json import canonical_json_string

        return canonical_json_string(value)
    return orjson.dumps(value).decode()


def tool_arguments_object(block: Any, provider_name: str) -> dict[str, Any]:
    """The argument object for an object-only wire, or a clear conversion error."""
    raw = getattr(block, "extra", {}).get(RAW_ARGUMENTS_KEY)
    if isinstance(raw, str):
        if not raw.strip():
            return {}
        try:
            parsed = json.loads(raw)
        except ValueError, TypeError:
            parsed = None
        if isinstance(parsed, dict):
            return parsed
        raise ProviderError(
            message=(
                f"Tool call '{getattr(block, 'name', '')}' arguments are not a valid "
                f"JSON object and cannot be converted to {provider_name} format: {raw!r}"
            ),
            error_type="invalid_request_error",
            status_code=400,
            provider_name=provider_name,
        )
    value = getattr(block, "input", None)
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    raise ProviderError(
        message=(
            f"Tool call '{getattr(block, 'name', '')}' input is not a JSON object and "
            f"cannot be converted to {provider_name} format: {value!r}"
        ),
        error_type="invalid_request_error",
        status_code=400,
        provider_name=provider_name,
    )


__all__ = [
    "RAW_ARGUMENTS_KEY",
    "is_valid_non_object_json",
    "parse_tool_arguments_or_raw",
    "parse_wire_tool_arguments",
    "tool_arguments_json",
    "tool_arguments_object",
]
