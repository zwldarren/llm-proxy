"""Cache-stable canonical JSON serialization for tool-call payloads.

Mirrors cc-switch's ``json_canonical``: tool-call arguments are re-serialized
with sorted object keys and compact separators so the same logical call
produces byte-identical output across turns; upstream prefix/prompt caches
(DeepSeek, OpenAI, Kimi, ...) match on exact bytes, so a client that re-encodes
key order between turns would otherwise split the cache. Only *rebuilt* request
bodies pass through here; raw-reuse tiers forward client bytes verbatim.
"""

import json
from typing import Any

import orjson


def canonical_json_string(value: Any) -> str:
    """Serialize ``value`` as compact JSON with sorted object keys.

    orjson raises on non-``str`` dict keys; protocol-parsed data never carries
    non-string keys, and internally built tool inputs use string literals.
    """
    try:
        return orjson.dumps(value, option=orjson.OPT_SORT_KEYS).decode()
    except TypeError:
        # orjson rejects integers outside 64 bits; keep them exact via stdlib.
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_json_string_if_parseable(value: str) -> str:
    """Re-serialize ``value`` in canonical form when it is valid JSON; empty or
    non-JSON strings (freeform custom-tool input) pass through unchanged.
    """
    trimmed = value.strip()
    if not trimmed:
        return value
    try:
        return canonical_json_string(orjson.loads(trimmed))
    except orjson.JSONDecodeError:
        return value


__all__ = ["canonical_json_string", "canonical_json_string_if_parseable"]
