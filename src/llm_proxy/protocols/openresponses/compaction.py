"""Conversation compaction for ``/v1/responses/compact`` (spec 2026-04-24).

The proxy serializes the full item list (previous input + previous output + new
input) into an opaque blob carried by a ``compaction`` item, marked so it can
rehydrate its own blobs on a follow-up request; foreign (e.g. Codex) blobs keep
passing through as opaque encrypted content.
"""

import json
import secrets
import time
from typing import Any

from llm_proxy.core.reasoning_credentials import PROXY_ISSUER, split_credential, tag_credential
from llm_proxy.protocols.openresponses.usage_payload import build_usage_payload

_COMPACTION_MARKER = "llm-proxy-compaction:v1:"


def encode_compaction_blob(items: list[dict[str, Any]]) -> str:
    """Encode a list of conversation items into an opaque compaction blob.

    Tagged with :data:`PROXY_ISSUER` so the outbound seam reads it as foreign to
    every vendor and rehydrates it locally instead of forwarding ciphertext
    (ADR-0072).
    """
    payload = {"items": items}
    blob = _COMPACTION_MARKER + json.dumps(payload, separators=(",", ":"))
    return tag_credential(PROXY_ISSUER, blob) or blob


def decode_compaction_blob(blob: str) -> list[dict[str, Any]] | None:
    """Decode a proxy-produced blob, or None for a foreign (Codex) payload."""
    _, payload = split_credential(blob)
    if not isinstance(payload, str) or not payload.startswith(_COMPACTION_MARKER):
        return None
    try:
        decoded = json.loads(payload[len(_COMPACTION_MARKER) :])
    except ValueError, TypeError:
        return None
    items = decoded.get("items")
    return items if isinstance(items, list) else None


def build_compaction_response(
    model: str,
    items: list[dict[str, Any]],
    *,
    response_id: str | None = None,
    created_at: int | None = None,
) -> dict[str, Any]:
    """Build a ``response.compaction`` body, generating id and timestamp when omitted."""
    compaction_item: dict[str, Any] = {
        "type": "compaction",
        "id": f"comp_{secrets.token_hex(12)}",
        "encrypted_content": encode_compaction_blob(items),
        "created_by": "llm-proxy",
    }
    return {
        "id": response_id or f"compaction_{secrets.token_hex(12)}",
        "object": "response.compaction",
        "output": [compaction_item],
        "created_at": created_at or int(time.time()),
        "usage": build_usage_payload(),
    }


__all__ = [
    "encode_compaction_blob",
    "decode_compaction_blob",
    "build_compaction_response",
]
