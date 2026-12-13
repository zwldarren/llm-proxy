"""Issuer identity for opaque reasoning credentials, and the tag that carries it.

A credential — an Anthropic thinking ``signature``, a Responses
``encrypted_content`` blob, a redacted payload, a Gemini ``thoughtSignature`` —
is replayable only to the vendor that minted it. :func:`stamp_credential_origins`
records that issuer on the blocks a response parsed into; :func:`tag_credential`
states it in-band when the proxy bridges a value into a carrier its issuer did not
mint (an Anthropic signature riding a Responses ``encrypted_content``), because
the bridged value is otherwise indistinguishable from a genuine one. Every parse
seam unwraps it again (:func:`split_credential`). An untagged value means "no
provenance" and reads as native to the wire it rides — see
:mod:`llm_proxy.core.reasoning_admission`, which owns that rule.
"""

import base64
import re

from llm_proxy.models.content_blocks import (
    RedactedThinkingBlock,
    ServerToolUseBlock,
    ThinkingBlock,
    ToolUseBlock,
)

#: Marks a value this proxy tagged. Long enough that a vendor blob cannot start
#: with it by accident, short enough to stay negligible beside the payload.
TAG_PREFIX = "llmp1."

#: Issuer of a Gemini ``thoughtSignature``. Google mints these by construction of
#: the format, so a gateway serving the Gemini dialect stamps the same name the
#: parsers do instead of its own provider type.
GEMINI_ISSUER = "gemini"

#: Issuer of a blob this proxy manufactured (a ``/v1/responses/compact`` carrier).
#: Rehydratable locally and never admissible at a vendor, so every provider type
#: reads it as foreign.
PROXY_ISSUER = "llm-proxy"

#: Provider types are registry names; anything outside this shape cannot be
#: represented on the wire (and is treated as untagged).
_ISSUER_RE = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")


def tag_credential(issuer: str | None, payload: str | None) -> str | None:
    """Return ``payload`` carrying ``issuer``, or unchanged when there is none.

    ``None`` issuer means the proxy does not know who minted the value; tagging
    would only add bytes, so the payload travels verbatim and is later read as
    native to whatever wire it rides.
    """
    if not payload or not issuer or not _ISSUER_RE.fullmatch(issuer):
        return payload
    encoded = base64.urlsafe_b64encode(payload.encode("utf-8")).decode("ascii")
    return f"{TAG_PREFIX}{issuer}.{encoded.rstrip('=')}"


def split_credential(value: str | None) -> tuple[str | None, str | None]:
    """Return ``(issuer, payload)``, unwrapping a tag this proxy added.

    An untagged value yields ``(None, value)``: the payload is preserved byte for
    byte because a vendor verifies the exact string it minted.
    """
    if not value or not value.startswith(TAG_PREFIX):
        return None, value
    rest = value[len(TAG_PREFIX) :]
    issuer, _, encoded = rest.partition(".")
    if not encoded or not _ISSUER_RE.fullmatch(issuer):
        return None, value
    try:
        padding = "=" * (-len(encoded) % 4)
        payload = base64.urlsafe_b64decode(encoded + padding).decode("utf-8")
    except ValueError, TypeError:
        return None, value
    return issuer, payload


def stamp_credential_origins(blocks: list | None, issuer: str) -> None:
    """Record ``issuer`` on every credential the parsed blocks carry.

    Called with the provider type that answered, so a later request can tell
    this vendor's credentials from another's. Blocks that already carry an
    origin keep it: a credential that reached here through a client round-trip
    was already attributed (or deliberately left unknown).
    """
    if not blocks or not issuer:
        return
    for block in blocks:
        if isinstance(block, (ThinkingBlock, RedactedThinkingBlock)):
            if block.signature_origin is None and _carries_credential(block):
                block.signature_origin = issuer
        elif isinstance(block, (ToolUseBlock, ServerToolUseBlock)) and (
            block.thought_signature_origin is None and block.thought_signature
        ):
            block.thought_signature_origin = issuer


def _carries_credential(block: ThinkingBlock | RedactedThinkingBlock) -> bool:
    if isinstance(block, RedactedThinkingBlock):
        return bool(block.data)
    return bool(block.signature or block.encrypted_content)


def untag_block_credential(block: object) -> None:
    """Replace one block's tagged credentials with their payload and issuer.

    The parse-side counterpart of :func:`tag_credential` for canonical blocks
    reconstructed from a client wire.
    """
    if isinstance(block, ThinkingBlock):
        for field in ("signature", "encrypted_content"):
            issuer, payload = split_credential(getattr(block, field))
            if issuer is not None:
                setattr(block, field, payload)
                block.signature_origin = block.signature_origin or issuer
    elif isinstance(block, RedactedThinkingBlock):
        issuer, payload = split_credential(block.data)
        if issuer is not None:
            block.data = payload or ""
            block.signature_origin = block.signature_origin or issuer
    elif isinstance(block, (ToolUseBlock, ServerToolUseBlock)) and block.thought_signature:
        issuer, payload = split_credential(block.thought_signature)
        if issuer is not None:
            block.extra["thought_signature"] = payload
            block.thought_signature_origin = block.thought_signature_origin or issuer


def untag_block_credentials(blocks: list | None) -> None:
    """Apply :func:`untag_block_credential` to every block in ``blocks``."""
    for block in blocks or ():
        untag_block_credential(block)


__all__ = [
    "GEMINI_ISSUER",
    "PROXY_ISSUER",
    "TAG_PREFIX",
    "split_credential",
    "stamp_credential_origins",
    "tag_credential",
    "untag_block_credential",
    "untag_block_credentials",
]
