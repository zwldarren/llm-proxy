"""Unified finish reason mappings across providers."""

from enum import StrEnum
from typing import Literal


class FinishReason(StrEnum):
    """Standard OpenAI finish reason values."""

    STOP = "stop"
    LENGTH = "length"
    TOOL_CALLS = "tool_calls"
    CONTENT_FILTER = "content_filter"
    CONTEXT_LENGTH = "context_length"  # Anthropic: model_context_window_exceeded


# Gemini ``FinishReason`` enum values (API discovery document) to OpenAI.
GEMINI_TO_OPENAI: frozendict[str, str] = frozendict(
    {
        "STOP": "stop",
        "MAX_TOKENS": "length",
        "SAFETY": "content_filter",
        "RECITATION": "content_filter",
        "LANGUAGE": "content_filter",
        # Invalid or disallowed tool calls carry no executable call; advertising
        # ``tool_calls`` would make clients expect a payload that is not there.
        "MALFORMED_FUNCTION_CALL": "stop",
        "IMAGE_SAFETY": "content_filter",
        "IMAGE_PROHIBITED_CONTENT": "content_filter",
        "IMAGE_OTHER": "stop",
        "IMAGE_RECITATION": "content_filter",
        "NO_IMAGE": "content_filter",
        "UNEXPECTED_TOOL_CALL": "stop",
        "TOO_MANY_TOOL_CALLS": "stop",
        "MISSING_THOUGHT_SIGNATURE": "stop",
        "MALFORMED_RESPONSE": "stop",
        "OTHER": "stop",
        "BLOCKLIST": "content_filter",
        "PROHIBITED_CONTENT": "content_filter",
        "SPII": "content_filter",
        "ESCALATION": "content_filter",
        # Prohibited Use Policy limit on the account: the candidate was filtered.
        "PUP_LIMITED_DISABLED": "content_filter",
        # The response hit the per-call cap but is resumable via
        # ``continuationToken``; OpenAI's closest meaning is ``length``. Both
        # paths surface the token, so a truncated turn stays resumable.
        "CONTINUATION": "length",
        "FINISH_REASON_UNSPECIFIED": "stop",
    }
)

ANTHROPIC_TO_OPENAI: frozendict[str, str] = frozendict(
    {
        "end_turn": "stop",
        "max_tokens": "length",
        "tool_use": "tool_calls",
        "stop_sequence": "stop_sequence",
        "pause_turn": "pause_turn",
        "refusal": "content_filter",
        "model_context_window_exceeded": "context_length",
        # Newer Messages stop reasons: preserve the raw value so a rebuilt
        # Anthropic response never treats a failed/truncated turn as success.
        "schema_enforcement_failed": "schema_enforcement_failed",
        "server_timeout": "server_timeout",
        # Beta compaction turns: preserve the value so the Anthropic client still
        # sees ``stop_reason: "compaction"``.
        "compaction": "compaction",
    }
)

OPENAI_TO_ANTHROPIC: frozendict[str, str] = frozendict(
    {
        "stop": "end_turn",
        "length": "max_tokens",
        "tool_calls": "tool_use",
        "content_filter": "refusal",
        "pause_turn": "pause_turn",
        "refusal": "refusal",
        "context_length": "model_context_window_exceeded",
        "stop_sequence": "stop_sequence",
        "compaction": "compaction",
        "schema_enforcement_failed": "schema_enforcement_failed",
        "server_timeout": "server_timeout",
    }
)

#: Official Anthropic ``StopReason`` enum plus the beta ``compaction`` turn the
#: proxy preserves end-to-end; any other value is illegal on the wire.
ANTHROPIC_STOP_REASONS: frozenset[str] = frozenset(
    {
        "end_turn",
        "max_tokens",
        "stop_sequence",
        "tool_use",
        "pause_turn",
        "refusal",
        "model_context_window_exceeded",
        "schema_enforcement_failed",
        "server_timeout",
        # Raw compaction value preserved through the canonical channel.
        "compaction",
    }
)


def to_anthropic_stop_reason(reason: str | None) -> str:
    """Coerce any upstream finish reason onto the official StopReason enum.

    Unknown values (``function_call``, ``eos``, ``error``) must not leak onto
    the Anthropic wire; they collapse to ``end_turn``.
    """
    if not reason:
        return "end_turn"
    if reason in ANTHROPIC_STOP_REASONS:
        return reason
    mapped = OPENAI_TO_ANTHROPIC.get(reason)
    return mapped if mapped is not None else "end_turn"


#: Official OpenAI Chat Completions ``finish_reason`` enum; canonical-channel
#: values outside it must not reach an OpenAI-protocol client.
OPENAI_FINISH_REASONS: frozenset[str] = frozenset(
    {"stop", "length", "tool_calls", "content_filter", "function_call"}
)


def to_openai_finish_reason(reason: str | None) -> str | None:
    """Clamp any canonical finish reason onto the official OpenAI enum.

    Canonical extras (``compaction``, ``stop_sequence``, ``context_length``)
    do not exist on the OpenAI wire; they fold onto their closest member.
    """
    if not reason:
        return reason
    if reason in OPENAI_FINISH_REASONS:
        return reason
    if reason == "context_length":
        return "length"
    if reason == "server_timeout":
        return "length"
    if reason == "schema_enforcement_failed":
        return "content_filter"
    return "stop"


GEMINI_TO_ANTHROPIC: frozendict[str, str] = frozendict(
    {
        "STOP": "end_turn",
        "MAX_TOKENS": "max_tokens",
        "SAFETY": "refusal",
        "RECITATION": "refusal",
        "LANGUAGE": "refusal",
        "MALFORMED_FUNCTION_CALL": "end_turn",
        "IMAGE_SAFETY": "refusal",
        "IMAGE_PROHIBITED_CONTENT": "refusal",
        "IMAGE_OTHER": "end_turn",
        "IMAGE_RECITATION": "refusal",
        "NO_IMAGE": "refusal",
        "UNEXPECTED_TOOL_CALL": "end_turn",
        "TOO_MANY_TOOL_CALLS": "end_turn",
        "MISSING_THOUGHT_SIGNATURE": "end_turn",
        "MALFORMED_RESPONSE": "end_turn",
        "OTHER": "end_turn",
        "BLOCKLIST": "refusal",
        "PROHIBITED_CONTENT": "refusal",
        "SPII": "refusal",
        "ESCALATION": "refusal",
        "PUP_LIMITED_DISABLED": "refusal",
        "CONTINUATION": "max_tokens",
        "FINISH_REASON_UNSPECIFIED": "end_turn",
    }
)


def map_finish_reason(
    reason: str | None,
    source: Literal["openai", "anthropic", "gemini"],
    target: Literal["openai", "anthropic"],
) -> str | None:
    """Map a finish reason between provider formats; ``None`` when unmapped."""
    if reason is None:
        return None

    if source == "gemini" and target == "openai":
        return GEMINI_TO_OPENAI.get(reason)
    elif source == "gemini" and target == "anthropic":
        return GEMINI_TO_ANTHROPIC.get(reason)
    elif source == "anthropic" and target == "openai":
        return ANTHROPIC_TO_OPENAI.get(reason)
    elif source == "openai" and target == "anthropic":
        return OPENAI_TO_ANTHROPIC.get(reason)
    elif source == target:
        return reason

    return None
