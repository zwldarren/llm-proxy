"""Shared Interactions-API usage → billable token-count mapping.

The vocabulary differs from the legacy ``usageMetadata``: ``total_input_tokens``,
``total_output_tokens`` (excluding thinking), ``total_thought_tokens``,
``total_cached_tokens``, ``total_tool_use_tokens`` (reported separately) and
``grounding_tool_count`` (per-tool search counts).

Tool-use prompt tokens bill at the input rate unless they came from Google
Search grounding, which Google charges per request; thinking tokens bill at the
output rate. The parser and the stream converter share this so both bill alike.
"""

from typing import Any


def interactions_normalize_usage(usage: dict[str, Any]) -> dict[str, Any]:
    """Normalize OpenAI-style usage aliases to the Interactions vocabulary.

    The migration guide shows ``prompt_tokens``/``completion_tokens`` on
    ``interaction.completed`` while the reference documents the new names; both
    are accepted, and the new vocabulary wins when both are present.
    """
    normalized = dict(usage)
    if "total_input_tokens" not in normalized and "prompt_tokens" in normalized:
        normalized["total_input_tokens"] = normalized["prompt_tokens"]
    if "total_output_tokens" not in normalized and "completion_tokens" in normalized:
        normalized["total_output_tokens"] = normalized["completion_tokens"]
    return normalized


def interactions_input_tokens_by_modality(usage: dict[str, Any]) -> dict[str, int]:
    """Return ``{modality: tokens}`` from ``input_tokens_by_modality``, which fills
    the OpenAI Images ``input_tokens_details`` shape with real numbers.
    """
    result: dict[str, int] = {}
    for item in usage.get("input_tokens_by_modality") or []:
        if isinstance(item, dict) and item.get("modality") and item.get("tokens") is not None:
            result[str(item["modality"])] = int(item["tokens"])
    return result


def interactions_web_search_requests(usage: dict[str, Any] | None) -> int:
    """The number of Google Search grounding requests in *usage*; one call may
    issue several searches.
    """
    if not isinstance(usage, dict):
        return 0
    usage = interactions_normalize_usage(usage)
    count = 0
    for item in usage.get("grounding_tool_count") or []:
        if isinstance(item, dict) and item.get("type") == "google_search":
            count += item.get("count", 0) or 0
    return count


def interactions_billable_token_counts(
    usage: dict[str, Any], *, has_search_grounding: bool
) -> tuple[int, int]:
    """Return ``(input_tokens, output_tokens)`` from an Interactions usage dict.

    Search-grounded tool-use tokens are excluded from input billing. The API
    reports them as one aggregate, so grounding combined with function calling
    undercounts input, the same limitation as the legacy usageMetadata mapping.
    """
    usage = interactions_normalize_usage(usage)
    input_tokens = usage.get("total_input_tokens", 0) or 0
    tool_use = usage.get("total_tool_use_tokens", 0) or 0
    output_tokens = usage.get("total_output_tokens", 0) or 0
    thoughts = usage.get("total_thought_tokens", 0) or 0

    if not has_search_grounding:
        input_tokens += tool_use

    return input_tokens, output_tokens + thoughts


__all__ = [
    "interactions_billable_token_counts",
    "interactions_input_tokens_by_modality",
    "interactions_normalize_usage",
    "interactions_web_search_requests",
]
