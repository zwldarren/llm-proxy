"""Dialect aliases folded at parse time, so the record holds one fact per field.

Shared by every path that reads the chat dialect (response parser, streaming
converters, protocol transformers, adapters); dialect-alias normalization is
exactly what usage intake owns (ADR-0025).
"""

from typing import Any

__all__ = ["fold_deepseek_cache_hits", "fold_top_level_reasoning_tokens"]


def fold_top_level_reasoning_tokens(usage: dict[str, Any]) -> dict[str, Any]:
    """Fold SGLang's top-level ``usage.reasoning_tokens`` into the nested OpenAI details.

    SGLang reports reasoning tokens at the top level instead of under
    ``completion_tokens_details``. The canonical record keeps thinking tokens
    flat (the intake adapter lifts both expressions, ``_lift_reasoning``); this
    fold serves the dict a streaming tier forwards to the client verbatim, where
    the OpenAI shape is what the client reads. A zero/negative report adds
    nothing and an existing nested value wins; the input dict is never mutated
    (a new dict is returned when a fold applies).
    """
    reasoning_tokens = usage.get("reasoning_tokens")
    if not isinstance(reasoning_tokens, int) or reasoning_tokens <= 0:
        return usage

    details = usage.get("completion_tokens_details")
    if not isinstance(details, dict):
        details = {}
    if details.get("reasoning_tokens") is not None:
        return usage
    return {
        **usage,
        "completion_tokens_details": {**details, "reasoning_tokens": reasoning_tokens},
    }


def fold_deepseek_cache_hits(cached_tokens: int | None, cache_hits: Any) -> int | None:
    """Fold DeepSeek's top-level ``prompt_cache_hit_tokens`` into ``cached_tokens``.

    DeepSeek reports ``prompt_tokens = hit + miss``, so folding hits into
    ``cached_tokens`` applies cache pricing instead of silently billing them at
    the full input rate. An explicit ``cached_tokens`` value wins.
    """
    if cached_tokens is not None:
        return cached_tokens
    if isinstance(cache_hits, int) and cache_hits > 0:
        return cache_hits
    return None
