import math
from typing import Any

#: Keys placed in ``InternalRequest.extra`` only as a cross-protocol translation
#: channel; dropped at the outbound chokepoint (``BaseHttpProvider._finalize_body``).
#: The Anthropic serializer folds ``disable_parallel_tool_use`` into ``tool_choice``,
#: and OpenAI-shaped destinations read the client's ``parallel_tool_calls`` param,
#: so dropping the marker loses nothing. ``_system_blocks`` carries Anthropic's
#: per-block system prompt metadata for the Anthropic provider serializer; every
#: other destination has already consumed the merged system text. (``parallel_tool_calls``
#: itself is NOT internal: the Anthropic protocol parser synthesizes it as the channel
#: for Anthropic's ``tool_choice.disable_parallel_tool_use``, a real chat/Responses
#: field.)
INTERNAL_EXTRA_KEYS: frozenset[str] = frozenset(
    {
        "disable_parallel_tool_use",
        "_system_blocks",
        "_legacy_functions",
        "_legacy_function_call",
    }
)


def extract_extra_fields(data: dict[str, Any], known_fields: set[str]) -> dict[str, Any]:
    """Fields of *data* not in *known_fields*: candidates for ``InternalRequest.extra``."""
    return {k: v for k, v in data.items() if k not in known_fields}


def is_int(value: Any) -> bool:
    """Whether ``value`` is a real int (``bool`` is an ``int`` subclass and would
    otherwise read a ``true`` wire field as the count ``1``)."""
    return isinstance(value, int) and not isinstance(value, bool)


def as_count(value: Any) -> int | None:
    """A wire-reported count as an int, or None.

    Cohere declares its ``ApiMeta`` counters as doubles (``tokens.input_tokens``,
    ``billed_units.search_units``), so a body may carry ``192.0``; a whole float
    is the same count and accepted, while a fractional one or a ``bool`` is not a
    token count and rejected.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def reported_echo_cost(usage: Any) -> float | None:
    """A finite, nonnegative billed cost for response echo, including zero.

    Zero is a meaningful upstream answer (a free route) and must reach the
    client; the billing shortcut separately ignores nonpositive values.
    """
    if not isinstance(usage, dict):
        return None
    cost = usage.get("cost")
    if (
        isinstance(cost, int | float)
        and not isinstance(cost, bool)
        and math.isfinite(cost)
        and cost >= 0
    ):
        return float(cost)
    return None


def reported_cost(usage: Any) -> float | None:
    """The positive billed cost reported in an OpenRouter-style ``usage.cost``.

    The billing pipeline reads it from ``provider_info["openrouter_cost"]`` in
    preference to a local estimate. ``bool`` is rejected explicitly (an ``int``
    subclass; ``cost: true`` would otherwise read as a 1.0 USD charge).
    """
    cost = reported_echo_cost(usage)
    return cost if cost is not None and cost > 0 else None


def extract_unknown_response_fields(
    response: dict[str, Any], known_fields: set[str]
) -> dict[str, Any]:
    """Fields of *response* not in *known_fields*, kept in ``provider_info`` so
    provider-specific metadata is not silently dropped."""
    if not known_fields:
        return {}
    return {k: v for k, v in response.items() if k not in known_fields}


__all__ = [
    "INTERNAL_EXTRA_KEYS",
    "as_count",
    "extract_extra_fields",
    "extract_unknown_response_fields",
    "is_int",
    "reported_cost",
    "reported_echo_cost",
]
