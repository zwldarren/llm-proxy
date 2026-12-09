"""Finish-reason vocabulary and failure-detail extraction for the Gemini
Interactions API (shared).

``interaction.status`` → OpenAI finish reason, and failure-detail message
building for failed/cancelled interactions. Used by both the response parser
and the streaming converter so the two paths stay consistent.
"""

from collections.abc import Mapping
from typing import Any, Final

# Looked up through ``Mapping`` — the ``frozendict`` stub's parameterized ``get``
# overloads reject the ``Any | None`` status read at the call sites (ty).
STATUS_TO_FINISH_REASON: Final[Mapping[str, str]] = frozendict(
    {
        "completed": "stop",
        "requires_action": "tool_calls",
        "incomplete": "length",
        "budget_exceeded": "length",
        # Long Decode needs a follow-up request with the returned
        # ``continuation_token``; the proxy does not chain hops, so the turn is
        # reported as truncated instead of silently ending as a normal stop.
        "requires_continuation": "length",
    }
)

# Statuses treated as terminal errors, propagated to the client.
FAILED_STATUSES: Final[frozenset[str]] = frozenset({"failed", "cancelled"})


def interaction_error_message(payload: dict[str, Any]) -> str:
    """Extract a human-readable failure message from an Interaction payload.

    The Interaction resource carries failure details in ``error`` (singular,
    per the SDK docs); ``errors`` is a defensive fallback. Returns "" when
    no details are present.
    """
    raw_error = payload.get("error") or payload.get("errors") or []
    error_items = raw_error if isinstance(raw_error, list) else [raw_error]
    return "; ".join(
        f"{e.get('code', '')}: {e.get('message', '')}" for e in error_items if isinstance(e, dict)
    )
