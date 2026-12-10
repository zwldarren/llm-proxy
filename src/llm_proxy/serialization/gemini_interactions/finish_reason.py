"""Shared finish-reason vocabulary and failure-detail extraction for the Gemini
Interactions API: ``interaction.status`` → OpenAI finish reason, plus the message
built for failed or cancelled interactions.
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
        # Long Decode needs a follow-up request carrying ``continuation_token``;
        # the proxy does not chain hops, so the turn reports as truncated.
        "requires_continuation": "length",
    }
)

# Statuses treated as terminal errors, propagated to the client.
FAILED_STATUSES: Final[frozenset[str]] = frozenset({"failed", "cancelled"})


def interaction_error_message(payload: dict[str, Any]) -> str:
    """Extract a failure message from an Interaction payload.

    Failure details live in ``error`` (singular, per the SDK docs); ``errors`` is
    a defensive fallback, and no details yields "".
    """
    raw_error = payload.get("error") or payload.get("errors") or []
    error_items = raw_error if isinstance(raw_error, list) else [raw_error]
    return "; ".join(
        f"{e.get('code', '')}: {e.get('message', '')}" for e in error_items if isinstance(e, dict)
    )
