"""Built-in (server-side) tool steps in the Interactions timeline.

Gemini 3+ *tool context circulation* returns built-in tool invocations and
results as their own steps (``google_search_call`` / ``google_search_result``,
``code_execution_call`` / ``code_execution_result``, ``url_context_*``,
``mcp_server_tool_*``, ``file_search_*``, ``google_maps_*``, ``tool_search_*``,
``retrieval_*``, ``processing_*``). The docs require stateless clients to pass
those steps back verbatim on the next turn, signatures included, or the tool
context is lost. ``interactions.create`` responses therefore keep them, and the
request builder replays them right before the ``function_call`` step of the
turn they preceded (the block the client's next request anchors on).

Both the non-streaming response parser and the streaming converter use this
module so the two paths cache the same request-safe shape.
"""

from typing import Any

#: Built-in step types that must be replayed in stateless history. ``thought``
#: and the model/client steps are rebuilt from their own blocks instead.
REPLAY_STEP_TYPES: frozenset[str] = frozenset(
    {
        "code_execution_call",
        "code_execution_result",
        "file_search_call",
        "file_search_result",
        "google_maps_call",
        "google_maps_result",
        "google_search_call",
        "google_search_result",
        "mcp_server_tool_call",
        "mcp_server_tool_result",
        "processing_call",
        "processing_result",
        "retrieval_call",
        "retrieval_result",
        "tool_search_call",
        "tool_search_result",
        "url_context_call",
        "url_context_result",
    }
)

#: Fields the API adds to a returned step but does not accept on replay.
_RESPONSE_ONLY_KEYS: frozenset[str] = frozenset({"status", "error", "created", "updated", "object"})


def is_replayable_step(step: Any) -> bool:
    """Whether *step* is a built-in tool step that belongs in stateless history."""
    return isinstance(step, dict) and step.get("type") in REPLAY_STEP_TYPES


def replay_step(step: Any) -> dict[str, Any] | None:
    """Return a request-safe copy of a built-in step, or None when unusable.

    Response-only bookkeeping (``status``, ``error`` …) is stripped; everything
    else, notably ``signature``, ``id`` and ``call_id``, is carried verbatim.
    """
    if not is_replayable_step(step):
        return None
    replayed = {key: value for key, value in step.items() if key not in _RESPONSE_ONLY_KEYS}
    return replayed if replayed.get("type") else None


def merge_step_delta(step: dict[str, Any], delta: dict[str, Any]) -> None:
    """Merge one streamed ``step.delta`` payload into its in-progress step.

    Streams deliver a built-in step as ``step.start`` + deltas; the exact delta
    shape varies per tool, so the merge is structural: content lists append,
    objects merge, string fragments (``arguments`` / ``result``) concatenate,
    and any other value replaces the previous one.
    """
    for key, value in delta.items():
        if key == "type":
            continue
        current = step.get(key)
        if isinstance(current, list) and isinstance(value, list):
            step[key] = [*current, *value]
        elif isinstance(current, dict) and isinstance(value, dict):
            step[key] = {**current, **value}
        elif (
            isinstance(current, str)
            and isinstance(value, str)
            and key
            in (
                "arguments",
                "result",
            )
        ):
            step[key] = current + value
        else:
            step[key] = value


__all__ = ["REPLAY_STEP_TYPES", "is_replayable_step", "merge_step_delta", "replay_step"]
