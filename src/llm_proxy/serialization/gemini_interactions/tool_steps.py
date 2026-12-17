"""Built-in (server-side) tool steps in the Interactions timeline.

Gemini 3+ tool context circulation returns built-in tool invocations and results
as their own steps (``google_search_*``, ``code_execution_*``, ``url_context_*``,
``mcp_server_tool_*`` ...). Stateless clients must pass them back verbatim,
signatures included, or the tool context is lost, so the request builder replays
them right before the ``function_call`` step they preceded. The response parser
and the streaming converter share this module to cache one request-safe shape.
"""

from typing import Any

import orjson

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
    return isinstance(step, dict) and step.get("type") in REPLAY_STEP_TYPES


def replay_step(step: Any) -> dict[str, Any] | None:
    """Return a request-safe copy of a built-in step, or ``None`` when unusable.

    Response-only bookkeeping (``status``, ``error`` ...) is stripped; everything
    else, notably ``signature``, ``id`` and ``call_id``, is carried verbatim.
    """
    if not is_replayable_step(step):
        return None
    replayed = {key: value for key, value in step.items() if key not in _RESPONSE_ONLY_KEYS}
    return replayed if replayed.get("type") else None


def merge_step_delta(step: dict[str, Any], delta: dict[str, Any]) -> None:
    """Merge one streamed ``step.delta`` payload into its in-progress step.

    The delta shape varies per tool, so the merge is structural: lists append,
    objects merge, ``arguments``/``result`` fragments concatenate, and any other
    value replaces the previous one.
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


def google_search_queries(step: dict[str, Any]) -> set[str]:
    """Queries surfaced by a ``google_search_call`` step (empty when unreported)."""
    arguments = step.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = orjson.loads(arguments)
        except orjson.JSONDecodeError, TypeError:
            return set()
    if not isinstance(arguments, dict):
        return set()
    raw = arguments.get("queries")
    if not isinstance(raw, list):
        return set()
    return {query for query in raw if isinstance(query, str) and query}


def google_search_request_count(steps: list[Any]) -> int:
    """Billed search count implied by ``google_search_call`` steps.

    Distinct non-empty queries are one billable search each (mirroring Google's
    unique-query rule); a call that surfaces no queries still counts as one.
    """
    queries: set[str] = set()
    bare_calls = 0
    for step in steps:
        if not isinstance(step, dict) or step.get("type") != "google_search_call":
            continue
        found = google_search_queries(step)
        if found:
            queries.update(found)
        else:
            bare_calls += 1
    return len(queries) + bare_calls


__all__ = [
    "REPLAY_STEP_TYPES",
    "google_search_queries",
    "google_search_request_count",
    "is_replayable_step",
    "merge_step_delta",
    "replay_step",
]
