"""Accuracy tests for Signal A (metadata) and Signal B (structural) helpers.

Covers the tool-chain depth accounting that fixed the tool-context over-tiering,
the structural signal's precomputed text-context path, and the continuation
relay / lightweight direct-fill distinctions.
"""

from llm_proxy.routing.signals.metadata import MetadataSignal
from llm_proxy.routing.signals.structural import StructuralSignal
from llm_proxy.routing.text_context import RoutingTextContext
from llm_proxy.routing.types import TierVote

RELAY_TEXT = "Continue the task until it is complete."


def _tool_response(name: str) -> dict:
    return {
        "role": "tool",
        "content": f'<tool_response> {{"name": "{name}", "content": {{"status": "ok"}}}}',
    }


def _chain_messages(tool_steps: int, *, last_user: str = RELAY_TEXT) -> list[dict]:
    messages: list[dict] = [
        {"role": "user", "content": "Set the thermostat schedule for the week."}
    ]
    for _ in range(tool_steps):
        messages.append({"role": "assistant", "content": ""})
        messages.append(_tool_response("set_thermostat_schedule"))
    messages.append({"role": "user", "content": last_user})
    return messages


# ─── Signal A: tool-chain depth ───


def test_one_tool_result_with_relay_is_low_tier():
    vote = MetadataSignal().predict({"messages": _chain_messages(1)})
    assert vote.tier_id == 0
    assert vote.confidence >= 0.60


def test_two_and_three_tool_results_with_relay_are_medium():
    for steps in (2, 3):
        vote = MetadataSignal().predict({"messages": _chain_messages(steps)})
        assert vote.tier_id == 1
        assert vote.confidence >= 0.55


def test_hermes_summarize_followup_stays_medium():
    """The shipped open-source tool-context seed is MEDIUM, not SIMPLE."""
    messages = _chain_messages(1, last_user="Summarize what came back and the next step.")
    vote = MetadataSignal().predict({"messages": messages})
    assert vote.tier_id == 1


def test_tool_definitions_without_tool_traffic_stay_low():
    messages = [{"role": "user", "content": "hello"}]
    vote = MetadataSignal().predict(
        {"messages": messages, "tools": [{"type": "function", "function": {"name": "bash"}}]}
    )
    assert vote.tier_id == 0
    assert vote.confidence >= 0.5


def test_lightweight_single_shot_direct_fill_is_low_tier():
    messages = [
        {"role": "user", "content": "Set the thermostat to 68 degrees."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "t1",
                    "function": {
                        "name": "set_thermostat",
                        "arguments": '{"temperature": 68}',
                    },
                }
            ],
        },
        _tool_response("set_thermostat"),
    ]
    vote = MetadataSignal().predict({"messages": messages})
    assert vote.tier_id == 0
    assert vote.confidence >= 0.60


def test_non_lightweight_direct_fill_is_not_downgraded_to_low():
    messages = [
        {"role": "user", "content": "Run the full pytest suite and report."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "t1",
                    "function": {
                        "name": "run_pytest_suite",
                        "arguments": '{"target": "tests"}',
                    },
                }
            ],
        },
        _tool_response("run_pytest_suite"),
    ]
    vote = MetadataSignal().predict({"messages": messages})
    assert vote.tier_id >= 1


def test_deep_tool_loop_still_escalates():
    messages = [{"role": "user", "content": "work through the refactor"}]
    for i in range(9):
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": f"t{i}", "function": {"name": "bash"}}],
            }
        )
        messages.append({"role": "tool", "tool_call_id": f"t{i}", "content": "ok"})
    messages.append({"role": "user", "content": "Fix the remaining error in the module."})
    vote = MetadataSignal().predict({"messages": messages})
    assert vote.tier_id >= 2


# ─── Signal B: precomputed text context ───


def test_structural_context_path_matches_fallback():
    messages = [
        {"role": "user", "content": "Refactor this async module with retry/backoff."},
        {"role": "system", "content": "You are a senior engineer."},
    ]
    fallback = StructuralSignal().predict({"messages": messages})
    ctx = RoutingTextContext.from_messages(messages)
    with_ctx = StructuralSignal().predict({"messages": messages, "text_context": ctx})
    assert with_ctx.tier_id == fallback.tier_id
    assert abs(with_ctx.confidence - fallback.confidence) < 1e-9


def test_structural_context_uses_closed_form_ask():
    body = (
        "The military history of the United States covers operations against Germany, "
        "Italy and Japan beginning with the December 1941 attack on Pearl Harbor. "
    ) * 30
    text = f"{body}\n\nAnswer only yes or no: was the united states in world war 2?"
    ctx = RoutingTextContext.from_messages([{"role": "user", "content": text}])
    vote = StructuralSignal().predict(
        {"messages": [{"role": "user", "content": text}], "text_context": ctx}
    )
    assert vote.tier_id == 0


def test_structural_predict_details_returns_vote_and_complexity():
    ctx = RoutingTextContext.from_messages(
        [{"role": "user", "content": "Refactor this async module with retry and backoff."}]
    )
    vote, complexity = StructuralSignal().predict_details(
        {"messages": ctx.messages, "text_context": ctx}
    )
    assert isinstance(vote, TierVote)
    assert 0.0 <= complexity <= 1.0


def test_structural_abstains_on_bare_continuation_relay():
    for text in (RELAY_TEXT, "continue", "继续"):
        ctx = RoutingTextContext.from_messages([{"role": "user", "content": text}])
        vote = StructuralSignal().predict({"messages": ctx.messages, "text_context": ctx})
        assert vote.abstained
        assert vote.tier_id is None
        fallback = StructuralSignal().predict({"messages": [{"role": "user", "content": text}]})
        assert fallback.abstained
