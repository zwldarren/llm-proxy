"""Zero-manual-effort implicit feedback detectors and client-abort tracking."""

import asyncio
import json
import time
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, Request
from pydantic import ValidationError

from llm_proxy.config.types.smart_routing import (
    RoutingAsyncAuditorConfig,
    SmartRoutingConfig,
)
from llm_proxy.routing.implicit_feedback import (
    ImplicitFeedbackTracker,
    detect_abort_retry,
    detect_history_fork,
    detect_implicit_feedback,
    detect_tool_thrashing,
    record_client_abort,
    record_implicit_feedback,
)


class _FakeStore:
    def __init__(self) -> None:
        self.signals: list[tuple[str, float, str | None, str | None]] = []

    def apply_implicit_signal(
        self,
        name: str,
        quality: float,
        *,
        tier: str | None = None,
        task_type: str | None = None,
    ) -> None:
        self.signals.append((name, quality, tier, task_type))


def _decision(model: str = "flash", key: str | None = "conv-1") -> SimpleNamespace:
    return SimpleNamespace(model=model, conversation_key=key, tier="medium", task_type="coding")


def _tool_call_step(call_id: str, name: str, args: str, result: str) -> list[dict]:
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": call_id, "type": "function", "function": {"name": name, "arguments": args}}
            ],
        },
        {"role": "tool", "tool_call_id": call_id, "content": result},
    ]


# ── config ──


def test_async_auditor_config_defaults_and_bounds():
    cfg = RoutingAsyncAuditorConfig()
    assert cfg.enabled is False
    assert cfg.model == ""
    assert cfg.is_configured is False
    assert cfg.sample_rate == 0.02
    assert cfg.audit_on_implicit_anomaly is True
    assert cfg.deadline_s == 5.0
    assert cfg.max_concurrent == 2
    assert cfg.max_prompt_chars == 4000
    assert cfg.max_response_chars == 4000

    enabled = RoutingAsyncAuditorConfig(enabled=True, model="  jev  ")
    assert enabled.is_configured is True
    assert RoutingAsyncAuditorConfig(enabled=True, model="   ").is_configured is False

    for field, value in (
        ("sample_rate", -0.01),
        ("sample_rate", 1.01),
        ("deadline_s", 0.0),
        ("deadline_s", 31.0),
        ("max_concurrent", 0),
        ("max_concurrent", 17),
        ("max_prompt_chars", 100),
        ("max_response_chars", 50001),
    ):
        with pytest.raises(ValidationError):
            RoutingAsyncAuditorConfig(**{field: value})

    sr = SmartRoutingConfig(async_auditor={"enabled": True, "model": "judge"})
    assert sr.async_auditor.is_configured
    assert SmartRoutingConfig.from_row(sr.to_row()) == sr
    assert SmartRoutingConfig().async_auditor.is_configured is False


# ── client abort / retry ──


def test_record_client_abort_marks_state_without_shifting_turn_timestamp():
    tracker = ImplicitFeedbackTracker()
    first = [{"role": "user", "content": "Explain RAFT"}]
    record_implicit_feedback(
        _decision("m-aborted"), first, _FakeStore(), now=1000.0, tracker=tracker
    )
    record_client_abort("conv-1", "m-aborted", tracker=tracker, now=1010.0)
    state = tracker.get("conv-1", now=1010.0)
    assert state is not None
    assert state.aborted_at == 1010.0
    assert state.aborted_model == "m-aborted"
    assert state.updated_at == 1000.0

    # Empty key and None model degrade gracefully.
    record_client_abort(None, "m-aborted", tracker=tracker, now=1011.0)
    record_client_abort("conv-1", None, tracker=tracker, now=1012.0)
    assert tracker.get("conv-1", now=1012.0).aborted_model == "m-aborted"


def test_detect_abort_retry_window():
    event = detect_abort_retry(100.0, "m1", now=130.0)
    assert event is not None
    assert event.model == "m1"
    assert event.signal == "weak"
    assert event.reason == "client-abort-retry"
    assert detect_abort_retry(100.0, "m1", now=160.0) is not None  # exact boundary
    assert detect_abort_retry(100.0, "m1", now=160.5) is None  # past 60s
    assert detect_abort_retry(100.0, "m1", now=99.0) is None  # clock skew backwards
    assert detect_abort_retry(0.0, "m1", now=120.0) is None
    assert detect_abort_retry(100.0, None, now=120.0) is None
    assert detect_abort_retry(100.0, "m1", now=195.0, window_seconds=120.0) is not None


def test_record_implicit_feedback_abort_then_retry_within_60s_penalizes_once():
    tracker = ImplicitFeedbackTracker()
    store = _FakeStore()
    first = [{"role": "user", "content": "Write a complex SQL query"}]
    record_implicit_feedback(
        _decision("weak-model"), first, store, requested_model="auto", now=1000.0, tracker=tracker
    )
    record_client_abort("conv-1", "weak-model", tracker=tracker, now=1010.0)

    # Resend after hitting Stop: single-turn resend keeps user_turn_count == 1,
    # yet the reason must be client-abort-retry (not history-fork) and fire once.
    applied = record_implicit_feedback(
        _decision("other-model"),
        first,
        store,
        requested_model="auto",
        now=1030.0,
        tracker=tracker,
    )
    assert applied == ["client-abort-retry"]
    assert len(store.signals) == 1
    assert store.signals[0][0] == "weak-model"
    assert store.signals[0][1] == 0.15

    state = tracker.get("conv-1", now=1030.0)
    assert state.aborted_at == 0.0
    assert state.aborted_model is None


def test_abort_retry_after_window_does_not_fire_abort_signal():
    tracker = ImplicitFeedbackTracker()
    store = _FakeStore()
    first = [{"role": "user", "content": "Write a complex SQL query"}]
    record_implicit_feedback(_decision("weak-model"), first, store, now=1000.0, tracker=tracker)
    record_client_abort("conv-1", "weak-model", tracker=tracker, now=1010.0)

    # Follow-up 70s after the abort (outside the 60s abort window), advancing the conversation.
    followup = first + [
        {"role": "assistant", "content": "Here is a partial query"},
        {"role": "user", "content": "Now explain how window functions differ"},
    ]
    applied = record_implicit_feedback(
        _decision("other-model"), followup, store, now=1080.0, tracker=tracker
    )
    assert "client-abort-retry" not in applied
    assert store.signals == []

    # Pure detect_implicit_feedback likewise emits nothing outside the abort window.
    assert (
        detect_implicit_feedback(
            followup,
            prev_model="weak-model",
            now=1080.0,
            aborted_at=1010.0,
            aborted_model="weak-model",
            previous_user_turns=1,
        )
        == []
    )


# ── history fork / edit-and-resend ──


def test_detect_history_fork_cases():
    base = [{"role": "user", "content": "Q1"}]
    # Regenerate: identical user text, same user_turn_count, no trailing assistant.
    regenerate = base + [{"role": "assistant", "content": "A1"}, {"role": "user", "content": "Q1"}]
    # Single-turn regenerate also has identical text and count == previous (1).
    single_turn_regen = [{"role": "user", "content": "Q1"}]
    assert detect_history_fork(single_turn_regen, previous_user_turns=1, previous_user_text="Q1")
    assert detect_history_fork(regenerate, previous_user_turns=2, previous_user_text="Q1")

    # Edit an earlier turn and resend: user_turn_count drops.
    edited = [{"role": "user", "content": "Q1 edited"}]
    assert detect_history_fork(edited, previous_user_turns=2, previous_user_text="Q1")

    # Normal multi-turn: user_turn_count increases.
    multi_turn = base + [{"role": "assistant", "content": "A1"}, {"role": "user", "content": "Q2"}]
    assert not detect_history_fork(multi_turn, previous_user_turns=1, previous_user_text="Q1")

    # Tool-loop continuations: messages end with tool calls or tool results, not user.
    tool_loop_tail = base + _tool_call_step("1", "read_file", '{"path": "a.py"}', "content of a")
    assert not detect_history_fork(tool_loop_tail, previous_user_turns=1, previous_user_text="Q1")
    pending_tool = base + [base_assistant_call()]
    assert not detect_history_fork(pending_tool, previous_user_turns=1, previous_user_text="Q1")

    # First turn / cold state / empty latest user text never fork.
    assert not detect_history_fork(base, previous_user_turns=0, previous_user_text="")
    assert not detect_history_fork(base, previous_user_turns=None)
    assert not detect_history_fork(
        [{"role": "user", "content": "   "}], previous_user_turns=1, previous_user_text="Q1"
    )


def base_assistant_call() -> dict:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "c1", "function": {"name": "run", "arguments": "{}"}}],
    }


def test_implicit_feedback_emits_single_history_fork_penalty():
    edited = [
        {"role": "user", "content": "Explain B-trees"},
        {"role": "assistant", "content": "B-trees are..."},
        {"role": "user", "content": "Explain B+ trees in detail instead"},
    ]
    # previous_user_turns=3 > current 2 (user truncated earlier turns).
    events = detect_implicit_feedback(
        edited,
        prev_model="m1",
        now=200.0,
        previous_user_turns=3,
        previous_user_text="Explain B+ trees",
    )
    assert events == [("m1", "weak", "history-fork-resend")]


# ── tool thrashing ──


def test_detect_tool_thrashing_thresholds_and_distinct_args():
    user = [{"role": "user", "content": "Investigate the bug"}]
    one = _tool_call_step("1", "search_code", '{"query": "foo bar"}', "hit 1")
    two = one + _tool_call_step("2", "search_code", '{"query": "foo bar"}', "hit 2")
    three = two + _tool_call_step("3", "search_code", '{"query": "foo bar"}', "hit 3")
    four = three + _tool_call_step("4", "search_code", '{"query": "foo bar"}', "hit 4")

    assert detect_tool_thrashing(two) is None
    assert detect_tool_thrashing(three) == "weak"
    assert detect_tool_thrashing(four) == "strong"
    # A trailing tool-free assistant answer ends the agent tool run.
    assert (
        detect_tool_thrashing(three + [{"role": "assistant", "content": "Found the root cause"}])
        is None
    )

    # Distinct args reset the consecutive run.
    distinct = two + _tool_call_step(
        "3", "search_code", '{"query": "completely different needle"}', "x"
    )
    assert detect_tool_thrashing(distinct) is None

    # Different tool name also breaks the run.
    mixed_tool = two + _tool_call_step("3", "read_file", '{"query": "foo bar"}', "x")
    assert detect_tool_thrashing(mixed_tool) is None

    # Jaccard-similar arguments (>= 0.85 token overlap) count as near-identical.
    words = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
    args_a = json.dumps({"query": words, "limit": 10})
    args_b = json.dumps({"query": words, "limit": 11})
    near = user + _tool_call_step("1", "read_file", args_a, "ok")
    near += _tool_call_step("2", "read_file", args_a, "ok")
    near += _tool_call_step("3", "read_file", args_b, "ok")
    assert detect_tool_thrashing(near) == "weak"

    # Anthropic-style tool_use blocks are also understood.
    anthropic = (
        user
        + [
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "name": "bash", "input": {"cmd": "ls"}}],
            },
        ]
        * 3
    )
    assert detect_tool_thrashing(anthropic) == "weak"


def test_tool_thrashing_in_implicit_feedback_and_cooldown_upgrade():
    user = [{"role": "user", "content": "Run the command"}]
    steps3 = (
        _tool_call_step("1", "bash", '{"cmd": "pytest tests/a.py"}', "ok")
        + _tool_call_step("2", "bash", '{"cmd": "pytest tests/a.py"}', "ok")
        + _tool_call_step("3", "bash", '{"cmd": "pytest tests/a.py"}', "ok")
    )
    events = detect_implicit_feedback(user + steps3, prev_model="loop-model", now=100.0)
    assert events == [("loop-model", "weak", "tool-thrashing")]

    # Never double-penalizes even when corrections or forks also match.
    multi = user + steps3 + [{"role": "user", "content": "that's wrong"}]
    mixed_events = detect_implicit_feedback(multi, prev_model="loop-model", now=100.0)
    assert len(mixed_events) == 1

    # Via record_implicit_feedback: seed the conversation model on turn 1, then
    # 3x weak penalty, 4th call upgrades to strong despite cooldown, 5th suppressed.
    tracker = ImplicitFeedbackTracker()
    store = _FakeStore()
    assert (
        record_implicit_feedback(_decision("loop-model"), user, store, now=990.0, tracker=tracker)
        == []
    )
    r1 = record_implicit_feedback(
        _decision("loop-model"), user + steps3, store, now=1000.0, tracker=tracker
    )
    assert r1 == ["tool-thrashing"]
    steps4 = steps3 + _tool_call_step("4", "bash", '{"cmd": "pytest tests/a.py"}', "ok")
    r2 = record_implicit_feedback(
        _decision("loop-model"), user + steps4, store, now=1010.0, tracker=tracker
    )
    assert r2 == ["tool-thrashing"]
    assert store.signals == [
        ("loop-model", 0.15, "medium", "coding"),
        ("loop-model", 0.35, "medium", "coding"),
    ]
    steps5 = steps4 + _tool_call_step("5", "bash", '{"cmd": "pytest tests/a.py"}', "ok")
    assert (
        record_implicit_feedback(
            _decision("loop-model"), user + steps5, store, now=1020.0, tracker=tracker
        )
        == []
    )


# ── Error -> Clean verification attribution ──


def test_error_to_clean_transition_reward():
    tracker = ImplicitFeedbackTracker()
    store = _FakeStore()
    turn1 = [{"role": "user", "content": "Fix the failing test"}] + _tool_call_step(
        "1", "bash", '{"cmd": "pytest"}', "FAILED tests/test_a.py - AssertionError: boom"
    )
    assert (
        record_implicit_feedback(
            _decision("solver-model"), turn1, store, now=1000.0, tracker=tracker
        )
        == []
    )
    state = tracker.get("conv-1", now=1000.0)
    assert state.had_tool_error is True

    turn2 = turn1 + _tool_call_step("2", "bash", '{"cmd": "pytest"}', "12 passed, 0 failed in 0.3s")
    events = detect_implicit_feedback(
        turn2,
        prev_model="solver-model",
        now=1010.0,
        previous_had_tool_error=True,
    )
    assert events == [("solver-model", "ok", "error-to-clean-verification")]

    applied = record_implicit_feedback(
        _decision("next-model"), turn2, store, now=1010.0, tracker=tracker
    )
    assert applied == ["error-to-clean-verification"]
    assert store.signals[-1][0] == "solver-model"
    assert store.signals[-1][1] == 0.9
    assert tracker.get("conv-1", now=1010.0).had_tool_error is False

    # Without a prior tool error, a clean pass reports the ordinary reason.
    clean_only = [{"role": "user", "content": "Run tests"}] + _tool_call_step(
        "9", "bash", '{"cmd": "pytest"}', "5 passed"
    )
    assert detect_implicit_feedback(clean_only, prev_model="m", now=1.0) == [
        ("m", "ok", "clean-verification")
    ]


# ── unified.py disconnect wiring ──


async def test_unified_cancelled_disconnect_records_client_abort():
    from llm_proxy.core.processing.base import RequestContext, ServiceDependencies
    from llm_proxy.core.processing.unified import UnifiedProcessor
    from llm_proxy.core.request_facts import facts_for
    from llm_proxy.services import runtime_services

    app = FastAPI()
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/chat/completions",
        "headers": [],
        "app": app,
    }
    req = Request(scope)
    facts_for(req).client_disconnected = True

    decision = SimpleNamespace(
        model="m-served", conversation_key="conv-abort", tier=None, task_type=None
    )
    tracker = runtime_services(req).implicit_feedback_tracker()
    seeded = tracker.get_or_create("conv-abort", now=time.monotonic())
    seeded.model = "m-served"

    class _BoomStage:
        async def process(self, state, context):
            raise asyncio.CancelledError()

    class _Tracing:
        async def on_error(self, *args, **kwargs):
            return None

    processor = UnifiedProcessor.__new__(UnifiedProcessor)
    processor.protocol_name = "openai"
    processor._stages = [_BoomStage()]

    async def _fake_event_context(**kwargs):
        return SimpleNamespace()

    processor._create_event_context = _fake_event_context

    ctx = RequestContext(
        orchestrator=None,
        services=ServiceDependencies(adapter_factory=None, tracing_registry=_Tracing()),
        routing_decision=decision,
    )
    with pytest.raises(asyncio.CancelledError):
        await processor._run_pipeline(
            strategy=None,
            unified_request=SimpleNamespace(),
            raw_request_data={},
            req=req,
            context=ctx,
        )

    final_state = (
        runtime_services(req).implicit_feedback_tracker().get("conv-abort", now=time.monotonic())
    )
    assert final_state is not None
    assert final_state.aborted_at > 0.0
    assert final_state.aborted_model == "m-served"


# ── code-review regressions ──


def _anthropic_tool_step(
    tool_id: str, name: str, tool_input: dict, result: str, **kw
) -> list[dict]:
    return [
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": tool_id, "name": name, "input": tool_input}],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": tool_id,
                    "content": result,
                    **kw,
                }
            ],
        },
    ]


def test_anthropic_inline_tool_result_never_reads_as_history_fork():
    # Anthropic tool results are role='user' messages, so _user_turn_count grows
    # on tool steps; the inline tool_result guard must prevent fork/retry penalties.
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "Run the tests"}]},
        *_anthropic_tool_step("t1", "bash", {"cmd": "pytest"}, "still running"),
    ]
    assert not detect_history_fork(
        messages, previous_user_turns=2, previous_user_text="Run the tests"
    )
    assert (
        detect_implicit_feedback(
            messages,
            prev_model="m1",
            now=100.0,
            previous_user_turns=2,
            previous_user_text="Run the tests",
        )
        == []
    )

    # Responses function_call_output shapes likewise do not read as user forks.
    fco_block = [
        {"role": "user", "content": "Q"},
        {"role": "user", "content": [{"type": "function_call_output", "output": "ok"}]},
    ]
    assert not detect_history_fork(fco_block, previous_user_turns=2, previous_user_text="Q")
    fco_top = [{"role": "user", "type": "function_call_output", "output": "ok"}]
    assert not detect_history_fork(fco_top, previous_user_turns=1, previous_user_text="Q")


def test_anthropic_inline_tool_result_thrashing_and_clean_error_transition():
    from llm_proxy.routing.implicit_feedback import detect_clean_success

    user = [{"role": "user", "content": "Check the tests"}]
    three = (
        user
        + _anthropic_tool_step("1", "bash", {"cmd": "pytest -q"}, "ok")
        + _anthropic_tool_step("2", "bash", {"cmd": "pytest -q"}, "ok")
        + _anthropic_tool_step("3", "bash", {"cmd": "pytest -q"}, "ok")
    )
    four = three + _anthropic_tool_step("4", "bash", {"cmd": "pytest -q"}, "ok")

    assert detect_tool_thrashing(three) == "weak"
    assert detect_tool_thrashing(four) == "strong"
    assert detect_implicit_feedback(three, prev_model="m-thrash", now=1.0) == [
        ("m-thrash", "weak", "tool-thrashing")
    ]

    # Clean verification detection reads inline tool_result text (string and block list).
    passed = user + _anthropic_tool_step("c1", "bash", {"cmd": "pytest"}, "9 passed, 0 failed")
    assert detect_clean_success(passed) is True
    passed_blocks = user + [
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "c2",
                    "content": [{"type": "text", "text": "9 passed, 0 failed"}],
                }
            ],
        }
    ]
    assert detect_clean_success(passed_blocks) is True
    failed_inline = user + _anthropic_tool_step(
        "c3", "bash", {"cmd": "pytest"}, "FAILED tests/test_x.py", is_error=True
    )
    assert detect_clean_success(failed_inline) is False

    # Error -> Clean transition tracks had_tool_error from inline tool_result failures.
    tracker = ImplicitFeedbackTracker()
    store = _FakeStore()
    fail_turn = user + _anthropic_tool_step(
        "e1", "bash", {"cmd": "pytest"}, "AssertionError: boom", is_error=True
    )
    record_implicit_feedback(_decision("anth-model"), fail_turn, store, now=1000.0, tracker=tracker)
    assert tracker.get("conv-1", now=1000.0).had_tool_error is True
    clean_turn = fail_turn + _anthropic_tool_step(
        "e2", "bash", {"cmd": "pytest"}, "10 passed, 0 failed"
    )
    applied = record_implicit_feedback(
        _decision("anth-model-next"), clean_turn, store, now=1010.0, tracker=tracker
    )
    assert applied == ["error-to-clean-verification"]
    assert store.signals[-1][0] == "anth-model"


def test_abort_event_charges_aborted_model_and_handles_missing_prev_model():
    messages = [{"role": "user", "content": "resend"}]
    # prev_model differs from the model that was actually aborted.
    events = detect_implicit_feedback(
        messages,
        prev_model="next-turn-model",
        now=130.0,
        aborted_at=100.0,
        aborted_model="aborted-model",
    )
    assert events == [("aborted-model", "weak", "client-abort-retry")]

    # prev_model=None must not suppress a valid in-window abort penalty.
    assert detect_implicit_feedback(
        messages,
        prev_model=None,
        now=130.0,
        aborted_at=100.0,
        aborted_model="aborted-model",
    ) == [("aborted-model", "weak", "client-abort-retry")]

    # Expired abort window with prev_model=None emits nothing (no None reward).
    clean = [{"role": "user", "content": "q"}] + _tool_call_step("1", "bash", "{}", "5 passed")
    assert (
        detect_implicit_feedback(
            clean, prev_model=None, now=200.0, aborted_at=100.0, aborted_model="aborted-model"
        )
        == []
    )

    # End-to-end via tracker when record_client_abort created the state cold.
    tracker = ImplicitFeedbackTracker()
    store = _FakeStore()
    record_client_abort("cold-conv", "aborted-cold", tracker=tracker, now=100.0)
    assert tracker.get("cold-conv", now=105.0).model is None
    applied = record_implicit_feedback(
        _decision("new-model", "cold-conv"), messages, store, now=105.0, tracker=tracker
    )
    assert applied == ["client-abort-retry"]
    assert store.signals[0][0] == "aborted-cold"
    assert store.signals[0][1] == 0.15
