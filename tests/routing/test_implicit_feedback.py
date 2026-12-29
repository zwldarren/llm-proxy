"""Tests for the implicit quality feedback loop over conversation history."""

from types import SimpleNamespace

from llm_proxy.routing.implicit_feedback import (
    ImplicitFeedbackTracker,
    apply_implicit_feedback,
    count_trailing_tool_failures,
    detect_clean_success,
    detect_dissatisfaction,
    detect_implicit_feedback,
    detect_repeat_retry,
    detect_tool_failure_cascade,
    is_repeat_question,
    record_implicit_feedback,
    text_similarity,
)


def _decision(model: str = "m-next", conversation_key: str | None = "conv-1") -> SimpleNamespace:
    return SimpleNamespace(model=model, conversation_key=conversation_key)


class _FakeStore:
    """Records the quality-channel calls a real ModelExperienceStore would receive."""

    def __init__(self) -> None:
        self.quality_signals: list[tuple[str, float]] = []
        self.dirty: list[str] = []

    def apply_implicit_signal(
        self,
        name: str,
        quality_signal: float,
        *,
        tier: str | None = None,
        task_type: str | None = None,
    ) -> None:
        del tier, task_type
        self.quality_signals.append((name, quality_signal))
        self.dirty.append(name)

    def mark_dirty(self, name: str) -> None:
        self.dirty.append(name)


# ── similarity and repeat detection ──


def test_text_similarity_and_repeat_question():
    assert text_similarity("hello world", "hello world") == 1.0
    assert text_similarity("", "anything") == 0.0
    assert is_repeat_question("Explain Raft consensus", "explain raft consensus")
    # A resend with a nudge appended still counts as the same question.
    assert is_repeat_question(
        "How do I configure the proxy for Azure models?",
        "How do I configure the proxy for Azure models? answer again",
    )
    assert not is_repeat_question(
        "How do I configure the proxy for Azure models?",
        "How do I configure Redis rate limiting for Gemini keys?",
    )


def test_detect_repeat_retry_respects_window():
    assert detect_repeat_retry("run the tests", "run the tests", elapsed_seconds=45.0)
    # Inside the state window but past the retry window: not a retry.
    assert not detect_repeat_retry("run the tests", "run the tests", elapsed_seconds=900.0)
    assert not detect_repeat_retry("run the tests", None, elapsed_seconds=10.0)
    assert not detect_repeat_retry("run the tests", "design a queue", elapsed_seconds=10.0)


# ── dissatisfaction detection ──


def test_detect_dissatisfaction_needs_a_previous_assistant_turn():
    first_turn = [{"role": "user", "content": "that's wrong"}]
    assert detect_dissatisfaction(first_turn) is None

    corrected = [
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "It is 5."},
        {"role": "user", "content": "That's wrong"},
    ]
    assert detect_dissatisfaction(corrected) == ("weak", "user-correction")

    zh = [
        {"role": "user", "content": "帮我算一下这个积分"},
        {"role": "assistant", "content": "结果是 0。"},
        {"role": "user", "content": "完全不对，重新算"},
    ]
    assert detect_dissatisfaction(zh) == ("weak", "user-correction")


def test_detect_dissatisfaction_strong_upgrade_request():
    messages = [
        {"role": "user", "content": "Fix my failing test"},
        {"role": "assistant", "content": "Try deleting the test."},
        {"role": "user", "content": "用更强的模型"},
    ]
    assert detect_dissatisfaction(messages) == ("strong", "manual-model-switch")

    en = [
        {"role": "user", "content": "Fix my failing test"},
        {"role": "assistant", "content": "Try deleting the test."},
        {"role": "user", "content": "Switch to a better model, this is useless"},
    ]
    assert detect_dissatisfaction(en) == ("strong", "manual-model-switch")


# ── tool failure cascade and clean success ──


def _tool_step(call_id: str, content: str) -> list[dict]:
    return [
        {"role": "assistant", "content": "", "tool_calls": [{"id": call_id}]},
        {"role": "tool", "tool_call_id": call_id, "content": content},
    ]


def test_consecutive_tool_failures_count_and_break_on_success():
    two_failures = [
        {"role": "user", "content": "run the tests"},
        *_tool_step("1", "AssertionError: expected 1, got 2"),
        *_tool_step("2", "FAILED tests/test_x.py - AssertionError"),
    ]
    assert count_trailing_tool_failures(two_failures) == 2
    assert detect_tool_failure_cascade(two_failures) == "weak"

    three_failures = two_failures + _tool_step("3", "Traceback (most recent call last): boom")
    assert count_trailing_tool_failures(three_failures) == 3
    assert detect_tool_failure_cascade(three_failures) == "strong"

    # A passing result between failures breaks the cascade.
    broken = [
        {"role": "user", "content": "run the tests"},
        *_tool_step("1", "AssertionError: boom"),
        *_tool_step("2", "5 passed, 0 failed"),
        *_tool_step("3", "AssertionError: boom"),
    ]
    assert count_trailing_tool_failures(broken) == 1
    assert detect_tool_failure_cascade(broken) is None

    # A user turn ends the agent loop.
    new_user_turn = [
        {"role": "user", "content": "run the tests"},
        *_tool_step("1", "AssertionError: boom"),
        *_tool_step("2", "AssertionError: boom"),
        {"role": "user", "content": "now explain the failure"},
    ]
    assert count_trailing_tool_failures(new_user_turn) == 0


def test_zero_failed_summary_is_not_a_failure():
    passed = [
        {"role": "user", "content": "run pytest"},
        *_tool_step("1", "5 passed, 0 failed in 0.21s"),
    ]
    assert detect_tool_failure_cascade(passed) is None
    assert detect_clean_success(passed) is True


def test_detect_clean_success_requires_a_clean_tool_result():
    passing = [
        {"role": "user", "content": "run pytest"},
        *_tool_step("1", "tests/test_x.py 3 passed in 0.10s"),
    ]
    assert detect_clean_success(passing) is True

    failing = [
        {"role": "user", "content": "run pytest"},
        *_tool_step("1", "FAILED tests/test_x.py::test_a - AssertionError"),
    ]
    assert detect_clean_success(failing) is False

    plain_read = [
        {"role": "user", "content": "read the file"},
        *_tool_step("1", "def main():\n    return 0\n"),
    ]
    assert detect_clean_success(plain_read) is False

    no_tools = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
    assert detect_clean_success(no_tools) is False


# ── detect_implicit_feedback assembly ──


def test_detect_implicit_feedback_penalizes_previous_model_on_retry():
    messages = [
        {"role": "user", "content": "Why does pytest fail with ModuleNotFoundError?"},
        {"role": "assistant", "content": "Install the package."},
        {"role": "user", "content": "Why does pytest fail with ModuleNotFoundError?"},
    ]
    events = detect_implicit_feedback(messages, prev_model="flash", now=100.0)
    assert events == [("flash", "weak", "repeat-retry")]

    # No previous model: nothing to charge the signal to.
    assert detect_implicit_feedback(messages, prev_model=None, now=100.0) == []


def test_detect_implicit_feedback_manual_switch_after_auto():
    messages = [
        {"role": "user", "content": "Design a lock-free B+ tree"},
        {"role": "assistant", "content": "Here is one."},
        {"role": "user", "content": "Now add crash recovery"},
    ]
    events = detect_implicit_feedback(
        messages,
        prev_model="cheap-flash",
        now=100.0,
        previous_was_virtual=True,
        requested_model="flagship-pro",
    )
    assert events == [("cheap-flash", "weak", "manual-switch-after-auto")]

    # A virtual alias on the current request says nothing about the previous model.
    assert (
        detect_implicit_feedback(
            messages,
            prev_model="cheap-flash",
            now=100.0,
            previous_was_virtual=True,
            requested_model="auto",
        )
        == []
    )
    # Pinning the same model auto already chose is not a rejection.
    assert (
        detect_implicit_feedback(
            messages,
            prev_model="cheap-flash",
            now=100.0,
            previous_was_virtual=True,
            requested_model="cheap-flash",
        )
        == []
    )


def test_detect_implicit_feedback_rewards_clean_verification():
    messages = [
        {"role": "user", "content": "run the tests"},
        *_tool_step("1", "12 passed, 0 failed"),
        {"role": "assistant", "content": "All tests pass now."},
    ]
    events = detect_implicit_feedback(messages, prev_model="mid", now=100.0)
    assert events == [("mid", "ok", "clean-verification")]


def test_detect_implicit_feedback_tool_cascade_penalizes_once():
    messages = [
        {"role": "user", "content": "run the tests"},
        *_tool_step("1", "AssertionError: boom"),
        *_tool_step("2", "AssertionError: boom"),
        *_tool_step("3", "FAILED tests/test_x.py"),
    ]
    events = detect_implicit_feedback(messages, prev_model="mid", now=100.0)
    assert len(events) == 1
    assert events[0][:2] == ("mid", "strong")
    assert events[0][2] == "tool-failure-cascade"


# ── apply_implicit_feedback stores ──


def test_apply_implicit_feedback_uses_quality_channel():
    store = _FakeStore()
    applied = apply_implicit_feedback(
        store,
        [("flash", "weak", "repeat-retry"), ("mid", "ok", "clean-verification")],
    )
    assert applied == ["repeat-retry", "clean-verification"]
    assert store.quality_signals == [("flash", 0.15), ("mid", 0.9)]


def test_apply_implicit_feedback_prefers_continuous_quality_channel():
    calls: list[tuple[str, float]] = []

    class _QualityStore:
        def apply_implicit_signal(self, name: str, quality: float, **_: object) -> None:
            calls.append((name, quality))

    applied = apply_implicit_feedback(_QualityStore(), [("flash", "weak", "repeat-retry")])
    assert applied == ["repeat-retry"]
    assert calls == [("flash", 0.15)]


def test_apply_implicit_feedback_noops_without_a_store():
    assert apply_implicit_feedback(None, [("flash", "weak", "repeat-retry")]) == []


# ── record_implicit_feedback: state, cooldown, TTL ──


def test_record_implicit_feedback_tracks_turns_and_applies_retry_penalty():
    tracker = ImplicitFeedbackTracker()
    store = _FakeStore()
    first = [{"role": "user", "content": "Why does pytest fail with ModuleNotFoundError?"}]

    # Turn 1: nothing to score yet; the state records what served the turn.
    assert (
        record_implicit_feedback(
            _decision("flash"), first, store, requested_model="auto", now=1000.0, tracker=tracker
        )
        == []
    )
    assert store.quality_signals == []

    retry = [*first, {"role": "assistant", "content": "Install it."}, first[-1]]
    applied = record_implicit_feedback(
        _decision("flash"), retry, store, requested_model="auto", now=1060.0, tracker=tracker
    )
    assert applied == ["repeat-retry"]
    assert store.quality_signals == [("flash", 0.15)]
    assert store.dirty == ["flash"]


def _retry_turns(question: str, count: int) -> list[dict]:
    """A conversation where the user has resent ``question`` ``count`` times."""
    messages = [{"role": "user", "content": question}]
    for index in range(count - 1):
        messages += [
            {"role": "assistant", "content": f"answer {index}"},
            {"role": "user", "content": question},
        ]
    return messages


def test_record_implicit_feedback_cooldown_collapses_rapid_retries():
    tracker = ImplicitFeedbackTracker()
    store = _FakeStore()
    question = "Why does pytest fail with ModuleNotFoundError?"
    record_implicit_feedback(
        _decision("flash"), _retry_turns(question, 1), store, now=1000.0, tracker=tracker
    )

    assert record_implicit_feedback(
        _decision("flash"), _retry_turns(question, 2), store, now=1050.0, tracker=tracker
    ) == ["repeat-retry"]
    # Two more resends inside the one-minute cooldown are collapsed into the first.
    for now, turns in ((1060.0, 3), (1070.0, 4)):
        assert (
            record_implicit_feedback(
                _decision("flash"), _retry_turns(question, turns), store, now=now, tracker=tracker
            )
            == []
        )
    assert store.quality_signals == [("flash", 0.15)]

    # Past the cooldown the next resend is charged again.
    assert record_implicit_feedback(
        _decision("flash"), _retry_turns(question, 5), store, now=1111.0, tracker=tracker
    ) == ["repeat-retry"]
    assert store.quality_signals == [("flash", 0.15), ("flash", 0.15)]


def test_tool_loop_step_reuses_the_question_without_penalizing_it():
    tracker = ImplicitFeedbackTracker()
    store = _FakeStore()
    question = [{"role": "user", "content": "run the tests"}]
    record_implicit_feedback(_decision("flash"), question, store, now=1000.0, tracker=tracker)
    # The agent loop resends the same user turn with a tool result appended: the
    # identical question is not a retry of itself.
    for now, call_id in ((1010.0, "1"), (1020.0, "2")):
        loop = [*question, *_tool_step(call_id, "still running")]
        assert (
            record_implicit_feedback(_decision("flash"), loop, store, now=now, tracker=tracker)
            == []
        )
    assert store.quality_signals == []


def test_record_implicit_feedback_clean_success_is_rate_limited_per_model():
    tracker = ImplicitFeedbackTracker()
    store = _FakeStore()
    messages = [
        {"role": "user", "content": "run the tests"},
        *_tool_step("1", "12 passed, 0 failed"),
    ]
    record_implicit_feedback(_decision("mid", "c1"), messages, store, now=1000.0, tracker=tracker)
    assert record_implicit_feedback(
        _decision("mid", "c1"), messages, store, now=1100.0, tracker=tracker
    ) == ["clean-verification"]
    # Another conversation finishing clean inside the cooldown does not farm another reward.
    record_implicit_feedback(_decision("mid", "c2"), messages, store, now=1050.0, tracker=tracker)
    assert (
        record_implicit_feedback(
            _decision("mid", "c2"), messages, store, now=1200.0, tracker=tracker
        )
        == []
    )
    assert store.quality_signals == [("mid", 0.9)]

    # After five minutes the model can be rewarded again.
    assert record_implicit_feedback(
        _decision("mid", "c1"), messages, store, now=1500.0, tracker=tracker
    ) == ["clean-verification"]


def test_record_implicit_feedback_expires_and_bounds_conversation_state():
    tracker = ImplicitFeedbackTracker(max_entries=2, ttl_seconds=60.0)
    store = _FakeStore()
    message = [{"role": "user", "content": "hello"}]
    for key in ("c1", "c2", "c3"):
        record_implicit_feedback(_decision("m1", key), message, store, now=100.0, tracker=tracker)
    assert len(tracker) == 2
    assert tracker.get("c1", now=100.0) is None  # oldest evicted
    assert tracker.get("c3", now=100.0) is not None

    # TTL expiry drops the conversation, so the next turn starts cold.
    assert tracker.get("c3", now=200.0) is None


def test_record_implicit_feedback_respects_config_gate_and_missing_key():
    tracker = ImplicitFeedbackTracker()
    store = _FakeStore()
    messages = [
        {"role": "user", "content": "run the tests"},
        *_tool_step("1", "12 passed, 0 failed"),
    ]
    record_implicit_feedback(_decision("mid", "c1"), messages, store, now=1000.0, tracker=tracker)
    disabled = SimpleNamespace(smart_routing=SimpleNamespace(implicit_feedback=False))
    assert (
        record_implicit_feedback(
            _decision("mid", "c1"),
            messages,
            store,
            now=1010.0,
            tracker=tracker,
            config=disabled,
        )
        == []
    )
    # Two turns on the derived key: the first is cold, the second sees the state.
    record_implicit_feedback(_decision("mid", None), messages, store, now=2000.0, tracker=tracker)
    assert record_implicit_feedback(
        _decision("mid", None), messages, store, now=2600.0, tracker=tracker
    ) == ["clean-verification"]
    assert (
        record_implicit_feedback(_decision("mid", "c1"), [], store, now=1010.0, tracker=tracker)
        == []
    )


def test_record_implicit_feedback_updates_tracked_buckets():
    from llm_proxy.routing.model_experience import ModelExperienceStore
    from llm_proxy.routing.types import Tier

    tracker = ImplicitFeedbackTracker()
    store = ModelExperienceStore()
    question = "Why does pytest fail with ModuleNotFoundError?"
    first = [{"role": "user", "content": question}]
    decision = SimpleNamespace(
        model="flash", conversation_key="conv-buckets", tier=Tier.MEDIUM, task_type="coding"
    )
    record_implicit_feedback(
        decision, first, store, requested_model="auto", now=1000.0, tracker=tracker
    )
    retry = [*first, {"role": "assistant", "content": "Install it."}, first[-1]]
    applied = record_implicit_feedback(
        decision, retry, store, requested_model="auto", now=1060.0, tracker=tracker
    )
    assert applied == ["repeat-retry"]
    exp = store.get("flash")
    assert exp.quality_samples == 1
    assert exp.samples == 0
    assert exp.reward_mean < 0.5
    tier_bucket = store._buckets[("flash", "tier", "medium")]
    task_bucket = store._buckets[("flash", "task", "coding")]
    assert tier_bucket.quality_samples == 1
    assert task_bucket.quality_samples == 1
    assert tier_bucket.reward_mean < 0.5
    assert task_bucket.reward_mean < 0.5


def test_implicit_feedback_config_model_parses_and_toggles():
    from llm_proxy.config.types.smart_routing import (
        RoutingImplicitFeedbackConfig,
        SmartRoutingConfig,
    )

    default = SmartRoutingConfig()
    assert default.implicit_feedback.enabled is True
    assert SmartRoutingConfig.from_row(default.to_row()) == default
    disabled = SmartRoutingConfig.from_row({"implicit_feedback": {"enabled": False}})
    assert disabled.implicit_feedback.enabled is False
    legacy = SmartRoutingConfig.from_row({"implicit_feedback": False})
    assert legacy.implicit_feedback.enabled is False

    tracker = ImplicitFeedbackTracker()
    store = _FakeStore()
    messages = [
        {"role": "user", "content": "run the tests"},
        *_tool_step("1", "12 passed, 0 failed"),
    ]
    gated = SimpleNamespace(
        smart_routing=SimpleNamespace(
            implicit_feedback=RoutingImplicitFeedbackConfig(enabled=False)
        )
    )
    assert (
        record_implicit_feedback(
            _decision("mid", "c1"), messages, store, now=1000.0, tracker=tracker, config=gated
        )
        == []
    )
