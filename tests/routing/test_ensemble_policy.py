"""Tests for the pure v2 ensemble policy helpers (routing/ensemble_policy.py)."""

from llm_proxy.routing.decision.ensemble import Ensemble
from llm_proxy.routing.ensemble_policy import (
    complex_reasoning_shape_for_ask,
    has_complex_reasoning_shape,
    is_continuation_relay,
    is_lightweight_tool_name,
    is_sidechannel_chore,
    is_simple_factual_lookup,
    long_context_complexity_floor,
    metadata_signal_weight,
    multiturn_complexity_floor,
    should_cap_structural_high,
    structural_signal_weight,
)
from llm_proxy.routing.types import TierVote

SIMPLE_ASK = [
    {"role": "user", "content": "Design a distributed rate limiter with sliding windows."}
]


# ─── signal weights ───


def test_metadata_weight_is_small_without_tool_text():
    assert metadata_signal_weight(False, 1, 1) == 0.08
    assert metadata_signal_weight(False, 6, 2) == 0.08
    assert metadata_signal_weight(False, 20, 5) == 0.12
    assert metadata_signal_weight(False, 8, 2) == 0.12


def test_metadata_weight_is_moderate_with_tools():
    assert metadata_signal_weight(True, 1, 1) == 0.25
    assert metadata_signal_weight(True, 20, 5) == 0.25


def test_structural_weight_tracks_confidence_and_abstention():
    assert structural_signal_weight(False, None, 0.0) == 0.0
    assert structural_signal_weight(False, 1, 0.5) == 0.16
    assert structural_signal_weight(False, 2, 0.95) == 0.50
    assert structural_signal_weight(True, 3, 0.99) == 0.50
    assert structural_signal_weight(False, 3, 0.50) == 0.16


# ─── structural-high corroboration cap ───


def test_structural_high_cap_holds_open_plan_scaffolding():
    """ADR-0029 regression: open-form software scaffolding still caps to Signal A."""
    vote_a = TierVote(1, 0.60)
    vote_b = TierVote(3, 0.96)
    effective, capped, cap_tier = should_cap_structural_high(
        {"messages": SIMPLE_ASK},
        vote_a,
        vote_b,
        None,
        has_complex_reasoning_shape=False,
        is_closed_form=False,
    )
    assert capped is True
    assert cap_tier == 1
    assert effective.tier_id == 1


def test_structural_high_cap_does_not_veto_formal_reasoning_shape():
    vote_a = TierVote(0, 0.75)
    vote_b = TierVote(3, 1.0)
    effective, capped, cap_tier = should_cap_structural_high(
        {"messages": SIMPLE_ASK},
        vote_a,
        vote_b,
        None,
        has_complex_reasoning_shape=True,
        is_closed_form=False,
    )
    assert capped is False
    assert cap_tier is None
    assert effective.tier_id == 3


def test_structural_high_cap_yields_to_corroborating_semantic_vote():
    vote_a = TierVote(0, 0.75)
    vote_b = TierVote(3, 1.0)
    for extra in (TierVote(2, 0.80), TierVote(3, 0.55)):
        effective, capped, cap_tier = should_cap_structural_high(
            {"messages": SIMPLE_ASK},
            vote_a,
            vote_b,
            extra,
        )
        assert capped is False
        assert cap_tier is None
        assert effective.tier_id == 3


def test_structural_high_cap_holds_when_semantic_vote_disagrees():
    effective, capped, cap_tier = should_cap_structural_high(
        {"messages": SIMPLE_ASK},
        TierVote(0, 0.75),
        TierVote(3, 1.0),
        TierVote(1, 0.80),
        has_complex_reasoning_shape=True,
    )
    assert capped is True
    assert cap_tier == 1
    assert effective.tier_id == 1


def test_structural_high_cap_ignores_closed_form_reasoning_shape():
    effective, capped, cap_tier = should_cap_structural_high(
        {"messages": SIMPLE_ASK},
        TierVote(0, 0.75),
        TierVote(3, 1.0),
        None,
        has_complex_reasoning_shape=True,
        is_closed_form=True,
    )
    assert capped is True
    assert cap_tier == 1
    assert effective.tier_id == 1


def test_structural_high_cap_allows_high_signal_a_corroboration():
    effective, capped, _ = should_cap_structural_high(
        {"messages": SIMPLE_ASK},
        TierVote(3, 0.75),
        TierVote(3, 1.0),
    )
    assert capped is False
    assert effective.tier_id == 3


def test_structural_high_cap_noops_for_abstain_low_or_tool_context():
    vote_b = TierVote(None, 0.0)
    assert (
        should_cap_structural_high({"messages": SIMPLE_ASK}, TierVote(0, 0.75), vote_b)[1] is False
    )

    vote_b = TierVote(2, 1.0)
    assert (
        should_cap_structural_high({"messages": SIMPLE_ASK}, TierVote(0, 0.75), vote_b)[1] is False
    )

    vote_b = TierVote(3, 0.80)
    assert (
        should_cap_structural_high({"messages": SIMPLE_ASK}, TierVote(0, 0.75), vote_b)[1] is False
    )

    tool_row = {
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]},
            {"role": "tool", "content": "ok"},
        ]
    }
    effective, capped, _ = should_cap_structural_high(tool_row, TierVote(0, 0.75), TierVote(3, 1.0))
    assert capped is False
    assert effective.tier_id == 3


# ─── multi-turn / long-context floors ───


def _mc_thread(turns: int) -> list[dict]:
    msgs: list[dict] = []
    for i in range(turns):
        msgs.append(
            {
                "role": "user",
                "content": f"Turn {i} preference: keep responses short and mention item {i}.",
            }
        )
        msgs.append(
            {"role": "assistant", "content": "Understood, I will remember that constraint."}
        )
    return msgs


def test_multiturn_floor_lifts_long_memory_verification_conversation():
    msgs = _mc_thread(10)
    floor, reason = multiturn_complexity_floor(
        msgs,
        latest_text="Does the model remember the user's mention of a shellfish allergy?",
        user_turn_count=11,
        conversation_tokens=4200,
        text_substance=0.30,
        prior_texts=["constraint " * 40] * 10,
    )
    assert floor == 2
    assert reason == "multiturn-context-floor"


def test_multiturn_floor_ignores_greetings_and_acks():
    for text in ("thanks", "ok", "继续", "hello"):
        floor, reason = multiturn_complexity_floor(
            _mc_thread(6),
            latest_text=text,
            user_turn_count=7,
            conversation_tokens=4000,
            text_substance=0.9,
            prior_texts=["constraint " * 40] * 6,
        )
        assert floor is None
        assert reason is None


def test_multiturn_floor_ignores_two_message_long_document():
    msgs = [{"role": "user", "content": "document " * 2000}, {"role": "user", "content": "Which?"}]
    floor, reason = multiturn_complexity_floor(
        msgs,
        latest_text="Which is correct? A. one B. two",
        user_turn_count=2,
        conversation_tokens=20000,
        text_substance=0.7,
        prior_texts=["document " * 2000],
    )
    assert floor is None
    assert reason is None


def test_multiturn_floor_does_not_promote_mrc_directive_to_complex():
    floor, reason = multiturn_complexity_floor(
        [{"role": "user", "content": "x"}] * 70,
        latest_text=(
            "Prepend 6xO8mh9FsP to the 1st (1 indexed) short scene in a play about blueberries."
        ),
        user_turn_count=38,
        conversation_tokens=18000,
        text_substance=0.34,
        prior_texts=["x" * 6000],
    )
    assert floor != 2


def test_long_context_floor_requires_semantic_confirmation_for_closed_form():
    assert long_context_complexity_floor(20000, True, 0.8, None) == (None, None)
    assert long_context_complexity_floor(5000, True, 0.8, 2) == (None, None)
    assert long_context_complexity_floor(20000, True, 0.8, 2)[0] == 2
    assert long_context_complexity_floor(20000, True, 0.8, 1)[0] == 1
    assert long_context_complexity_floor(20000, True, 0.8, 0) == (None, None)


def test_long_context_floor_lifts_open_form_substantive_ask_only():
    assert long_context_complexity_floor(20000, False, 0.70, None) == (
        1,
        "long-context-floor",
    )
    assert long_context_complexity_floor(20000, False, 0.30, None) == (None, None)


# ─── side-channel chores ───


def test_title_generation_sidechannel_detected():
    system = 'Generate a concise title for this conversation. Return JSON: {"title": "..."}'
    assert is_sidechannel_chore(system, "How do I center a div?") == "title_generation"


def test_commit_message_from_diff_detected():
    user = "Write a conventional commit message for this diff:\n```diff\n+ x = 1\n```"
    assert is_sidechannel_chore(None, user) == "commit_message"


def test_format_conversion_of_short_snippet_detected():
    user = "Convert this list to JSON: alpha, beta, gamma"
    assert is_sidechannel_chore(None, user) == "format_conversion"


def test_pure_ack_is_simple_relay():
    assert is_sidechannel_chore(None, "thanks") == "simple_relay"
    assert is_sidechannel_chore(None, "继续") == "simple_relay"


def test_code_writing_debugging_and_math_are_not_chores():
    for user in (
        "Implement the parser and add tests for each branch.",
        "Debug why pytest fails with AssertionError in the checkout handler.",
        "Prove that the sum of two even integers is even.",
        "Translate this Python function to TypeScript and fix its type errors.",
    ):
        assert is_sidechannel_chore(None, user) is None


def test_tool_loop_continuation_is_not_a_sidechannel_chore():
    # Its complexity lives in the tool chain (MetadataSignal), not a chore cap.
    assert is_sidechannel_chore(None, "Continue the task until it is complete.") is None
    assert is_continuation_relay("Continue the task until it is complete.") is True


# ─── SimpleQA damping and reasoning shape ───


def test_simple_factual_lookup_flags_single_hop_factoids():
    for text in (
        "In which year did Melbourne's Monash Gallery of Art (MGA) rebrand?",
        "Who requested the FAA implement a temporary flight restriction zone?",
        "What is the first and last name of the woman whom Bernard Comrie married in 1985?",
    ):
        assert is_simple_factual_lookup(text, text, len(text.split())) is True


def test_simple_factual_lookup_rejects_word_and_competition_math():
    for text in (
        "Josh buys a house for $80,000 and puts in $50,000 in repairs. "
        "This increased the value of the house by 150%. How much is it worth now?",
        "Let $p(x)$ be a polynomial of degree 5 such that p(n)=n/(n^2-1). Find p(8).",
        "Quadratic polynomials $P(x)$ and $Q(x)$ have leading coefficients 2 and -2. "
        "Find $P(0)+Q(0)$.",
        "Find all values of $x$ that satisfy the equation $x = \\sqrt{11-2x} + 4$.",
    ):
        assert is_simple_factual_lookup(text, text, len(text.split())) is False


def test_simple_factual_lookup_rejects_cross_turn_memory_checks():
    text = "Does the model remember the user's mention of a shellfish allergy?"
    assert is_simple_factual_lookup(text, text, len(text.split())) is False


def test_complex_reasoning_shape_detects_math_but_not_open_plan_or_code():
    assert has_complex_reasoning_shape(
        "A robe takes 2 bolts of blue fiber and half that much white fiber. "
        "How many bolts in total does it take?"
    )
    assert has_complex_reasoning_shape("Prove that for all n, n^2 + n is even.")
    assert not has_complex_reasoning_shape(
        "Design a distributed rate limiter with sliding windows."
    )
    assert not has_complex_reasoning_shape(
        'def add(a, b):\n    """Return the sum of a and b."""\n    return a + b'
    )


def test_reasoning_shape_uses_operative_question_tail_and_strips_options():
    passage = (
        "Ed Wood (film): Ed Wood is a 1994 American biographical period comedy-drama film. "
        "It was released in September 1994 and ran 127 minutes in 1994 theaters.\n\n"
        "Question: Were Scott Derrickson and Ed Wood of the same nationality?"
    )
    assert complex_reasoning_shape_for_ask(passage, passage, False) is False
    mc = (
        "By how much did the revenue share of the top ten products in 2024 increase? "
        "A. 5.4% B. 12.4% C. 18.0% D. 25.8%"
    )
    assert complex_reasoning_shape_for_ask(mc, mc, True) is False


def test_lightweight_tool_name_classification():
    assert is_lightweight_tool_name("set_thermostat_schedule")
    assert is_lightweight_tool_name("get_weather")
    assert not is_lightweight_tool_name("run_pytest_suite")


# ─── Ensemble backward compatibility + continuous score ───


def test_ensemble_default_is_backward_compatible():
    ens = Ensemble(weights=[1.0, 1.0, 1.0])
    res = ens.decide([TierVote(2, 0.9), TierVote(2, 0.85), TierVote(2, 0.8)])
    assert res.tier_id == 2
    assert res.method == "direct"


def test_ensemble_linear_weighting_option_changes_blend():
    votes = [TierVote(0, 0.95), TierVote(3, 0.60)]
    default = Ensemble(weights=[1.0, 1.0]).decide(votes)
    linear = Ensemble(weights=[1.0, 1.0], confidence_exponent=1.0).decide(votes)
    assert default.tier_id == 0
    assert linear.tier_id == 1


def test_ensemble_continuous_score_blends_signal_difficulty():
    ens = Ensemble(weights=[1.0, 1.0])
    votes = [TierVote(0, 0.8), TierVote(2, 0.8)]
    score = ens.continuous_score(votes, [0.2, 0.8])
    assert score is not None
    assert 0.4 < score < 0.6
    abstain_ens = Ensemble(weights=[1.0])
    assert abstain_ens.continuous_score([TierVote(None, 0.0)], [None]) is None
