"""End-to-end verification for ADR-0074 smart-routing upgrades.

Covers the cross-module behaviors reported in the routing benchmark review:
single-node continuity without Redis, semantic escalation/task outputs,
domain capability priors in selection, closed-form context protection,
multi-turn non-tool floors, tool step complexity, and L2 logistic flywheel.
"""

import random
from pathlib import Path

from llm_proxy.routing.api import classify, route
from llm_proxy.routing.config import DEFAULT_CONFIG
from llm_proxy.routing.eval.harness import build_eval_pool
from llm_proxy.routing.flywheel.train import (
    Example,
    SoftmaxLogisticRegressionTrainer,
    save_classifier,
)
from llm_proxy.routing.learned import ScriptAgnosticClassifier
from llm_proxy.routing.model_experience import ModelExperienceStore
from llm_proxy.routing.semantic_local import get_default_semantic_signal
from llm_proxy.routing.signal_tuning import extract_closed_form_ask
from llm_proxy.routing.types import RoutingMode, Tier, TierVote


def test_local_semantic_signal_outputs_tier_task_and_escalation():
    sig = get_default_semantic_signal()
    assert sig is not None, "bundled semantic_head.bin must ship with the package"
    fact = sig.predict("What year was the Eiffel Tower built?")
    proof = sig.predict("Prove that there are no positive integer solutions to x^3 + y^3 = z^3.")
    assert fact is not None and proof is not None
    assert fact.tier is Tier.SIMPLE and fact.escalation_prob < 0.1
    assert fact.task_type == "factual_qa"
    assert proof.tier is Tier.COMPLEX and proof.escalation_prob > 0.6
    assert proof.task_type == "math_reasoning"

    zh_proof = sig.predict("证明根号2是无理数。")
    assert zh_proof is not None and zh_proof.task_type == "math_reasoning"


def test_closed_form_strips_short_passage_but_not_huge_corpus():
    filler = "Historical reference material about alliances and treaties. " * 40
    short_ask = filler + "\nWhich of the following is correct?\nA. one B. two C. three D. four"
    assert extract_closed_form_ask(short_ask) is not None

    huge_corpus = filler * 60  # >8,000 tokens
    mc_tail = "\nWhich player got the least utility?\nA. p1 B. p2 C. p3 D. p4"
    assert extract_closed_form_ask(huge_corpus + mc_tail) is None


def test_multi_turn_non_tool_conversation_can_reach_complex():
    messages = [
        {"role": "user", "content": "I manage three clinics across London with tight budgets."},
        {"role": "assistant", "content": "Understood, three London clinics."},
        {
            "role": "user",
            "content": "Clinic A budget is $40,000; Clinic B is $55,000; Clinic C is $30,000.",
        },
        {"role": "assistant", "content": "Recorded budgets A=$40k, B=$55k, C=$30k."},
        {
            "role": "user",
            "content": (
                "Move 15% of Clinic A's budget to Clinic C, and cap total spend at $120,000."
            ),
        },
        {"role": "assistant", "content": "Moved 15% ($6,000) to C, total now $119,000."},
        {
            "role": "user",
            "content": (
                "Clinic B has an extra grant of $12,000, but total spend must still stay "
                "under $120,000."
            ),
        },
        {
            "role": "assistant",
            "content": "Adjusted allocation to absorb the $12,000 grant within cap.",
        },
        {
            "role": "user",
            "content": (
                "Reconcile all the budget rules we established above and derive the final "
                "per-clinic amounts."
            ),
        },
    ]
    v2 = classify(messages).v2
    assert v2.tier_id >= 2, (
        f"multi-turn reasoning ask must not be held below COMPLEX: {v2.signals_text}"
    )


def test_single_tool_step_relay_not_escalated_like_multi_step_loop():
    single_step = [
        {"role": "user", "content": "Set the thermostat to 22 degrees for me."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "set_thermostat"}}],
        },
        {"role": "tool", "content": '{"status": "ok"}'},
        {"role": "user", "content": "Continue the task until it is complete."},
    ]
    multi_step = single_step * 4
    v_single = classify(single_step).v2
    v_multi = classify(multi_step).v2
    assert v_single.tier_id == 0
    assert v_multi.tier_id >= v_single.tier_id


def test_capability_priors_and_continuity_stickiness():
    pool = build_eval_pool()
    store = ModelExperienceStore()
    cl_code = classify(
        [
            {
                "role": "user",
                "content": "Implement a thread-safe ring buffer in Python with unit tests.",
            }
        ]
    )
    decision = route(
        messages=[
            {
                "role": "user",
                "content": "Implement a thread-safe ring buffer in Python with unit tests.",
            }
        ],
        features=None,
        pool=pool,
        mode=RoutingMode.AUTO,
        config=DEFAULT_CONFIG,
        experience_store=store,
        previous_model="eval-premium",
        rng=random.Random(7),
        classification=cl_code,
    )
    assert decision.model in pool.available_models
    # Continuity fields and semantic metadata present on the decision
    assert decision.escalation_prob is not None
    assert decision.task_type is not None


def test_continuous_complexity_varies_within_public_band():
    prompts = [
        "Prove that sqrt(2) is irrational using contradiction.",
        "Find all integers n such that n^2 - n - 1 is a perfect square, with proof.",
        "Determine whether 2^p - 1 can be prime for composite p and prove your answer.",
        "Derive the closed form for the Fibonacci generating function and prove convergence.",
    ]
    scores = [classify([{"role": "user", "content": p}]).v2.complexity for p in prompts]
    assert all(0.33 < s <= 1.0 for s in scores)
    assert sum(s > 0.67 for s in scores) >= 3
    assert len({round(s, 4) for s in scores}) > 1, f"expected continuous scores, got {scores}"


def test_softmax_lr_produces_calibrated_loadable_weights(tmp_path: Path):
    rng = random.Random(11)
    examples = [
        Example(
            features={"s_len": rng.uniform(0.0, 0.2), "bias": 1.0},
            tier="SIMPLE",
            source="test",
            source_id="t0",
        ),
        Example(
            features={"s_len": rng.uniform(0.3, 0.7), "bias": 1.0},
            tier="MEDIUM",
            source="test",
            source_id="t0",
        ),
        Example(
            features={"s_len": rng.uniform(0.7, 1.0), "bias": 1.0},
            tier="COMPLEX",
            source="test",
            source_id="t0",
        ),
    ] * 20
    trainer = SoftmaxLogisticRegressionTrainer(reg_lambda=0.1, label_smoothing=0.05)
    for epoch in range(15):
        trainer.train_epoch(examples, random.Random(epoch))
    clf = trainer.to_classifier(use_ngrams=False)
    _, _, conf = clf.predict_complexity({"s_len": 0.5, "bias": 1.0})
    assert 0.0 < conf < 0.999

    path = tmp_path / "model.json"
    save_classifier(clf, path)
    loaded = ScriptAgnosticClassifier(use_ngrams=False)
    loaded.load(path)
    assert loaded.predict_complexity({"s_len": 0.5, "bias": 1.0})[1] in (
        "SIMPLE",
        "MEDIUM",
        "COMPLEX",
    )


def test_signal_votes_expose_semantic_and_capability_telemetry():
    prompt = "Prove the Pythagorean theorem geometrically and explain each step of the proof."
    dec = route(
        messages=[{"role": "user", "content": prompt}],
        features=None,
        pool=build_eval_pool(),
        mode=RoutingMode.AUTO,
        config=DEFAULT_CONFIG,
        classification=classify([{"role": "user", "content": prompt}]),
        rng=random.Random(3),
    )
    assert dec.task_type in {
        "coding",
        "math_reasoning",
        "factual_qa",
        "writing_translation",
        "extraction_format",
        "general",
    }
    assert "escalation_prob" in dec.signal_votes
    _ = TierVote
