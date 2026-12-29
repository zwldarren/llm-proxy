"""Offline soft-label distillation tests for ``flywheel.distill_semantic``.

Everything here runs on tiny synthetic features/embeddings: no network, no
model2vec download, no scikit-learn. numpy is only a dev-extra for the offline
trainer, so the module skips itself when numpy is not installed
(``uv run --with numpy pytest tests/routing/test_semantic_distill_soft.py``).
"""

import math

import pytest

from llm_proxy.routing.flywheel import distill_semantic as ds
from llm_proxy.routing.semantic_local import N_LOGITS
from llm_proxy.routing.types import TASK_TYPES

np = pytest.importorskip("numpy")

N_TIERS = len(ds.TIER_NAMES)
N_TASKS = len(TASK_TYPES)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / exps.sum(axis=-1, keepdims=True)


def _cross_entropy(logits: np.ndarray, targets: np.ndarray) -> float:
    probs = _softmax(logits)
    return float(-np.mean(np.sum(targets * np.log(np.clip(probs, 1e-12, 1.0)), axis=1)))


def test_build_soft_supervision_mixes_hard_and_external_weights():
    judge_tasks = [0.0] * N_TASKS
    judge_tasks[0] = 1.0
    kept = [
        ds.Example("hard simple", 0, 0, "synthetic"),
        ds.Example("hard middle", 1, 3, "synthetic"),
        ds.SoftExample(
            "pair",
            ds.tier_distribution_from_escalation(0.8),
            None,
            0.8,
            "pairwise",
            0.5,
        ),
        ds.SoftExample("judge", (0.1, 0.3, 0.6), tuple(judge_tasks), 0.7, "judge_soft", 0.25),
    ]
    sup = ds._build_soft_supervision(kept, 1.0, np)
    assert sup.tier_weights.tolist() == pytest.approx([1.0, 1.0, 0.5, 0.25])
    assert sup.task_weights.tolist() == pytest.approx([1.0, 1.0, 0.0, 0.25])
    assert sup.tier_targets[0].tolist() == [1.0, 0.0, 0.0]
    assert sup.tier_targets[1].tolist() == [0.0, 1.0, 0.0]
    assert sup.tier_targets[2].tolist() == pytest.approx(ds.tier_distribution_from_escalation(0.8))
    # The escalation head sees SIMPLE/COMPLEX hard rows plus soft rows only.
    assert sup.esc_weights.tolist() == pytest.approx([1.0, 0.0, 0.5, 0.25])
    assert sup.esc_targets.tolist() == pytest.approx([0.0, 0.5, 0.8, 0.7])
    assert sup.task_targets[2].tolist() == pytest.approx([1.0 / N_TASKS] * N_TASKS)

    scaled = ds._build_soft_supervision(kept, 2.0, np)
    assert scaled.tier_weights.tolist() == pytest.approx([2.0, 2.0, 0.5, 0.25])
    assert scaled.esc_weights.tolist() == pytest.approx([2.0, 0.0, 0.5, 0.25])

    sliced = ds._slice_supervision(sup, np.asarray([1, 3]), np)
    assert sliced.tier_weights.tolist() == pytest.approx([1.0, 0.25])
    assert sliced.task_targets.shape == (2, N_TASKS)


def test_softmax_head_reduces_loss_on_linearly_separable_set():
    rng = np.random.default_rng(7)
    centers = np.array(
        [[2.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0]],
        dtype=np.float64,
    )
    X = np.vstack([centers[i] + 0.3 * rng.standard_normal((8, 4)) for i in range(N_TIERS)])
    targets = np.repeat(np.eye(N_TIERS), 8, axis=0)
    weights = np.ones(len(X))

    W, bias = ds._adam_linear_fit(X, targets, weights, 0.01, np, softmax_loss=True)
    logits = X @ W.T + bias
    final_loss = _cross_entropy(logits, targets)
    zero_loss = _cross_entropy(np.zeros_like(logits), targets)
    assert zero_loss == pytest.approx(math.log(N_TIERS), abs=1e-9)
    assert final_loss < 0.15
    assert final_loss < zero_loss * 0.2
    assert float(np.mean(logits.argmax(axis=1) == targets.argmax(axis=1))) == 1.0

    # Deterministic: identical inputs give identical weights.
    W_again, bias_again = ds._adam_linear_fit(X, targets, weights, 0.01, np, softmax_loss=True)
    assert np.allclose(W, W_again)
    assert np.allclose(bias, bias_again)


def test_soft_targets_beat_hard_labels_on_fractional_targets():
    X = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.5, 0.5, 0.0],
            [0.0, 0.0, 1.0],
            [0.1, 0.0, 1.0],
            [0.0, 0.1, 1.0],
            [0.05, 0.05, 1.0],
        ]
    )
    soft_targets = np.array([[0.5, 0.5, 0.0]] * 4 + [[0.0, 0.0, 1.0]] * 4)
    hard_targets = np.eye(N_TIERS)[soft_targets.argmax(axis=1)]
    weights = np.ones(len(X))

    W_soft, b_soft = ds._adam_linear_fit(X, soft_targets, weights, 0.01, np, softmax_loss=True)
    W_hard, b_hard = ds._adam_linear_fit(X, hard_targets, weights, 0.01, np, softmax_loss=True)
    soft_loss = _cross_entropy(X @ W_soft.T + b_soft, soft_targets)
    hard_loss = _cross_entropy(X @ W_hard.T + b_hard, soft_targets)
    assert soft_loss < hard_loss
    # Below the uniform-prediction floor: mass is pushed off COMPLEX but kept
    # split 50/50 between SIMPLE and MEDIUM, which hard labels cannot express.
    assert soft_loss < math.log(N_TIERS)
    probs = _softmax(X[:4] @ W_soft.T + b_soft)
    assert float(np.mean(probs[:, 0])) == pytest.approx(0.5, abs=0.1)
    assert float(np.mean(probs[:, 2])) < 0.1


def test_sigmoid_head_learns_fractional_escalation_targets():
    X = np.array([[2.0, 0.0], [1.5, 0.1], [0.0, 2.0], [-0.1, 1.5]])
    targets = np.array([0.75, 0.75, 0.25, 0.25])
    weights = np.ones(len(X))
    W, bias = ds._adam_linear_fit(X, targets, weights, 0.01, np, softmax_loss=False)
    probs = 1.0 / (1.0 + np.exp(-(X @ W + bias[0])))
    assert float(np.mean(np.abs(probs - targets))) < 0.05
    assert float(probs[0]) > 0.6
    assert float(probs[2]) < 0.4


def test_zero_weight_rows_are_ignored():
    X = np.array([[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]])
    targets = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    W_full, _ = ds._adam_linear_fit(X, targets, np.ones(3), 0.0, np, softmax_loss=True)
    W_part, b_part = ds._adam_linear_fit(
        X, targets, np.array([1.0, 0.0, 1.0]), 0.0, np, softmax_loss=True
    )
    assert not np.allclose(W_full, W_part)
    logits = X @ W_part.T + b_part
    assert int(logits[0].argmax()) == 0
    assert int(logits[2].argmax()) == 2

    # A head with no weight mass at all stays at zero.
    W_none, b_none = ds._adam_linear_fit(X, targets, np.zeros(3), 0.01, np, softmax_loss=True)
    assert np.allclose(W_none, 0.0)
    assert np.allclose(b_none, 0.0)


def test_stack_and_predict_soft_heads_layout():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((12, 5))
    tier_targets = rng.dirichlet(np.ones(N_TIERS), size=12)
    task_targets = rng.dirichlet(np.ones(N_TASKS), size=12)
    esc_targets = rng.random(12)
    sup = ds.SoftSupervision(
        tier_targets=tier_targets,
        tier_weights=np.ones(12),
        task_targets=task_targets,
        task_weights=np.ones(12),
        esc_targets=esc_targets,
        esc_weights=np.ones(12),
    )
    heads = ds._fit_soft_heads(X, sup, 0.01, np)
    W, bias = ds._stack_soft_weights(heads, np)
    assert W.shape == (N_LOGITS, X.shape[1])
    assert bias.shape == (N_LOGITS,)
    pred = ds._predict_soft_heads(W, bias, X, np)
    # Layout: rows 0..2 tier, row 3 escalation, rows 4..9 task.
    assert np.allclose(pred["tier_logits"], X @ W[:3].T + bias[:3])
    assert np.allclose(pred["esc_logits"], X @ W[3] + bias[3])
    assert np.allclose(pred["task_logits"], X @ W[4:].T + bias[4:])

    metrics = ds._supervision_metrics(pred, sup, np)
    assert metrics["n"] == 12
    assert metrics["tier_kl"] is not None and metrics["tier_kl"] >= 0.0
    assert metrics["escalation_mae"] is not None and metrics["escalation_mae"] >= 0.0
    assert 0.0 <= ds._composite_score(metrics) <= 1.0

    subset = ds._supervision_metrics(pred, sup, np, np.asarray([0, 5, 7]))
    assert subset["n"] == 3


def test_tokenizer_aligned_vocab_selection_for_identifiers():
    model_vocab = {
        "▁circuit": 0,
        "breaker": 1,
        "store": 2,
        "▁model": 3,
        "experience": 4,
        "buckets": 5,
        "▁the": 6,
    }
    vocab, _, stats = ds._select_vocab(
        ["CircuitBreakerStore model_experience_buckets"], model_vocab, [], 10
    )
    assert set(vocab) == {"▁circuit", "breaker", "store", "▁model", "experience", "buckets"}
    assert stats["referenced_keys"] == 6


def test_soft_pipeline_end_to_end_with_synthetic_embeddings():
    vocab = ["▁simple", "▁medium", "▁complex", "▁task", "▁ask", "▁write"]
    vocab_ids = {key: idx for idx, key in enumerate(vocab)}
    rng = np.random.default_rng(11)
    embedding = 0.05 * rng.standard_normal((len(vocab), 4))
    embedding[vocab_ids["▁simple"]] = np.array([2.0, 0.0, 0.0, 0.0])
    embedding[vocab_ids["▁medium"]] = np.array([0.0, 2.0, 0.0, 0.0])
    embedding[vocab_ids["▁complex"]] = np.array([0.0, 0.0, 2.0, 0.0])

    coding_task = [0.0] * N_TASKS
    coding_task[TASK_TYPES.index("coding")] = 1.0
    examples: list[ds.Example | ds.SoftExample] = [
        ds.Example("simple task", 0, 0, "synthetic"),
        ds.Example("simple task", 0, 0, "synthetic-2"),
        ds.Example("medium task", 1, 1, "synthetic"),
        ds.Example("complex task", 2, 2, "synthetic"),
        ds.Example("complex task", 2, 2, "synthetic-2"),
        ds.SoftExample(
            "simple ask",
            ds.tier_distribution_from_escalation(0.05),
            None,
            0.05,
            "pairwise",
            0.5,
        ),
        ds.SoftExample(
            "complex write",
            (0.02, 0.08, 0.9),
            tuple(coding_task),
            0.9,
            "judge_soft",
            0.5,
        ),
    ]
    X, kept, coverage = ds.build_feature_matrix(examples, set(vocab), vocab_ids, embedding, np)
    assert len(kept) == len(examples)
    assert coverage["kept_examples"] == len(examples)

    supervised = [examples[i] for i in kept]
    sup = ds._build_soft_supervision(supervised, 1.0, np)
    heads = ds._fit_soft_heads(X, sup, 0.01, np)
    W, bias = ds._stack_soft_weights(heads, np)
    pred = ds._predict_soft_heads(W, bias, X, np)
    metrics = ds._supervision_metrics(pred, sup, np)
    assert metrics["n"] == len(examples)
    assert metrics["tier_accuracy"] >= 0.85
    assert metrics["esc_accuracy"] >= 0.85
    assert metrics["escalation_mae"] < 0.15

    # External rows without task targets stay out of the task head loss.
    assert sup.task_weights[len(examples) - 2] == 0.0
    # And the packed asset round-trips with the same 10-logit layout.
    rows = (embedding[np.asarray([vocab_ids[key] for key in vocab])] @ W.T).tolist()
    asset = ds.pack_folded_asset(vocab, rows, [float(v) for v in bias])
    prediction = ds.LocalSemanticSignal.from_bytes(asset).predict("complex task")
    assert prediction is not None
    assert prediction.tier.value in ds.TIER_NAMES
