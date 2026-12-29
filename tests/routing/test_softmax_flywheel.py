"""Tests for the softmax logistic-regression trainer and APGR-aligned gating."""

import json
import random
from pathlib import Path
from types import SimpleNamespace

import orjson
import pytest

from llm_proxy.routing.flywheel.store import LabelRecord
from llm_proxy.routing.flywheel.train import (
    AveragedPerceptronTrainer,
    Example,
    SoftmaxLogisticRegressionTrainer,
    compute_class_weights,
    render_report,
    save_classifier,
    train_and_gate,
)
from llm_proxy.routing.learned import ScriptAgnosticClassifier
from llm_proxy.routing.types import Tier


def _fit(trainer, examples: list[Example], epochs: int, seed: int = 7):
    rng = random.Random(seed)
    for _ in range(epochs):
        trainer.train_epoch(examples, rng)
    return trainer


def _error_rates(
    classifier: ScriptAgnosticClassifier, examples: list[Example]
) -> tuple[float, float]:
    under = over = 0
    rank = {"SIMPLE": 0, "MEDIUM": 1, "COMPLEX": 2}
    for example in examples:
        predicted = classifier.predict_complexity(example.features)[1]
        if rank[predicted] < rank[example.tier]:
            under += 1
        elif rank[predicted] > rank[example.tier]:
            over += 1
    total = max(1, len(examples))
    return under / total, over / total


# ── probability calibration ──


def test_softmax_lr_probabilities_stay_calibrated_on_tiny_noisy_data():
    rng = random.Random(11)
    examples: list[Example] = []
    tiers = ("SIMPLE", "MEDIUM", "COMPLEX")
    for index in range(36):
        signal = rng.random()
        features = {"s_f1": round(signal, 3), "s_f2": round(rng.random(), 3)}
        if signal < 0.35:
            tier = "SIMPLE"
        elif signal < 0.7:
            tier = "MEDIUM"
        else:
            tier = "COMPLEX"
        if rng.random() < 0.15:
            # 15% label noise: the model cannot fit this to certainty.
            tier = rng.choice(tiers)
        examples.append(Example(features=features, tier=tier, source="t", source_id=f"e{index}"))

    trainer = SoftmaxLogisticRegressionTrainer(
        class_weights=compute_class_weights(examples),
        under_tier_penalty=1.5,
        reg_lambda=0.05,
        label_smoothing=0.05,
    )
    _fit(trainer, examples, epochs=40)
    classifier = trainer.to_classifier()

    confidences = [classifier.predict_complexity(e.features)[2] for e in examples]
    # L2 + label smoothing keep the softmax from collapsing onto 0.99/1.0.
    assert max(confidences) < 0.999
    # ... but it still learns the signal rather than staying uniform.
    assert max(confidences) > 0.5
    assert min(confidences) >= 1.0 / 3.0 - 1e-9
    for example in examples:
        complexity, tier, confidence = classifier.predict_complexity(example.features)
        assert 0.0 <= complexity <= 1.0
        assert tier in tiers
        assert 0.0 < confidence <= 1.0


def test_softmax_lr_under_tier_rate_beats_unweighted_perceptron():
    rng = random.Random(3)
    centers = {"SIMPLE": (0.8, 0.05, 0.02), "MEDIUM": (0.1, 0.75, 0.2), "COMPLEX": (0.05, 0.3, 0.7)}
    examples: list[Example] = []
    for tier, count in (("SIMPLE", 80), ("MEDIUM", 15), ("COMPLEX", 10)):
        center = centers[tier]
        for index in range(count):
            features = {
                f"s_f{j + 1}": round(max(0.0, rng.gauss(center[j], 0.08)), 3) for j in range(3)
            }
            if tier == "COMPLEX" and index % 2 == 0:
                # Hard COMPLEX examples sit close to the MEDIUM centroid; an
                # unweighted perceptron under-tiers them, a class-weighted and
                # under-tier-penalized softmax does not.
                features = {
                    "s_f1": round(max(0.0, rng.gauss(0.08, 0.08)), 3),
                    "s_f2": round(max(0.0, rng.gauss(0.6, 0.08)), 3),
                    "s_f3": round(max(0.0, rng.gauss(0.38, 0.08)), 3),
                }
            examples.append(
                Example(
                    features=features,
                    tier=tier,
                    source="t",
                    source_id=f"{tier[0]}{index}",
                )
            )

    perceptron = _fit(AveragedPerceptronTrainer(under_tier_penalty=1.0), examples, epochs=15)
    softmax = _fit(
        SoftmaxLogisticRegressionTrainer(
            class_weights=compute_class_weights(examples), under_tier_penalty=2.0
        ),
        examples,
        epochs=15,
    )
    perceptron_under, _ = _error_rates(perceptron.to_classifier(), examples)
    softmax_under, softmax_over = _error_rates(softmax.to_classifier(), examples)
    assert perceptron_under > 0.0
    assert softmax_under < perceptron_under
    assert softmax_over <= 0.05

    # The weighted softmax is still a strong classifier, not an all-COMPLEX fudge.
    softmax_classifier = softmax.to_classifier()
    accuracy = sum(
        1 for e in examples if softmax_classifier.predict_complexity(e.features)[1] == e.tier
    ) / len(examples)
    assert accuracy > 0.9


def test_softmax_lr_bias_and_under_tier_gradient_scale():
    trainer = SoftmaxLogisticRegressionTrainer(
        class_weights={"SIMPLE": 1.0, "MEDIUM": 1.0, "COMPLEX": 3.0},
        under_tier_penalty=2.0,
    )
    examples = [
        Example(features={"s_x": 1.0}, tier="COMPLEX", source="t", source_id="c0"),
        Example(features={"s_x": 1.0}, tier="SIMPLE", source="t", source_id="s0"),
    ]
    rng = random.Random(1)
    trainer.train_epoch(examples, rng)
    # The intercept moved off zero and the bias is serialized next to the weights.
    assert any(abs(value) > 0.0 for value in trainer._bias.values())
    classifier = trainer.to_classifier()
    assert set(classifier._bias) == {"SIMPLE", "MEDIUM", "COMPLEX"}
    assert classifier._kind == "multinomial_lr"


# ── artifact round trip ──


def test_save_classifier_round_trips_softmax_weights_and_bias(tmp_path: Path):
    rng = random.Random(5)
    examples = [
        Example(
            features={
                "s_code": round(rng.random(), 3),
                "s_len": round(rng.random(), 3),
            },
            tier=("SIMPLE", "MEDIUM", "COMPLEX")[index % 3],
            source="t",
            source_id=f"e{index}",
        )
        for index in range(30)
    ]
    trainer = _fit(SoftmaxLogisticRegressionTrainer(), examples, epochs=10)
    classifier = trainer.to_classifier()
    path = tmp_path / "model_online.json"
    save_classifier(classifier, path)

    payload = orjson.loads(path.read_text())
    assert payload["kind"] == "multinomial_lr"
    assert set(payload["bias"]) == {"SIMPLE", "MEDIUM", "COMPLEX"}
    assert set(payload["avg_weights"]) == {"SIMPLE", "MEDIUM", "COMPLEX"}

    loaded = ScriptAgnosticClassifier()
    loaded.load(path)
    assert loaded._kind == "multinomial_lr"
    assert loaded._bias == classifier._bias
    for example in examples[:5]:
        assert loaded.predict_complexity(example.features) == classifier.predict_complexity(
            example.features
        )


# ── train_and_gate integration ──


def _records() -> list[LabelRecord]:
    return [
        LabelRecord(
            source="test",
            source_id=f"c{index}",
            messages=[
                {
                    "role": "user",
                    "content": f"marker{index % 3}token "
                    + ("apple " if index % 3 == 0 else "banana " if index % 3 == 1 else "canary ")
                    * 40,
                }
            ],
            verdict_tier=("SIMPLE", "MEDIUM", "COMPLEX")[index % 3],
        )
        for index in range(90)
    ]


def _stub_ensemble(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the Platt re-read hermetic: the ensemble echoes the trained tier."""

    def fake_classify(messages, features=None, **_):
        text = ""
        for message in messages or []:
            if isinstance(message, dict) and message.get("role") == "user":
                content = message.get("content")
                text = content if isinstance(content, str) else ""
        index = 0 if "marker0" in text else 1 if "marker1" in text else 2
        return SimpleNamespace(
            v2=SimpleNamespace(tier_id=list(Tier)[index], confidence=0.8, signals_text=())
        )

    monkeypatch.setattr("llm_proxy.routing.api.classify", fake_classify)


def test_train_and_gate_softmax_lr_writes_loadable_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _stub_ensemble(monkeypatch)
    out_model = tmp_path / "model_online.json"
    out_cal = tmp_path / "calibration.json"
    report = train_and_gate(
        _records(),
        holdout_fraction=0.25,
        seed=1,
        epochs=8,
        warm_start=False,
        trainer_kind="softmax_lr",
        out_model=out_model,
        out_calibration=out_cal,
    )
    assert report.examples == 90
    assert report.trainer_kind == "softmax_lr"
    assert report.candidate_scores.keys() == {"softmax_lr"}
    assert report.gate_passed is True
    assert report.new_apgr is not None and report.new_apgr > 0.5
    assert report.new_holdout_accuracy is not None and report.new_holdout_accuracy > 0.8
    assert out_model.exists() and out_cal.exists()

    loaded = ScriptAgnosticClassifier()
    loaded.load(out_model)
    assert loaded._trained
    assert loaded._kind == "multinomial_lr"
    assert set(loaded._bias) == {"SIMPLE", "MEDIUM", "COMPLEX"}

    rendered = render_report(report)
    assert "trainer softmax_lr" in rendered
    assert "APGR=" in rendered


def test_train_and_gate_auto_ranks_both_candidates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _stub_ensemble(monkeypatch)
    report = train_and_gate(
        _records(),
        holdout_fraction=0.25,
        seed=2,
        epochs=8,
        trainer_kind="auto",
        out_model=tmp_path / "model_online.json",
    )
    assert set(report.candidate_scores) == {"softmax_lr", "perceptron"}
    assert report.trainer_kind in {"softmax_lr", "perceptron"}
    # The selected candidate is the better of the two on the validation composite.
    best = max(report.candidate_scores, key=lambda kind: report.candidate_scores[kind])
    assert report.trainer_kind == best
    assert report.gate_passed is True


def test_train_and_gate_perceptron_only_path_stays_perceptron(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _stub_ensemble(monkeypatch)
    out_model = tmp_path / "model_online.json"
    report = train_and_gate(
        _records(),
        holdout_fraction=0.25,
        seed=3,
        epochs=8,
        trainer_kind="perceptron",
        out_model=out_model,
    )
    assert report.trainer_kind == "perceptron"
    assert set(report.candidate_scores) == {"perceptron"}
    saved = json.loads(out_model.read_text())
    assert saved["kind"] == "perceptron"
    assert set(saved["avg_weights"]) == {"SIMPLE", "MEDIUM", "COMPLEX"}


def test_train_and_gate_rejects_unknown_trainer_kind():
    with pytest.raises(ValueError):
        train_and_gate(_records(), trainer_kind="boosting")


def test_cmd_train_accepts_trainer_option():
    from llm_proxy.routing.flywheel.__main__ import build_parser

    args = build_parser().parse_args(["train", "--labels", "labels.jsonl"])
    assert args.trainer == "auto"
    args = build_parser().parse_args(
        ["train", "--labels", "labels.jsonl", "--trainer", "softmax_lr"]
    )
    assert args.trainer == "softmax_lr"
    with pytest.raises(SystemExit):
        build_parser().parse_args(["train", "--labels", "labels.jsonl", "--trainer", "nope"])
