"""Train the routing classifier from flywheel labels, and gate the result.

Feature construction is byte-identical to the request path (closed-form ask
or last user message, compacted system prompt, ``_extract_all_features``).
Two trainers compete: an averaged perceptron and an L2-regularized softmax
logistic regression whose probabilities are calibrated by construction. The
best epoch is chosen on a validation slice, the candidate with the higher
APGR-aligned composite score on that slice is selected, and the gate scores
the untouched holdout; the artifact is written only when the new model beats
the shipped one, to the sanctioned hot-swap path (``model_online.json``), never
to the packaged asset. The Platt temperature is re-fit from (raw ensemble
confidence, correct) pairs on the same holdout.
"""

import math
import random
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import orjson

from llm_proxy.routing import classifier as classifier_module
from llm_proxy.routing.classifier import _extract_all_features
from llm_proxy.routing.flywheel.store import LabelRecord
from llm_proxy.routing.learned import ScriptAgnosticClassifier
from llm_proxy.routing.signal_tuning import (
    compact_structural_system_prompt,
    extract_closed_form_ask,
    strip_client_wrapper_blocks,
)
from llm_proxy.routing.signals.structural import (
    _extract_latest_system_message,
)

TIER_ORDER = ("SIMPLE", "MEDIUM", "COMPLEX")
_TIER_INDEX: frozendict[str, int] = frozendict({tier: idx for idx, tier in enumerate(TIER_ORDER)})


def compute_class_weights(examples: list[Example]) -> dict[str, float]:
    """Inverse-frequency weights normalized around 1.0, capped at 5x for stability."""
    counts: dict[str, int] = defaultdict(int)
    for example in examples:
        counts[example.tier] += 1
    present = [c for c in counts.values() if c > 0]
    if not present:
        return {tier: 1.0 for tier in TIER_ORDER}
    mean_count = sum(present) / len(present)
    return {
        tier: min(5.0, mean_count / counts[tier]) if counts[tier] > 0 else 1.0
        for tier in TIER_ORDER
    }


def _last_user_text(messages: list[dict[str, Any]]) -> str:
    """The last user turn's text, empty when there is none."""
    for message in reversed(messages):
        if isinstance(message, dict) and message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, str):
                return content
            parts: list[str] = []
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        parts.append(part["text"])
            return "\n".join(parts)
    return ""


def build_training_features(record: LabelRecord) -> dict[str, float] | None:
    """The exact feature vector the request path would build for this prompt.

    Mirrors ``signals/structural.py::predict``: classification text is the
    detected closed-form ask when present, else the last user message; the
    system prompt is compacted the same way. Returns ``None`` when the record
    has no user text to learn from.
    """
    raw_text = _last_user_text(record.messages)
    # The serving path strips client-injected wrapper scaffolds before the
    # closed-form-ask detection (see ``_extract_last_user_message``); mirror it
    # so a log-sourced record builds the features the deployed model scores.
    stripped = strip_client_wrapper_blocks(raw_text)
    text = (stripped or raw_text).strip()
    if not text:
        return None
    classification_text = extract_closed_form_ask(text) or text
    system_prompt = compact_structural_system_prompt(
        _extract_latest_system_message(record.messages)
    )
    classifier_module._ensure_model_loaded()
    return _extract_all_features(classification_text, system_prompt=system_prompt)


@dataclass
class Example:
    """One training/holdout example: features, label tier, and the messages.

    The messages are kept so the same holdout can be re-read through the full
    ensemble for the Platt re-fit — the ensemble, not the bare classifier, is
    whose confidence the calibration temperature serves.
    """

    features: dict[str, float]
    tier: str
    source: str
    source_id: str
    messages: list[dict[str, Any]] = field(default_factory=list)


def load_examples(records: list[LabelRecord]) -> list[Example]:
    """Labeled examples from records that carry a resolved verdict tier."""
    examples: list[Example] = []
    for record in records:
        if record.verdict_tier not in TIER_ORDER:
            continue
        features = build_training_features(record)
        if features is None:
            continue
        examples.append(
            Example(
                features=features,
                tier=record.verdict_tier,
                source=record.source,
                source_id=record.source_id,
                messages=record.messages,
            )
        )
    return examples


class AveragedPerceptronTrainer:
    """Multiclass cost-sensitive averaged perceptron over sparse float features.

    Supports inverse-frequency class weights, asymmetric under-tier penalty
    (under-tiering hurts answer quality while over-tiering only spends tokens,
    ADR-0018), and light L2 shrinkage to prevent rare char n-grams from
    overfitting small flywheel corpora.
    """

    def __init__(
        self,
        init: ScriptAgnosticClassifier | None = None,
        *,
        under_tier_penalty: float = 1.0,
        class_weights: dict[str, float] | None = None,
        l2_decay: float = 0.0,
    ) -> None:
        tiers = ScriptAgnosticClassifier.TIERS
        if init is not None:
            self._weights = {
                tier: defaultdict(float, init._avg_weights.get(tier, {})) for tier in tiers
            }
        else:
            self._weights = {tier: defaultdict(float) for tier in tiers}
        self._avg_weights = {tier: dict(self._weights[tier]) for tier in tiers}
        self._update_count = 0
        self._under_tier_penalty = max(1.0, float(under_tier_penalty))
        self._class_weights = dict(class_weights) if class_weights else {}
        self._l2_decay = max(0.0, min(0.1, float(l2_decay)))

    def _scores(self, features: dict[str, float]) -> dict[str, float]:
        return {
            tier: sum(value * weights.get(name, 0.0) for name, value in features.items())
            for tier, weights in self._weights.items()
        }

    def _predict(self, features: dict[str, float]) -> str:
        scores = self._scores(features)
        # When under-tiering is penalized asymmetrically, break exact ties
        # conservatively toward the higher tier; otherwise tie-break lower.
        order = tuple(reversed(TIER_ORDER)) if self._under_tier_penalty > 1.0 else TIER_ORDER
        best = order[0]
        best_score = scores[best]
        for tier in order[1:]:
            if scores[tier] > best_score:
                best, best_score = tier, scores[tier]
        return best

    def _mistake_scale(self, target: str, predicted: str) -> float:
        scale = float(self._class_weights.get(target, 1.0))
        if _TIER_INDEX.get(predicted, 0) < _TIER_INDEX.get(target, 0):
            scale *= self._under_tier_penalty
        return scale

    def _apply_update(self, features: dict[str, float], target: str, predicted: str) -> None:
        self._update_count += 1
        denominator = float(self._update_count)
        step = self._mistake_scale(target, predicted)
        shrink = 1.0 - self._l2_decay if self._l2_decay > 0.0 else 1.0
        for tier in TIER_ORDER:
            weights = self._weights[tier]
            delta_sign = 0.0
            if tier == target:
                delta_sign = step
            elif tier == predicted:
                delta_sign = -step
            average = self._avg_weights[tier]
            for name, value in features.items():
                if shrink < 1.0 and name in weights:
                    weights[name] *= shrink
                if delta_sign:
                    weights[name] += delta_sign * value
                # Running mean of the post-update weights, touched coordinates
                # only; a coordinate's first touch starts the mean at its
                # current weight (there is no earlier state to average over).
                if name in average:
                    average[name] += (weights[name] - average[name]) / denominator
                else:
                    average[name] = weights[name]

    def train_epoch(self, examples: list[Example], rng: random.Random) -> float:
        """One pass; returns the training-set accuracy for the pass."""
        shuffled = list(examples)
        rng.shuffle(shuffled)
        mistakes = 0
        for example in shuffled:
            predicted = self._predict(example.features)
            if predicted != example.tier:
                self._apply_update(example.features, example.tier, predicted)
                mistakes += 1
        return 1.0 - mistakes / max(1, len(shuffled))

    def snapshot(self) -> AveragedPerceptronTrainer:
        """Copy of the current training state, for best-epoch selection."""
        copy = AveragedPerceptronTrainer(
            init=None,
            under_tier_penalty=self._under_tier_penalty,
            class_weights=self._class_weights,
            l2_decay=self._l2_decay,
        )
        copy._weights = {
            tier: defaultdict(float, dict(self._weights[tier]))
            for tier in ScriptAgnosticClassifier.TIERS
        }
        copy._avg_weights = {
            tier: defaultdict(float, dict(self._avg_weights[tier]))
            for tier in ScriptAgnosticClassifier.TIERS
        }
        copy._update_count = self._update_count
        return copy

    def to_classifier(self, use_ngrams: bool = True) -> ScriptAgnosticClassifier:
        """Export the trained state in the ``model.json`` layout."""
        trained = ScriptAgnosticClassifier(use_ngrams=use_ngrams)
        trained._avg_weights = {
            tier: defaultdict(float, dict(self._avg_weights[tier]))
            for tier in ScriptAgnosticClassifier.TIERS
        }
        trained._weights = {
            tier: defaultdict(float, dict(self._weights[tier]))
            for tier in ScriptAgnosticClassifier.TIERS
        }
        trained._update_count = max(1, self._update_count)
        trained._trained = True
        return trained


def _softmax(logits: dict[str, float]) -> dict[str, float]:
    peak = max(logits.values())
    exp_scores = {
        tier: math.exp(max(-50.0, min(50.0, value - peak))) for tier, value in logits.items()
    }
    total = sum(exp_scores.values()) or 1.0
    return {tier: value / total for tier, value in exp_scores.items()}


class SoftmaxLogisticRegressionTrainer:
    """L2-regularized multinomial logistic regression over sparse float features.

    Mini-batch Adam on the active sparse coordinates of a label-smoothed
    softmax cross-entropy loss. Class weights and an asymmetric under-tier
    multiplier scale each example's gradient (under-tiering costs answer
    quality while over-tiering only spends tokens, ADR-0018); L2 shrinks the
    n-gram weights; label smoothing plus L2 keep the logits from saturating on
    small flywheel corpora so the softmax probabilities stay calibrated.
    """

    _BETA1 = 0.9
    _BETA2 = 0.999
    _ADAM_EPS = 1e-8

    def __init__(
        self,
        *,
        class_weights: dict[str, float] | None = None,
        under_tier_penalty: float = 1.5,
        reg_lambda: float = 0.05,
        label_smoothing: float = 0.05,
        learning_rate: float = 0.05,
        max_grad_norm: float = 5.0,
        batch_size: int = 32,
        seed: int = 20261014,
    ) -> None:
        self._weights: dict[str, defaultdict[str, float]] = {
            tier: defaultdict(float) for tier in TIER_ORDER
        }
        self._bias: dict[str, float] = {tier: 0.0 for tier in TIER_ORDER}
        self._m: dict[str, defaultdict[str, float]] = {
            tier: defaultdict(float) for tier in TIER_ORDER
        }
        self._v: dict[str, defaultdict[str, float]] = {
            tier: defaultdict(float) for tier in TIER_ORDER
        }
        self._mb: dict[str, float] = {tier: 0.0 for tier in TIER_ORDER}
        self._vb: dict[str, float] = {tier: 0.0 for tier in TIER_ORDER}
        self._step = 0
        self._class_weights = dict(class_weights) if class_weights else {}
        self._under_tier_penalty = max(0.0, float(under_tier_penalty))
        self._reg_lambda = max(0.0, float(reg_lambda))
        self._label_smoothing = max(0.0, min(0.5, float(label_smoothing)))
        self._learning_rate = float(learning_rate)
        self._max_grad_norm = float(max_grad_norm)
        self._batch_size = max(1, int(batch_size))
        self._seed = seed
        self._rng = random.Random(seed)

    def _logits(self, features: dict[str, float]) -> dict[str, float]:
        logits: dict[str, float] = {}
        for tier in TIER_ORDER:
            weights = self._weights[tier]
            total = self._bias[tier]
            for name, value in features.items():
                total += value * weights.get(name, 0.0)
            logits[tier] = total
        return logits

    def _probabilities(self, features: dict[str, float]) -> dict[str, float]:
        return _softmax(self._logits(features))

    def _predict(self, features: dict[str, float]) -> str:
        probs = self._probabilities(features)
        best = TIER_ORDER[0]
        best_prob = probs[best]
        for tier in TIER_ORDER[1:]:
            if probs[tier] > best_prob:
                best, best_prob = tier, probs[tier]
        return best

    def _train_batch(self, batch: list[Example]) -> int:
        grad: dict[str, defaultdict[str, float]] = {tier: defaultdict(float) for tier in TIER_ORDER}
        grad_bias = {tier: 0.0 for tier in TIER_ORDER}
        correct = 0
        other_target = self._label_smoothing / (len(TIER_ORDER) - 1)
        for example in batch:
            logits = self._logits(example.features)
            probs = _softmax(logits)
            predicted = max(TIER_ORDER, key=lambda tier: probs[tier])
            target = example.tier
            if predicted == target:
                correct += 1
            target_idx = _TIER_INDEX.get(target, 1)
            predicted_idx = _TIER_INDEX.get(predicted, 0)
            scale = float(self._class_weights.get(target, 1.0))
            if predicted_idx < target_idx:
                scale *= 1.0 + self._under_tier_penalty * (target_idx - predicted_idx)
            residuals: dict[str, float] = {}
            for tier in TIER_ORDER:
                wanted = (1.0 - self._label_smoothing) if tier == target else other_target
                residuals[tier] = scale * (probs[tier] - wanted)
            # ||dL/dw|| = ||x|| * ||residual|| for the feature part, so one pass
            # over the example bounds the whole sparse gradient.
            norm_x = math.sqrt(sum(value * value for value in example.features.values()))
            norm_residual = math.sqrt(sum(value * value for value in residuals.values()))
            gradient_norm = norm_x * norm_residual
            clip = (
                self._max_grad_norm / gradient_norm
                if self._max_grad_norm > 0.0 and gradient_norm > self._max_grad_norm
                else 1.0
            )
            for tier in TIER_ORDER:
                residual = residuals[tier] * clip
                grad_bias[tier] += residual
                tier_grad = grad[tier]
                for name, value in example.features.items():
                    tier_grad[name] += residual * value
        self._apply_gradients(grad, grad_bias, float(len(batch)))
        return correct

    def _apply_gradients(
        self,
        grad: dict[str, defaultdict[str, float]],
        grad_bias: dict[str, float],
        count: float,
    ) -> None:
        self._step += 1
        correction1 = 1.0 - self._BETA1**self._step
        correction2 = 1.0 - self._BETA2**self._step
        rate = self._learning_rate
        for tier in TIER_ORDER:
            weights = self._weights[tier]
            first_moment = self._m[tier]
            second_moment = self._v[tier]
            bias_grad = grad_bias[tier] / count
            self._mb[tier] = self._BETA1 * self._mb[tier] + (1.0 - self._BETA1) * bias_grad
            self._vb[tier] = self._BETA2 * self._vb[tier] + (1.0 - self._BETA2) * bias_grad**2
            bias_m_hat = self._mb[tier] / correction1
            bias_v_hat = self._vb[tier] / correction2
            self._bias[tier] -= rate * bias_m_hat / (math.sqrt(bias_v_hat) + self._ADAM_EPS)
            for name, total in grad[tier].items():
                # Lazy L2: an epoch touches every active feature, so the decay
                # term only has to ride along with the coordinates in the batch.
                value = total / count + self._reg_lambda * weights.get(name, 0.0)
                first_moment[name] = self._BETA1 * first_moment[name] + (1.0 - self._BETA1) * value
                second_moment[name] = (
                    self._BETA2 * second_moment[name] + (1.0 - self._BETA2) * value * value
                )
                m_hat = first_moment[name] / correction1
                v_hat = second_moment[name] / correction2
                weights[name] -= rate * m_hat / (math.sqrt(v_hat) + self._ADAM_EPS)

    def train_epoch(self, examples: list[Example], rng: random.Random) -> float:
        """One pass; returns the training-set accuracy for the pass."""
        if not examples:
            return 1.0
        order = list(examples)
        rng.shuffle(order)
        correct = 0
        for start in range(0, len(order), self._batch_size):
            correct += self._train_batch(order[start : start + self._batch_size])
        return correct / len(order)

    def snapshot(self) -> SoftmaxLogisticRegressionTrainer:
        """Copy of the current training state, for best-epoch selection."""
        copy = SoftmaxLogisticRegressionTrainer(
            class_weights=self._class_weights,
            under_tier_penalty=self._under_tier_penalty,
            reg_lambda=self._reg_lambda,
            label_smoothing=self._label_smoothing,
            learning_rate=self._learning_rate,
            max_grad_norm=self._max_grad_norm,
            batch_size=self._batch_size,
            seed=self._seed,
        )
        copy._weights = {tier: defaultdict(float, dict(self._weights[tier])) for tier in TIER_ORDER}
        copy._bias = dict(self._bias)
        copy._m = {tier: defaultdict(float, dict(self._m[tier])) for tier in TIER_ORDER}
        copy._v = {tier: defaultdict(float, dict(self._v[tier])) for tier in TIER_ORDER}
        copy._mb = dict(self._mb)
        copy._vb = dict(self._vb)
        copy._step = self._step
        return copy

    def to_classifier(self, use_ngrams: bool = True) -> ScriptAgnosticClassifier:
        """Export the trained weights as a ``multinomial_lr`` classifier."""
        trained = ScriptAgnosticClassifier(use_ngrams=use_ngrams)
        weights = {
            tier: {
                name: float(value) for name, value in self._weights[tier].items() if value != 0.0
            }
            for tier in ScriptAgnosticClassifier.TIERS
        }
        bias = {tier: float(self._bias[tier]) for tier in ScriptAgnosticClassifier.TIERS}
        update_count = max(1, self._step)
        trained.set_dense_weights(
            weights, kind="multinomial_lr", update_count=update_count, bias=bias
        )
        return trained


def save_classifier(classifier: ScriptAgnosticClassifier, path: Path) -> None:
    """Write the ``model.json`` layout (same keys the loader reads)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(orjson.dumps(classifier.to_payload()).decode("utf-8"), encoding="utf-8")


def load_shipped_classifier() -> ScriptAgnosticClassifier | None:
    """The packaged model, for baseline comparison and warm starts."""
    shipped = ScriptAgnosticClassifier()
    path = classifier_module.asset_path("model.json")
    if not path.exists():
        return None
    shipped.load(path)
    return shipped


def predict_with(classifier: ScriptAgnosticClassifier, features: dict[str, float]) -> str:
    _, tier, _ = classifier.predict_complexity(features)
    return tier


@dataclass
class TrainReport:
    examples: int = 0
    train_size: int = 0
    validation_size: int = 0
    holdout_size: int = 0
    per_epoch_validation: list[float] = field(default_factory=list)
    best_epoch: int = 0
    new_holdout_accuracy: float | None = None
    shipped_holdout_accuracy: float | None = None
    new_under_tier_rate: float | None = None
    new_over_tier_rate: float | None = None
    new_apgr: float | None = None
    shipped_under_tier_rate: float | None = None
    shipped_over_tier_rate: float | None = None
    shipped_apgr: float | None = None
    trainer_kind: str | None = None
    candidate_scores: dict[str, float] = field(default_factory=dict)
    new_holdout_by_tier: dict[str, float] = field(default_factory=dict)
    shipped_holdout_by_tier: dict[str, float] = field(default_factory=dict)
    new_confusion: dict[str, dict[str, int]] = field(default_factory=dict)
    label_source_counts: dict[str, int] = field(default_factory=dict)
    label_verdict_counts: dict[str, int] = field(default_factory=dict)
    platt_temperature_new: float | None = None
    platt_temperature_shipped: float | None = None
    no_baseline: bool = False
    support_gate_failed: bool = False
    gate_passed: bool = False
    model_written: str | None = None
    calibration_written: str | None = None


def _holdout_accuracy(
    classifier: ScriptAgnosticClassifier, examples: list[Example]
) -> tuple[float, dict[str, float], dict[str, dict[str, int]]]:
    correct = 0
    per_tier_total: dict[str, int] = defaultdict(int)
    per_tier_correct: dict[str, int] = defaultdict(int)
    confusion: dict[str, dict[str, int]] = {tier: {} for tier in TIER_ORDER}
    for example in examples:
        predicted = predict_with(classifier, example.features)
        per_tier_total[example.tier] += 1
        confusion[example.tier][predicted] = confusion[example.tier].get(predicted, 0) + 1
        if predicted == example.tier:
            correct += 1
            per_tier_correct[example.tier] += 1
    accuracy = correct / max(1, len(examples))
    by_tier = {
        tier: (per_tier_correct[tier] / per_tier_total[tier]) if per_tier_total[tier] else 0.0
        for tier in TIER_ORDER
    }
    return accuracy, by_tier, confusion


def _platt_pairs(
    examples: list[Example],
    classifier: ScriptAgnosticClassifier,
) -> list[dict[str, Any]]:
    """(raw ensemble confidence, correct) pairs with *classifier* installed.

    The ensemble's raw confidence is read through ``api.classify`` with the
    process-local calibrator swapped for the identity, and Signal B runs the
    given classifier — that is the (confidence, correctness) distribution the
    re-fitted temperature must serve.
    """
    import llm_proxy.routing.api as routing_api
    from llm_proxy.routing.decision.calibration import PlattCalibrator

    saved_classifier = classifier_module._model
    saved_load_flag = classifier_module._model_load_attempted
    saved_calibrator = routing_api._calibrator
    classifier_module._model = classifier
    classifier_module._model_load_attempted = True
    routing_api._calibrator = PlattCalibrator(temperature=1.0)
    pairs: list[dict[str, Any]] = []
    try:
        for example in examples:
            # Re-read the same messages through the ensemble; the training
            # features came from these messages, so the read is consistent by
            # construction.
            result = routing_api.classify(example.messages)
            # The v2 ensemble scores four tiers; both upper bands collapse to
            # COMPLEX in the three-tier label space (see label.py).
            tier = {0: "SIMPLE", 1: "MEDIUM", 2: "COMPLEX", 3: "COMPLEX"}.get(result.v2.tier_id)
            pairs.append(
                {
                    "confidence": result.v2.confidence,
                    "correct": tier == example.tier,
                }
            )
    finally:
        classifier_module._model = saved_classifier
        classifier_module._model_load_attempted = saved_load_flag
        routing_api._calibrator = saved_calibrator
    return pairs


def _error_rates(confusion: dict[str, dict[str, int]]) -> tuple[float, float]:
    """Return ``(under_tier_rate, over_tier_rate)`` from a confusion matrix."""
    total = 0
    under = 0
    over = 0
    for actual, preds in confusion.items():
        actual_idx = _TIER_INDEX.get(actual, 0)
        for predicted, count in preds.items():
            total += count
            pred_idx = _TIER_INDEX.get(predicted, 0)
            if pred_idx < actual_idx:
                under += count
            elif pred_idx > actual_idx:
                over += count
    denom = max(1, total)
    return under / denom, over / denom


def _apgr_score(examples: list[Example], classifier: ScriptAgnosticClassifier) -> float | None:
    """APGR of the classifier's complexity gate over ``examples``.

    Reuses the eval rig's cost-quality curve (``cost_quality_summary``) over the
    same binary strong/weak collapse, so the flywheel's candidate ranking and
    the offline rig read the same number off the same machinery. Returns
    ``None`` when the slice has no tier variety (there is no gap to recover).
    """
    if not examples:
        return None
    from llm_proxy.routing.eval.harness import CaseResult, EvalCase, cost_quality_summary
    from llm_proxy.routing.types import Tier

    results: list[CaseResult] = []
    for example in examples:
        complexity, predicted, confidence = classifier.predict_complexity(example.features)
        results.append(
            CaseResult(
                case=EvalCase(
                    id=example.source_id,
                    subset="flywheel",
                    messages=example.messages,
                    expected_tier=Tier(example.tier),
                ),
                repeat=0,
                ensemble_tier=Tier(predicted),
                ensemble_complexity=complexity,
                ensemble_confidence=confidence,
            )
        )
    summary = cost_quality_summary(results)
    if summary is None:
        return None
    apgr = summary.get("apgr")
    return float(apgr) if apgr is not None else None


def _candidate_score(
    examples: list[Example], classifier: ScriptAgnosticClassifier
) -> tuple[float, float, float, float | None]:
    """Composite validation score: APGR minus the asymmetric error rates.

    Under-tiering loses answer quality while over-tiering only spends tokens,
    so the under-tier weight is heavier (ADR-0018). APGR falls back to match
    rate when the slice has no tier variety.
    """
    accuracy, _, confusion = _holdout_accuracy(classifier, examples)
    under_rate, over_rate = _error_rates(confusion)
    apgr = _apgr_score(examples, classifier)
    base = apgr if apgr is not None else accuracy
    composite = base - 0.5 * under_rate - 0.3 * over_rate
    return composite, accuracy, under_rate, apgr


_TRAINER_KINDS: frozendict[str, tuple[str, ...]] = frozendict(
    {
        "auto": ("softmax_lr", "perceptron"),
        "softmax_lr": ("softmax_lr",),
        "softmax": ("softmax_lr",),
        "logistic_regression": ("softmax_lr",),
        "perceptron": ("perceptron",),
        "averaged_perceptron": ("perceptron",),
    }
)


def _resolve_trainer_kinds(trainer_kind: str) -> tuple[str, ...]:
    key = (trainer_kind or "auto").strip().lower()
    if key not in _TRAINER_KINDS:
        known = ", ".join(sorted(_TRAINER_KINDS))
        raise ValueError(f"Unknown trainer kind {trainer_kind!r} (known: {known})")
    return _TRAINER_KINDS[key]


def _build_trainer(
    kind: str,
    init: ScriptAgnosticClassifier | None,
    class_weights: dict[str, float] | None,
    under_tier_penalty: float,
    l2_decay: float,
    softmax_l2: float,
) -> AveragedPerceptronTrainer | SoftmaxLogisticRegressionTrainer:
    if kind == "softmax_lr":
        return SoftmaxLogisticRegressionTrainer(
            class_weights=class_weights,
            under_tier_penalty=under_tier_penalty,
            reg_lambda=softmax_l2,
        )
    return AveragedPerceptronTrainer(
        init=init,
        under_tier_penalty=under_tier_penalty,
        class_weights=class_weights,
        l2_decay=l2_decay,
    )


def _fit_best_epoch(
    trainer: AveragedPerceptronTrainer | SoftmaxLogisticRegressionTrainer,
    train: list[Example],
    validation: list[Example],
    rng: random.Random,
    epochs: int,
) -> tuple[Any, list[float], int]:
    """Train ``epochs`` passes; keep the epoch with the best validation accuracy."""
    best_accuracy, best_trainer, best_epoch = -1.0, trainer, 0
    trace: list[float] = []
    for epoch in range(1, epochs + 1):
        trainer.train_epoch(train, rng)
        accuracy, _, _ = _holdout_accuracy(trainer.to_classifier(), validation)
        trace.append(round(accuracy, 4))
        if accuracy > best_accuracy:
            best_epoch = epoch
            best_accuracy, best_trainer = accuracy, trainer.snapshot()
    return best_trainer, trace, best_epoch


def train_and_gate(
    records: list[LabelRecord],
    *,
    holdout_fraction: float = 0.2,
    seed: int = 20261014,
    epochs: int = 15,
    warm_start: bool = False,
    under_tier_penalty: float = 2.0,
    class_balanced: bool = True,
    l2_decay: float = 0.001,
    softmax_l2: float = 0.05,
    trainer_kind: str = "auto",
    min_tier_support: int = 0,
    out_model: Path | None = None,
    out_calibration: Path | None = None,
) -> TrainReport:
    """Train on the labeled records, evaluate, and gate the artifact write.

    ``trainer_kind`` selects the candidate set: ``"auto"`` trains both the
    softmax logistic regression and the averaged perceptron and keeps whichever
    scores higher on the APGR-aligned composite over the validation slice;
    ``"softmax_lr"`` or ``"perceptron"`` trains that trainer alone.
    """
    report = TrainReport()
    all_examples = load_examples(records)
    report.examples = len(all_examples)
    verdict_counts: dict[str, int] = defaultdict(int)
    source_counts: dict[str, int] = defaultdict(int)
    for record in records:
        verdict_counts[record.verdict_tier or "abstain"] += 1
        source_counts[record.source] += 1
    report.label_verdict_counts = dict(verdict_counts)
    report.label_source_counts = dict(source_counts)
    if len(all_examples) < 40:
        return report  # too little to split meaningfully; report and stop

    examples = list(all_examples)
    rng = random.Random(seed)
    rng.shuffle(examples)
    holdout_size = max(10, int(len(examples) * holdout_fraction))
    holdout, train_pool = examples[:holdout_size], examples[holdout_size:]
    # The best epoch is chosen on a validation slice carved from the training
    # pool; the gate then scores the untouched holdout. Argmaxing ``epochs``
    # holdout evaluations and gating on the same rows would bias the new
    # model's accuracy upward and could install an overfit-to-holdout model.
    validation_size = min(max(5, int(len(train_pool) * 0.2)), len(train_pool) // 2)
    validation, train = train_pool[:validation_size], train_pool[validation_size:]
    report.train_size, report.validation_size = len(train), len(validation)
    report.holdout_size = len(holdout)

    init = load_shipped_classifier() if warm_start else None
    weights = compute_class_weights(train) if class_balanced else None
    kinds = _resolve_trainer_kinds(trainer_kind)
    fitted: dict[str, Any] = {}
    traces: dict[str, list[float]] = {}
    best_epochs: dict[str, int] = {}
    scores: dict[str, float] = {}
    for kind in kinds:
        trainer = _build_trainer(kind, init, weights, under_tier_penalty, l2_decay, softmax_l2)
        best_trainer, trace, best_epoch = _fit_best_epoch(trainer, train, validation, rng, epochs)
        classifier = best_trainer.to_classifier()
        fitted[kind] = classifier
        traces[kind] = trace
        best_epochs[kind] = best_epoch
        composite, _, _, _ = _candidate_score(validation, classifier)
        scores[kind] = round(composite, 4)
    # Ties keep the earlier candidate (softmax_lr), which is the calibrated one.
    selected_kind = max(kinds, key=lambda kind: scores[kind])
    new_classifier = fitted[selected_kind]
    report.trainer_kind = selected_kind
    report.per_epoch_validation = traces[selected_kind]
    report.best_epoch = best_epochs[selected_kind]
    report.candidate_scores = scores

    new_accuracy, new_by_tier, new_confusion = _holdout_accuracy(new_classifier, holdout)
    under_rate, over_rate = _error_rates(new_confusion)
    shipped = load_shipped_classifier()
    shipped_accuracy, shipped_by_tier = None, {}
    shipped_under_rate: float | None = None
    shipped_over_rate: float | None = None
    shipped_apgr: float | None = None
    if shipped is not None:
        shipped_accuracy, shipped_by_tier, shipped_confusion = _holdout_accuracy(shipped, holdout)
        shipped_under_rate, shipped_over_rate = _error_rates(shipped_confusion)
        shipped_apgr = _apgr_score(holdout, shipped)
    report.new_holdout_accuracy = new_accuracy
    report.new_under_tier_rate = round(under_rate, 4)
    report.new_over_tier_rate = round(over_rate, 4)
    report.new_apgr = _apgr_score(holdout, new_classifier)
    report.new_holdout_by_tier = {k: round(v, 4) for k, v in new_by_tier.items()}
    report.new_confusion = new_confusion
    report.shipped_holdout_accuracy = shipped_accuracy
    report.shipped_under_tier_rate = (
        round(shipped_under_rate, 4) if shipped_under_rate is not None else None
    )
    report.shipped_over_tier_rate = (
        round(shipped_over_rate, 4) if shipped_over_rate is not None else None
    )
    report.shipped_apgr = shipped_apgr
    report.shipped_holdout_by_tier = {k: round(v, 4) for k, v in shipped_by_tier.items()}

    # Platt re-fit on the same holdout, for the new model and (diagnostically)
    # for the shipped one.
    from llm_proxy.routing.decision.calibration import (
        PlattCalibrator,
        fit_platt_from_evals,
        save_calibrator,
    )

    new_pairs = _platt_pairs(holdout, new_classifier)
    temperature_new = fit_platt_from_evals(new_pairs).temperature
    report.platt_temperature_new = temperature_new
    if shipped is not None:
        shipped_pairs = _platt_pairs(holdout, shipped)
        report.platt_temperature_shipped = fit_platt_from_evals(shipped_pairs).temperature

    report.no_baseline = shipped_accuracy is None
    if min_tier_support > 0:
        tier_totals = {tier: verdict_counts.get(tier, 0) for tier in TIER_ORDER}
        report.support_gate_failed = any(count < min_tier_support for count in tier_totals.values())
    accuracy_passed = shipped_accuracy is None or new_accuracy > shipped_accuracy
    report.gate_passed = accuracy_passed and not report.support_gate_failed
    if report.gate_passed and out_model is not None:
        save_classifier(new_classifier, out_model)
        report.model_written = str(out_model)
    if report.gate_passed and out_calibration is not None and temperature_new:
        out_calibration.parent.mkdir(parents=True, exist_ok=True)
        save_calibrator(PlattCalibrator(temperature=temperature_new), out_calibration)
        report.calibration_written = str(out_calibration)
    return report


def render_report(report: TrainReport) -> str:
    lines = ["# Flywheel training report", ""]
    lines.append(f"- Labeled records: {report.examples} usable ({report.label_verdict_counts})")
    lines.append(f"- Sources: {report.label_source_counts}")
    lines.append(
        f"- Train/validation/holdout: {report.train_size}/"
        f"{report.validation_size}/{report.holdout_size}"
    )
    lines.append(
        f"- Validation accuracy per epoch (best epoch {report.best_epoch}, "
        f"trainer {report.trainer_kind or 'n/a'}): {report.per_epoch_validation}"
    )
    if report.candidate_scores:
        lines.append(f"- Candidate composite scores (validation): {report.candidate_scores}")
    lines.append(
        f"- NEW holdout accuracy: {_fmt(report.new_holdout_accuracy)} "
        f"(by tier: {report.new_holdout_by_tier}, "
        f"under={_fmt(report.new_under_tier_rate)}, over={_fmt(report.new_over_tier_rate)}, "
        f"APGR={_apgr_repr(report.new_apgr)})"
    )
    lines.append(
        f"- SHIPPED holdout accuracy: {_fmt(report.shipped_holdout_accuracy)} "
        f"(by tier: {report.shipped_holdout_by_tier}, "
        f"under={_fmt(report.shipped_under_tier_rate)}, "
        f"over={_fmt(report.shipped_over_tier_rate)}, "
        f"APGR={_apgr_repr(report.shipped_apgr)})"
    )
    lines.append(f"- Confusion (new): {report.new_confusion}")
    lines.append(
        f"- Platt temperature new/shipped: {report.platt_temperature_new} / "
        f"{report.platt_temperature_shipped}"
    )
    if report.no_baseline:
        lines.append("- No shipped baseline found: the gate passes without a comparison")
    if report.support_gate_failed:
        lines.append("- Support gate FAILED: at least one tier is below min_tier_support")
    lines.append(
        "- Gate: "
        + ("PASSED — artifact written" if report.gate_passed else "NOT PASSED — nothing written")
    )
    if report.model_written:
        lines.append(f"- Model: {report.model_written}")
    if report.calibration_written:
        lines.append(f"- Calibration suggestion: {report.calibration_written}")
    return "\n".join(lines)


def _fmt(value: float | None) -> str:
    return f"{value:.2%}" if value is not None else "n/a"


def _apgr_repr(value: float | None) -> str:
    return f"{value:.4f}" if value is not None else "n/a"


__all__ = [
    "AveragedPerceptronTrainer",
    "Example",
    "SoftmaxLogisticRegressionTrainer",
    "TrainReport",
    "build_training_features",
    "compute_class_weights",
    "load_examples",
    "render_report",
    "save_classifier",
    "train_and_gate",
]
