"""Counterfactual policy evaluation from bandit (selected-action-only) logs.

Pure estimators over a sequence of :class:`LoggedDecision` records — IPS,
self-normalized IPS (SNIPS), doubly robust (DR) and the direct method (DM) —
so a target policy can be evaluated without ever having logged its actions.
No randomness, no I/O: callers supply logs and a target action per record.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

#: A target action is either a per-record sequence or a callable over the record.
TargetActions = Sequence[str] | Callable[[Any], str]


@dataclass(frozen=True)
class LoggedDecision:
    """One logged arm pull: chosen action, its propensity, reward and q-hats."""

    chosen: str
    propensity: float
    reward: float
    #: Per-arm baseline predictions ``q_hat(context, action)`` used by DR/DM.
    predicted_rewards: Mapping[str, float] = field(default_factory=dict)


def _get(record: Any, name: str, index: int) -> Any:
    if isinstance(record, Mapping):
        if name not in record:
            raise ValueError(f"record {index}: missing field {name!r}")
        return record[name]
    if not hasattr(record, name):
        raise ValueError(f"record {index}: missing field {name!r}")
    return getattr(record, name)


def _finite_number(value: Any, name: str, index: int) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"record {index}: {name} must be numeric, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"record {index}: {name} must be finite, got {value!r}")
    return number


def _normalize(
    records: Sequence[Any],
) -> list[tuple[str, float, float, Mapping[str, Any]]]:
    if not records:
        raise ValueError("records must not be empty")
    normalized: list[tuple[str, float, float, Mapping[str, Any]]] = []
    for index, record in enumerate(records):
        chosen = _get(record, "chosen", index)
        if not isinstance(chosen, str) or not chosen:
            raise ValueError(f"record {index}: chosen must be a non-empty string")
        propensity = _finite_number(_get(record, "propensity", index), "propensity", index)
        if not (0.0 < propensity <= 1.0):
            raise ValueError(f"record {index}: propensity must be in (0, 1], got {propensity!r}")
        reward = _finite_number(_get(record, "reward", index), "reward", index)
        predicted = _get(record, "predicted_rewards", index)
        if not isinstance(predicted, Mapping):
            raise ValueError(f"record {index}: predicted_rewards must be a mapping")
        normalized.append((chosen, propensity, reward, predicted))
    return normalized


def _resolve_targets(records: Sequence[Any], target_actions: TargetActions) -> list[str]:
    raw_targets: list[Any]
    if callable(target_actions):
        raw_targets = [target_actions(record) for record in records]
    else:
        if isinstance(target_actions, str):
            raise ValueError("target_actions must be a sequence of actions, not a string")
        raw_targets = list(target_actions)
    if len(raw_targets) != len(records):
        raise ValueError(
            f"target_actions length {len(raw_targets)} does not match records length {len(records)}"
        )
    targets: list[str] = []
    for index, action in enumerate(raw_targets):
        if not isinstance(action, str) or not action:
            raise ValueError(f"target action {index} must be a non-empty string")
        targets.append(action)
    return targets


def _validate_weight_clip(weight_clip: float | None) -> float | None:
    if weight_clip is None:
        return None
    if isinstance(weight_clip, bool) or not isinstance(weight_clip, int | float):
        raise ValueError(f"weight_clip must be numeric, got {weight_clip!r}")
    value = float(weight_clip)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"weight_clip must be finite and positive, got {weight_clip!r}")
    return value


def _weights(
    normalized: Sequence[tuple[str, float, float, Mapping[str, Any]]],
    targets: Sequence[str],
    weight_clip: float | None,
) -> list[float]:
    weights: list[float] = []
    for (chosen, propensity, _, _), target in zip(normalized, targets, strict=True):
        if chosen != target:
            weights.append(0.0)
            continue
        weight = 1.0 / propensity
        if weight_clip is not None:
            weight = min(weight, weight_clip)
        weights.append(weight)
    return weights


def _q_hat(
    predicted: Mapping[str, Any],
    action: str,
    *,
    index: int,
) -> float:
    if action not in predicted:
        raise ValueError(f"record {index}: predicted_rewards has no entry for {action!r}")
    return _finite_number(predicted[action], f"predicted_rewards[{action!r}]", index)


def inverse_propensity_score(
    records: Sequence[Any],
    target_actions: TargetActions,
    *,
    weight_clip: float | None = None,
) -> float:
    """Standard IPS: ``mean(1[a_logged == a_target] * reward / propensity)``.

    ``weight_clip`` caps the importance weight ``w = 1 / p`` (never the reward).
    """
    normalized = _normalize(records)
    targets = _resolve_targets(records, target_actions)
    clip = _validate_weight_clip(weight_clip)
    weights = _weights(normalized, targets, clip)
    return math.fsum(
        weight * reward for weight, (_, _, reward, _) in zip(weights, normalized, strict=True)
    ) / len(normalized)


def self_normalized_ips(
    records: Sequence[Any],
    target_actions: TargetActions,
    *,
    weight_clip: float | None = None,
) -> float | None:
    """SNIPS: ``sum(w_i r_i) / sum(w_i)`` over matching rows.

    Returns ``None`` when no sampled row matches the target action (total
    importance weight is zero), since the ratio is undefined.
    """
    normalized = _normalize(records)
    targets = _resolve_targets(records, target_actions)
    clip = _validate_weight_clip(weight_clip)
    weights = _weights(normalized, targets, clip)
    total_weight = math.fsum(weights)
    if total_weight <= 0.0:
        return None
    numerator = math.fsum(
        weight * reward for weight, (_, _, reward, _) in zip(weights, normalized, strict=True)
    )
    return numerator / total_weight


def doubly_robust(
    records: Sequence[Any],
    target_actions: TargetActions,
    *,
    weight_clip: float | None = None,
) -> float:
    """DR estimator: ``mean(q_hat(target) + w * (reward - q_hat(logged)))``.

    ``w = 1[a_logged == a_target] / propensity`` (optionally clipped). Both the
    target and the logged action must have an entry in ``predicted_rewards``.
    """
    normalized = _normalize(records)
    targets = _resolve_targets(records, target_actions)
    clip = _validate_weight_clip(weight_clip)
    weights = _weights(normalized, targets, clip)
    terms: list[float] = []
    for index, ((chosen, _, reward, predicted), target, weight) in enumerate(
        zip(normalized, targets, weights, strict=True)
    ):
        target_q = _q_hat(predicted, target, index=index)
        logged_q = _q_hat(predicted, chosen, index=index)
        terms.append(target_q + weight * (reward - logged_q))
    return math.fsum(terms) / len(normalized)


def direct_method(records: Sequence[Any], target_actions: TargetActions) -> float:
    """DM baseline: ``mean(q_hat(target))`` from ``predicted_rewards``."""
    normalized = _normalize(records)
    targets = _resolve_targets(records, target_actions)
    terms = [
        _q_hat(predicted, target, index=index)
        for index, ((_, _, _, predicted), target) in enumerate(
            zip(normalized, targets, strict=True)
        )
    ]
    return math.fsum(terms) / len(normalized)


def observed_mean_reward(records: Sequence[Any]) -> float:
    """Mean reward actually logged under the behavior policy."""
    normalized = _normalize(records)
    return math.fsum(reward for _, _, reward, _ in normalized) / len(normalized)


def evaluate_estimators(
    records: Sequence[Any],
    target_actions: TargetActions,
    *,
    weight_clip: float | None = None,
) -> dict[str, Any]:
    """All estimators plus the raw logged mean, for reports and the CLI."""
    normalized = _normalize(records)
    targets = _resolve_targets(records, target_actions)
    clip = _validate_weight_clip(weight_clip)
    weights = _weights(normalized, targets, clip)
    n = len(normalized)
    weighted_rewards = math.fsum(
        weight * reward for weight, (_, _, reward, _) in zip(weights, normalized, strict=True)
    )
    total_weight = math.fsum(weights)
    ips = weighted_rewards / n
    snips = None if total_weight <= 0.0 else weighted_rewards / total_weight
    dr_terms: list[float] = []
    dm_terms: list[float] = []
    for index, ((chosen, _, reward, predicted), target, weight) in enumerate(
        zip(normalized, targets, weights, strict=True)
    ):
        target_q = _q_hat(predicted, target, index=index)
        logged_q = _q_hat(predicted, chosen, index=index)
        dm_terms.append(target_q)
        dr_terms.append(target_q + weight * (reward - logged_q))
    return {
        "n": n,
        "weight_clip": clip,
        "observed_mean_reward": math.fsum(reward for _, _, reward, _ in normalized) / n,
        "ips": ips,
        "snips": snips,
        "dr": math.fsum(dr_terms) / n,
        "dm": math.fsum(dm_terms) / n,
    }
