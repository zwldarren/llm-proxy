"""Tests for counterfactual bandit-log estimators (IPS/SNIPS/DR/DM)."""

import math
import random
import statistics

import pytest

from llm_proxy.routing.eval.offpolicy import (
    LoggedDecision,
    direct_method,
    doubly_robust,
    evaluate_estimators,
    inverse_propensity_score,
    observed_mean_reward,
    self_normalized_ips,
)


def _hand_records() -> list[LoggedDecision]:
    return [
        LoggedDecision(
            chosen="a",
            propensity=0.5,
            reward=1.0,
            predicted_rewards={"a": 0.5, "b": 0.8},
        ),
        LoggedDecision(
            chosen="b",
            propensity=0.25,
            reward=1.0,
            predicted_rewards={"a": 0.4, "b": 0.9},
        ),
        LoggedDecision(
            chosen="a",
            propensity=0.5,
            reward=0.0,
            predicted_rewards={"a": 0.6, "b": 0.7},
        ),
    ]


class TestHandComputedFormulas:
    def test_ips_value(self):
        records = _hand_records()
        value = inverse_propensity_score(records, ["a", "a", "a"])
        assert value == pytest.approx(2.0 / 3.0)

    def test_snips_value(self):
        records = _hand_records()
        value = self_normalized_ips(records, ["a", "a", "a"])
        assert value == pytest.approx(0.5)

    def test_direct_method_value(self):
        records = _hand_records()
        value = direct_method(records, ["a", "a", "a"])
        assert value == pytest.approx((0.5 + 0.4 + 0.6) / 3.0)

    def test_doubly_robust_value(self):
        records = _hand_records()
        value = doubly_robust(records, ["a", "a", "a"])
        # (1.5 + 0.4 - 0.6) / 3
        assert value == pytest.approx(1.3 / 3.0)

    def test_weight_clip_caps_importance_weight_not_reward(self):
        records = _hand_records()
        targets = ["a", "a", "a"]
        assert inverse_propensity_score(records, targets, weight_clip=1.5) == pytest.approx(0.5)
        assert self_normalized_ips(records, targets, weight_clip=1.5) == pytest.approx(0.5)
        # r1: 0.5 + 1.5*0.5 = 1.25; r3: 0.6 + 1.5*(-0.6) = -0.3
        assert doubly_robust(records, targets, weight_clip=1.5) == pytest.approx(1.35 / 3.0)

    def test_callable_targets_match_sequence_targets(self):
        records = _hand_records()
        targets = ["a", "a", "a"]
        assert inverse_propensity_score(records, lambda _: "a") == pytest.approx(
            inverse_propensity_score(records, targets)
        )
        assert doubly_robust(records, lambda _: "a") == pytest.approx(
            doubly_robust(records, targets)
        )

    def test_mapping_records_are_accepted(self):
        records = [
            {"chosen": "a", "propensity": 0.5, "reward": 1.0, "predicted_rewards": {"a": 0.5}},
            {"chosen": "b", "propensity": 0.5, "reward": 0.0, "predicted_rewards": {"a": 0.2}},
        ]
        assert inverse_propensity_score(records, ["a", "a"]) == pytest.approx(1.0)
        assert direct_method(records, ["a", "a"]) == pytest.approx(0.35)

    def test_snips_returns_none_when_no_rows_match_target(self):
        records = _hand_records()
        assert self_normalized_ips(records, ["z", "z", "z"]) is None
        # IPS is zero when nothing matches; DR falls back to the DM baseline.
        assert inverse_propensity_score(records, ["z", "z", "z"]) == pytest.approx(0.0)
        unmatched = [
            LoggedDecision("a", 0.5, 1.0, {"a": 0.5, "c": 0.7}),
            LoggedDecision("b", 0.5, 0.0, {"b": 0.2, "c": 0.4}),
        ]
        assert doubly_robust(unmatched, ["c", "c"]) == pytest.approx(
            direct_method(unmatched, ["c", "c"])
        )

    def test_observed_mean_and_estimator_bundle(self):
        records = _hand_records()
        assert observed_mean_reward(records) == pytest.approx(2.0 / 3.0)
        bundle = evaluate_estimators(records, ["a", "a", "a"])
        assert bundle["n"] == 3
        assert bundle["ips"] == pytest.approx(2.0 / 3.0)
        assert bundle["snips"] == pytest.approx(0.5)
        assert bundle["dr"] == pytest.approx(1.3 / 3.0)
        assert bundle["dm"] == pytest.approx(0.5)
        assert bundle["observed_mean_reward"] == pytest.approx(2.0 / 3.0)


class TestValidation:
    def test_empty_records_raises(self):
        with pytest.raises(ValueError, match="empty"):
            inverse_propensity_score([], [])

    def test_mismatched_target_length_raises(self):
        records = _hand_records()
        with pytest.raises(ValueError, match="length"):
            inverse_propensity_score(records, ["a", "a"])

    def test_string_target_actions_rejected(self):
        with pytest.raises(ValueError, match="sequence"):
            inverse_propensity_score(_hand_records(), "a")

    @pytest.mark.parametrize("bad", [0.0, -0.1, float("nan"), float("inf"), 1.5])
    def test_invalid_propensity_raises(self, bad):
        records = [
            LoggedDecision(
                chosen="a",
                propensity=bad,
                reward=1.0,
                predicted_rewards={"a": 0.5},
            )
        ]
        with pytest.raises(ValueError, match="propensity"):
            inverse_propensity_score(records, ["a"])

    def test_zero_and_negative_propensity_never_produce_inf(self):
        for bad in (0.0, -1.0):
            records = [
                LoggedDecision("a", bad, 1.0, {"a": 0.5}),
            ]
            with pytest.raises(ValueError):
                doubly_robust(records, ["a"])

    def test_missing_predicted_reward_for_dr_raises(self):
        records = [LoggedDecision("a", 0.5, 1.0, {"a": 0.5})]
        with pytest.raises(ValueError, match="predicted_rewards"):
            doubly_robust(records, ["b"])

    def test_missing_logged_prediction_raises(self):
        records = [LoggedDecision("a", 0.5, 1.0, {"b": 0.8})]
        with pytest.raises(ValueError, match="predicted_rewards"):
            doubly_robust(records, ["b"])

    def test_invalid_weight_clip_raises(self):
        for bad in (0.0, -1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="weight_clip"):
                inverse_propensity_score(_hand_records(), ["a", "a", "a"], weight_clip=bad)


def _synthetic_records(
    *,
    n: int,
    seed: int,
    weak_prob: float = 0.95,
    noise: float = 0.02,
    q_hat: dict[str, float] | None = None,
) -> list[LoggedDecision]:
    rng = random.Random(seed)
    predictions = q_hat or {"weak": 0.3, "strong": 0.8}
    records: list[LoggedDecision] = []
    for _ in range(n):
        if rng.random() < weak_prob:
            chosen, propensity, mean = "weak", weak_prob, 0.3
        else:
            chosen, propensity, mean = "strong", 1.0 - weak_prob, 0.8
        reward = max(0.0, min(1.0, mean + rng.uniform(-noise, noise)))
        records.append(
            LoggedDecision(
                chosen=chosen,
                propensity=propensity,
                reward=reward,
                predicted_rewards=predictions,
            )
        )
    return records


class TestMonteCarloBiasCorrection:
    def test_estimators_recover_good_arm_despite_biased_logging(self):
        records = _synthetic_records(n=20_000, seed=1234)
        targets = ["strong"] * len(records)
        logged_mean = observed_mean_reward(records)
        # 95% weak pulls: the raw log mean sits near the weak arm's 0.3.
        assert abs(logged_mean - 0.8) > 0.3
        assert abs(inverse_propensity_score(records, targets) - 0.8) < 0.05
        snips = self_normalized_ips(records, targets)
        assert snips is not None
        assert abs(snips - 0.8) < 0.05
        assert abs(doubly_robust(records, targets) - 0.8) < 0.05

    def test_dr_has_lower_variance_than_ips_on_noisy_rewards(self):
        dr_estimates: list[float] = []
        ips_estimates: list[float] = []
        for seed in range(20):
            records = _synthetic_records(n=2000, seed=seed, noise=0.2)
            targets = ["strong"] * len(records)
            ips_estimates.append(inverse_propensity_score(records, targets))
            dr_estimates.append(doubly_robust(records, targets))
        assert statistics.variance(dr_estimates) <= statistics.variance(ips_estimates)
        assert not math.isnan(statistics.variance(dr_estimates))
