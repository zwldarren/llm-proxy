"""Finite-sample split-conformal risk calibration for cascade escalation gates.

A conformal quantile turns a calibration set of nonconformity scores into a
threshold with a finite-sample coverage guarantee: the next exchangeable score
falls at or below the returned quantile with probability at least ``1 - alpha``.
``risk_control_threshold`` adds an exact binomial (Clopper-Pearson) upper bound
so the accepted region stays below a risk budget with confidence ``1 - delta``.
Pure Python, no third-party statistics dependency.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field


def split_conformal_quantile(
    scores: Sequence[float],
    alpha: float,
    *,
    fallback: float | None = None,
) -> float:
    """Finite-sample split-conformal upper quantile of *scores* at level ``alpha``.

    Uses the standard order statistic ``k = ceil((n + 1) * (1 - alpha))``,
    1-indexed into the sorted scores. When ``k > n`` no finite threshold can
    guarantee the requested coverage, so ``fallback`` is returned when supplied
    and ``+inf`` otherwise. Raises ``ValueError`` for an empty score set, an
    alpha outside ``(0, 1)``, or non-finite scores.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    values = [float(score) for score in scores]
    if not values:
        raise ValueError("scores must not be empty")
    if any(not math.isfinite(score) for score in values):
        raise ValueError("scores must be finite")
    values.sort()
    n = len(values)
    # Subtract a tiny epsilon so exact products such as 100 * 0.95 do not round
    # up to the next integer and shift the order statistic.
    k = math.ceil((n + 1) * (1.0 - alpha) - 1e-12)
    if k > n:
        return fallback if fallback is not None else float("inf")
    return values[k - 1]


def calibrate_escalation_threshold(
    nonconformity_scores: Sequence[float],
    alpha: float,
) -> float:
    """Threshold on a nonconformity score (e.g. ``p_under``) for escalation.

    The returned value is the split-conformal upper quantile: an exchangeable
    future score exceeds it with probability at most ``alpha``, so escalating
    when the decision risk score is at or above the threshold spends the risk
    budget on the highest-risk tail.
    """
    return split_conformal_quantile(nonconformity_scores, alpha)


def _binomial_cdf(successes: int, trials: int, p: float) -> float:
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if successes >= trials else 0.0
    total = 0.0
    q = 1.0 - p
    for i in range(successes + 1):
        total += math.comb(trials, i) * (p**i) * (q ** (trials - i))
    return total


def clopper_pearson_upper(successes: int, trials: int, delta: float = 0.1) -> float:
    """Exact one-sided Clopper-Pearson upper confidence bound on a rate.

    Returns the smallest ``p`` such that ``P(Binomial(trials, p) <= successes)
    <= delta``, i.e. the upper end of the ``1 - delta`` confidence interval.
    """
    if trials <= 0:
        raise ValueError("trials must be positive")
    if not 0 <= successes <= trials:
        raise ValueError("successes must be between 0 and trials")
    if not 0.0 < delta < 1.0:
        raise ValueError(f"delta must be in (0, 1), got {delta!r}")
    if successes >= trials:
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(64):
        mid = (low + high) / 2.0
        if _binomial_cdf(successes, trials, mid) > delta:
            low = mid
        else:
            high = mid
    return high


def risk_control_threshold(
    scores: Sequence[float],
    alpha: float,
    *,
    delta: float = 0.1,
) -> float:
    """Risk-controlling upper threshold on *scores* with confidence ``1 - delta``.

    Accepts when ``score <= threshold``. The number of tolerated calibration
    exceedances ``k`` is the largest count whose Clopper-Pearson upper bound is
    at most *alpha*; the threshold is the order statistic leaving at most ``k``
    scores above it. Returns ``-inf`` (below every score, so ``n`` scores lie
    above it) if tolerating all ``n`` exceedances is within budget.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    values = [float(score) for score in scores]
    if not values:
        raise ValueError("scores must not be empty")
    if any(not math.isfinite(score) for score in values):
        raise ValueError("scores must be finite")
    values.sort()
    n = len(values)
    allowed = 0
    for k in range(n + 1):
        if clopper_pearson_upper(k, n, delta) <= alpha:
            allowed = k
        else:
            break
    if allowed >= n:
        return float("-inf")
    return values[n - allowed - 1]


@dataclass
class ConformalCalibrator:
    """Mutable calibration set with runtime score registration."""

    alpha: float
    scores: list[float] = field(default_factory=list)

    def register(self, score: float) -> None:
        self.scores.append(float(score))

    def register_many(self, scores: Sequence[float]) -> None:
        self.scores.extend(float(score) for score in scores)

    def threshold(self) -> float:
        return split_conformal_quantile(self.scores, self.alpha)
