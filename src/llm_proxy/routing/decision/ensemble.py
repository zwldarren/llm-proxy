"""Weighted ensemble over v2 signals with risk_tolerance control and optional calibration."""

from typing import Protocol

from llm_proxy.routing.types import EnsembleResult, TierVote


class _Calibrator(Protocol):
    """Minimal protocol for a Platt calibrator."""

    def calibrate(self, raw: float) -> float: ...


# Below this LOW-tier confidence, escalate to MID. Holdout retune: 0.55 was
# best once conditional Signal B activation was enabled for long conversations.
_LOW_ESCALATION_THRESHOLD = 0.55


class Ensemble:
    def __init__(
        self,
        weights: list[float],
        risk_tolerance: float = 0.5,
        direct_threshold: float = 0.55,
        calibrator: _Calibrator | None = None,
        *,
        confidence_exponent: float = 2.0,
    ):
        self._weights = weights
        self._threshold = direct_threshold + (0.5 - risk_tolerance) * 0.3
        self._calibrator = calibrator
        # Confidence² amplification is the tuned default; 1.0 gives linear
        # (non-c²) weighting for callers that want it.
        self._confidence_exponent = confidence_exponent

    def continuous_score(
        self,
        votes: list[TierVote],
        continuous_scores: list[float | None],
    ) -> float | None:
        """Blend per-signal continuous difficulty (0..3+) alongside tier votes.

        Returns a weight-and-confidence blended difficulty score, or ``None``
        when no signal contributed a finite score or all abstained. Kept
        separate from :meth:`decide` so ``EnsembleResult`` (a frozen, slotted
        record) stays backward compatible; callers that blend continuously can
        read both the tier verdict and this score.
        """
        if len(votes) != len(self._weights) or len(continuous_scores) != len(self._weights):
            raise ValueError(
                f"Expected {len(self._weights)} votes/scores, got "
                f"{len(votes)}/{len(continuous_scores)}"
            )
        total_weight = 0.0
        total = 0.0
        for vote, weight, score in zip(votes, self._weights, continuous_scores, strict=True):
            if vote.tier_id is None or score is None:
                continue
            confidence = max(0.0, min(1.0, vote.confidence))
            w = confidence**self._confidence_exponent * weight
            total += w * float(score)
            total_weight += w
        if total_weight <= 0:
            return None
        return total / total_weight

    def decide(self, votes: list[TierVote]) -> EnsembleResult:
        if len(votes) != len(self._weights):
            raise ValueError(f"Expected {len(self._weights)} votes, got {len(votes)}")
        tier_scores = [0.0, 0.0, 0.0, 0.0]
        total_weight = 0.0
        confidence_weighted_sum = 0.0
        confidence_nominal_weight = 0.0

        for vote, weight in zip(votes, self._weights, strict=True):
            if vote.tier_id is None:
                continue
            # Adaptive weighting: confidence² amplifies high-confidence signals
            # A signal at 0.9 confidence gets 0.81 weight vs 0.49 at 0.7 (LENS 2025)
            confidence = max(0.0, min(1.0, vote.confidence))
            w = confidence**self._confidence_exponent * weight
            tier_scores[vote.tier_id] += w
            total_weight += w
            confidence_weighted_sum += vote.confidence * weight
            confidence_nominal_weight += weight

        if total_weight == 0:
            return EnsembleResult(
                tier_id=None,
                confidence=0.0,
                raw_confidence=0.0,
                method="abstain",
                tier_scores=tier_scores,
            )

        normalized = [s / total_weight for s in tier_scores]
        best_tier = max(range(4), key=lambda i: normalized[i])
        signal_confidence = (
            confidence_weighted_sum / confidence_nominal_weight
            if confidence_nominal_weight > 0
            else 0.0
        )
        raw_confidence = normalized[best_tier] * signal_confidence

        confidence = raw_confidence
        if self._calibrator is not None:
            confidence = self._calibrator.calibrate(raw_confidence)

        if confidence >= self._threshold:
            # Low-confidence escalation: weaker LOW predictions are unreliable
            # on ambiguous prompts. Bump to MID where a more capable model
            # reduces hallucination risk.
            if best_tier == 0 and confidence < _LOW_ESCALATION_THRESHOLD:
                return EnsembleResult(
                    tier_id=1,
                    confidence=confidence,
                    raw_confidence=raw_confidence,
                    method="escalated",
                    tier_scores=normalized,
                )
            return EnsembleResult(
                tier_id=best_tier,
                confidence=confidence,
                raw_confidence=raw_confidence,
                method="direct",
                tier_scores=normalized,
            )

        safe_tier = min(best_tier + 1, 3)
        # Below-threshold conservatism escalates one tier, except when the cast
        # votes all agree on the tier already: concordance between two
        # independent signals is the tier decision, only the confidence is soft.
        # Measured: the unconditional bump over-tiered every concordant MEDIUM
        # tool-loop pair to COMPLEX 100% on the recorded corpora
        # (corpus/README.md); at least two cast votes are required so a lone
        # low-confidence vote keeps its safety escalation.
        cast = [v for v in votes if v.tier_id is not None]
        if len(cast) >= 2 and all(v.tier_id == best_tier for v in cast):
            safe_tier = best_tier
        return EnsembleResult(
            tier_id=safe_tier,
            confidence=confidence,
            raw_confidence=raw_confidence,
            method="conservative",
            tier_scores=normalized,
        )
