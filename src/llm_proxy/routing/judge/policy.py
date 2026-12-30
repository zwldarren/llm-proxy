"""When the routing judge is consulted, and what a consultation leaves behind.

Pure policy, no I/O (ADR-0018), shared with the evaluation rig so the gate that
ships is the gate that was measured. Questions, in order: may the judge speak
(enabled, configured, mode listed); may this turn be judged (first turn only,
never background: from turn two onward the judge cannot see the agent state
that decides difficulty); does the gate fire (predicates measured; every
recorded corpus prefers the gate closed once the ensemble's over-tier
distortion is fixed, ADR-0029, with the operator's open-gate override).
Shadow consultations record and never obey, so ``owns_tier`` stays false.
"""

from dataclasses import dataclass
from typing import Any

from llm_proxy.config.types.smart_routing import RoutingJudgeConfig
from llm_proxy.routing.judge.rubric import RUBRIC_VERSION, JudgeVerdict
from llm_proxy.routing.types import RoutingMode

#: Roles whose presence means the conversation is no longer on its first turn.
_FOLLOWUP_ROLES = frozenset({"assistant", "tool"})


def complexity_band_fires(complexity: float, band: tuple[float, float]) -> bool:
    """Whether ``complexity`` lands in the half-open band ``[low, high)``.

    Half-open, matching the public tier mapping (``_derive_tier`` maps
    ``[0.33, 0.67)`` to MEDIUM) and ADR-0018's band. Configuration rejects a
    degenerate band, which would be a trigger nobody measured.
    """
    low, high = band
    return low <= complexity < high


def not_low_anchor_fires(complexity: float) -> bool:
    """Whether the ensemble placed the turn anywhere but the trivial low anchor.

    Ensemble complexity snaps to the anchors ``{0.00, 0.40, 0.68, 0.90}``, so
    this is the same predicate the rig reports as ``not_low_anchor``. Consults
    80-96% of eligible turns: the ship-measured default of ADR-0028, amended
    off once the corpora showed the judge below the fixed ensemble on every
    high-call gate (ADR-0029).
    """
    return complexity > 0.0


def verdict_consumable(
    verdict: JudgeVerdict,
    *,
    min_confidence: float | None,
    min_escalation: float | None,
) -> bool:
    """Whether a non-abstaining verdict may own the tier (the consumption bar).

    The bar is the judge's own meta-confidence, never the ensemble's: the
    probability mass on the option it chose (``verdict.confidence``) or on
    "a frontier model would beat a cheap one" (``escalation_probability``);
    the corpora show confident verdicts far more accurate than hedged ones
    (ADR-0029). Either configured bar met applies the verdict; both unset apply
    every non-abstaining verdict. The bars ride the consultation, so the same
    pure rule decides ownership on the request path and in the rig.
    """
    if verdict.tier is None:
        return False
    if min_confidence is None and min_escalation is None:
        return True
    if min_confidence is not None and verdict.confidence >= min_confidence:
        return True
    return (
        min_escalation is not None
        and verdict.escalation_probability is not None
        and verdict.escalation_probability >= min_escalation
    )


def _message_contains_tool_result(message: dict[str, Any]) -> bool:
    """True when a message carries an inline tool-result block (Anthropic/Responses)."""
    if message.get("type") == "function_call_output":
        return True
    content = message.get("content")
    if isinstance(content, list):
        return any(
            isinstance(part, dict) and part.get("type") in {"tool_result", "function_call_output"}
            for part in content
        )
    return False


def is_human_turn_start(messages: list[dict[str, Any]] | None) -> bool:
    """True when the conversation ends with a new human message (not a tool step).

    Allows both turn one and multi-turn human follow-ups while skipping
    assistant-trailing turns and tool-loop steps (OpenAI ``role='tool'``,
    Anthropic ``tool_result`` blocks, Responses ``function_call_output``).
    """
    rows = [m for m in (messages or []) if isinstance(m, dict)]
    if not rows:
        return False
    last = rows[-1]
    if last.get("role") != "user":
        return False
    return not _message_contains_tool_result(last)


def is_first_turn(messages: list[dict[str, Any]] | None) -> bool:
    """True when this request opens a conversation rather than continuing one.

    One user turn and no assistant or tool output. A system prompt does not
    disqualify the turn: it is part of the ask, not history.
    """
    rows = [m for m in (messages or []) if isinstance(m, dict)]
    if not rows:
        return False
    user_turns = 0
    for message in rows:
        role = message.get("role")
        if role == "user":
            user_turns += 1
            if user_turns > 1:
                return False
        elif role in _FOLLOWUP_ROLES or message.get("tool_calls"):
            return False
    return user_turns == 1


@dataclass(frozen=True, slots=True)
class JudgeConsultPlan:
    """Whether to consult the judge for one turn, and why.

    ``reason`` is written into the decision's telemetry, so it reads as a short
    machine-checkable label rather than prose.
    """

    consult: bool
    reason: str
    shadow: bool = False


def plan_judge_consult(
    judge: RoutingJudgeConfig,
    *,
    mode: RoutingMode,
    messages: list[dict[str, Any]] | None,
    confidence: float,
    complexity: float,
    sample: float,
    is_background: bool = False,
) -> JudgeConsultPlan:
    """Decide whether this turn gets a judge call.

    ``sample`` is a pre-drawn uniform value in ``[0, 1)``: drawing it here would
    make the policy untestable and the rig's shadow sampling unreproducible.

    ``is_background`` marks a request the client polls for instead of waiting on
    (the OpenResponses protocol's ``background`` mode). It is excluded whatever
    the gate says: a background call has no client latency budget for the judge
    to spend, so it is never a judged turn (ADR-0018).
    """
    if not judge.is_configured:
        return JudgeConsultPlan(consult=False, reason="judge-disabled")
    if mode.value not in judge.modes:
        return JudgeConsultPlan(consult=False, reason=f"mode-not-judged({mode.value})")
    if is_background:
        return JudgeConsultPlan(consult=False, reason="background-call")
    if judge.judge_followups:
        if not is_human_turn_start(messages):
            rows = [m for m in (messages or []) if isinstance(m, dict)]
            last = rows[-1] if rows else None
            is_tool_step = last is not None and (
                last.get("role") == "tool"
                or bool(last.get("tool_calls"))
                or _message_contains_tool_result(last)
            )
            reason = "tool-loop-step" if is_tool_step else "not-human-turn"
            return JudgeConsultPlan(consult=False, reason=reason)
    elif not is_first_turn(messages):
        return JudgeConsultPlan(consult=False, reason="not-first-turn")

    if judge.confidence_below is not None and confidence < judge.confidence_below:
        return JudgeConsultPlan(
            consult=True,
            reason=f"gate:confidence({confidence:.2f}<{judge.confidence_below:g})",
            shadow=judge.shadow,
        )
    band = judge.complexity_between
    if band is not None and complexity_band_fires(complexity, band):
        return JudgeConsultPlan(
            consult=True,
            reason=f"gate:complexity({complexity:.2f} in [{band[0]:g},{band[1]:g}))",
            shadow=judge.shadow,
        )
    if judge.not_low_anchor and not_low_anchor_fires(complexity):
        return JudgeConsultPlan(
            consult=True,
            reason=f"gate:not-low-anchor({complexity:.2f})",
            shadow=judge.shadow,
        )
    if judge.gate_is_open:
        return JudgeConsultPlan(consult=True, reason="gate:open", shadow=judge.shadow)

    if judge.shadow and sample < judge.shadow_sample_rate:
        # The gate did not fire, but the shadow window needs turns *outside* it:
        # agreement measured only inside the gate cannot tell whether the gate is
        # letting ambiguous turns through.
        return JudgeConsultPlan(consult=True, reason="shadow-sample", shadow=True)

    return JudgeConsultPlan(consult=False, reason="gate-not-fired")


@dataclass(frozen=True, slots=True)
class JudgeConsultation:
    """One judge call: why it happened, what came back, what it cost.

    Deliberately not a signal vote. The judge does not contribute a fourth
    prediction to the ensemble; it either owns the tier for an eligible turn or
    abstains and leaves the decision untouched (ADR-0018).
    """

    plan: JudgeConsultPlan
    model: str = ""
    verdict: JudgeVerdict | None = None
    latency_ms: float = 0.0
    provider_name: str | None = None
    #: The concrete model the judge's provider reported serving the call, when it
    #: reported one. ``model`` is the configured name; this is the deployment's.
    provider_model_name: str | None = None
    #: Wall-clock bounds of the call, epoch seconds. The call's own log row is
    #: timestamped from these, so it sits in the log store when it happened —
    #: during routing, before the client request that triggered it finished.
    started_at: float | None = None
    finished_at: float | None = None
    error: str | None = None
    #: Input tokens the judge call billed, when the upstream reported usage.
    input_tokens: int | None = None
    #: Output tokens the judge call billed. System One charges input only, so
    #: this is normally 0 — recorded for completeness, not for accounting.
    output_tokens: int | None = None
    #: What the call cost, in USD, and where that number came from. Judge spend
    #: is real even on the fail-open path (an HTTP 200 with an answer the proxy
    #: rejects has still been billed), which is why it rides the decision's
    #: telemetry rather than a classifier row of its own (ADR-0018).
    cost: float | None = None
    #: ``"provider"`` for an upstream-reported charge, ``"estimated"`` for one
    #: priced from the model's configured per-1M rates, ``None`` when neither
    #: was available. Never both: a reported charge is never re-estimated.
    cost_source: str | None = None
    #: Consumption bar carried from configuration at consult time (ADR-0029):
    #: the verdict's own tier probability mass and escalation probability must
    #: clear these for the verdict to own the tier. ``None`` bars are unset.
    apply_min_confidence: float | None = None
    apply_min_escalation: float | None = None

    @property
    def owns_tier(self) -> bool:
        """True when this verdict replaces the ensemble's tier for this turn.

        Not owning it: shadow (never obeyed), an abstained verdict, or neither
        consumption bar cleared (ADR-0029). A held verdict is recorded in full
        as evidence for the next consumption-policy measurement.
        """
        if self.plan.shadow or self.verdict is None:
            return False
        return verdict_consumable(
            self.verdict,
            min_confidence=self.apply_min_confidence,
            min_escalation=self.apply_min_escalation,
        )

    def as_meta(self) -> dict[str, Any]:
        """Flatten the consultation into the decision's telemetry record.

        ``confidence`` is the judge's own mass on its chosen option, a
        distribution-peakiness statistic for measurement only, never a
        :class:`TierVote` input. ``rubric_version`` pins logged verdicts to the
        rubric that produced them so verdicts stay comparable within one version.
        """
        verdict = self.verdict
        return {
            "gate": self.plan.reason,
            "shadow": self.plan.shadow,
            "owns_tier": self.owns_tier,
            "model": self.model,
            "rubric_version": RUBRIC_VERSION,
            "answered": self.verdict is not None and bool(self.verdict.answers),
            "tier": verdict.tier.value
            if verdict is not None and verdict.tier is not None
            else None,
            "probabilities": dict(verdict.probabilities) if verdict is not None else None,
            "confidence": round(verdict.confidence, 4) if verdict is not None else None,
            "abstain_probability": (
                round(verdict.abstain_probability, 4) if verdict is not None else None
            ),
            "escalation_probability": (
                round(verdict.escalation_probability, 4)
                if verdict is not None and verdict.escalation_probability is not None
                else None
            ),
            "task_type": verdict.task_type if verdict is not None else None,
            "task_type_probabilities": (
                dict(verdict.task_type_probabilities) if verdict is not None else None
            ),
            "upstream_confidence": (
                round(verdict.upstream_confidence, 4)
                if verdict is not None and verdict.upstream_confidence is not None
                else None
            ),
            "latency_ms": round(self.latency_ms, 1),
            "provider": self.provider_name,
            "provider_model_name": self.provider_model_name,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost": self.cost,
            "cost_source": self.cost_source,
            "error": self.error,
        }


__all__ = [
    "JudgeConsultPlan",
    "JudgeConsultation",
    "complexity_band_fires",
    "is_first_turn",
    "is_human_turn_start",
    "not_low_anchor_fires",
    "plan_judge_consult",
    "verdict_consumable",
]
