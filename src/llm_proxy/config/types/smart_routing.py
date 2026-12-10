"""Global smart routing configuration (stored in server_config)."""

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class RoutingJudgeConfig(BaseModel):
    """System One routing judge settings (ADR-0018).

    The judge settles decisions the signal ensemble is unsure about; consulted
    only when ``enabled``, the turn is the conversation's first, the request's
    virtual model is in ``modes``, and a gate predicate fires. The verdict owns
    the tier for that turn, but the ensemble's floors and caps apply afterwards
    either way: the judge can neither lift a request above a cap nor drop it
    below a floor. ``shadow`` records without applying (ship it first: agreement
    is measured on live traffic before the verdict is trusted), and
    ``shadow_sample_rate`` consults a small share of non-gated turns, the only
    way to see whether the gate itself lets ambiguous turns through."""

    enabled: bool = Field(default=False)
    #: Model to consult, by its registered name. Must be a System One model
    #: (``supports_systemone``), the same flag ``/v1/systemone`` requires: a judge
    #: call is a System One call.
    model: str = Field(default="")
    #: Virtual models whose turns may be judged. ``fast`` is excluded by default:
    #: cheap model choice is that mode's whole point.
    modes: list[Literal["auto", "fast", "best"]] = ["auto", "best"]
    #: Hard ceiling for the judge call; overrunning it is an abstention, not a
    #: slow response (the budget adds 150 ms at the 95th percentile).
    deadline_s: float = Field(default=0.5, gt=0.0, le=2.0)

    #: Fire when the ensemble's confidence is below this value.
    confidence_below: float | None = Field(default=None, ge=0.0, le=1.0)
    #: Fire when the ensemble's complexity lands inside the half-open band
    #: ``[low, high)``, the public tier mapping's convention (``[0.33, 0.67)`` is
    #: MEDIUM). The default targets MEDIUM, where the signals are weakest (ADR-0018).
    complexity_between: tuple[float, float] | None = None
    #: Fire on every turn the ensemble did not place at the SIMPLE anchor
    #: (complexity ``0.0``). Not shipped on by default: it consults 80-96% of
    #: eligible turns, and after the over-tier fix (ADR-0029) the recorded
    #: corpora show the judge (whose excerpt drops the evidence that makes
    #: long-context and multi-turn traffic hard) landing below the ensemble on
    #: every high-call gate. Kept for operators whose rig over their own shadow
    #: data shows a judge-only band. ADR-0028, amended by ADR-0029.
    not_low_anchor: bool = Field(default=False)
    #: Consult every gated-eligible turn, the deliberately open gate. With no
    #: predicate set the judge stays in shadow-only sampling (ADR-0029);
    #: ``always=True`` is the operator's explicit override.
    always: bool = Field(default=False)

    #: Apply a consulted verdict only when the judge's probability mass on the
    #: tier it chose reaches this bar (ADR-0029). Confident verdicts are markedly
    #: more accurate than hedged ones on the recorded corpora; a hedged verdict
    #: is still recorded, the ensemble just keeps the decision. ``None`` applies
    #: every non-abstaining verdict (pre-amendment behavior). Measure the bar
    #: with the rig over your own shadow data before trusting a number.
    apply_min_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    #: ... or apply the verdict when its escalation probability (a frontier model
    #: would measurably beat a cheap capable one) reaches this bar. Independent of
    #: ``apply_min_confidence``: either bar met applies; both unset apply every
    #: non-abstaining verdict.
    apply_min_escalation: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("complexity_between")
    @classmethod
    def _band_must_be_ordered(cls, value: tuple[float, float] | None) -> tuple[float, float] | None:
        if value is None:
            return None
        low, high = value
        if not (0.0 <= low < high <= 1.0):
            raise ValueError(
                "complexity_between must be a half-open band [low, high) with "
                f"0 <= low < high <= 1, got {list(value)}"
            )
        return (float(low), float(high))

    #: Prior user turns included, most recent first. The current ask is always
    #: included; assistant and tool content never is (the judge classifies the
    #: request, not the model's own prior output). The shipped gate consults
    #: first turns only, so the request path has no earlier turns to spend this
    #: budget on today; the excerpt's bounded shape is built regardless and the
    #: rig's follow-up cases exercise it, keeping the budget honest for the day
    #: consultation moves past turn one.
    context_turns: int = Field(default=3, ge=0)
    #: Characters allowed per prior user turn.
    context_chars: int = Field(default=4000, gt=0)
    #: Characters allowed for the current ask itself; overlong text keeps a head
    #: and a tail (head-only truncation once cut an ask sitting under long pasted
    #: content away entirely). ADR-0029.
    ask_chars: int = Field(default=8000, gt=0)

    #: Record the verdict but keep the ensemble's decision.
    shadow: bool = Field(default=True)
    #: Share of *non-gated* eligible turns to consult anyway (0 disables).
    shadow_sample_rate: float = Field(default=0.05, ge=0.0, le=1.0)

    @property
    def gate_is_open(self) -> bool:
        return self.always

    @property
    def is_configured(self) -> bool:
        return self.enabled and bool(self.model.strip())


class SmartRoutingConfig(BaseModel):
    enabled: bool = Field(default=False)
    #: Serve a request instead of failing it when routing cannot satisfy every
    #: preference. Off by default: a refusal is honest, a degraded answer is
    #: silent. When on, exactly two relaxations become possible, each recorded in
    #: the decision's reasoning: ignore a virtual-model assignment
    #: (``routing_assignments``) that empties the pool, and choose a model that
    #: fits the input tokens alone when none fits input plus output. Never
    #: relaxed: image capability, the allowlist (``allowed_models``/
    #: ``allowed_providers`` are permissions, not preferences) and the
    #: ``max_cost`` budget (an explicit cap).
    graceful_degradation: bool = Field(default=False)
    mode_weights: dict[str, float] = Field(
        default_factory=lambda: {"fast": 0.35, "auto": 0.65, "best": 1.0}
    )
    judge: RoutingJudgeConfig = Field(default_factory=RoutingJudgeConfig)

    @staticmethod
    def from_row(value: dict[str, Any] | None) -> SmartRoutingConfig:
        return SmartRoutingConfig(**(value or {}))

    def to_row(self) -> dict[str, Any]:
        return self.model_dump()
