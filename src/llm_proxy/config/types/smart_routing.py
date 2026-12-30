"""Global smart routing configuration (stored in server_config)."""

import math
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

#: Expected output/reasoning-token cost multipliers by reasoning_effort,
#: relative to the model's baseline effort-less output estimate. ``none`` and
#: ``minimal`` spend at or slightly below that baseline; each step up buys
#: more thinking tokens. Config overrides merge over these defaults.
DEFAULT_EFFORT_COST_MULTIPLIERS: frozendict[str, float] = frozendict(
    {
        "none": 0.80,
        "minimal": 0.95,
        "low": 1.15,
        "medium": 1.60,
        "high": 2.40,
        "xhigh": 4.00,
        "max": 4.00,
    }
)

#: Bounded quality-prior lifts in [0, 1] by reasoning_effort. Diminishing
#: returns: the jump from low to medium exceeds medium to high, and the top
#: efforts saturate at +0.16 rather than growing without bound.
DEFAULT_EFFORT_QUALITY_LIFTS: frozendict[str, float] = frozendict(
    {
        "none": 0.00,
        "minimal": 0.00,
        "low": 0.03,
        "medium": 0.07,
        "high": 0.12,
        "xhigh": 0.16,
        "max": 0.16,
    }
)


def _normalize_effort_values(
    value: dict[str, float],
    *,
    minimum: float,
    maximum: float | None = None,
) -> dict[str, float]:
    normalized: dict[str, float] = {}
    for raw_key, raw_value in value.items():
        key = str(raw_key).strip().lower()
        if not key:
            raise ValueError("effort keys must be non-empty strings")
        number = float(raw_value)
        if not math.isfinite(number) or number < minimum:
            raise ValueError(f"effort value for {key!r} must be finite and >= {minimum}")
        if maximum is not None and number > maximum:
            raise ValueError(f"effort value for {key!r} must be <= {maximum}")
        normalized[key] = number
    return normalized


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
    #: slow response. The 2.0 s default covers measured remote judge p50 (1.9 s).
    deadline_s: float = Field(default=2.0, gt=0.0, le=2.0)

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

    #: Consult the judge on follow-up human turns too (skipping tool-loop steps
    #: and assistant-trailing turns). When false, only the very first turn of a
    #: conversation is eligible.
    judge_followups: bool = Field(default=True)
    #: Maximum judge consultations per conversation; 0 disables the cap.
    max_consults_per_session: int = Field(default=2, ge=0, le=50)
    #: Minimum routing steps between judge calls on the same topic.
    min_steps_between_consults: int = Field(default=6, ge=0, le=200)
    #: Allow re-consultation on pivotal tool-loop steps (within budget/cooldown).
    pivotal_step_consult: bool = Field(default=True)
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


class RoutingEmbeddingSignalConfig(BaseModel):
    """Optional API-backed semantic signal (Signal C) with zero local ML deps.

    Calls a configured ``supports_embedding`` model (e.g. a local Ollama/vLLM
    embedding endpoint or hosted API) under a tight deadline, caches vectors in
    memory, and scores them in pure Python against a lightweight JSON probe
    (``embedding_probe.json``). Fails open to abstention on any error.
    """

    enabled: bool = Field(default=False)
    model: str = Field(default="")
    deadline_s: float = Field(default=0.25, gt=0.0, le=2.0)
    weight: float = Field(default=0.35, gt=0.0, le=1.0)
    min_confidence: float = Field(default=0.45, ge=0.0, le=1.0)
    cache_size: int = Field(default=1024, ge=0, le=50_000)
    probe_path: str | None = Field(default=None)

    @property
    def is_configured(self) -> bool:
        return self.enabled and bool(self.model.strip())


class RoutingLocalSemanticConfig(BaseModel):
    """Zero-dependency folded Model2Vec semantic signal (local Signal C)."""

    enabled: bool = Field(default=True)
    asset_path: str | None = Field(default=None)
    weight: float = Field(default=0.08, gt=0.0, le=2.0)
    min_confidence: float = Field(default=0.30, ge=0.0, le=1.0)
    max_chars: int = Field(default=16000, ge=500, le=200_000)


class RoutingImplicitFeedbackConfig(BaseModel):
    """Implicit conversation-level quality feedback (retries, corrections, tool cascades)."""

    enabled: bool = Field(default=True)


class RoutingAsyncAuditorConfig(BaseModel):
    """Opt-in background System One quality auditor (zero online latency).

    Samples completed routed responses (or turns with implicit anomalies) after
    the client response finishes and writes adequacy verdicts to the experience
    store. ``model`` must be marked ``supports_systemone``.
    """

    enabled: bool = Field(default=False)
    model: str = Field(default="")
    sample_rate: float = Field(default=0.02, ge=0.0, le=1.0)
    audit_on_implicit_anomaly: bool = Field(default=True)
    deadline_s: float = Field(default=5.0, gt=0.0, le=30.0)
    max_concurrent: int = Field(default=2, ge=1, le=16)
    max_prompt_chars: int = Field(default=4000, ge=200, le=50000)
    max_response_chars: int = Field(default=4000, ge=200, le=50000)

    @property
    def is_configured(self) -> bool:
        return self.enabled and bool(self.model.strip())


class RoutingPrivacyConfig(BaseModel):
    """Route PII/secret-bearing turns only to private/local models."""

    enabled: bool = Field(default=False)
    detect_email: bool = Field(default=True)
    detect_phone: bool = Field(default=True)
    detect_cn_id_card: bool = Field(default=True)
    detect_api_key: bool = Field(default=True)
    detect_private_ip: bool = Field(default=True)
    detect_credit_card: bool = Field(default=True)
    private_providers: list[str] = Field(default_factory=lambda: ["ollama", "vllm", "sglang"])
    private_models: list[str] = Field(default_factory=list)
    custom_patterns: list[str] = Field(default_factory=list)
    scan_all_user_turns: bool = Field(default=True)
    max_scan_chars: int = Field(default=20_000, ge=1000, le=200_000)

    @field_validator("custom_patterns")
    @classmethod
    def _validate_custom_patterns(cls, value: list[str]) -> list[str]:
        if len(value) > 32:
            raise ValueError("custom_patterns may contain at most 32 patterns")
        validated: list[str] = []
        for index, pattern in enumerate(value):
            if not isinstance(pattern, str) or not pattern:
                raise ValueError(f"custom_patterns[{index}] must be a non-empty string")
            if len(pattern) > 200:
                raise ValueError(f"custom_patterns[{index}] exceeds 200 characters")
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"custom_patterns[{index}] is not a valid regex") from exc
            validated.append(pattern)
        return validated


class RoutingCascadeConfig(BaseModel):
    """Deterministic execution-time cascade for under-tiered responses."""

    #: Opt-in: cascade re-serves are billable upstream calls.
    enabled: bool = Field(default=False)
    #: Also inspect streaming responses during the prefetch window.
    streaming: bool = Field(default=True)
    #: Maximum number of one-step quality upgrades per request.
    max_escalations: int = Field(default=1, ge=1, le=3)
    #: Tier ceiling when the initial model's served-quality lane is unknown or
    #: already PREMIUM; below-premium lanes may straddle a COMPLEX classifier tier.
    max_initial_tier: Literal["SIMPLE", "MEDIUM"] = Field(default="MEDIUM")
    #: Escalate on empty completion, invalid tool-call JSON, or schema failure.
    on_empty: bool = Field(default=True)
    on_invalid_tool_args: bool = Field(default=True)
    on_schema_violation: bool = Field(default=True)
    #: Escalate on template refusal responses.
    on_refusal: bool = Field(default=False)
    #: Escalate on truncated responses (``finish_reason`` length/max_tokens).
    on_truncation: bool = Field(default=True)
    #: Plain prose hitting ``max_tokens`` is usually a user-set budget, so only
    #: clearly unfinished plain text (open fence, mid-token/math cut) or this
    #: opt-in escalates; structured output and incomplete tool calls always
    #: escalate under ``on_truncation``.
    escalate_on_plain_text_length: bool = Field(default=False)
    #: Escalate on pathological n-gram repetition in the response text.
    on_repetition: bool = Field(default=True)
    #: Minimum word count before the repetition detector runs.
    min_repetition_tokens: int = Field(default=120, ge=20)
    #: Word n-gram width for the repetition detector.
    repetition_ngram: int = Field(default=5, ge=2, le=10)
    #: Trigger when distinct n-grams / total n-grams falls below this ratio.
    repetition_distinct_ratio: float = Field(default=0.55, gt=0.0, le=1.0)
    #: Trigger when one n-gram repeats consecutively at least this many times.
    repetition_loop_count: int = Field(default=8, ge=2)
    #: Escalate when upstream already returned token logprobs whose mean NLL
    #: exceeds ``max_mean_nll``; the threshold is opt-in (``None`` disables it).
    on_low_confidence: bool = Field(default=True)
    max_mean_nll: float | None = Field(default=None, gt=0.0)
    min_logprob_tokens: int = Field(default=16, ge=1)
    #: Opt-in expected-cost gate: compare direct-strong turn cost against
    #: weak-first cascade using ``decision.escalation_prob`` as ``p_fail``.
    #: Off by default because uncalibrated ``escalation_prob`` tracks weak-model
    #: failure (including mutual failure) rather than strong-model marginal gain.
    expected_cost_gate: bool = Field(default=False)
    expected_cost_min_savings: float = Field(default=0.0, ge=0.0)
    #: Split-conformal risk budget for content/uncertainty-triggered escalation.
    #: ``None`` disables the gate; requires ``conformal_calibration_scores``.
    conformal_alpha: float | None = Field(default=None, gt=0.0, lt=1.0)
    #: Calibration nonconformity scores (e.g. observed ``p_under`` values).
    conformal_calibration_scores: list[float] = Field(default_factory=list)


class RoutingCapabilityConfig(BaseModel):
    """Task-specialized quality priors and continuous escalation interpolation."""

    enabled: bool = Field(default=True)
    #: Compete across served-quality lanes in AUTO mode (lane tags act as soft
    #: scoring priors, not hard filters). Disable to restore hard lane guards.
    soft_lanes: bool = Field(default=True)
    #: Weight multiplier for served-quality alignment when soft lanes are active.
    soft_lane_alignment_scale: float = Field(default=0.35, ge=0.0, le=1.0)
    #: Exponent on the log-ratio cost curve in soft-lane AUTO (1.0 = default).
    soft_lane_cost_gamma: float = Field(default=1.0, gt=0.0, le=4.0)
    #: Apply the cross-lane marginal-gain prior in soft-lane AUTO for models
    #: without an explicit per-task capability score.
    marginal_gain_prior: bool = Field(default=True)
    #: Scale factor applied to the marginal-gain prior lift.
    marginal_gain_scale: float = Field(default=1.7, ge=0.0, le=5.0)
    #: Blend weight for per-(model, task_type) priors vs generic quality priors.
    task_weight: float = Field(default=0.55, ge=0.0, le=1.0)
    #: Blend continuous ``escalation_prob`` into selector complexity.
    use_escalation_prob: bool = Field(default=True)
    #: Compete (model, reasoning_effort) arms inside selection whenever a
    #: model's routing_effort_by_tier exposes at least two efforts. Pools with
    #: single-effort or unconfigured models keep one baseline arm, so their
    #: selection (and route()'s tier-effort fallback) is unchanged.
    joint_effort: bool = Field(default=True)
    #: Scale reasoning_effort by tool-loop step role: cheap effort on routine
    #: read-only observations, deep effort on verification failures and
    #: high-pressure steps, without leaving the warm model's prompt cache.
    step_effort_scaling: bool = Field(default=True)
    #: Per-effort output-cost multipliers, merged over the documented defaults.
    #: Input cost is never scaled; only output/thinking tokens are.
    effort_cost_multipliers: dict[str, float] = Field(
        default_factory=lambda: dict(DEFAULT_EFFORT_COST_MULTIPLIERS)
    )
    #: Per-effort quality-prior lifts in [0, 1], merged over the defaults.
    effort_quality_lifts: dict[str, float] = Field(
        default_factory=lambda: dict(DEFAULT_EFFORT_QUALITY_LIFTS)
    )
    #: Pull public benchmark priors (OpenRouter model metadata) automatically for
    #: auto-eligible models without manual ``routing_capabilities``.
    auto_sync_benchmarks: bool = Field(default=True)
    #: Minimum time between benchmark refresh attempts.
    benchmark_refresh_interval_s: int = Field(default=21600, ge=60, le=604800)
    #: Operator-overridable model metadata endpoint.
    benchmark_url: str = Field(default="https://openrouter.ai/api/v1/models")

    @field_validator("effort_cost_multipliers")
    @classmethod
    def _validate_effort_cost_multipliers(cls, value: dict[str, float]) -> dict[str, float]:
        return _normalize_effort_values(value, minimum=1e-6)

    @field_validator("effort_quality_lifts")
    @classmethod
    def _validate_effort_quality_lifts(cls, value: dict[str, float]) -> dict[str, float]:
        return _normalize_effort_values(value, minimum=0.0, maximum=1.0)


class RoutingCacheStickinessConfig(BaseModel):
    """Prompt-cache economics: context-scaled stickiness, write premium and ratchet."""

    #: False restores the flat legacy 0.06 incumbency bonus.
    enabled: bool = Field(default=True)
    #: Incumbency score bonus for a short prompt (near-zero context).
    base_stickiness: float = Field(default=0.06, ge=0.0, le=1.0)
    #: Bonus the exponential curve adds as the conversation grows.
    span_stickiness: float = Field(default=0.14, ge=0.0, le=1.0)
    #: Context length at which 63% of ``span_stickiness`` is reached.
    scale_tokens: int = Field(default=24_000, ge=1, le=2_000_000)
    #: Hard cap on the effective incumbency bonus.
    max_stickiness: float = Field(default=0.20, ge=0.0, le=1.0)
    #: Price of one cache-write token relative to a full-price input token on
    #: the model a switch lands on; 1.0 disables the write premium.
    cache_write_premium_ratio: float = Field(default=1.25, ge=1.0, le=2.0)
    #: Block long-session downgrades below the incumbent's served-quality lane.
    ratchet_enabled: bool = Field(default=True)
    #: Context length from which the upward-only lane ratchet engages
    #: (0 disables it regardless of ``ratchet_enabled``).
    ratchet_min_tokens: int = Field(default=32_000, ge=0, le=2_000_000)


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
    embedding_signal: RoutingEmbeddingSignalConfig = Field(
        default_factory=RoutingEmbeddingSignalConfig
    )
    semantic_signal: RoutingLocalSemanticConfig = Field(default_factory=RoutingLocalSemanticConfig)
    cascade: RoutingCascadeConfig = Field(default_factory=RoutingCascadeConfig)
    capabilities: RoutingCapabilityConfig = Field(default_factory=RoutingCapabilityConfig)
    cache_stickiness: RoutingCacheStickinessConfig = Field(
        default_factory=RoutingCacheStickinessConfig
    )
    implicit_feedback: RoutingImplicitFeedbackConfig = Field(
        default_factory=RoutingImplicitFeedbackConfig
    )
    async_auditor: RoutingAsyncAuditorConfig = Field(default_factory=RoutingAsyncAuditorConfig)
    privacy: RoutingPrivacyConfig = Field(default_factory=RoutingPrivacyConfig)

    @field_validator("implicit_feedback", mode="before")
    @classmethod
    def _legacy_implicit_feedback_bool(cls, value: Any) -> Any:
        return {"enabled": value} if isinstance(value, bool) else value

    @staticmethod
    def from_row(value: dict[str, Any] | None) -> SmartRoutingConfig:
        return SmartRoutingConfig(**(value or {}))

    def to_row(self) -> dict[str, Any]:
        return self.model_dump()
