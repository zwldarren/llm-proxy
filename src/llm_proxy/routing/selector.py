"""Model selection with cost estimation: all pool candidates compete and
``complexity`` drives the cost-vs-quality weight interpolation.

Port adaptations: the benchmark quality-estimate cache is not ported, so
"benchmark unavailable" defaults apply (quality priors 0.5, estimate None);
``_experience_snapshot`` handles the flat per-model ``ModelExperienceStore``
API; ``reasoning`` is a dict (``{"text", "parts"}`` or ``{"text","method"}``)
and ``candidate_scores`` maps model -> total, with the rich per-candidate
``CandidateScore`` records internal to the cost guards and ranking.
"""

import contextlib
import logging
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from llm_proxy.config.types.smart_routing import (
    DEFAULT_EFFORT_COST_MULTIPLIERS,
    DEFAULT_EFFORT_QUALITY_LIFTS,
    RoutingCacheStickinessConfig,
)
from llm_proxy.routing.model_experience import BUCKET_PRIOR_N, CandidateExperience
from llm_proxy.routing.quality import (
    QualityGuardResult,
    apply_quality_guards,
    continuity_alignment_score,
    quality_alignment_score,
    quality_rank,
    scoring_served_quality_target,
)
from llm_proxy.routing.selection.constraints import (
    _apply_constraints,
    _raise_budget_infeasible,
    _raise_constraint_infeasible,
    _raise_no_available_models,
)
from llm_proxy.routing.selection.cost import (
    _apply_cost_sanity_guard,
    _apply_premium_cost_benefit_guard,
    _apply_routine_premium_guard,
    _calc_cost,
)
from llm_proxy.routing.selection.scoring import (
    TASK_QUALITY_WEIGHT,
    _dynamic_quality_alignment_weight,
    _dynamic_quality_cost_weight,
    _experience_snapshot,
    _marginal_gain_lifts,
    _quality_prior_evidence_strength,
    _quality_prior_scores,
    _resolve_live_latency_norm,
    _should_disable_routine_auto_exploration,
    _should_sample_candidate_quality,
)
from llm_proxy.routing.structural import estimate_output_budget
from llm_proxy.routing.types import (
    BanditConfig,
    CandidateScore,
    CandidateScorecard,
    MediaDemand,
    ModelPricing,
    RoutingConstraints,
    RoutingDecision,
    RoutingFailureCode,
    RoutingFeatures,
    RoutingInfeasibility,
    RoutingInfeasibleError,
    RoutingMode,
    SelectionWeights,
    ServedQuality,
    Tier,
    pressure_rescue_active,
    pressure_rescue_premium_allowed,
    pressure_rescue_premium_window,
)

logger = logging.getLogger("llm-proxy.routing.selector")

#: Fixed refusal order, so a multi-modality request names the first capability gap.
_MEDIA_REFUSAL_ORDER: tuple[str, ...] = ("image", "audio", "video")

#: Refusal copy per modality. The quoted names are the admin UI labels.
_MEDIA_REFUSALS: frozendict[str, str] = frozendict(
    {
        "image": "No models support image input. "
        "Mark at least one model with 'Image input' enabled.",
        "audio": "No models support audio input. "
        "Mark at least one model with 'Audio input' enabled.",
        "video": "No models support video input. "
        "Mark at least one model with 'Video input' enabled.",
    }
)

#: Soft-lane AUTO tuning: served-quality alignment is a gentle preference and
#: cost is normalized on a log ratio to the cheapest candidate so cross-lane
#: price differences stay visible.
SOFT_LANE_ALIGNMENT_SCALE = 0.35
SOFT_LANE_COST_GAMMA = 1.0
#: Multiplier on the pure marginal-gain lift before it is added to the benchmark
#: prior for soft-lane AUTO candidates.
MARGINAL_GAIN_SCALE = 1.7

_rng = random.Random()

__all__ = [
    "MARGINAL_GAIN_SCALE",
    "SOFT_LANE_ALIGNMENT_SCALE",
    "SOFT_LANE_COST_GAMMA",
    "TASK_QUALITY_WEIGHT",
    "select_from_pool",
]


def _candidate_scorecard(score: CandidateScore) -> CandidateScorecard:
    """Build the canonical serializable scorecard from a CandidateScore.

    ``CandidateScorecard.as_dict()`` is the single source of truth for the
    persisted scorecard shape, so the verbose log payload and
    ``RoutingDecision.candidate_scorecards`` can never drift apart.
    """
    return CandidateScorecard(
        model=score.model,
        total=score.total,
        predicted_cost=score.predicted_cost,
        predicted_quality=score.predicted_quality,
        cost=score.cost,
        latency=score.latency,
        reliability=score.reliability,
        cache_affinity=score.cache_affinity,
        quality_alignment=score.quality_alignment,
        continuity_bias=score.continuity_bias,
        editorial=score.editorial,
        bandit_mean=score.bandit_mean,
        exploration_bonus=score.exploration_bonus,
        samples=score.samples,
        quality_samples=score.quality_samples,
        served_quality=score.served_quality,
        feedback_preference=score.feedback_preference,
        reasoning_effort=score.reasoning_effort,
    )


def _weights_dict(weights: SelectionWeights) -> dict[str, float]:
    return {
        "editorial": weights.editorial,
        "cost": weights.cost,
        "latency": weights.latency,
        "reliability": weights.reliability,
        "cache_affinity": weights.cache_affinity,
        "quality_alignment": weights.quality_alignment,
        "continuity": weights.continuity,
        "feedback_preference": weights.feedback_preference,
    }


def _stabilize_agent_step_selection(features: RoutingFeatures) -> bool:
    """Disable stochastic exploration for the current agent/tool step.

    Not a hard model lock and not session-level stickiness: it only removes
    Thompson-sampling randomness on steps carrying tool/protocol state.
    """
    return bool(
        features.is_agentic
        or features.has_tool_results
        or features.step_type in {"tool-selection", "tool-result-followup"}
    )


def _derive_tier(complexity: float) -> Tier:
    """Map continuous complexity back to the public 3-band tier model."""
    if complexity < 0.33:
        return Tier.SIMPLE
    if complexity < 0.67:
        return Tier.MEDIUM
    return Tier.COMPLEX


def _pressure_rescue_note(
    features: RoutingFeatures,
    *,
    tier: Tier,
    complexity: float,
    confidence: float,
) -> str:
    if not pressure_rescue_active(
        agent_pressure=features.agent_pressure,
        agent_step_count=features.agent_step_count,
        has_tool_results=features.has_tool_results,
        is_agentic=features.is_agentic,
        is_coding=features.is_coding,
    ):
        return ""
    if pressure_rescue_premium_allowed(
        tier=tier,
        complexity=complexity,
        confidence=confidence,
        step_risk=features.step_risk,
        agent_pressure=features.agent_pressure,
        agent_step_count=features.agent_step_count,
        has_tool_results=features.has_tool_results,
        is_agentic=features.is_agentic,
        is_coding=features.is_coding,
        verification_failed=features.verification_failed,
    ):
        if features.verification_failed:
            return "pressure-rescue=verification-review"
        return "pressure-rescue=premium-window"
    if pressure_rescue_premium_window(
        agent_pressure=features.agent_pressure,
        agent_step_count=features.agent_step_count,
        has_tool_results=features.has_tool_results,
        is_agentic=features.is_agentic,
        is_coding=features.is_coding,
    ):
        return "pressure-rescue=step-up"
    return "pressure-rescue=rolling-rebid"


def _filter_available_models(
    available_models: list[str],
    *,
    mode: RoutingMode,
    routing_assignments: dict[str, list[str]] | None,
    media_inputs: dict[str, frozenset[str]] | None = None,
    media_demand: MediaDemand | None = None,
    tool_support: dict[str, bool] | None = None,
    requires_tools: bool = False,
    context_lengths: dict[str, int | None] | None = None,
    estimated_input_tokens: int,
    max_output_tokens: int,
    degrade: bool = False,
) -> tuple[list[str], list[str]]:
    """Apply routing-assignment, media-support and context-length filters.

    Raises the canonical infeasibility errors in order: empty pool, no
    mode-compatible model, no image/audio/video-capable model, no sufficient
    context length. Media input is read from message content parts, including the
    parts nested in a tool result. With ``degrade``, two relaxations replace raising,
    each recorded as a note: a mode-assignment that empties the pool is ignored, and a
    model holding the input with one token to spare is accepted (a model with no
    output headroom would be provider-rejected anyway). Media capability is never
    relaxed: a model that cannot see the image (or hear the audio, or watch the
    video) cannot serve the request.
    """
    notes: list[str] = []
    if not available_models:
        _raise_no_available_models()

    def _refuse(message: str) -> None:
        """Refuse the pool, carrying whatever the ladder already relaxed.

        A note recorded before this point is part of the diagnosis: the
        refusal happened *after* degradation moved the pool.
        """
        raise _annotate_with_degradation_notes(
            RoutingInfeasibleError(
                RoutingInfeasibility(
                    code=RoutingFailureCode.NO_AVAILABLE_MODELS,
                    message=message,
                )
            ),
            notes,
        )

    # A model with explicit routing_assignments serves only its listed modes;
    # models without any are available for all modes.
    if routing_assignments:
        mode_value = mode.value if hasattr(mode, "value") else str(mode)
        assigned = [
            m
            for m in available_models
            if m not in routing_assignments
            or not routing_assignments[m]
            or mode_value in routing_assignments[m]
        ]
        if assigned:
            available_models = assigned
        elif degrade:
            notes.append("degraded=mode-assignment")
        else:
            _raise_no_available_models()

    if media_demand is not None and media_demand.modalities and media_inputs is not None:
        candidates = available_models
        available_models = [
            m
            for m in candidates
            if not media_demand.unsupported_by(media_inputs.get(m, frozenset()))
        ]
        if not available_models:
            # A candidate survives only when it declares *every* demanded modality, so
            # name a modality that no candidate declares: listing one that some model
            # has would point the operator at a capability that is already enabled.
            missing_everywhere = [
                modality
                for modality in _MEDIA_REFUSAL_ORDER
                if modality in media_demand.modalities
                and not any(modality in media_inputs.get(m, frozenset()) for m in candidates)
            ]
            if missing_everywhere:
                _refuse(_MEDIA_REFUSALS[missing_everywhere[0]])
            # Every demanded modality exists on some candidate, but no candidate has
            # them together. A modality with no refusal copy lands here too.
            ordered = [m for m in _MEDIA_REFUSAL_ORDER if m in media_demand.modalities]
            ordered += sorted(media_demand.modalities - set(ordered))
            _refuse(
                f"No single model declares every media input this request carries "
                f"({', '.join(ordered)}). Enable the missing combination on one model, "
                "or split the request."
            )

    if requires_tools and tool_support:
        available_models = [m for m in available_models if tool_support.get(m, True)]
        if not available_models:
            _refuse(
                "No routed model supports tool calling. "
                "Enable tool calling on at least one routed model."
            )

    if context_lengths:
        required_capacity = estimated_input_tokens + max_output_tokens
        context_feasible: list[str] = []
        for m in available_models:
            cl = context_lengths.get(m)
            if cl is None or cl >= required_capacity:
                context_feasible.append(m)
        if not context_feasible and degrade:
            # Second relaxation: fit the input, dropping the output-budget
            # preference. Must not refuse a request whose input a model could
            # hold, nor pick one with zero headroom (the provider would reject
            # it; ``max_output_tokens`` is at least 1).
            for m in available_models:
                cl = context_lengths.get(m)
                if cl is None or cl > estimated_input_tokens:
                    context_feasible.append(m)
            if context_feasible:
                notes.append("degraded=context-window")
        if context_feasible:
            available_models = context_feasible
        else:
            max_ctx = max(
                (cl for cl in context_lengths.values() if cl is not None),
                default=None,
            )
            _refuse(
                f"No routed model has sufficient context length for "
                f"~{required_capacity} tokens (input + output). "
                f"Largest configured context_length: {max_ctx}. "
                "Increase a model's context_length or add a model "
                "with a larger context window."
            )
    return available_models, notes


def _apply_constraints_or_raise(
    available_models: list[str],
    hard_constraints: RoutingConstraints,
) -> list[str]:
    candidates, failed_constraint, applied_constraints = _apply_constraints(
        available_models,
        hard_constraints,
    )
    if failed_constraint is not None:
        _raise_constraint_infeasible(
            available_models=available_models,
            candidate_count=len(available_models),
            constraints=hard_constraints,
            failed_constraint=failed_constraint,
            applied_constraints=applied_constraints,
        )
    return candidates


def _annotate_with_degradation_notes(
    error: RoutingInfeasibleError, notes: Sequence[str]
) -> RoutingInfeasibleError:
    """Fold the degradation notes a refusal was reached *after* into its message.

    The ladder can be climbed and the request still refused by something it
    must never relax (the allowlist, the explicit budget). Without this the
    notes die with the raise, and the 4xx the client sees gives no hint that
    degradation moved the pool before the refusal. Returns ``error`` unchanged
    when no relaxation fired.
    """
    if not notes:
        return error
    infeasibility = error.infeasibility
    return RoutingInfeasibleError(
        replace(
            infeasibility,
            message=f"{infeasibility.message} [{' '.join(notes)}]",
        )
    )


def _estimate_effective_output(prompt: str, tier: Tier, max_output_tokens: int) -> int:
    """Clamp the prompt-derived output budget to the request's max tokens."""
    difficulty_tier_label = tier.value
    budget = estimate_output_budget(prompt, difficulty_tier_label)
    return min(max_output_tokens, max(1, budget))


#: Price of a cache-read token relative to a full-price input token. The
#: baseline charges every candidate full input price, so incumbency is modeled
#: as a discount on the incumbent's cached share rather than a penalty on the
#: switcher (the switcher's cost is unchanged). 0.5 is conservative across
#: providers (Anthropic charges 0.1×, OpenAI 0.5×).
CACHE_READ_PRICE_RATIO = 0.5


def _cache_read_price_ratio(model_pricing: ModelPricing | None) -> float:
    """Cache-read price as a fraction of full input price, falling back to 0.5."""
    if (
        model_pricing is None
        or model_pricing.cached_read_price is None
        or not math.isfinite(model_pricing.cached_read_price)
        or model_pricing.cached_read_price < 0
        or not math.isfinite(model_pricing.input_price)
        or model_pricing.input_price <= 0
    ):
        return CACHE_READ_PRICE_RATIO
    return min(1.0, model_pricing.cached_read_price / model_pricing.input_price)


#: Cache-write price of a fresh prefix relative to a full-price input token
#: (Anthropic bills 1.25x for 5-minute cache writes).
CACHE_WRITE_PREMIUM_RATIO = 1.25

#: Flat incumbency score bonus used when context scaling is disabled.
LEGACY_MODEL_STICKINESS = 0.06


def _bounded_write_premium(ratio: float) -> float:
    """Clamp the configured cache-write multiplier to [1.0, 2.0]."""
    if not math.isfinite(ratio):
        return 1.0
    return max(1.0, min(2.0, ratio))


def _bills_cache_writes(model_pricing: ModelPricing | None) -> bool:
    """True when the model publishes cache pricing, so a fresh write is billed."""
    if model_pricing is None or model_pricing.cached_read_price is None:
        return False
    return math.isfinite(model_pricing.cached_read_price) and model_pricing.cached_read_price >= 0.0


def cache_stickiness_bonus(
    config: RoutingCacheStickinessConfig,
    context_tokens: int,
) -> float:
    """Incumbency score bonus scaled by the conversation's context length.

    A long session loses a larger warm prefix cache on a switch, so the bonus
    follows ``base + span * (1 - exp(-tokens / scale))`` capped at
    ``max_stickiness``. ``enabled=False`` restores the flat legacy 0.06.
    """
    if not config.enabled:
        return LEGACY_MODEL_STICKINESS
    base = max(0.0, config.base_stickiness)
    span = max(0.0, config.span_stickiness)
    cap = max(0.0, config.max_stickiness)
    if config.scale_tokens <= 0:
        return min(cap, base + span)
    curve = base + span * (1.0 - math.exp(-max(0, context_tokens) / config.scale_tokens))
    return max(0.0, min(cap, curve))


def _cache_retention_input_factor(
    previous_model: str | None,
    model: str,
    prev_cache_affinity: float,
    model_pricing: ModelPricing | None = None,
    cache_write_premium_ratio: float = CACHE_WRITE_PREMIUM_RATIO,
) -> float:
    """Input-token multiplier pricing the prefix cache a switch creates or keeps.

    Staying on the previous model bills the cached share at the cache-read
    ratio. Switching destroys that cache, so the model a switch lands on pays
    its cache-write premium on the cacheable share when it publishes cache
    pricing; a model without published cache pricing keeps the full-price
    baseline, which is the switch's cost.
    """
    if prev_cache_affinity <= 0.0:
        return 1.0
    affinity = min(1.0, prev_cache_affinity)
    if previous_model and model == previous_model:
        ratio = _cache_read_price_ratio(model_pricing)
        return 1.0 - (1.0 - ratio) * affinity
    if previous_model is None or not _bills_cache_writes(model_pricing):
        return 1.0
    premium = _bounded_write_premium(cache_write_premium_ratio)
    return min(2.0, 1.0 + (premium - 1.0) * affinity)


#: Context length from which the cache model splits the warm prefix from the
#: newest-turn fresh delta. Shorter prompts keep the flat legacy estimate.
CACHE_INCREMENTAL_MIN_TOKENS = 4_000
#: Assumed share of a long context that is newest-turn fresh input. Only prior
#: history is cacheable; the fresh delta always bills at full input price.
CACHE_FRESH_DELTA_SHARE = 0.10
CACHE_FRESH_DELTA_MIN_TOKENS = 1_024


def _cache_aware_input_factor(
    previous_model: str | None,
    model: str,
    prev_cache_affinity: float,
    estimated_input_tokens: int,
    model_pricing: ModelPricing | None = None,
    cache_write_premium_ratio: float = CACHE_WRITE_PREMIUM_RATIO,
) -> float:
    """Price a warm prefix's cache read and a switch's full prefill premium.

    On long sessions the newest turn is fresh input while the prior history is
    cacheable, bounded by the incumbent's observed cache affinity. Staying on
    the incumbent bills that cached prefix at its cached-read price plus the
    fresh delta at full input price; switching cannot reuse the prefix and
    bills full prefill, plus the cache-write premium on cache-billing models.
    """
    if prev_cache_affinity <= 0.0 or not previous_model:
        return 1.0
    if estimated_input_tokens < CACHE_INCREMENTAL_MIN_TOKENS:
        return _cache_retention_input_factor(
            previous_model,
            model,
            prev_cache_affinity,
            model_pricing,
            cache_write_premium_ratio,
        )
    affinity = min(1.0, prev_cache_affinity)
    if model == previous_model:
        fresh_delta = min(
            estimated_input_tokens,
            max(
                CACHE_FRESH_DELTA_MIN_TOKENS,
                int(estimated_input_tokens * CACHE_FRESH_DELTA_SHARE),
            ),
        )
        cacheable_share = max(0.0, 1.0 - fresh_delta / max(1, estimated_input_tokens))
        cached_prefix_share = min(affinity, cacheable_share)
        ratio = _cache_read_price_ratio(model_pricing)
        return 1.0 - (1.0 - ratio) * cached_prefix_share
    if not _bills_cache_writes(model_pricing):
        return 1.0
    return min(2.0, _bounded_write_premium(cache_write_premium_ratio))


def _apply_cache_ratchet(
    candidates: list[str],
    feasible_models: list[str],
    *,
    previous_model: str | None,
    incumbent_quality: ServedQuality | None,
    quality_by_model: dict[str, ServedQuality],
    context_tokens: int,
    cache_warm: bool,
    config: RoutingCacheStickinessConfig,
) -> tuple[list[str], str]:
    """Upward-only served-quality ratchet for long sessions with a warm incumbent.

    Above ``ratchet_min_tokens`` the router may not drop below the incumbent's
    served-quality lane merely because the newest turn looks simple; same-lane
    and higher-lane models stay eligible. ``cache_warm`` requires proven cache
    observations: without them there is no warm prefix to protect and the
    ordinary tier guards apply. ``feasible_models`` is the post-constraint pool,
    so allowlists and capability/media/context filters still win, and an empty
    ratcheted set falls back to ``candidates`` so the ratchet can never render
    routing infeasible.
    """
    if (
        not config.ratchet_enabled
        or config.ratchet_min_tokens <= 0
        or not previous_model
        or incumbent_quality is None
        or not cache_warm
        or context_tokens < config.ratchet_min_tokens
    ):
        return candidates, ""

    incumbent_rank = quality_rank(incumbent_quality)

    def _lane(model: str) -> int:
        quality = quality_by_model.get(model)
        return quality_rank(quality) if quality is not None else -1

    # Draw from hard-feasible ``feasible_models`` rather than ``candidates``:
    # simple-turn quality guards may have dropped the incumbent lane, and
    # upward ratchet explicitly overrides that drop (never allowlist/budget).
    ratcheted = [model for model in feasible_models if _lane(model) >= incumbent_rank]
    if not ratcheted or set(ratcheted) == set(candidates):
        return candidates, ""
    return ratcheted, f"cache-ratchet={previous_model}"


@dataclass(frozen=True, slots=True)
class _QualityState:
    """Served-quality guard result plus the scoring alignment target."""

    guard: QualityGuardResult
    alignment_target: ServedQuality


def _apply_quality_guards_and_target(
    candidates: list[str],
    *,
    mode: RoutingMode,
    tier: Tier,
    served_qualities: dict[str, ServedQuality] | None,
    features: RoutingFeatures,
    complexity: float,
    confidence: float,
    cache_incumbent: str | None = None,
    soft_lanes: bool = False,
) -> tuple[list[str], _QualityState]:
    quality_guard = apply_quality_guards(
        candidates,
        mode=mode,
        tier=tier,
        served_qualities=served_qualities or {},
        continuity_floor=features.continuity_quality_floor,
        step_risk=features.step_risk,
        agent_pressure=features.agent_pressure,
        is_agentic=features.is_agentic,
        has_tool_results=features.has_tool_results,
        cache_incumbent=cache_incumbent,
        soft_lanes=soft_lanes,
    )
    alignment_target = scoring_served_quality_target(
        mode,
        tier,
        quality_guard.target,
        quality_guard.floor,
        complexity=complexity,
        confidence=confidence,
        step_risk=features.step_risk,
        is_agentic=features.is_agentic,
        is_coding=features.is_coding,
        has_tool_results=features.has_tool_results,
        session_present=features.session_present,
        agent_step_count=features.agent_step_count,
        agent_pressure=features.agent_pressure,
        verification_failed=features.verification_failed,
        soft_lanes=soft_lanes,
    )
    return quality_guard.allowed_models, _QualityState(
        guard=quality_guard,
        alignment_target=alignment_target,
    )


def _collect_experience(
    candidates: list[str],
    model_experience: object | None,
    mode: RoutingMode,
    tier: Tier,
    task_type: str | None = None,
) -> dict[str, CandidateExperience]:
    """Snapshot per-model experience, falling back to the best-known tier."""
    experience: dict[str, CandidateExperience] = {}
    for m in candidates:
        exp_snapshot = _experience_snapshot(model_experience, m, mode, tier, task_type=task_type)
        if exp_snapshot.samples == 0 and exp_snapshot.quality_samples == 0:
            best_alt = exp_snapshot
            for alt_tier in (Tier.SIMPLE, Tier.MEDIUM, Tier.COMPLEX):
                alt = _experience_snapshot(model_experience, m, mode, alt_tier, task_type=task_type)
                if alt.samples > best_alt.samples or (
                    alt.samples == best_alt.samples
                    and alt.quality_samples > best_alt.quality_samples
                ):
                    best_alt = alt
            exp_snapshot = best_alt
        experience[m] = exp_snapshot
    return experience


#: Effort ordering for deterministic arm generation and exact-tie breaking.
_EFFORT_ORDER: frozendict[str, int] = frozendict(
    {
        "none": 0,
        "minimal": 1,
        "low": 2,
        "medium": 3,
        "high": 4,
        "xhigh": 5,
        "max": 6,
    }
)


@dataclass(frozen=True, slots=True)
class _Arm:
    """One selectable (model, reasoning_effort) candidate arm."""

    key: str
    model: str
    effort: str | None
    output_cost_multiplier: float = 1.0
    quality_lift: float = 0.0


def _effort_order(effort: str | None) -> int:
    if not effort:
        return -1
    return _EFFORT_ORDER.get(effort.strip().lower(), len(_EFFORT_ORDER))


def _effort_sort_key(effort: str) -> tuple[int, str]:
    return (_effort_order(effort), effort)


#: Reasoning notes emitted when tool-loop step-role scaling modulates effort.
STEP_EFFORT_READ_OBSERVATION_NOTE = "step-effort=read-observation(low-bias)"
STEP_EFFORT_HIGH_RISK_NOTE = "step-effort=high-risk(high-bias)"


def _step_effort_mode(features: RoutingFeatures, *, step_effort_scaling: bool) -> str:
    """Which tool-loop step-role effort modulation applies to this turn."""
    if not step_effort_scaling:
        return ""
    if not (features.has_tool_results or features.agent_step_count > 0):
        return ""
    if (
        features.step_role == "verification_failure"
        or features.verification_failed
        or (features.step_risk == "high" and features.agent_pressure >= 0.55)
    ):
        return "high-risk"
    if (
        features.step_role == "read_observation"
        and features.step_risk != "high"
        and not features.verification_failed
    ):
        return "read-observation"
    return ""


@dataclass(frozen=True, slots=True)
class _StepEffortAdjustment:
    """Per-arm quality/cost bias applied for one tool-loop step role."""

    quality_lift_scale: float = 1.0
    quality_lift_add: float = 0.0
    score_bias: float = 0.0
    applied: bool = False


def _step_effort_adjustment(mode: str, effort: str | None) -> _StepEffortAdjustment:
    """Bias effort arms toward cheap reads or deep verification without a swap."""
    if not mode or not effort:
        return _StepEffortAdjustment()
    order = _effort_order(effort)
    low_effort = order <= _EFFORT_ORDER["low"]
    high_effort = order >= _EFFORT_ORDER["high"]
    if mode == "read-observation":
        if low_effort:
            return _StepEffortAdjustment(score_bias=0.04, applied=True)
        if high_effort:
            return _StepEffortAdjustment(
                quality_lift_scale=0.25,
                score_bias=-0.05,
                applied=True,
            )
        return _StepEffortAdjustment(
            quality_lift_scale=0.60,
            score_bias=-0.01,
            applied=True,
        )
    if mode == "high-risk":
        if high_effort:
            return _StepEffortAdjustment(
                quality_lift_add=0.08,
                score_bias=0.06,
                applied=True,
            )
        if low_effort:
            return _StepEffortAdjustment(
                quality_lift_scale=0.50,
                score_bias=-0.04,
                applied=True,
            )
        return _StepEffortAdjustment(applied=True)
    return _StepEffortAdjustment()


def _simple_effort_from_mapping(mapping: object) -> str | None:
    if not isinstance(mapping, dict):
        return None
    for key, value in mapping.items():
        if (
            isinstance(key, str)
            and key.strip().lower() == "simple"
            and isinstance(value, str)
            and value.strip()
        ):
            return value.strip().lower()
    return None


def _effort_value_table(
    overrides: dict[str, float] | None,
    defaults: frozendict[str, float],
    *,
    lower: float,
    upper: float | None = None,
) -> dict[str, float]:
    table = dict(defaults)
    for raw_key, raw_value in (overrides or {}).items():
        key = str(raw_key).strip().lower()
        if not key or isinstance(raw_value, bool):
            continue
        try:
            value = float(raw_value)
        except TypeError, ValueError:
            continue
        if not math.isfinite(value) or value < lower:
            continue
        if upper is not None:
            value = min(upper, value)
        table[key] = value
    return table


def _build_arms(
    candidates: list[str],
    *,
    effort_by_tier: dict[str, dict[str, str]] | None,
    joint_effort: bool,
    cost_multipliers: dict[str, float] | None,
    quality_lifts: dict[str, float] | None,
    step_effort_mode: str = "",
) -> list[_Arm]:
    """Expand filtered models into (model, reasoning_effort) competition arms.

    A model expands only when its ``effort_by_tier`` mapping names at least two
    distinct efforts; single-effort and unconfigured models keep one baseline
    arm so their selection behavior (and route()'s tier-effort fallback) stays
    unchanged. Arms share the model's experience bucket; the quality lift stands
    in for the expected marginal reasoning benefit without inventing per-effort
    sample counts.
    """
    multiplier_table = _effort_value_table(
        cost_multipliers,
        DEFAULT_EFFORT_COST_MULTIPLIERS,
        lower=0.05,
    )
    lift_table = _effort_value_table(
        quality_lifts,
        DEFAULT_EFFORT_QUALITY_LIFTS,
        lower=0.0,
        upper=1.0,
    )
    arms: list[_Arm] = []
    for model in candidates:
        mapping = effort_by_tier.get(model) if isinstance(effort_by_tier, dict) else None
        efforts = (
            sorted(
                {
                    str(value).strip().lower()
                    for value in mapping.values()
                    if isinstance(value, str) and value.strip()
                },
                key=_effort_sort_key,
            )
            if isinstance(mapping, dict)
            else []
        )
        if not joint_effort or len(efforts) < 2:
            fallback_effort = (
                _simple_effort_from_mapping(mapping)
                if step_effort_mode == "read-observation"
                else None
            )
            if fallback_effort is None:
                arms.append(_Arm(key=model, model=model, effort=None))
            else:
                arms.append(
                    _Arm(
                        key=model,
                        model=model,
                        effort=fallback_effort,
                        output_cost_multiplier=multiplier_table.get(fallback_effort, 1.0),
                        quality_lift=lift_table.get(fallback_effort, 0.0),
                    )
                )
            continue
        for effort in efforts:
            arms.append(
                _Arm(
                    key=f"{model}@{effort}",
                    model=model,
                    effort=effort,
                    output_cost_multiplier=multiplier_table.get(effort, 1.0),
                    quality_lift=lift_table.get(effort, 0.0),
                )
            )
    return arms


@dataclass(frozen=True, slots=True)
class _CostModel:
    """Per-arm dollar costs plus the max-cost-filtered candidate set."""

    arms: list[_Arm]
    quality_priors: dict[str, float]
    experience: dict[str, CandidateExperience]
    dollar_costs: dict[str, float]
    cheapest_cost: float
    actual_cost_norm: dict[str, float]
    live_latency: dict[str, float] = field(default_factory=dict)
    task_capabilities: dict[str, dict[str, float]] = field(default_factory=dict)
    explicit_task_capabilities: dict[str, frozenset[str]] | None = None
    task_type: str | None = None


def _normalized_costs(
    dollar_costs: dict[str, float],
    cheapest_cost: float,
    *,
    soft_lanes: bool,
    gamma: float,
) -> dict[str, float]:
    """Map arm dollar costs to [0, 1].

    Legacy scoring uses ``log1p(cost * 1000)`` min-max, which compresses every
    cheap candidate near zero once one candidate is an order of magnitude
    pricier. Soft lanes instead normalize ``log1p(cost / cheapest)`` so a
    $0.30/1k model and a $1.50/1k model receive visibly different cost scores.
    ``gamma`` > 1 sharpens the curve, < 1 flattens it.
    """
    if not dollar_costs:
        return {}
    if soft_lanes:
        if cheapest_cost > 0.0:
            reference = cheapest_cost
        else:
            # Mixed pool with $0 local/free models: anchor paid models against
            # the cheapest paid model so free=0 while paid price ratios stay intact.
            positive_costs = [c for c in dollar_costs.values() if c > 0.0]
            reference = min(positive_costs) if positive_costs else 1.0
        scaled = {k: math.log1p(max(0.0, c) / reference) for k, c in dollar_costs.items()}
        try:
            exponent = float(gamma)
        except TypeError, ValueError:
            exponent = 1.0
        if not math.isfinite(exponent) or exponent <= 0.0:
            exponent = 1.0
    else:
        scaled = {k: math.log1p(c * 1000) for k, c in dollar_costs.items()}
        exponent = 1.0
    max_scaled = max(scaled.values())
    min_scaled = min(scaled.values())
    span = max_scaled - min_scaled
    if span <= 0:
        return {k: 0.5 for k in dollar_costs}
    return {k: ((v - min_scaled) / span) ** exponent for k, v in scaled.items()}


def _build_cost_model(
    arms: list[_Arm],
    model_experience: object | None,
    mode: RoutingMode,
    tier: Tier,
    *,
    estimated_input_tokens: int,
    effective_output: int,
    pricing: dict[str, ModelPricing],
    hard_constraints: RoutingConstraints,
    available_models: list[str],
    previous_model: str | None = None,
    prev_cache_affinity: float = 0.0,
    cache_write_premium_ratio: float = CACHE_WRITE_PREMIUM_RATIO,
    task_capabilities: dict[str, dict[str, float]] | None = None,
    explicit_task_capabilities: dict[str, frozenset[str]] | None = None,
    agentic_priors: dict[str, float] | None = None,
    is_agentic: bool = False,
    task_type: str | None = None,
    task_probs: Mapping[str, float] | None = None,
    quality_priors: dict[str, float] | None = None,
    provider_stats: Any = None,
    provider_mapping_keys: dict[str, tuple[str, ...]] | None = None,
    stream: bool = False,
    live_latency_norm: dict[str, float] | None = None,
    task_weight: float = TASK_QUALITY_WEIGHT,
    soft_lanes: bool = False,
    soft_lane_cost_gamma: float = SOFT_LANE_COST_GAMMA,
) -> _CostModel:
    """Compute per-arm dollar costs and apply the max_cost constraint.

    Raises ``RoutingInfeasibleError`` (budget) when no arm fits ``max_cost``.
    The arm matching the conversation's previous model keeps the provider-side
    prefix cache: the cached share of its input bills at the cache-read ratio,
    estimated by the previous model's observed cache-affinity EWMA; every other
    arm pays the full-price baseline. Effort multiplies only output tokens.
    """
    base_models = list(dict.fromkeys(arm.model for arm in arms))
    resolved_priors = _quality_prior_scores(
        base_models,
        task_capabilities=task_capabilities,
        task_type=task_type,
        task_probs=task_probs,
        base_quality_priors=quality_priors,
        task_weight=task_weight,
        agentic_priors=agentic_priors,
        is_agentic=is_agentic,
        explicit_task_capabilities=explicit_task_capabilities,
    )
    experience = _collect_experience(base_models, model_experience, mode, tier, task_type=task_type)
    if live_latency_norm is not None:
        live_latency = {m: v for m, v in live_latency_norm.items() if m in base_models}
    else:
        live_latency = _resolve_live_latency_norm(
            base_models,
            provider_stats,
            provider_mapping_keys,
            stream=stream,
        )
    dollar_costs = {
        arm.key: _calc_cost(
            arm.model,
            round(
                estimated_input_tokens
                * _cache_aware_input_factor(
                    previous_model,
                    arm.model,
                    prev_cache_affinity,
                    estimated_input_tokens,
                    pricing.get(arm.model),
                    cache_write_premium_ratio,
                )
            ),
            effective_output,
            pricing,
            input_cost_multiplier=experience[arm.model].input_cost_multiplier,
            output_cost_multiplier=arm.output_cost_multiplier,
        )
        for arm in arms
    }
    cheapest_cost = min(dollar_costs.values()) if dollar_costs else 0.0
    cost_curve_soft = soft_lanes and mode is RoutingMode.AUTO
    actual_cost_norm = _normalized_costs(
        dollar_costs,
        cheapest_cost,
        soft_lanes=cost_curve_soft,
        gamma=soft_lane_cost_gamma,
    )
    if hard_constraints.max_cost is not None:
        affordable = [arm for arm in arms if dollar_costs[arm.key] <= hard_constraints.max_cost]
        if affordable:
            arms = affordable
            base_models = list(dict.fromkeys(arm.model for arm in arms))
            resolved_priors = {m: resolved_priors[m] for m in base_models}
            experience = {m: experience[m] for m in base_models}
            dollar_costs = {arm.key: dollar_costs[arm.key] for arm in arms}
            live_latency = {m: live_latency[m] for m in base_models if m in live_latency}
            cheapest_cost = min(dollar_costs.values()) if dollar_costs else 0.0
            if cost_curve_soft:
                actual_cost_norm = _normalized_costs(
                    dollar_costs,
                    cheapest_cost,
                    soft_lanes=True,
                    gamma=soft_lane_cost_gamma,
                )
        else:
            _raise_budget_infeasible(
                available_models=available_models,
                candidate_count=len(base_models),
                constraints=hard_constraints,
                max_cost=hard_constraints.max_cost,
                cheapest_cost=cheapest_cost if dollar_costs else None,
            )
    return _CostModel(
        arms=arms,
        quality_priors=resolved_priors,
        experience=experience,
        dollar_costs=dollar_costs,
        cheapest_cost=cheapest_cost,
        actual_cost_norm=actual_cost_norm,
        live_latency=live_latency,
        task_capabilities=task_capabilities or {},
        explicit_task_capabilities=explicit_task_capabilities,
        task_type=task_type,
    )


@dataclass(frozen=True, slots=True)
class _BanditState:
    """Thompson-sampling state resolved for this request."""

    active: bool
    routine_exploration_disabled: bool
    prior_n: float
    config: BanditConfig


def _resolve_bandit_state(
    bc: BanditConfig,
    tier: Tier,
    mode: RoutingMode,
    features: RoutingFeatures,
) -> _BanditState:
    bandit_active = bc.enabled and tier in bc.enabled_tiers
    routine_exploration_disabled = bandit_active and _should_disable_routine_auto_exploration(
        mode=mode,
        tier=tier,
        features=features,
    )
    if routine_exploration_disabled:
        bandit_active = False
    return _BanditState(
        active=bandit_active,
        routine_exploration_disabled=routine_exploration_disabled,
        prior_n=max(0.0, float(bc.prior_n)),
        config=bc,
    )


@dataclass(frozen=True, slots=True)
class _ResolvedWeights:
    """Computed quality-vs-cost weights for this request."""

    q_weight: float
    default_q_weight: float
    quality_alignment_weight: float
    gate_fraction: float


def _compute_weights(
    mode: RoutingMode,
    mode_weights: dict[str, float] | None,
    *,
    complexity: float,
    confidence: float,
    alignment_target: ServedQuality,
    weights: SelectionWeights,
    tier: Tier,
    features: RoutingFeatures,
    escalation_prob: float | None = None,
    soft_lanes: bool = False,
    soft_lane_alignment_scale: float = SOFT_LANE_ALIGNMENT_SCALE,
) -> _ResolvedWeights:
    """Resolve quality-vs-cost weights and the relative quality gate.

    Mode controls the preference: FAST strongly prefers cheap, AUTO balances
    best-quality-per-dollar, BEST prefers quality and largely ignores cost.
    ``mode_weights`` (admin UI ``SmartRoutingConfig``) overrides the defaults.
    In AUTO, a judge escalation probability smooths the weight interpolation
    continuously between tiers; the discrete public tier stays complexity-based.
    """
    mu = complexity
    if mode is RoutingMode.AUTO and escalation_prob is not None:
        try:
            ep = float(escalation_prob)
        except TypeError, ValueError:
            ep = math.nan
        if math.isfinite(ep):
            ep = max(0.0, min(1.0, ep))
            escalation_mu = 0.68 * ep + 0.15
            mu = max(0.0, min(1.0, 0.5 * complexity + 0.5 * escalation_mu))
    _default_mode_weights = {
        RoutingMode.FAST: 0.35,
        RoutingMode.AUTO: 0.65,
        RoutingMode.BEST: 1.0,
    }
    if mode_weights is not None:
        merged = dict(_default_mode_weights)
        for k, v in mode_weights.items():
            with contextlib.suppress(ValueError, TypeError):
                merged[RoutingMode(k)] = v
        mode_quality_weight = merged
    else:
        mode_quality_weight = _default_mode_weights
    base_q_weight = mode_quality_weight.get(mode, 0.65)
    default_q_weight = base_q_weight + mu * (1.0 - base_q_weight) * 0.8
    q_weight = _dynamic_quality_cost_weight(
        default_q_weight,
        mode=mode,
        tier=tier,
        complexity=complexity,
        target=alignment_target,
        step_risk=features.step_risk,
        agent_pressure=features.agent_pressure,
    )
    q_weight = max(0.0, min(1.0, q_weight))
    quality_alignment_weight = _dynamic_quality_alignment_weight(
        weights.quality_alignment,
        mode=mode,
        tier=tier,
        complexity=complexity,
        confidence=confidence,
        target=alignment_target,
        step_risk=features.step_risk,
        agent_pressure=features.agent_pressure,
    )
    if soft_lanes and mode is RoutingMode.AUTO:
        try:
            alignment_scale = float(soft_lane_alignment_scale)
        except TypeError, ValueError:
            alignment_scale = SOFT_LANE_ALIGNMENT_SCALE
        if not math.isfinite(alignment_scale):
            alignment_scale = SOFT_LANE_ALIGNMENT_SCALE
        quality_alignment_weight *= max(0.0, min(1.0, alignment_scale))

    mode_gate_fraction = {
        RoutingMode.FAST: 0.50,
        RoutingMode.AUTO: 0.60,
        RoutingMode.BEST: 0.85,
    }
    gate_fraction = mode_gate_fraction.get(mode, 0.60)
    return _ResolvedWeights(
        q_weight=q_weight,
        default_q_weight=default_q_weight,
        quality_alignment_weight=quality_alignment_weight,
        gate_fraction=gate_fraction,
    )


def _score_candidates(
    cost_model: _CostModel,
    *,
    quality_state: _QualityState,
    features: RoutingFeatures,
    bandit_state: _BanditState,
    mode: RoutingMode,
    tier: Tier,
    complexity: float,
    weights: SelectionWeights,
    resolved_weights: _ResolvedWeights,
    rng: random.Random,
    stickiness_bonus: float = LEGACY_MODEL_STICKINESS,
    prompt: str = "",
    task_type: str | None = None,
    confidence: float = 0.5,
    escalation_prob: float | None = None,
    soft_lanes: bool = False,
    marginal_gain_prior: bool = True,
    marginal_gain_scale: float = MARGINAL_GAIN_SCALE,
    step_effort_mode: str = "",
) -> tuple[list[CandidateScore], dict[str, float], int, dict[str, float]]:
    """Score every candidate; return (ranked, qualities, premium blocked)."""
    mu = complexity
    ranked: list[CandidateScore] = []
    all_predicted_qualities: dict[str, float] = {}
    premium_exploration_blocked = 0

    marginal_gain_lifts: dict[str, float] = {}
    if marginal_gain_prior and soft_lanes and mode is RoutingMode.AUTO:
        try:
            lift_scale = float(marginal_gain_scale)
        except TypeError, ValueError:
            lift_scale = MARGINAL_GAIN_SCALE
        if not math.isfinite(lift_scale):
            lift_scale = MARGINAL_GAIN_SCALE
        base_models = list(dict.fromkeys(arm.model for arm in cost_model.arms))
        effective_task_type = task_type or cost_model.task_type
        is_followup = bool(
            features.session_present
            or features.previous_model
            or features.has_tool_results
            or features.agent_step_count > 0
        )
        pure_lifts = _marginal_gain_lifts(
            base_models,
            quality_state.guard.quality_by_model,
            prompt=prompt,
            task_type=effective_task_type,
            complexity=complexity,
            confidence=confidence,
            escalation_prob=escalation_prob,
            is_followup=is_followup,
        )
        capabilities = cost_model.task_capabilities or {}
        explicit_caps = cost_model.explicit_task_capabilities
        for model, lift in pure_lifts.items():
            # Only explicit operator overrides bypass marginal-gain lifts;
            # auto-synced benchmark capabilities apply symmetrically across the pool.
            if effective_task_type:
                if explicit_caps is not None:
                    if effective_task_type in explicit_caps.get(model, frozenset()):
                        continue
                elif effective_task_type in (capabilities.get(model) or {}):
                    continue
            marginal_gain_lifts[model] = lift * lift_scale

    for arm in cost_model.arms:
        model = arm.model
        arm_key = arm.key
        exp = cost_model.experience[model]
        step_adjustment = _step_effort_adjustment(step_effort_mode, arm.effort)
        effort_lift = arm.quality_lift
        if step_adjustment.applied:
            effort_lift = max(
                0.0,
                min(
                    1.0,
                    effort_lift * step_adjustment.quality_lift_scale
                    + step_adjustment.quality_lift_add,
                ),
            )
        # Effort lift adjusts the quality prior; the arm shares the model's
        # experience bucket, so shrinkage still uses the real quality_samples.
        benchmark_q = max(
            0.0,
            min(
                1.0,
                cost_model.quality_priors.get(model, 0.5)
                + effort_lift
                + marginal_gain_lifts.get(model, 0.0),
            ),
        )
        effective_latency = cost_model.live_latency.get(model, exp.latency)
        # Benchmark quality-estimate cache intentionally not ported (see module
        # docstring): "benchmark unavailable" means a None estimate here.
        quality_estimate = None
        cost_norm = cost_model.actual_cost_norm.get(arm_key, 0.5)
        candidate_quality = quality_state.guard.quality_by_model.get(
            model, quality_state.guard.floor
        )
        quality_alignment = quality_alignment_score(
            candidate_quality, quality_state.alignment_target
        )
        continuity_bias = continuity_alignment_score(
            candidate_quality, features.previous_served_quality
        )
        model_stickiness = (
            stickiness_bonus
            if features.previous_model and model == features.previous_model
            else 0.0
        )

        evidence_prior_n = _quality_prior_evidence_strength(quality_estimate, bandit_state.prior_n)
        # Shrinkage uses real quality signals only: HTTP request volume must
        # never dilute a model's quality prior or wash out penalties.
        quality_samples = exp.quality_samples
        concentration = evidence_prior_n + quality_samples
        bucket_reward = exp.bucket_reward_mean
        if soft_lanes and mode is RoutingMode.AUTO and bucket_reward is not None:
            # One hierarchical blend of the static prior, the model EWMA and the
            # bucket EWMA; weighting the already-shrunk bucket estimate by its
            # sample count again would shrink the same observations twice.
            bucket_samples = exp.bucket_quality_samples
            model_reward = (
                exp.model_reward_mean if exp.model_reward_mean is not None else exp.reward_mean
            )
            concentration = evidence_prior_n + BUCKET_PRIOR_N + bucket_samples
            base_quality = (
                evidence_prior_n * benchmark_q
                + BUCKET_PRIOR_N * model_reward
                + bucket_samples * bucket_reward
            ) / concentration
        else:
            base_quality = (evidence_prior_n * benchmark_q + quality_samples * exp.reward_mean) / (
                evidence_prior_n + quality_samples
            )

        predicted_quality = base_quality

        # External benchmark evidence acts as prior concentration; complex tasks
        # must not turn reliable priors into high-variance draws just because
        # they are hard.
        exploration_scale = max(3.0, 4.0 + mu * 6.0)
        ts_concentration = max(exploration_scale, concentration)
        ts_alpha = max(0.5, ts_concentration * base_quality)
        ts_beta = max(0.5, ts_concentration * (1.0 - base_quality))
        should_sample = _should_sample_candidate_quality(
            bandit_active=bandit_state.active,
            mode=mode,
            tier=tier,
            candidate_quality=candidate_quality,
            candidate_cost=cost_model.dollar_costs[arm_key],
            cheapest_cost=cost_model.cheapest_cost,
            bandit_config=bandit_state.config,
            features=features,
        )
        if should_sample:
            predicted_quality = rng.betavariate(ts_alpha, ts_beta)
        elif bandit_state.active and candidate_quality is ServedQuality.PREMIUM:
            premium_exploration_blocked += 1
        exploration_bonus = 0.0
        all_predicted_qualities[arm_key] = predicted_quality

        # effective_latency is normalized elapsed time (higher = slower), so subtract it.
        auxiliary = (
            -weights.latency * effective_latency
            + weights.reliability * exp.reliability
            + weights.cache_affinity * exp.cache_affinity
            + resolved_weights.quality_alignment_weight * quality_alignment
            + weights.continuity * continuity_bias
            + model_stickiness
            + weights.feedback_preference * exp.preference_ewma
        )
        total = (
            resolved_weights.q_weight * predicted_quality
            - (1.0 - resolved_weights.q_weight) * cost_model.actual_cost_norm[arm_key]
            + auxiliary
            + step_adjustment.score_bias
        )

        ranked.append(
            CandidateScore(
                model=model,
                reasoning_effort=arm.effort,
                total=total,
                predicted_cost=cost_model.dollar_costs[arm_key],
                predicted_quality=predicted_quality,
                editorial=benchmark_q,
                quality_prior_confidence=float(getattr(quality_estimate, "confidence", 0.0)),
                cost=cost_norm,
                latency=effective_latency,
                reliability=exp.reliability,
                cache_affinity=exp.cache_affinity,
                quality_alignment=quality_alignment,
                continuity_bias=continuity_bias,
                served_quality=candidate_quality.value,
                bandit_mean=exp.reward_mean,
                exploration_bonus=exploration_bonus,
                samples=exp.samples,
                quality_samples=exp.quality_samples,
                feedback_preference=exp.preference_ewma,
            )
        )
    return ranked, all_predicted_qualities, premium_exploration_blocked, marginal_gain_lifts


@dataclass(frozen=True, slots=True)
class _GuardNotes:
    """Guardrail notes emitted by the ranking guards."""

    cost: str
    premium_cost: str
    routine_premium: str


def _rank_and_apply_guards(
    ranked: list[CandidateScore],
    all_predicted_qualities: dict[str, float],
    gate_fraction: float,
    *,
    mode: RoutingMode,
    tier: Tier,
    complexity: float,
    confidence: float,
    alignment_target: ServedQuality,
    features: RoutingFeatures,
) -> tuple[list[CandidateScore], _GuardNotes]:
    """Apply the relative quality gate and the cost/premium guardrails."""
    best_quality = max(all_predicted_qualities.values()) if all_predicted_qualities else 0.5
    quality_gate = best_quality * gate_fraction

    def rank_key(score: CandidateScore) -> tuple[float, int]:
        # Higher total wins; on an exact tie lower reasoning effort (and thus
        # lower expected cost) wins, with stable order breaking remaining ties.
        return (-score.total, _effort_order(score.reasoning_effort))

    gated = [s for s in ranked if s.predicted_quality >= quality_gate]
    if gated:
        gated.sort(key=rank_key)
        below = [s for s in ranked if s.predicted_quality < quality_gate]
        below.sort(key=rank_key)
        ranked = gated + below
    else:
        ranked.sort(key=lambda s: (-s.predicted_quality, _effort_order(s.reasoning_effort)))

    ranked, cost_guard_note = _apply_cost_sanity_guard(
        ranked,
        mode=mode,
        tier=tier,
        confidence=confidence,
        features=features,
    )
    ranked, premium_cost_note = _apply_premium_cost_benefit_guard(
        ranked,
        mode=mode,
        tier=tier,
        complexity=complexity,
        confidence=confidence,
        features=features,
    )
    ranked, routine_premium_note = _apply_routine_premium_guard(
        ranked,
        mode=mode,
        tier=tier,
        target=alignment_target,
        features=features,
    )
    return ranked, _GuardNotes(
        cost=cost_guard_note,
        premium_cost=premium_cost_note,
        routine_premium=routine_premium_note,
    )


def _compute_savings(estimated_input_tokens: int, effective_output: int, cost: float) -> float:
    """Savings vs a fixed 5/25 per-MToken baseline, floored at zero."""
    bp = ModelPricing(5.0, 25.0)
    baseline_cost = (estimated_input_tokens / 1_000_000) * bp.input_price + (
        effective_output / 1_000_000
    ) * bp.output_price
    return max(0.0, (baseline_cost - cost) / baseline_cost) if baseline_cost > 0 else 0.0


def _build_reasoning_parts(
    reasoning_text: str,
    *,
    mode: RoutingMode,
    complexity: float,
    constraint_tags: tuple[str, ...],
    step_stable: bool,
    features: RoutingFeatures,
    selected: CandidateScore,
    pressure_rescue_note: str,
    guard_notes: _GuardNotes,
    quality_state: _QualityState,
    resolved_weights: _ResolvedWeights,
    weights: SelectionWeights,
    bandit_state: _BanditState,
    premium_exploration_blocked: int,
    cache_loss_priced: bool = False,
    task_type: str | None = None,
    escalation_prob: float | None = None,
    marginal_gain_lifts: dict[str, float] | None = None,
    step_effort_note: str = "",
) -> list[str]:
    """Assemble the human-readable reasoning trail for the decision."""
    reasoning_parts = [
        reasoning_text,
        f"chooser=pool(complexity={complexity:.2f})",
        f"mode={mode.value}",
    ]
    if task_type:
        reasoning_parts.append(f"task-type={task_type}")
    if escalation_prob is not None:
        reasoning_parts.append(f"escalation-prob={escalation_prob:.2f}")

    if constraint_tags:
        reasoning_parts.append(f"constraints={','.join(constraint_tags)}")
    if step_stable:
        reasoning_parts.append("step-stable=no-bandit")
    if features.previous_model and selected.model == features.previous_model:
        reasoning_parts.append(f"model-stickiness={selected.model}")
    elif features.previous_model:
        reasoning_parts.append(f"model-switch={features.previous_model}->{selected.model}")
        if cache_loss_priced:
            reasoning_parts.append("cache-loss-priced=switch")
    if selected.reasoning_effort:
        reasoning_parts.append(f"reasoning-effort={selected.reasoning_effort}")
    if step_effort_note:
        reasoning_parts.append(step_effort_note)
    selected_lift = (marginal_gain_lifts or {}).get(selected.model, 0.0)
    if abs(selected_lift) >= 0.01:
        reasoning_parts.append(f"marginal-gain={selected.model}({selected_lift:+.2f})")
    if abs(selected.feedback_preference) >= 0.05:
        reasoning_parts.append(f"feedback-preference={selected.feedback_preference:+.2f}")
    if pressure_rescue_note:
        reasoning_parts.append(pressure_rescue_note)
    if guard_notes.cost:
        reasoning_parts.append(guard_notes.cost)
    if guard_notes.premium_cost:
        reasoning_parts.append(guard_notes.premium_cost)
    if guard_notes.routine_premium:
        reasoning_parts.append(guard_notes.routine_premium)
    if bandit_state.routine_exploration_disabled:
        reasoning_parts.append("routine-exploration=base-prior")
    if premium_exploration_blocked:
        reasoning_parts.append(f"premium-exploration=base-prior({premium_exploration_blocked})")
    reasoning_parts.extend(quality_state.guard.notes)
    if quality_state.alignment_target is not quality_state.guard.target:
        reasoning_parts.append(
            f"served-quality-score-target={quality_state.alignment_target.value}"
        )
    if resolved_weights.q_weight < resolved_weights.default_q_weight - 0.001:
        reasoning_parts.append(f"economy-fit=cost-aware(q={resolved_weights.q_weight:.2f})")
    if resolved_weights.quality_alignment_weight > weights.quality_alignment:
        reasoning_parts.append(
            f"served-quality-fit-weight={resolved_weights.quality_alignment_weight:.2f}"
        )

    return reasoning_parts


def _build_decision(
    *,
    selected: CandidateScore,
    tier: Tier,
    complexity: float,
    confidence: float,
    reasoning_parts: list[str],
    savings: float,
    ranked: list[CandidateScore],
    weights: SelectionWeights,
    signal_votes: dict[str, Any] | None,
    task_type: str | None = None,
    escalation_prob: float | None = None,
) -> RoutingDecision:
    """Assemble the final RoutingDecision from the ranked candidates."""
    scorecards = [_candidate_scorecard(s).as_dict() for s in ranked]
    return RoutingDecision(
        model=selected.model,
        tier=tier,
        complexity=complexity,
        confidence=confidence,
        reasoning={
            "text": " | ".join(reasoning_parts),
            "parts": tuple(reasoning_parts),
            "method": "pool",
        },
        cost_estimate=selected.predicted_cost,
        savings=savings,
        candidate_scores={s.score_key: s.total for s in ranked},
        candidate_scorecards=scorecards,
        weights_used=_weights_dict(weights),
        guardrail_notes=list(reasoning_parts),
        signal_votes=signal_votes or {},
        reasoning_effort=selected.reasoning_effort,
        escalation_prob=escalation_prob,
        task_type=task_type,
    )


def select_from_pool(
    complexity: float,
    mode: RoutingMode,
    confidence: float,
    reasoning_text: str,
    available_models: list[str],
    estimated_input_tokens: int,
    max_output_tokens: int,
    prompt: str,
    pricing: dict[str, ModelPricing],
    constraints: RoutingConstraints | None = None,
    routing_features: RoutingFeatures | None = None,
    selection_weights: SelectionWeights | None = None,
    bandit_config: BanditConfig | None = None,
    model_experience: object | None = None,
    raw_confidence: float | None = None,
    rng: random.Random | None = None,
    routing_assignments: dict[str, list[str]] | None = None,
    mode_weights: dict[str, float] | None = None,
    served_qualities: dict[str, ServedQuality] | None = None,
    media_inputs: dict[str, frozenset[str]] | None = None,
    media_demand: MediaDemand | None = None,
    tool_support: dict[str, bool] | None = None,
    requires_tools: bool = False,
    context_lengths: dict[str, int | None] | None = None,
    signal_votes: dict[str, Any] | None = None,
    degrade: bool = False,
    task_capabilities: dict[str, dict[str, float]] | None = None,
    explicit_task_capabilities: dict[str, frozenset[str]] | None = None,
    agentic_priors: dict[str, float] | None = None,
    task_type: str | None = None,
    task_probs: Mapping[str, float] | None = None,
    quality_priors: dict[str, float] | None = None,
    provider_stats: Any = None,
    provider_mapping_keys: dict[str, tuple[str, ...]] | None = None,
    stream: bool = False,
    live_latency_norm: dict[str, float] | None = None,
    escalation_prob: float | None = None,
    task_weight: float = TASK_QUALITY_WEIGHT,
    effort_by_tier: dict[str, dict[str, str]] | None = None,
    joint_effort: bool = True,
    step_effort_scaling: bool = True,
    effort_cost_multipliers: dict[str, float] | None = None,
    effort_quality_lifts: dict[str, float] | None = None,
    cache_stickiness: RoutingCacheStickinessConfig | None = None,
    soft_lanes: bool = True,
    soft_lane_alignment_scale: float = SOFT_LANE_ALIGNMENT_SCALE,
    soft_lane_cost_gamma: float = SOFT_LANE_COST_GAMMA,
    marginal_gain_prior: bool = True,
    marginal_gain_scale: float = MARGINAL_GAIN_SCALE,
) -> RoutingDecision:
    """Select the best model from the full candidate pool.

    All available models compete; ``complexity`` drives the cost-vs-quality
    trade-off via weight interpolation. Models whose ``effort_by_tier``
    mapping exposes at least two efforts expand into (model, effort) arms when
    ``joint_effort`` is enabled; arms share the filtered base candidates, so
    constraints and allowlists apply identically. ``degrade`` enables the
    graceful degradation ladder (mode assignment, output half of the context
    window) instead of refusing; the allowlist and explicit budget cap are never
    relaxed. In AUTO, ``soft_lanes`` keeps only genuine hard quality floors
    (high step risk and continuity) and lets candidates compete across lanes
    with a gentle alignment preference; BEST and FAST keep hard lane matching.
    """
    effective_rng = rng if rng is not None else _rng
    weights = selection_weights or SelectionWeights()
    stickiness_config = cache_stickiness or RoutingCacheStickinessConfig()
    bc = bandit_config or BanditConfig()
    hard_constraints = constraints or RoutingConstraints()
    tier = _derive_tier(complexity)
    effective_features = routing_features or RoutingFeatures()
    step_stable = _stabilize_agent_step_selection(effective_features)
    step_effort_mode = _step_effort_mode(
        effective_features,
        step_effort_scaling=step_effort_scaling,
    )
    if step_stable and bc.enabled:
        bc = replace(bc, enabled=False)

    available_models, degradation_notes = _filter_available_models(
        available_models,
        mode=mode,
        routing_assignments=routing_assignments,
        media_inputs=media_inputs,
        media_demand=media_demand,
        tool_support=tool_support,
        requires_tools=requires_tools,
        context_lengths=context_lengths,
        estimated_input_tokens=estimated_input_tokens,
        max_output_tokens=max_output_tokens,
        degrade=degrade,
    )

    try:
        candidates = _apply_constraints_or_raise(available_models, hard_constraints)
    except RoutingInfeasibleError as exc:
        if not degradation_notes:
            raise
        raise _annotate_with_degradation_notes(exc, degradation_notes) from exc
    effective_output = _estimate_effective_output(prompt, tier, max_output_tokens)

    prev_snapshot = (
        _experience_snapshot(
            model_experience,
            effective_features.previous_model,
            mode,
            tier,
            task_type=task_type,
        )
        if effective_features.previous_model
        else None
    )
    # ``CandidateExperience.cache_affinity`` defaults to a neutral 0.5, so an
    # unobserved model is indistinguishable from one measured at a 0.5 hit
    # rate. Only samples prove a cache exists: without them the incumbent keeps
    # the full-price baseline, exactly like every other candidate.
    prev_cache_affinity = (
        prev_snapshot.cache_affinity
        if prev_snapshot is not None and prev_snapshot.samples > 0
        else 0.0
    )
    cache_incumbent = (
        effective_features.previous_model
        if effective_features.previous_model and prev_cache_affinity > 0.0
        else None
    )

    feasible_models = candidates
    guard_candidates, quality_state = _apply_quality_guards_and_target(
        candidates,
        mode=mode,
        tier=tier,
        served_qualities=served_qualities,
        features=effective_features,
        complexity=complexity,
        confidence=confidence,
        cache_incumbent=cache_incumbent,
        soft_lanes=soft_lanes,
    )
    incumbent_quality = (served_qualities or {}).get(
        effective_features.previous_model or ""
    ) or effective_features.previous_served_quality
    candidates, ratchet_note = _apply_cache_ratchet(
        guard_candidates,
        feasible_models,
        previous_model=effective_features.previous_model,
        incumbent_quality=incumbent_quality,
        quality_by_model=quality_state.guard.quality_by_model,
        context_tokens=estimated_input_tokens,
        cache_warm=prev_cache_affinity > 0.0,
        config=stickiness_config,
    )

    def _cost_model_for(candidate_models: list[str]) -> _CostModel:
        arms = _build_arms(
            candidate_models,
            effort_by_tier=effort_by_tier,
            joint_effort=joint_effort,
            cost_multipliers=effort_cost_multipliers,
            quality_lifts=effort_quality_lifts,
            step_effort_mode=step_effort_mode,
        )
        try:
            return _build_cost_model(
                arms,
                model_experience,
                mode,
                tier,
                estimated_input_tokens=estimated_input_tokens,
                effective_output=effective_output,
                pricing=pricing,
                hard_constraints=hard_constraints,
                available_models=available_models,
                previous_model=effective_features.previous_model,
                prev_cache_affinity=prev_cache_affinity,
                cache_write_premium_ratio=stickiness_config.cache_write_premium_ratio,
                task_capabilities=task_capabilities,
                explicit_task_capabilities=explicit_task_capabilities,
                agentic_priors=agentic_priors,
                is_agentic=bool(effective_features.is_agentic or requires_tools),
                task_type=task_type,
                task_probs=task_probs,
                quality_priors=quality_priors,
                provider_stats=provider_stats,
                provider_mapping_keys=provider_mapping_keys,
                stream=stream,
                live_latency_norm=live_latency_norm,
                task_weight=task_weight,
                soft_lanes=soft_lanes,
                soft_lane_cost_gamma=soft_lane_cost_gamma,
            )
        except RoutingInfeasibleError as exc:
            if not degradation_notes:
                raise
            raise _annotate_with_degradation_notes(exc, degradation_notes) from exc

    try:
        cost_model = _cost_model_for(candidates)
    except RoutingInfeasibleError:
        if not ratchet_note:
            raise
        # The explicit budget cap outranks the ratchet; retry the wider lanes.
        ratchet_note = f"cache-ratchet-skipped=budget({effective_features.previous_model})"
        cost_model = _cost_model_for(guard_candidates)

    bandit_state = _resolve_bandit_state(bc, tier, mode, effective_features)
    resolved_weights = _compute_weights(
        mode,
        mode_weights,
        complexity=complexity,
        confidence=confidence,
        alignment_target=quality_state.alignment_target,
        weights=weights,
        tier=tier,
        features=effective_features,
        escalation_prob=escalation_prob,
        soft_lanes=soft_lanes,
        soft_lane_alignment_scale=soft_lane_alignment_scale,
    )

    ranked, all_predicted_qualities, premium_exploration_blocked, marginal_gain_lifts = (
        _score_candidates(
            cost_model,
            quality_state=quality_state,
            features=effective_features,
            bandit_state=bandit_state,
            mode=mode,
            tier=tier,
            complexity=complexity,
            weights=weights,
            resolved_weights=resolved_weights,
            rng=effective_rng,
            stickiness_bonus=cache_stickiness_bonus(stickiness_config, estimated_input_tokens),
            prompt=prompt,
            task_type=task_type,
            confidence=confidence,
            escalation_prob=escalation_prob,
            soft_lanes=soft_lanes,
            marginal_gain_prior=marginal_gain_prior,
            marginal_gain_scale=marginal_gain_scale,
            step_effort_mode=step_effort_mode,
        )
    )

    ranked, guard_notes = _rank_and_apply_guards(
        ranked,
        all_predicted_qualities,
        resolved_weights.gate_fraction,
        mode=mode,
        tier=tier,
        complexity=complexity,
        confidence=confidence,
        alignment_target=quality_state.alignment_target,
        features=effective_features,
    )

    selected = ranked[0]
    step_effort_note = ""
    if selected.reasoning_effort:
        if step_effort_mode == "read-observation":
            step_effort_note = STEP_EFFORT_READ_OBSERVATION_NOTE
        elif step_effort_mode == "high-risk":
            step_effort_note = STEP_EFFORT_HIGH_RISK_NOTE
    savings = _compute_savings(estimated_input_tokens, effective_output, selected.predicted_cost)

    reasoning_parts = _build_reasoning_parts(
        reasoning_text,
        mode=mode,
        complexity=complexity,
        constraint_tags=hard_constraints.tags(),
        step_stable=step_stable,
        features=effective_features,
        selected=selected,
        pressure_rescue_note=_pressure_rescue_note(
            effective_features,
            tier=tier,
            complexity=complexity,
            confidence=confidence,
        ),
        guard_notes=guard_notes,
        quality_state=quality_state,
        resolved_weights=resolved_weights,
        weights=weights,
        bandit_state=bandit_state,
        premium_exploration_blocked=premium_exploration_blocked,
        cache_loss_priced=(
            effective_features.previous_model is not None
            and selected.model != effective_features.previous_model
            and prev_cache_affinity > 0.0
        ),
        task_type=task_type,
        escalation_prob=escalation_prob,
        marginal_gain_lifts=marginal_gain_lifts,
        step_effort_note=step_effort_note,
    )
    reasoning_parts.extend(degradation_notes)
    if ratchet_note:
        reasoning_parts.append(ratchet_note)

    return _build_decision(
        selected=selected,
        tier=tier,
        complexity=complexity,
        confidence=confidence,
        reasoning_parts=reasoning_parts,
        savings=savings,
        ranked=ranked,
        weights=weights,
        signal_votes=signal_votes,
        task_type=task_type,
        escalation_prob=escalation_prob,
    )
