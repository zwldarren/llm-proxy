"""Candidate scoring helpers: experience snapshots, quality priors and
evidence strength, candidate-quality sampling gates, and the dynamic
quality-alignment / quality-cost weight adjustments driven by mode, tier,
complexity and agent pressure.
"""

import logging
import math
from collections.abc import Mapping
from typing import Any

from llm_proxy.config.types.smart_routing import RoutingCapabilityConfig
from llm_proxy.routing.model_experience import CandidateExperience, candidate_experience_from_model
from llm_proxy.routing.quality import quality_rank
from llm_proxy.routing.types import (
    TASK_TYPES,
    BanditConfig,
    RoutingFeatures,
    RoutingMode,
    ServedQuality,
    Tier,
)

logger = logging.getLogger("llm-proxy.routing.scoring")


def _experience_snapshot(
    store: Any,
    model: str,
    mode: RoutingMode,
    tier: Tier,
    task_type: str | None = None,
) -> CandidateExperience:
    if store is None:
        return CandidateExperience()
    # Scoped lookup first when the store supports it: its tier/task buckets
    # already blend per-(model, tier, task_type) observations.
    if hasattr(store, "get_experience"):
        tier_key = tier.value.lower() if hasattr(tier, "value") else str(tier).lower()
        try:
            scoped = store.get_experience(model, tier=tier_key, task_type=task_type)
        except TypeError:
            try:
                scoped = store.get_experience(model)
            except Exception as exc:
                logger.warning(
                    "Experience store get_experience(%r) failed; using neutral default: %s",
                    model,
                    exc,
                )
                scoped = None
        except Exception as exc:
            logger.warning(
                "Experience store get_experience(%r) failed; using neutral default: %s",
                model,
                exc,
            )
            scoped = None
        if isinstance(scoped, CandidateExperience):
            return scoped
        if scoped is not None and hasattr(scoped, "reward_mean"):
            return candidate_experience_from_model(scoped)
    # ``get(name)`` first: the process-lifetime store serves warm per-model
    # entries straight from memory, and calling ``snapshot()`` per candidate
    # would copy the whole cache once per candidate per request.
    if hasattr(store, "get"):
        try:
            return candidate_experience_from_model(store.get(model))
        except Exception as exc:
            # Real reliability/latency/cost signals are discarded here; a
            # degraded provider could win if this fires silently, so log it.
            logger.warning(
                "Experience store get(%r) failed; using neutral default: %s",
                model,
                exc,
            )
            return CandidateExperience()
    snapshot: object | None = None
    if hasattr(store, "snapshot"):
        try:
            snapshot = store.snapshot(model, mode, tier)
        except TypeError:
            try:
                snapshot = store.snapshot(model, mode)
            except TypeError:
                try:
                    # Another store shape's snapshot() takes no args
                    # and returns a mapping of model -> experience.
                    snapshot = store.snapshot()
                except TypeError:
                    snapshot = None
        if isinstance(snapshot, CandidateExperience):
            return snapshot
        if isinstance(snapshot, dict) and model in snapshot:
            return candidate_experience_from_model(snapshot[model])
    return CandidateExperience()


#: Default weight of the task-specific capability prior when blending with the
#: base model prior (aligned with ``RoutingCapabilityConfig.task_weight``).
TASK_QUALITY_WEIGHT = RoutingCapabilityConfig.model_fields["task_weight"].default


#: Knowledge-need cues: short context-free asks (factual lookups) benefit most
#: from a stronger served lane, while long self-contained specs (code fences,
#: multi-line problem statements) do not.
_KNOWLEDGE_SHORT_CHARS = 180.0
_KNOWLEDGE_LONG_CHARS = 360.0
_MARGINAL_GAIN_MAX_POSITIVE = 0.5
_MARGINAL_GAIN_MAX_NEGATIVE = 0.25
_MARGINAL_GAIN_RANK_EXPONENT = 4.0


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x3040 <= code <= 0x30FF
        or 0xAC00 <= code <= 0xD7AF
    )


def _effective_prompt_chars(text: str) -> float:
    """Character length weighted for CJK semantic density (~2.5 Latin chars per CJK char)."""
    cjk = sum(1 for ch in text if _is_cjk_char(ch))
    return float(len(text)) + 1.5 * float(cjk)


def _prompt_knowledge_components(prompt: str) -> tuple[float, float]:
    """Return (length_need, specness) for a prompt, both in [0, 1]."""
    text = (prompt or "").strip()
    if not text:
        return 0.0, 0.0
    chars = _effective_prompt_chars(text)
    length_need = _clamp01(
        (_KNOWLEDGE_LONG_CHARS - chars) / (_KNOWLEDGE_LONG_CHARS - _KNOWLEDGE_SHORT_CHARS)
    )
    lines = [line for line in text.splitlines() if line.strip()]
    bullet_lines = sum(
        1
        for line in lines
        if line.lstrip().startswith(("- ", "* ", "• "))
        or (
            len(line.lstrip()) > 2
            and line.lstrip()[0].isdigit()
            and line.lstrip()[1:3] in {". ", ") "}
        )
    )
    specness = 0.0
    if "```" in text or text.count("~~~") >= 2:
        specness = 1.0
    if len(lines) >= 3 and chars >= 300:
        specness = 1.0
    else:
        specness = max(specness, _clamp01((len(lines) - 2) / 2.0))
    specness = max(specness, _clamp01((bullet_lines - 2) / 4.0))
    specness = max(specness, _clamp01((chars - 400) / 600.0))
    return length_need, specness


def _knowledge_need(
    prompt: str,
    *,
    task_type: str | None,
    complexity: float,
    confidence: float,
    escalation_prob: float | None,
    is_followup: bool = False,
) -> float:
    """Estimate how much a prompt leans on parametric knowledge lookup.

    High for short context-free questions, low for long self-contained specs
    and ongoing multi-turn follow-ups. ``escalation_prob`` is deliberately
    ignored: positive escalation predicts mutual failure or a base-lane win,
    never a premium-lane marginal gain.
    """
    text = (prompt or "").strip()
    if not text:
        return 0.0
    length_need, specness = _prompt_knowledge_components(text)
    need = max(0.0, min(length_need, 1.0 - specness))

    has_question_mark = "?" in text or "？" in text
    if is_followup:
        # Short follow-ups in an active conversation ("continue", "make point 2
        # shorter") lean on conversation context, not parametric world knowledge.
        if not has_question_mark or _effective_prompt_chars(text) < 40.0:
            return 0.0
        need *= 0.25

    cue_multiplier = 1.0
    if has_question_mark:
        cue_multiplier += 0.08
    if any(ch.isdigit() for ch in text):
        cue_multiplier += 0.04
    task_factor = 1.0
    normalized_task = (task_type or "").strip().lower()
    if normalized_task in {"factual_qa", "general", "creative_writing"}:
        cue_multiplier += 0.05
    elif normalized_task in {"math_reasoning", "coding", "frontend_ui", "graphics_3d"}:
        cue_multiplier -= 0.05
    elif not normalized_task:
        task_factor = 0.25
    need *= max(0.0, cue_multiplier) * task_factor

    try:
        complexity_value = _clamp01(float(complexity))
    except TypeError, ValueError:
        complexity_value = 0.5
    need *= max(0.5, 1.0 - 0.3 * complexity_value)
    try:
        confidence_value = _clamp01(float(confidence))
    except TypeError, ValueError:
        confidence_value = 0.5
    need *= _clamp01((confidence_value - 0.65) / 0.25)
    return _clamp01(need)


def _marginal_gain_lifts(
    models: list[str],
    quality_by_model: dict[str, ServedQuality] | None,
    *,
    prompt: str,
    task_type: str | None,
    complexity: float,
    confidence: float,
    escalation_prob: float | None,
    is_followup: bool = False,
) -> dict[str, float]:
    """Per-model quality-prior adjustments for cross-lane marginal gain.

    Higher served lanes receive a positive lift on high knowledge-need prompts,
    scaled by their rank advantage over the pool's cheapest lane. Long
    self-contained low/medium-complexity specs apply a small negative lift to
    PREMIUM (rank 2) because its heavy truncation loses value on specs the base
    lane can already solve; genuinely complex specs (``complexity >= 0.9``)
    taper that penalty down to zero. Output is clamped to [-0.25, +0.5].
    """
    if not models:
        return {}
    quality_by_model = quality_by_model or {}
    ranks = {model: quality_rank(quality_by_model.get(model)) for model in models}
    min_rank = min(ranks.values())
    max_advantage = max(rank - min_rank for rank in ranks.values())
    need = _knowledge_need(
        prompt,
        task_type=task_type,
        complexity=complexity,
        confidence=confidence,
        escalation_prob=escalation_prob,
        is_followup=is_followup,
    )
    _, specness = _prompt_knowledge_components(prompt)
    lifts: dict[str, float] = {}
    for model in models:
        rank = ranks[model]
        advantage = rank - min_rank
        fraction = (advantage / max_advantage) if max_advantage > 0 else 0.0
        positive = _MARGINAL_GAIN_MAX_POSITIVE * need * (fraction**_MARGINAL_GAIN_RANK_EXPONENT)
        negative = 0.0
        if rank == 2 and max_advantage > 0:
            negative = -_MARGINAL_GAIN_MAX_NEGATIVE * specness
        lifts[model] = max(
            -_MARGINAL_GAIN_MAX_NEGATIVE,
            min(_MARGINAL_GAIN_MAX_POSITIVE, positive + negative),
        )
    return lifts


def _normalize_task_probs(task_probs: Mapping[str, float] | None) -> dict[str, float] | None:
    """Normalize finite positive probability mass over canonical ``TASK_TYPES``."""
    if not task_probs:
        return None
    cleaned: dict[str, float] = {}
    total = 0.0
    for raw_key, raw_value in task_probs.items():
        if isinstance(raw_value, bool):
            continue
        try:
            prob = float(raw_value)
        except TypeError, ValueError:
            continue
        if not math.isfinite(prob) or prob <= 0.0:
            continue
        key = str(raw_key).strip().lower()
        if key not in TASK_TYPES:
            continue
        cleaned[key] = cleaned.get(key, 0.0) + prob
        total += prob
    if total <= 0.0:
        return None
    return {key: val / total for key, val in cleaned.items()}


def _clamp_finite_unit(raw_score: Any) -> float | None:
    if raw_score is None or isinstance(raw_score, bool):
        return None
    try:
        value = float(raw_score)
    except TypeError, ValueError:
        return None
    if not math.isfinite(value):
        return None
    return max(0.0, min(1.0, value))


def _quality_prior_scores(
    models: list[str],
    benchmark_quality: dict[str, float] | None = None,
    *,
    task_capabilities: dict[str, dict[str, float]] | None = None,
    task_type: str | None = None,
    task_probs: Mapping[str, float] | None = None,
    base_quality_priors: dict[str, float] | None = None,
    task_weight: float = TASK_QUALITY_WEIGHT,
    agentic_priors: dict[str, float] | None = None,
    is_agentic: bool = False,
    explicit_task_capabilities: dict[str, frozenset[str]] | None = None,
) -> dict[str, float]:
    """Quality prior from benchmark/config data, optionally task-specialized.

    Returns 0.5 (neutral) for unknown models — the experience system learns
    actual quality over time. When ``task_probs`` is provided, the expected
    capability across tasks ``sum_t P(t) * cap(m, t)`` blends into the base
    prior with ``task_weight`` (reducing exactly to hard ``task_type`` lookup
    for a one-hot distribution, while smoothing multi-domain and uncertain
    prompts). On agentic/tool-loop turns (``is_agentic``) for ``coding`` or
    ``general``, models without an explicit manual override use their
    calibrated ``agentic_priors`` instead of the single-turn prior.
    """
    explicit_base: set[str] = set()
    if base_quality_priors:
        priors = {m: float(base_quality_priors.get(m, 0.5)) for m in models}
        explicit_base = {m for m in models if m in base_quality_priors}
    elif benchmark_quality:
        priors = {m: float(benchmark_quality.get(m, 0.5)) for m in models}
        explicit_base = {m for m in models if m in benchmark_quality}
    else:
        priors = {m: 0.5 for m in models}

    normalized_probs = _normalize_task_probs(task_probs)
    use_agentic_hard = bool(
        is_agentic and agentic_priors and (not task_type or task_type in {"coding", "general"})
    )
    if (
        normalized_probs is None
        and (not task_type or not task_capabilities)
        and not use_agentic_hard
    ):
        return priors
    if not task_capabilities and not (is_agentic and agentic_priors):
        return priors

    weight = max(0.0, min(1.0, float(task_weight)))
    default_weight = max(TASK_QUALITY_WEIGHT, 1e-9)
    blended: dict[str, float] = {}

    def _task_score_for(
        model: str,
        target_task: str,
        explicit_keys: frozenset[str],
    ) -> float | None:
        if (
            is_agentic
            and target_task in {"coding", "general"}
            and target_task not in explicit_keys
            and agentic_priors
            and model in agentic_priors
        ):
            return _clamp_finite_unit(agentic_priors[model])
        if task_capabilities:
            caps = task_capabilities.get(model)
            if caps and target_task in caps:
                return _clamp_finite_unit(caps[target_task])
        return None

    for m in models:
        prior = priors[m]
        explicit_keys = (
            explicit_task_capabilities.get(m, frozenset())
            if explicit_task_capabilities is not None
            else frozenset()
        )
        effective_weight = weight if m in explicit_base else min(1.0, weight / default_weight)

        if normalized_probs is not None:
            expected = 0.0
            any_specialized = False
            for t_name, prob in normalized_probs.items():
                score = _task_score_for(m, t_name, explicit_keys)
                if score is not None:
                    expected += prob * score
                    any_specialized = True
                else:
                    expected += prob * prior
            if any_specialized:
                prior = (1.0 - effective_weight) * prior + effective_weight * expected
        else:
            raw_score: float | None = None
            if (
                use_agentic_hard
                and not (task_type and task_type in explicit_keys)
                and agentic_priors
                and m in agentic_priors
            ):
                raw_score = _clamp_finite_unit(agentic_priors[m])
            elif task_type:
                raw_score = _task_score_for(m, task_type, explicit_keys)
            if raw_score is not None:
                prior = (1.0 - effective_weight) * prior + effective_weight * raw_score
        blended[m] = prior
    return blended


def _resolve_live_latency_norm(
    models: list[str],
    provider_stats: Any,
    provider_mapping_keys: dict[str, tuple[str, ...]] | None,
    *,
    stream: bool = False,
) -> dict[str, float]:
    """Normalize live provider latencies to [0, 1] per candidate model.

    Streaming reads the TTFT bucket and scales at 2000ms; non-streaming reads
    TOTAL and scales at 8000ms. Mapping keys are ordered by priority, so the
    first measured key for a model wins; unmeasured models are omitted and keep
    their experience-derived latency.
    """
    if provider_stats is None or not provider_mapping_keys:
        return {}
    from llm_proxy.core.provider_stats import LatencyKind

    kind = LatencyKind.TTFT if stream else LatencyKind.TOTAL
    scale_ms = 2000.0 if stream else 8000.0
    resolved: dict[str, float] = {}
    for model in models:
        keys = provider_mapping_keys.get(model) or ()
        latency_ms: float | None = None
        for key in keys:
            try:
                value = provider_stats.get(key, kind)
            except TypeError:
                try:
                    value = provider_stats.get(key)
                except Exception:
                    value = None
            except Exception:
                value = None
            if value is None:
                continue
            try:
                candidate = float(value)
            except TypeError, ValueError:
                continue
            if math.isfinite(candidate) and candidate >= 0.0:
                latency_ms = candidate
                break
        if latency_ms is None:
            continue
        resolved[model] = min(1.0, latency_ms / scale_ms)
    return resolved


def _quality_prior_evidence_strength(
    quality_estimate: object | None,
    default_prior_n: float,
) -> float:
    """Return pseudo-count strength for external quality priors.

    Benchmark priors are not all equal. An exact, fresh, multi-sample estimate
    should reduce exploration variance more than a fuzzy or unknown prior,
    while still leaving room for local outcome feedback to override it.
    """
    base = max(0.0, float(default_prior_n))
    if quality_estimate is None:
        return base

    try:
        confidence = max(0.0, min(1.0, float(getattr(quality_estimate, "confidence", 0.0))))
    except TypeError, ValueError:
        confidence = 0.0
    try:
        samples = max(0, int(getattr(quality_estimate, "sample_count", 0)))
    except TypeError, ValueError:
        samples = 0

    if confidence <= 0.0 or samples <= 0:
        return base

    # Diminishing returns: 40 external runs should stabilize exploration, but
    # not dominate real local feedback forever.
    external_strength = min(30.0, 5.0 * math.sqrt(float(samples))) * confidence
    return max(base, base + external_strength)


def _dynamic_quality_alignment_weight(
    base_weight: float,
    *,
    mode: RoutingMode,
    tier: Tier,
    complexity: float,
    confidence: float,
    target: ServedQuality,
    step_risk: str,
    agent_pressure: float,
) -> float:
    """Adjust fit pressure only when target fit matters.

    This is intentionally a scoring signal, not a model cap. A model outside
    the target quality can still win when its measured quality/cost is better.
    """
    if mode is not RoutingMode.AUTO:
        return base_weight

    normalized_step_risk = str(step_risk or "normal").strip().lower()
    if target is ServedQuality.ECONOMY and (tier is Tier.SIMPLE or normalized_step_risk == "low"):
        return max(base_weight, 0.22)

    if target is ServedQuality.BALANCED and agent_pressure >= 0.55:
        pressure = max(0.0, min(1.0, (agent_pressure - 0.55) / 0.45))
        low_risk_pressure = 0.5 if normalized_step_risk == "low" else 1.0
        return base_weight + (0.08 * pressure * low_risk_pressure)

    if tier is not Tier.COMPLEX or target is not ServedQuality.PREMIUM:
        return base_weight

    complexity_pressure = max(0.0, min(1.0, (complexity - 0.84) / 0.16))
    confidence_pressure = max(0.0, min(1.0, (confidence - 0.60) / 0.30))
    rescue_pressure = max(0.0, min(1.0, (agent_pressure - 0.55) / 0.45))
    pressure = max(min(complexity_pressure, confidence_pressure), rescue_pressure)
    return base_weight + (0.30 * pressure)


def _dynamic_quality_cost_weight(
    default_weight: float,
    *,
    mode: RoutingMode,
    tier: Tier,
    complexity: float,
    target: ServedQuality,
    step_risk: str,
    agent_pressure: float,
) -> float:
    """Lower marginal quality weight once an economy model is the right fit."""
    if mode is not RoutingMode.AUTO:
        return default_weight
    normalized_step_risk = str(step_risk or "normal").strip().lower()
    if target is not ServedQuality.ECONOMY:
        return default_weight
    if agent_pressure >= 0.55 and normalized_step_risk != "low":
        return default_weight
    if tier is not Tier.SIMPLE and normalized_step_risk != "low":
        return default_weight

    economy_weight = 0.42 + (0.20 * max(0.0, min(1.0, complexity)))
    return min(default_weight, economy_weight)


def _should_sample_candidate_quality(
    *,
    bandit_active: bool,
    mode: RoutingMode,
    tier: Tier,
    candidate_quality: ServedQuality,
    candidate_cost: float,
    cheapest_cost: float,
    bandit_config: BanditConfig,
    features: RoutingFeatures,
) -> bool:
    if not bandit_active:
        return False
    if mode is not RoutingMode.AUTO:
        return True
    if tier is Tier.COMPLEX:
        return True
    if candidate_quality is not ServedQuality.PREMIUM:
        return True

    if cheapest_cost <= 0:
        materially_expensive = candidate_cost > 0
    else:
        materially_expensive = candidate_cost > cheapest_cost * max(
            2.0, float(bandit_config.max_cost_ratio)
        )
    if not materially_expensive:
        return True

    return bool(
        str(features.step_risk or "").strip().lower() == "high"
        or features.continuity_quality_floor is ServedQuality.PREMIUM
    )


def _should_disable_routine_auto_exploration(
    *,
    mode: RoutingMode,
    tier: Tier,
    features: RoutingFeatures,
) -> bool:
    if mode is not RoutingMode.AUTO:
        return False
    if tier is Tier.COMPLEX:
        return False
    return not bool(
        str(features.step_risk or "").strip().lower() == "high"
        or features.continuity_quality_floor is ServedQuality.PREMIUM
    )
