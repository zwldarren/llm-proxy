import asyncio
import logging
import random
from dataclasses import replace
from typing import Any

from llm_proxy.config.types.main import ProxyConfig
from llm_proxy.core.exceptions import ConfigurationError
from llm_proxy.routing import api as routing_api
from llm_proxy.routing.config import (
    DEFAULT_CONFIG,
    bool_setting,
    float_setting,
    int_setting,
    mapping_setting,
)
from llm_proxy.routing.features import _latest_tool_result_message
from llm_proxy.routing.implicit_feedback import count_trailing_tool_failures
from llm_proxy.routing.judge.consult import consult_judge, judge_call_kwargs
from llm_proxy.routing.judge.policy import (
    JudgeConsultation,
    is_human_turn_start,
    plan_judge_consult,
)
from llm_proxy.routing.message_extract import message_text
from llm_proxy.routing.model_experience import ModelExperienceStore
from llm_proxy.routing.pool import build_candidate_pool
from llm_proxy.routing.privacy import detect_request_privacy, private_compliant_models
from llm_proxy.routing.selection.scoring import TASK_QUALITY_WEIGHT
from llm_proxy.routing.selector import (
    MARGINAL_GAIN_SCALE,
    SOFT_LANE_ALIGNMENT_SCALE,
    SOFT_LANE_COST_GAMMA,
)
from llm_proxy.routing.session_state import SessionRoutingState
from llm_proxy.routing.signals.embedding_api import predict_embedding_vote
from llm_proxy.routing.types import (
    RoutingConstraints,
    RoutingDecision,
    RoutingFailureCode,
    RoutingFeatures,
    RoutingInfeasibility,
    RoutingInfeasibleError,
    RoutingMode,
)
from llm_proxy.services import RuntimeServices

logger = logging.getLogger("llm-proxy.routing.resolver")


def _request_requires_tools(request: object) -> bool:
    """True when the request carries a non-empty list/tuple of tool definitions."""
    tools = getattr(request, "tools", None)
    return isinstance(tools, (list, tuple)) and len(tools) > 0


def _last_user_word_count(messages: list[dict]) -> int:
    for message in reversed(messages):
        if isinstance(message, dict) and message.get("role") == "user":
            return len(message_text(message).split())
    return 0


def _embedding_signal_warranted(
    messages: list[dict],
    classification: routing_api.RoutingClassification,
) -> bool:
    """Skip remote embedding I/O for trivial or high-confidence local calls."""
    v2 = classification.v2
    if v2.tier_id == 0 and v2.confidence >= 0.70:
        return False
    if _last_user_word_count(messages) <= 4:
        return False
    votes_agree = (
        not v2.vote_a.abstained
        and not v2.vote_b.abstained
        and v2.vote_a.tier_id == v2.vote_b.tier_id
    )
    if votes_agree:
        return False
    return not (v2.confidence >= 0.80 and v2.tier_id != 3)


async def resolve_virtual_model(
    *,
    mode: RoutingMode,
    messages: list[dict],
    request: Any,
    config: ProxyConfig,
    config_manager: Any,
    services: RuntimeServices,
    request_id: str | None = None,
    mode_weights: dict[str, float] | None = None,
    previous_model: str | None = None,
    conversation_key: str | None = None,
    allowed_models: list[str] | None = None,
    rng: random.Random | None = None,
    session_state: SessionRoutingState | None = None,
) -> RoutingDecision:
    pool = build_candidate_pool(
        config,
        circuit_breaker=services.circuit_breaker(),
        static_cache=services.static_pool_cache(),
    )
    if not pool.available_models:
        raise ConfigurationError(
            "Smart routing is enabled but no models are marked auto_eligible. "
            "Mark at least one model as auto-eligible in the model configuration."
        )

    privacy_cfg = config.smart_routing.privacy
    privacy_rules: tuple[str, ...] = ()
    privacy_models: tuple[str, ...] | None = None
    if bool_setting(privacy_cfg, "enabled", False):
        privacy_rules = detect_request_privacy(messages, privacy_cfg)
        if privacy_rules:
            compliant = private_compliant_models(config, pool.available_models, privacy_cfg)
            if allowed_models is not None:
                api_allowed = set(allowed_models)
                compliant = tuple(model for model in compliant if model in api_allowed)
            if not compliant:
                rules = ",".join(privacy_rules)
                raise RoutingInfeasibleError(
                    RoutingInfeasibility(
                        code=RoutingFailureCode.ALLOWLIST_EXHAUSTED,
                        message=(
                            f"Privacy routing matched sensitive content (rules={rules}), "
                            "but no private-compliant model is available."
                        ),
                        available_model_count=len(pool.available_models),
                        candidate_count=0,
                        constraint_tags=("model-subset",),
                        failed_constraints=("model-subset",),
                    )
                )
            privacy_models = compliant

    effective_allowed: list[str] | None = (
        list(allowed_models) if allowed_models is not None else None
    )
    if privacy_models is not None:
        effective_allowed = list(privacy_models)

    constraints: RoutingConstraints | None = None
    if effective_allowed is not None:
        # Enforce key/user allowlist before spending any judge/signal I/O.
        # An empty list is a valid deny-all restriction (not "unrestricted").
        allowed_set = set(effective_allowed)
        if not any(m in allowed_set for m in pool.available_models):
            raise RoutingInfeasibleError(
                RoutingInfeasibility(
                    code=RoutingFailureCode.ALLOWLIST_EXHAUSTED,
                    message="No routed model satisfied the allowed_models constraint.",
                    available_model_count=len(pool.available_models),
                    candidate_count=0,
                    constraint_tags=("model-subset",),
                    failed_constraints=("model-subset",),
                )
            )
        constraints = RoutingConstraints(allowed_models=tuple(effective_allowed))

    # The process-lifetime store carries the hydrated per-model EWMAs; a fresh
    # store (tests, early startup) reads neutral priors instead of failing.
    experience_store = services.experience_store() or ModelExperienceStore()

    # Classify locally first (including bundled zero-dependency semantic signal),
    # then decide whether this turn is one the judge should settle (ADR-0018).
    sem_cfg = config.smart_routing.semantic_signal
    sem_enabled = bool_setting(sem_cfg, "enabled", True)
    sem_weight = float_setting(sem_cfg, "weight", 0.08)
    sem_path = sem_cfg.asset_path
    sem_min_confidence = float_setting(sem_cfg, "min_confidence", 0.30)
    sem_max_chars = int_setting(sem_cfg, "max_chars", 16000)

    classification = routing_api.classify(
        messages,
        None,
        use_local_semantic=sem_enabled,
        semantic_weight=sem_weight,
        semantic_asset_path=sem_path,
        semantic_min_confidence=sem_min_confidence,
        semantic_max_chars=sem_max_chars,
        has_tool_defs=_request_requires_tools(request),
    )
    emb_cfg = getattr(config.smart_routing, "embedding_signal", None)
    embedding_configured = (
        emb_cfg is not None
        and getattr(emb_cfg, "is_configured", False) is True
        and _embedding_signal_warranted(messages, classification)
    )
    extra_vote = None
    if embedding_configured:
        extra_vote, consultation = await asyncio.gather(
            predict_embedding_vote(
                messages,
                signal_config=emb_cfg,
                config=config,
                services=services,
            ),
            _consult_judge_if_gated(
                classification,
                mode=mode,
                messages=messages,
                config=config,
                services=services,
                is_background=request_is_background(request),
                rng=rng,
                session_state=session_state,
            ),
        )
        if extra_vote is not None and not extra_vote.abstained:
            classification = classification.with_extra_vote(extra_vote, weight=emb_cfg.weight)
    else:
        consultation = await _consult_judge_if_gated(
            classification,
            mode=mode,
            messages=messages,
            config=config,
            services=services,
            is_background=request_is_background(request),
            rng=rng,
            session_state=session_state,
        )

    cap_cfg = config.smart_routing.capabilities
    cap_enabled = bool_setting(cap_cfg, "enabled", True)
    cap_soft_lanes = bool_setting(cap_cfg, "soft_lanes", True)
    cap_soft_lane_alignment_scale = float_setting(
        cap_cfg, "soft_lane_alignment_scale", SOFT_LANE_ALIGNMENT_SCALE
    )
    cap_soft_lane_cost_gamma = float_setting(cap_cfg, "soft_lane_cost_gamma", SOFT_LANE_COST_GAMMA)
    cap_marginal_gain_prior = bool_setting(cap_cfg, "marginal_gain_prior", True)
    cap_marginal_gain_scale = float_setting(cap_cfg, "marginal_gain_scale", MARGINAL_GAIN_SCALE)
    cap_use_escalation = bool_setting(cap_cfg, "use_escalation_prob", True)
    cap_task_weight = float_setting(cap_cfg, "task_weight", TASK_QUALITY_WEIGHT)
    cap_joint_effort = bool_setting(cap_cfg, "joint_effort", True)
    cap_step_effort_scaling = bool_setting(cap_cfg, "step_effort_scaling", True)
    cap_effort_cost = mapping_setting(cap_cfg, "effort_cost_multipliers")
    cap_effort_lifts = mapping_setting(cap_cfg, "effort_quality_lifts")

    decision = routing_api.route(
        messages=messages,
        features=None,
        pool=pool,
        mode=mode,
        config=DEFAULT_CONFIG,
        experience_store=experience_store,
        mode_weights=mode_weights,
        previous_model=previous_model,
        classification=classification,
        judge=consultation,
        degrade=config.smart_routing.graceful_degradation,
        constraints=constraints,
        requires_tools=_request_requires_tools(request),
        provider_stats=services.provider_stats(),
        stream=bool(getattr(request, "stream", False)),
        use_capabilities=cap_enabled,
        soft_lanes=cap_soft_lanes,
        soft_lane_alignment_scale=cap_soft_lane_alignment_scale,
        soft_lane_cost_gamma=cap_soft_lane_cost_gamma,
        marginal_gain_prior=cap_marginal_gain_prior,
        marginal_gain_scale=cap_marginal_gain_scale,
        use_escalation_prob=cap_use_escalation,
        task_weight=cap_task_weight,
        joint_effort=cap_joint_effort,
        step_effort_scaling=cap_step_effort_scaling,
        effort_cost_multipliers=cap_effort_cost,
        effort_quality_lifts=cap_effort_lifts,
        cache_stickiness=config.smart_routing.cache_stickiness,
        session_state=session_state,
    )

    # The conversation key is application-layer context: ``route()`` stays a pure
    # function of the request, so the key rides back on the decision for the log.
    if conversation_key is not None:
        decision = replace(decision, conversation_key=conversation_key)

    if privacy_rules and constraints is not None:
        note = f"privacy=restricted({','.join(privacy_rules)})"
        notes = [*list(getattr(decision, "guardrail_notes", None) or []), note]
        decision = replace(decision, guardrail_notes=notes, constraints=constraints)

    return decision


def request_is_background(request: object) -> bool:
    """True when the client polls for this request's answer instead of waiting.

    The OpenResponses protocol's ``background`` mode returns immediately and lets
    the caller poll ``GET /v1/responses/{id}``; such a turn has no client latency
    budget for the judge to spend, so it is never judged (ADR-0018). ``is True``,
    not truthiness, so a foreground ``background: None`` and a request object
    without the attribute at all both read as foreground.
    """
    return getattr(request, "background", False) is True


def _pivotal_tool_context(
    messages: list[dict],
    features: RoutingFeatures,
) -> tuple[bool, str | None, dict[str, Any] | None]:
    """Detect verification failures, repeated tool errors, or high pressure in a tool loop."""
    if is_human_turn_start(messages):
        return False, None, None
    has_tool_traffic = features.has_tool_results or any(
        isinstance(m, dict) and (m.get("role") == "tool" or m.get("tool_calls")) for m in messages
    )
    if not has_tool_traffic:
        return False, None, None

    consecutive_failures = count_trailing_tool_failures(messages)
    reasons: list[str] = []
    if features.verification_failed:
        reasons.append("verification-failed")
    if consecutive_failures >= 2:
        reasons.append("consecutive-tool-failures")
    if features.agent_pressure >= 0.70:
        reasons.append("agent-pressure")
    if not reasons:
        return False, None, None

    recent_tools: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        for call in message.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            function = call.get("function")
            name = (function.get("name") if isinstance(function, dict) else None) or call.get(
                "name"
            )
            if name:
                recent_tools.append(str(name))
        if message.get("role") == "tool" and message.get("name"):
            recent_tools.append(str(message["name"]))

    _tool_msg, tool_text, tool_command = _latest_tool_result_message(messages)
    excerpt = tool_text or tool_command
    summary = {
        "tool_steps": max(features.agent_step_count, len(recent_tools)),
        "consecutive_failures": consecutive_failures,
        "failure_kind": features.failure_kind or reasons[0],
        "recent_tools": recent_tools[-5:],
        "latest_error_excerpt": excerpt[:600],
    }
    return True, "+".join(reasons), summary


async def _consult_judge_if_gated(
    classification: routing_api.RoutingClassification,
    *,
    mode: RoutingMode,
    messages: list[dict],
    config: ProxyConfig,
    services: RuntimeServices,
    is_background: bool = False,
    rng: random.Random | None = None,
    session_state: SessionRoutingState | None = None,
) -> JudgeConsultation | None:
    """Consult the routing judge when the gate says this turn is ambiguous.

    Returns ``None`` in the common no-consult case: not configured, wrong mode,
    skipped follow-up/tool step, budget or cooldown bound, or gate did not fire.
    """
    judge_config = config.smart_routing.judge
    is_pivotal, pivotal_reason, trajectory_summary = _pivotal_tool_context(
        messages, classification.features
    )
    steps_since_last_judge = (
        session_state.step_count - session_state.last_judge_step
        if session_state is not None and session_state.last_judge_step >= 0
        else None
    )
    plan = plan_judge_consult(
        judge_config,
        mode=mode,
        messages=messages,
        confidence=classification.v2.confidence,
        complexity=classification.v2.complexity,
        sample=rng.random() if rng is not None else random.random(),
        is_background=is_background,
        session_judge_calls=session_state.judge_calls if session_state is not None else 0,
        steps_since_last_judge=steps_since_last_judge,
        last_judged_user_text=(
            session_state.last_user_text
            if session_state is not None and session_state.step_count > 0
            else None
        ),
        is_pivotal_tool_step=is_pivotal,
        pivotal_reason=pivotal_reason,
    )
    if not plan.consult:
        logger.debug("Routing judge skipped: %s", plan.reason)
        return None

    return await consult_judge(
        plan,
        messages=messages,
        judge=judge_config,
        trajectory_summary=(trajectory_summary if plan.reason.startswith("pivotal:") else None),
        **judge_call_kwargs(config, services, judge=judge_config),
    )
