"""Public API: the ``route()`` orchestration entry point.

Agent gating (design §7.2): the agent-specific floor/cap branches
(pressure-rescue floor, contextual follow-up floor, final-verification floor,
early-semantic-failure cap, routine-success cap) execute only when the request
is part of a tool loop (``features.has_tools`` or
``features.agent_step_count > 0``). Non-agent chat skips those branches; the
structured-output floor, vision floor, substance floors and
``_apply_tier_bounds``/``_derive_tier`` always run.
"""

import random
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from llm_proxy.config.types.smart_routing import RoutingCacheStickinessConfig
from llm_proxy.routing.config import (
    DEFAULT_CONFIG,
    get_bandit_config,
    get_selection_weights,
)
from llm_proxy.routing.decision.calibration import PlattCalibrator, load_calibration_temperature
from llm_proxy.routing.decision.ensemble import Ensemble
from llm_proxy.routing.ensemble_policy import (
    complex_reasoning_shape_for_ask,
    is_continuation_relay,
    is_sidechannel_chore,
    is_simple_factual_lookup,
    long_context_complexity_floor,
    metadata_signal_weight,
    multiturn_complexity_floor,
    should_cap_structural_high,
    structural_signal_weight,
    word_count,
)
from llm_proxy.routing.features import (
    _latest_tool_result_message,
    _message_text,
    _tool_result_is_verification_failure,
    extract_routing_features,
    messages_contextual_followup_floor,
)
from llm_proxy.routing.judge.policy import (
    JudgeConsultation,
    is_human_turn_start,
    is_topic_shift,
    reference_user_text,
)
from llm_proxy.routing.selector import (
    MARGINAL_GAIN_SCALE,
    SOFT_LANE_ALIGNMENT_SCALE,
    SOFT_LANE_COST_GAMMA,
    TASK_QUALITY_WEIGHT,
    _derive_tier,
    select_from_pool,
)
from llm_proxy.routing.semantic_local import SemanticLocalPrediction, get_default_semantic_signal
from llm_proxy.routing.session_state import SessionRoutingState
from llm_proxy.routing.signal_tuning import (
    DEFAULT_SIGNAL_TUNING,
    extract_closed_form_ask,
    is_closed_form_ask,
    system_prompt_has_structured_output_constraint,
    text_substance_score,
    vision_prompt_needs_medium_floor,
)
from llm_proxy.routing.signals.metadata import MetadataSignal
from llm_proxy.routing.signals.structural import StructuralSignal
from llm_proxy.routing.structural import estimate_tokens
from llm_proxy.routing.text_context import RoutingTextContext
from llm_proxy.routing.types import (
    CandidatePool,
    MediaDemand,
    RoutingConfig,
    RoutingConstraints,
    RoutingDecision,
    RoutingFeatures,
    RoutingMode,
    Tier,
    TierVote,
    pressure_rescue_active,
    pressure_rescue_premium_window,
)

_TIER_ID_TO_COMPLEXITY: frozendict[int, float] = frozendict({0: 0.0, 1: 0.40, 2: 0.68, 3: 0.90})
_TIER_ORDER: frozendict[Tier, int] = frozendict({Tier.SIMPLE: 0, Tier.MEDIUM: 1, Tier.COMPLEX: 2})
_PRESSURE_RESCUE_NEXT_TIER: frozendict[Tier, Tier] = frozendict(
    {
        Tier.SIMPLE: Tier.MEDIUM,
        Tier.MEDIUM: Tier.COMPLEX,
        Tier.COMPLEX: Tier.COMPLEX,
    }
)
_PUBLIC_TIER_COMPLEXITY: frozendict[Tier, float] = frozendict(
    {
        Tier.SIMPLE: 0.0,
        Tier.MEDIUM: 0.40,
        Tier.COMPLEX: 0.68,
    }
)

_DEFAULT_MAX_OUTPUT_TOKENS = 4096

# Signal A (metadata) and B (structural) are cheap and stateless; eagerly
# initialized at load time to avoid check-then-create races under concurrency.
_v2_sig_a: MetadataSignal = MetadataSignal()
_v2_sig_b: StructuralSignal = StructuralSignal()


# fmt: off
def _get_sig_a() -> MetadataSignal: return _v2_sig_a
def _get_sig_b() -> StructuralSignal: return _v2_sig_b
# fmt: on


# Calibrator singleton, lazily created: the vendored temperature asset deploys
# to the platform data dir on first read, which must not happen at import time.
_calibrator: PlattCalibrator | None = None


def _get_calibrator() -> PlattCalibrator:
    global _calibrator
    if _calibrator is None:
        _calibrator = PlattCalibrator(temperature=load_calibration_temperature())
    return _calibrator


def _derive_prompt(messages: list[dict[str, Any]] | None) -> str:
    """Best-effort current-turn prompt for token estimation/selection: the
    latest user turn, falling back to the latest message."""
    for message in reversed(messages or []):
        if isinstance(message, dict) and message.get("role") == "user":
            return _message_text(message.get("content"))
    if messages:
        last = messages[-1]
        if isinstance(last, dict):
            return _message_text(last.get("content"))
    return ""


def _estimate_conversation_tokens(messages: list[dict[str, Any]] | None) -> int:
    """Estimate tokens for the **full** conversation, not just the last user message."""
    if not messages:
        return 0
    msg_token_overhead = 4
    total = 0
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content", "")
        text = _message_text(content)
        total += estimate_tokens(text)
        total += msg_token_overhead
    return total


def _content_part_types(node: Any, depth: int = 0) -> list[str]:
    """Every content-part type under one message, including nested tool content.

    A media part can arrive inside a tool result (Anthropic ``tool_result.content``,
    Responses ``function_call_output.output``), and it still needs a model that can
    read it, so the walk descends into those two fields.
    """
    if depth > 4:
        return []
    if isinstance(node, list):
        return [part for item in node for part in _content_part_types(item, depth + 1)]
    if not isinstance(node, dict):
        return []
    types = [node["type"]] if isinstance(node.get("type"), str) else []
    for key in ("content", "output"):
        nested = node.get(key)
        if isinstance(nested, (list, dict)):
            types.extend(_content_part_types(nested, depth + 1))
    return types


def _message_media_demand(messages: list[dict[str, Any]] | None) -> MediaDemand:
    """Media modalities the conversation carries, from its content-part types."""
    part_types: list[str] = []
    for msg in messages or []:
        if isinstance(msg, dict):
            # The walk covers a message's ``content`` and a Responses
            # ``function_call_output``'s ``output`` alike.
            part_types.extend(_content_part_types(msg))
    return MediaDemand.from_part_types(part_types)


def _enrich_features_from_messages(
    features: RoutingFeatures,
    messages: list[dict[str, Any]] | None,
    *,
    max_output_tokens: int,
) -> RoutingFeatures:
    """Preserve caller-provided features while honoring explicit latest failures."""
    if not messages:
        return features

    inferred = extract_routing_features(messages, max_output_tokens=max_output_tokens)
    if not inferred.verification_failed:
        return features

    tier_floor = features.tier_floor
    if tier_floor is None or _TIER_ORDER[tier_floor] < _TIER_ORDER[Tier.MEDIUM]:
        tier_floor = Tier.MEDIUM

    return replace(
        features,
        has_tool_results=features.has_tool_results or inferred.has_tool_results,
        step_risk="high",
        is_agentic=features.is_agentic or inferred.is_agentic,
        is_coding=features.is_coding or inferred.is_coding,
        tier_floor=tier_floor,
        tier_cap=None,
        tier_cap_reason="",
        agent_step_count=max(features.agent_step_count, inferred.agent_step_count),
        agent_pressure=max(features.agent_pressure, inferred.agent_pressure),
        verification_failed=True,
        failure_kind=inferred.failure_kind or features.failure_kind,
    )


def _apply_tier_bounds(
    complexity: float,
    *,
    tier_floor: Tier | None,
    tier_cap: Tier | None,
) -> tuple[float, list[str]]:
    bounded = complexity
    notes: list[str] = []
    effective_tier = _derive_tier(bounded)

    if tier_floor is not None and _TIER_ORDER[effective_tier] < _TIER_ORDER[tier_floor]:
        bounded = _PUBLIC_TIER_COMPLEXITY[tier_floor]
        effective_tier = tier_floor
        notes.append(f"tier-floor={tier_floor.value}")

    if tier_cap is not None and _TIER_ORDER[effective_tier] > _TIER_ORDER[tier_cap]:
        bounded = _PUBLIC_TIER_COMPLEXITY[tier_cap]
        notes.append(f"tier-cap={tier_cap.value}")

    return bounded, notes


def _agent_pressure_supports_rescue(features: RoutingFeatures) -> bool:
    return pressure_rescue_active(
        agent_pressure=features.agent_pressure,
        agent_step_count=features.agent_step_count,
        has_tool_results=features.has_tool_results,
        is_agentic=features.is_agentic,
        is_coding=features.is_coding,
    )


def _pressure_rescue_tier_floor(
    v2: V2ClassifyResult,
    features: RoutingFeatures,
) -> tuple[Tier | None, str | None]:
    if not _agent_pressure_supports_rescue(features):
        return None, None

    predicted_tier = _derive_tier(v2.complexity)

    if features.verification_failed:
        return Tier.COMPLEX, "agent-pressure-floor=COMPLEX(verification-failed)"

    if not pressure_rescue_premium_window(
        agent_pressure=features.agent_pressure,
        agent_step_count=features.agent_step_count,
        has_tool_results=features.has_tool_results,
        is_agentic=features.is_agentic,
        is_coding=features.is_coding,
    ):
        return None, None

    rescue_floor = _PRESSURE_RESCUE_NEXT_TIER[predicted_tier]
    cap_reason = str(features.tier_cap_reason or "").strip().lower()
    if (
        cap_reason in {"routine-success", "short-observation", "recoverable-tool-error"}
        and predicted_tier is not Tier.COMPLEX
    ):
        return None, None
    return rescue_floor, f"agent-pressure-floor={rescue_floor.value}(from={predicted_tier.value})"


def _soften_tier_cap_for_agent_state(
    v2: V2ClassifyResult,
    features: RoutingFeatures,
    tier_cap: Tier | None,
    pressure_rescue_floor: Tier | None,
) -> tuple[Tier | None, str | None]:
    if tier_cap is None:
        return tier_cap, None

    predicted_tier = _derive_tier(v2.complexity)
    pressure_support = features.agent_pressure >= 0.55 and v2.tier_id >= 2
    high_risk_support = features.step_risk == "high" and v2.tier_id >= 2
    cap_reason = str(features.tier_cap_reason or "").strip().lower()
    rescue_exceeds_cap = (
        pressure_rescue_floor is not None
        and _TIER_ORDER[pressure_rescue_floor] > _TIER_ORDER[tier_cap]
    )

    if cap_reason == "environment-or-routine":
        if str(features.step_risk or "").strip().lower() == "low":
            return tier_cap, f"tier-cap-preserved({cap_reason}:low-risk-step)"
        routine_pressure_support = features.agent_pressure >= 0.65 and v2.tier_id >= 3
        if not routine_pressure_support:
            return tier_cap, f"tier-cap-preserved({cap_reason})"
    elif cap_reason in {
        "environment-recovery",
        "invocation-recovery",
        "suggestion-mode",
        "title-generation",
    }:
        return tier_cap, f"tier-cap-preserved({cap_reason})"
    elif cap_reason == "low-risk":
        standalone_complex_support = (
            not features.has_tool_results
            and not features.is_agentic
            and v2.tier_id >= 2
            and predicted_tier is Tier.COMPLEX
            and v2.confidence >= 0.25
        )
        if standalone_complex_support:
            return None, "tier-cap-softened(current-complex-evidence)"
        pressure_cap_support = rescue_exceeds_cap and (v2.tier_id >= 1 or v2.confidence >= 0.30)
        if pressure_cap_support:
            return None, f"tier-cap-softened(agent-pressure={features.agent_pressure:.2f})"
        return tier_cap, f"tier-cap-preserved({cap_reason})"
    elif cap_reason in {
        "routine-success",
        "short-observation",
        "recoverable-tool-error",
    }:
        pressure_cap_support = rescue_exceeds_cap and (v2.tier_id >= 1 or v2.confidence >= 0.30)
        if pressure_cap_support:
            return None, f"tier-cap-softened(agent-pressure={features.agent_pressure:.2f})"
        return tier_cap, f"tier-cap-preserved({cap_reason})"

    if _TIER_ORDER[predicted_tier] <= _TIER_ORDER[tier_cap]:
        return tier_cap, None

    if pressure_support or high_risk_support:
        reasons: list[str] = []
        if pressure_support:
            reasons.append(f"agent-pressure={features.agent_pressure:.2f}")
        if high_risk_support:
            reasons.append("risk=high")
        return None, "tier-cap-softened(" + ",".join(reasons) + ")"

    return tier_cap, None


def _strongest_non_structural_tier(vote_a: TierVote) -> int | None:
    supported: list[int] = []
    if not vote_a.abstained and vote_a.tier_id is not None and vote_a.confidence >= 0.65:
        supported.append(vote_a.tier_id)
    return max(supported) if supported else None


def _row_latest_user_text(row: dict[str, Any]) -> str:
    for message in reversed(row.get("messages", [])):
        if not isinstance(message, dict):
            continue
        if message.get("role") == "user":
            return _message_text(message.get("content"))
    return ""


def _row_closed_form_ask_text(row: dict[str, Any]) -> str | None:
    """The bounded selection ask of the latest user turn, when one exists.

    Either the terminal block of a long message (the material behind it is
    reference volume) or a turn that is itself a bounded selection question.
    When one exists, the substance/structural floors stand down: they exist
    for implementation/design asks, not selection over supplied material.
    """
    text = _row_latest_user_text(row)
    ask = extract_closed_form_ask(text)
    if ask is not None:
        return ask
    # The "turn is itself a bounded selection question" shape only holds for a
    # short question turn: running the marker test over a long message would
    # stand the floors down on any pasted volume that merely mentions a marker.
    if len(text) <= DEFAULT_SIGNAL_TUNING.closed_form_ask_min_chars and is_closed_form_ask(text):
        return text
    return None


def _row_has_structured_system_prompt(row: dict[str, Any]) -> bool:
    for message in row.get("messages", []):
        if not isinstance(message, dict):
            continue
        if message.get("role") != "system":
            continue
        if system_prompt_has_structured_output_constraint(_message_text(message.get("content"))):
            return True
    return False


def _allow_short_structural_medium_floor(row: dict[str, Any]) -> bool:
    """Signal B's soft medium floor only for short asks with real substance.

    Short prompts like "write one subject line" often trip the structural
    classifier's medium band; substance checks keep the floor from inflating
    trivial asks. A closed-form ask (yes/no directive, lettered options) is a
    selection task, not an implementation ask, so the floor never applies to it.
    """
    if _row_closed_form_ask_text(row) is not None:
        return False
    if _row_has_structured_system_prompt(row):
        return True
    text = _row_latest_user_text(row)
    if not text.strip():
        return True
    if text_substance_score(text) >= DEFAULT_SIGNAL_TUNING.short_medium_substance_score:
        return True
    return len(text.split()) > 15 and text_substance_score(text) > 0.0


def _latest_tool_text_and_command(
    messages: list[dict[str, Any]] | None,
) -> tuple[str, str]:
    _message, text, command = _latest_tool_result_message(messages)
    return text, command


def _messages_have_explicit_final_verification_failure(
    messages: list[dict[str, Any]] | None,
) -> bool:
    text, command = _latest_tool_text_and_command(messages)
    lowered = f"{command}\n{text}".lower()
    return bool("final verification" in lowered and _tool_result_is_verification_failure(text))


def _messages_need_vision_analysis_floor(messages: list[dict[str, Any]] | None) -> bool:
    if not messages:
        return False
    has_vision = False
    text_parts: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, list):
            for item in content:
                if not isinstance(item, dict):
                    continue
                if item.get("type") in {"image_url", "input_image"}:
                    has_vision = True
                if item.get("type") in {"text", "input_text"}:
                    text_parts.append(str(item.get("text") or ""))
        elif isinstance(content, str):
            text_parts.append(content)
    if not has_vision:
        return False
    return vision_prompt_needs_medium_floor(
        has_vision=True,
        prompt="\n".join(text_parts),
    )


def _cap_uncorroborated_structural_high(
    row: dict[str, Any],
    vote_a: TierVote,
    vote_b: TierVote,
    extra_vote: TierVote | None = None,
    *,
    is_closed_form: bool = False,
) -> tuple[TierVote, bool, int | None]:
    """Cap uncorroborated structural-high votes unless reasoning or Signal C backs them."""
    text_ctx: RoutingTextContext | None = row.get("text_context")
    user_text = text_ctx.stripped_user_text if text_ctx is not None else _row_latest_user_text(row)
    class_text = text_ctx.classification_text_and_system()[0] if text_ctx is not None else user_text
    return should_cap_structural_high(
        row,
        vote_a,
        vote_b,
        extra_vote,
        has_complex_reasoning_shape=complex_reasoning_shape_for_ask(
            user_text, class_text, is_closed_form
        ),
        is_closed_form=is_closed_form,
    )


@dataclass(frozen=True)
class V2ClassifyResult:
    complexity: float
    confidence: float
    tier_id: int
    method: str
    signals_text: tuple[str, ...]
    vote_a: TierVote
    vote_b: TierVote
    vote_c: TierVote | None = None
    task_type: str | None = None
    task_probs: dict[str, float] | None = None
    escalation_prob: float | None = None
    local_vote: TierVote | None = None


@dataclass(frozen=True, slots=True)
class _V2Inputs:
    """Everything the signal ensemble needs once per classification pass.

    Stored alongside the result so an extra vote (remote Signal C) can be merged
    by recomputing only the pure ensemble step, never text features, Signal B or
    local semantic inference a second time.
    """

    row: dict[str, Any]
    text_ctx: RoutingTextContext
    closed_form_ask: str | None
    is_closed: bool
    latest: str
    classification_text: str
    has_tools_any: bool
    vote_a: TierVote
    vote_b: TierVote
    struct_complexity: float
    chore: str | None
    simple_lookup: bool
    reasoning_shape: bool
    high_substance: bool
    semantic_vote: TierVote | None
    task_type: str | None
    task_probs: dict[str, float] | None
    escalation_prob: float | None
    risk_tolerance: float
    semantic_weight: float


@dataclass(frozen=True, slots=True)
class RoutingClassification:
    """One classification pass: the features extracted, and the ensemble on them.

    Callers that need the ensemble's verdict *before* routing — the judge gate
    does, since it decides whether to ask a second model — classify once and pass
    the result to :func:`route`, so the confidence the gate acts on is the
    confidence the decision was made from.
    """

    features: RoutingFeatures
    v2: V2ClassifyResult
    conversation_tokens: int = 0
    _v2_inputs: _V2Inputs | None = field(default=None, repr=False, compare=False)

    def with_extra_vote(
        self,
        extra_vote: TierVote | None,
        *,
        weight: float = 0.35,
    ) -> RoutingClassification:
        """Merge an extra signal vote without recomputing features or signals."""
        if extra_vote is None or extra_vote.abstained or self._v2_inputs is None:
            return self
        inputs = self._v2_inputs
        v2 = _v2_ensemble(
            inputs,
            extra_vote=extra_vote,
            extra_vote_weight=weight,
            risk_tolerance=inputs.risk_tolerance,
            semantic_weight=inputs.semantic_weight,
        )
        return replace(self, v2=v2)


def _build_signal_row(
    messages: list[dict[str, Any]] | None,
    routing_features: RoutingFeatures | None,
) -> dict[str, Any]:
    """Row dict for v2 signals from the message list.

    The source's ``prompt``/``system_prompt`` inputs are dropped (this port
    always has ``messages``); empty messages make the signals abstain or fall
    back to tier-0 metadata.
    """
    msgs: list[dict[str, Any]] = []
    if messages:
        for m in messages:
            normalized = dict(m)  # preserve tool_calls, tool_call_id, name, etc.
            content = normalized.get("content", "")
            if not isinstance(content, str):
                if isinstance(content, list):
                    parts = []
                    has_multimodal = False
                    for p in content:
                        if isinstance(p, dict):
                            p_type = p.get("type")
                            if p_type in {"text", "input_text"}:
                                parts.append(p.get("text", ""))
                            elif p_type in {
                                "input_image",
                                "image",
                                "image_url",
                                "input_file",
                                "input_audio",
                                "input_video",
                            }:
                                has_multimodal = True
                            elif p_type == "tool_result":
                                result_content = p.get("content", "")
                                if isinstance(result_content, str):
                                    parts.append(result_content)
                                elif isinstance(result_content, list):
                                    for item in result_content:
                                        if isinstance(item, dict) and item.get("type") == "text":
                                            parts.append(item.get("text", ""))
                        elif not isinstance(p, (dict, str)) and hasattr(p, "text"):
                            parts.append(getattr(p, "text", ""))
                        elif isinstance(p, str):
                            parts.append(p)
                    content = " ".join(parts)
                    # Preserve multimodal marker for signals to not abstain
                    if not content and has_multimodal:
                        content = "[multimodal_content]"
                else:
                    content = str(content)
                normalized["content"] = content
            msgs.append(normalized)

    msg_count = len(msgs)
    step_index = max(1, msg_count // 2)
    total_steps = max(step_index + 3, 10)

    scenario = "general"
    if routing_features:
        if routing_features.is_coding:
            scenario = "code_swe"
        elif routing_features.step_type == "tool-result-followup":
            scenario = "general_agent"

    return {
        "messages": msgs,
        "benchmark": "",
        "scenario": scenario,
        "step_index": step_index,
        "total_steps": total_steps,
        "routing_features": routing_features,
    }


_TIER_CONT_ANCHORS: frozendict[int, tuple[float, float]] = frozendict(
    {
        0: (0.01, 0.30),
        1: (0.34, 0.65),
        2: (0.68, 0.81),
        3: (0.82, 0.97),
    }
)


_SIMPLE_FACT_EXCLUDE_RE = re.compile(
    r"\b(?:more|less|fewer)\s+.*\bthan\b|\bwhen\b|\bwho\s+(?:worked|spent|was\s+in|became)\b"
    r"|\bhow\s+much\b|\bposition\b|\bheld\b|\bresponsible\b|\buntil\b|\bcompared\b"
    r"|\bdifferent\s+stages\b|\bnationality\b",
    re.IGNORECASE,
)


def _is_single_hop_fact_lookup(text: str) -> bool:
    s = (text or "").strip()
    if not s or "?" not in s or len(s) > 200 or len(s.split()) > 24:
        return False
    if not is_simple_factual_lookup(s, s, len(s.split())):
        return False
    return not bool(_SIMPLE_FACT_EXCLUDE_RE.search(s))


def _local_semantic_predict(
    text_ctx: RoutingTextContext,
    *,
    enabled: bool = True,
    asset_path: str | None = None,
    max_chars: int = 16000,
    min_confidence: float = 0.30,
) -> SemanticLocalPrediction | None:
    """Run bundled Model2Vec local semantic signal on a suitable text excerpt.

    ``min_confidence`` is accepted for callers that still pass it, but the gate
    lives on the discrete tier vote (:func:`_v2_prepare`): a low-confidence
    reading still contributes its continuous escalation probability and task
    type while abstaining from the vote cast.
    """
    del min_confidence
    if not enabled or not text_ctx.stripped_user_text.strip():
        return None
    if text_ctx.tool_result_count > 0 and is_continuation_relay(text_ctx.stripped_user_text):
        return None

    if text_ctx.user_turn_count > 4:
        users = [
            str(m.get("content") or "")
            for m in text_ctx.messages
            if isinstance(m, dict) and m.get("role") == "user"
        ]
        head = (users[0] if users else "")[:1200]
        tail = "\n".join(users[-4:])[:2200]
        text = f"{head}\n{tail}"
    elif text_ctx.user_turn_count >= 2 and text_ctx.conversation_tokens > 4000:
        # Long reference doc(s) followed by a question: keep a bounded context
        # excerpt alongside the ask so the semantic head sees the domain.
        first_user = ""
        for m in text_ctx.messages:
            if isinstance(m, dict) and m.get("role") == "user":
                first_user = str(m.get("content") or "")
                break
        text = f"{first_user[:1200]}\n\n{text_ctx.stripped_user_text[:2000]}"
    else:
        text = text_ctx.stripped_user_text

    signal = (
        get_default_semantic_signal(Path(asset_path))
        if asset_path
        else get_default_semantic_signal()
    )
    if signal is None:
        return None
    return signal.predict(text, max_chars=max_chars)


def _v2_prepare(
    messages: list[dict[str, Any]] | None,
    routing_features: RoutingFeatures | None,
    risk_tolerance: float = 0.5,
    *,
    text_ctx: RoutingTextContext | None = None,
    local_semantic: SemanticLocalPrediction | None = None,
    use_local_semantic: bool = True,
    semantic_weight: float = 0.08,
    semantic_min_confidence: float = 0.30,
    semantic_max_chars: int = 16000,
    has_tool_defs: bool = False,
) -> _V2Inputs:
    """Compute the expensive classification inputs once for the signal ensemble."""
    row = _build_signal_row(messages, routing_features)
    if text_ctx is None:
        text_ctx = RoutingTextContext.from_messages(
            row.get("messages", []), has_tool_defs=has_tool_defs
        )
    text_ctx.ensure_structural()
    row["text_context"] = text_ctx

    closed_form_ask = _row_closed_form_ask_text({"messages": row["messages"]})
    if text_ctx.stripped_user_text and len(text_ctx.stripped_user_text) != len(
        _row_latest_user_text({"messages": row["messages"]})
    ):
        closed_form_ask = extract_closed_form_ask(text_ctx.stripped_user_text)
        if closed_form_ask is None and (
            len(text_ctx.stripped_user_text) <= DEFAULT_SIGNAL_TUNING.closed_form_ask_min_chars
            and is_closed_form_ask(text_ctx.stripped_user_text)
        ):
            closed_form_ask = text_ctx.stripped_user_text
    is_closed = closed_form_ask is not None
    latest = text_ctx.stripped_user_text
    classification_text = closed_form_ask if closed_form_ask is not None else latest

    has_tool_activity = text_ctx.tool_result_count > 0 or text_ctx.tool_call_count > 0
    has_tools_any = has_tool_activity or has_tool_defs or text_ctx.has_tool_defs

    vote_a = _get_sig_a().predict(row)
    sig_b = _get_sig_b()
    if hasattr(sig_b, "predict_details"):
        vote_b, struct_complexity = sig_b.predict_details(row)
    else:
        vote_b = sig_b.predict(row)
        struct_complexity = _TIER_ID_TO_COMPLEXITY.get(vote_b.tier_id or 1, 0.40) / 0.90

    chore = is_sidechannel_chore(text_ctx.system_prompt, latest)
    simple_lookup = is_simple_factual_lookup(
        latest, classification_text, word_count(classification_text)
    )
    reasoning_shape = complex_reasoning_shape_for_ask(latest, classification_text, is_closed)
    high_substance = (
        text_ctx.text_high_substance >= DEFAULT_SIGNAL_TUNING.high_substance_score and not is_closed
    )

    semantic_vote: TierVote | None = None
    task_type: str | None = None
    task_probs: dict[str, float] | None = None
    escalation_prob: float | None = None
    sem_pred = local_semantic
    if use_local_semantic and sem_pred is None and chore is None:
        sem_pred = _local_semantic_predict(
            text_ctx,
            max_chars=semantic_max_chars,
            min_confidence=semantic_min_confidence,
        )
    if sem_pred is not None and chore is None:
        esc = sem_pred.escalation_prob
        p_s = sem_pred.tier_probs.get("SIMPLE", 0.0)
        p_c = sem_pred.tier_probs.get("COMPLEX", 0.0)
        # Conservative, precision-first semantic tier votes: static mean-pooled
        # embeddings are strongest at simple-vs-complex separation, weaker on
        # fine-grained MATH Lv3/Lv4 boundaries, so only extreme votes join the
        # ensemble and medium-confidence ones abstain. task_type and
        # escalation_prob still feed model selection directly below; the
        # configured confidence floor gates only the discrete vote.
        if sem_pred.confidence >= semantic_min_confidence:
            if (
                (esc < 0.18 and p_s >= 0.45) or (esc < 0.35 and p_s >= 0.75)
            ) and not reasoning_shape:
                semantic_vote = TierVote(tier_id=0, confidence=min(0.95, max(0.70, p_s)))
            elif esc > 0.86 and p_c >= 0.65 and not simple_lookup and not is_closed:
                semantic_vote = TierVote(tier_id=2, confidence=min(0.92, max(0.70, p_c)))
        task_type = sem_pred.task_type
        task_probs = dict(sem_pred.task_probs) if sem_pred.task_probs else None
        escalation_prob = esc

    return _V2Inputs(
        row=row,
        text_ctx=text_ctx,
        closed_form_ask=closed_form_ask,
        is_closed=is_closed,
        latest=latest,
        classification_text=classification_text,
        has_tools_any=has_tools_any,
        vote_a=vote_a,
        vote_b=vote_b,
        struct_complexity=struct_complexity,
        chore=chore,
        simple_lookup=simple_lookup,
        reasoning_shape=reasoning_shape,
        high_substance=high_substance,
        semantic_vote=semantic_vote,
        task_type=task_type,
        task_probs=task_probs,
        escalation_prob=escalation_prob,
        risk_tolerance=risk_tolerance,
        semantic_weight=semantic_weight,
    )


def _v2_ensemble(
    inputs: _V2Inputs,
    *,
    extra_vote: TierVote | None = None,
    extra_vote_weight: float = 0.35,
    risk_tolerance: float = 0.5,
    semantic_weight: float = 0.08,
) -> V2ClassifyResult:
    """Pure ensemble/floor assembly from prepared inputs (no feature extraction)."""
    row = inputs.row
    text_ctx = inputs.text_ctx
    closed_form_ask = inputs.closed_form_ask
    is_closed = inputs.is_closed
    latest = inputs.latest
    has_tools_any = inputs.has_tools_any
    vote_a = inputs.vote_a
    vote_b = inputs.vote_b
    struct_complexity = inputs.struct_complexity
    chore = inputs.chore
    simple_lookup = inputs.simple_lookup
    reasoning_shape = inputs.reasoning_shape
    high_substance = inputs.high_substance
    semantic_vote = inputs.semantic_vote
    task_type = inputs.task_type
    escalation_prob = inputs.escalation_prob

    corroborator = extra_vote
    if (
        semantic_vote is not None
        and not semantic_vote.abstained
        and (
            corroborator is None
            or corroborator.abstained
            or (semantic_vote.tier_id or 0) > (corroborator.tier_id or 0)
        )
    ):
        corroborator = semantic_vote

    effective_vote_b, structural_high_capped, structural_cap_tier = (
        _cap_uncorroborated_structural_high(
            row,
            vote_a,
            vote_b,
            corroborator,
            is_closed_form=is_closed,
        )
    )

    w_a = metadata_signal_weight(has_tools_any, text_ctx.msg_count, text_ctx.user_turn_count)
    votes: list[TierVote] = [vote_a]
    weights: list[float] = [w_a]
    if not effective_vote_b.abstained:
        votes.append(effective_vote_b)
        weights.append(
            structural_signal_weight(
                has_tools_any, effective_vote_b.tier_id, effective_vote_b.confidence
            )
        )
    semantic_active = semantic_vote is not None and not semantic_vote.abstained
    if semantic_active and semantic_vote is not None:
        votes.append(semantic_vote)
        weights.append(max(0.05, float(semantic_weight)))

    vote_c_active = extra_vote is not None and not extra_vote.abstained
    if vote_c_active and extra_vote is not None:
        votes.append(extra_vote)
        weights.append(max(0.05, float(extra_vote_weight)))

    ensemble = Ensemble(
        weights=weights, risk_tolerance=risk_tolerance, calibrator=_get_calibrator()
    )
    result = ensemble.decide(votes)
    tier_id = result.tier_id if result.tier_id is not None else 1
    if (
        result.method == "conservative"
        and escalation_prob is not None
        and escalation_prob < 0.15
        and not reasoning_shape
        and semantic_vote is not None
        and semantic_vote.tier_id == 0
        and (effective_vote_b.confidence if effective_vote_b.tier_id == 1 else 0) <= 0.55
        and not high_substance
    ):
        tier_id = 0
    elif (
        result.method == "conservative"
        and tier_id >= 2
        and escalation_prob is not None
        and escalation_prob < 0.15
        and not reasoning_shape
    ):
        tier_id = 1

    structural_floor_applied = False
    if (
        text_ctx.tool_msg_count == 0
        and not effective_vote_b.abstained
        and closed_form_ask is None
        and effective_vote_b.confidence >= (0.70 if text_ctx.has_system_prompt else 0.95)
        and (effective_vote_b.tier_id or 0) >= 1
        and tier_id < (effective_vote_b.tier_id or 0)
    ):
        tier_id = effective_vote_b.tier_id or 0
        structural_floor_applied = True
    structural_medium_floor_applied = False
    if (
        not structural_floor_applied
        and text_ctx.tool_msg_count == 0
        and not effective_vote_b.abstained
        and effective_vote_b.confidence >= 0.70
        and (effective_vote_b.tier_id or 0) >= 1
        and tier_id < 1
        and _allow_short_structural_medium_floor(row)
    ):
        tier_id = 1
        structural_medium_floor_applied = True
    substance_structural_high_floor_applied = False
    substance_complexity_floor_applied = False
    if (
        not structural_floor_applied
        and text_ctx.tool_msg_count == 0
        and not structural_high_capped
        and (vote_b.tier_id or 0) >= 3
        and vote_b.confidence >= 0.70
        and tier_id < 2
        and high_substance
    ):
        tier_id = 2
        substance_structural_high_floor_applied = True
    if (
        tier_id < 2
        and text_ctx.tool_msg_count == 0
        and not structural_high_capped
        and (effective_vote_b.tier_id or 0) >= 1
        and effective_vote_b.confidence >= 0.70
        and high_substance
    ):
        tier_id = 2
        substance_complexity_floor_applied = True

    extra_floor_notes: list[str] = []
    sem_tier_public = (
        (0 if semantic_vote.tier_id == 0 else 1 if semantic_vote.tier_id == 1 else 2)
        if semantic_vote is not None and not semantic_vote.abstained
        else None
    )
    mt_floor, mt_reason = multiturn_complexity_floor(
        row.get("messages", []),
        latest_text=latest,
        user_turn_count=text_ctx.user_turn_count,
        conversation_tokens=text_ctx.conversation_tokens,
        text_substance=text_ctx.text_substance,
        prior_texts=text_ctx.prior_user_texts,
        semantic_tier_id=sem_tier_public,
    )
    if mt_floor is not None and tier_id < mt_floor:
        tier_id = mt_floor
        extra_floor_notes.append(f"v2:{mt_reason}")
    lc_floor, lc_reason = long_context_complexity_floor(
        text_ctx.conversation_tokens,
        is_closed,
        text_ctx.text_substance,
        sem_tier_public,
    )
    if lc_floor is not None and tier_id < lc_floor:
        tier_id = lc_floor
        extra_floor_notes.append(f"v2:{lc_reason}")

    if chore and (sem_tier_public is None or sem_tier_public < 2):
        tier_id = min(tier_id, 0)
    long_context = text_ctx.conversation_tokens > 6000
    if simple_lookup and (
        (not long_context and (sem_tier_public is None or sem_tier_public < 2))
        or (long_context and (sem_tier_public is None or sem_tier_public == 0))
    ):
        tier_id = min(tier_id, 0)

    lo, hi = _TIER_CONT_ANCHORS.get(tier_id, (0.36, 0.63))
    if escalation_prob is not None:
        cont_signal = 0.35 * struct_complexity + 0.65 * escalation_prob
    else:
        cont_signal = struct_complexity
    cont_signal = max(0.0, min(1.0, cont_signal))
    complexity = max(0.0, min(1.0, lo + (hi - lo) * cont_signal))

    # Confidence: calibrated peak of vote mass without conservative inflation.
    conf_base = result.raw_confidence if result.raw_confidence > 0 else result.confidence
    confidence = max(0.25, min(0.98, conf_base))

    signals_parts = [
        f"v2:metadata={vote_a.tier_id}({vote_a.confidence:.2f})",
        f"v2:structural={vote_b.tier_id}({vote_b.confidence:.2f})[active]",
    ]
    if semantic_vote is not None:
        signals_parts.append(
            f"v2:semantic_local={semantic_vote.tier_id}({semantic_vote.confidence:.2f})"
        )
    if vote_c_active and extra_vote is not None:
        signals_parts.append(
            f"v2:embedding_api={extra_vote.tier_id}({extra_vote.confidence:.2f})[active]"
        )
    signals_parts.append(f"v2:tier={tier_id} complexity={complexity:.2f} method={result.method}")
    if structural_floor_applied:
        signals_parts.append("v2:structural-floor")
    if structural_medium_floor_applied:
        signals_parts.append("v2:structural-medium-floor")
    if substance_structural_high_floor_applied:
        signals_parts.append("v2:substance-structural-high-floor")
    if substance_complexity_floor_applied:
        signals_parts.append("v2:substance-complexity-floor")
    if structural_high_capped:
        signals_parts.append(f"v2:structural-high-cap={structural_cap_tier}")
    if chore:
        signals_parts.append(f"v2:sidechannel={chore}")
    signals_parts.extend(extra_floor_notes)
    signals_text = tuple(signals_parts)

    return V2ClassifyResult(
        complexity=complexity,
        confidence=confidence,
        tier_id=tier_id,
        method=result.method,
        signals_text=signals_text,
        vote_a=vote_a,
        vote_b=vote_b,
        vote_c=extra_vote if vote_c_active else None,
        task_type=task_type,
        task_probs=inputs.task_probs,
        escalation_prob=escalation_prob,
        local_vote=semantic_vote,
    )


def _v2_classify_with_inputs(
    messages: list[dict[str, Any]] | None,
    routing_features: RoutingFeatures | None,
    risk_tolerance: float = 0.5,
    extra_vote: TierVote | None = None,
    extra_vote_weight: float = 0.35,
    *,
    text_ctx: RoutingTextContext | None = None,
    local_semantic: SemanticLocalPrediction | None = None,
    use_local_semantic: bool = True,
    semantic_weight: float = 0.08,
    semantic_min_confidence: float = 0.30,
    semantic_max_chars: int = 16000,
    has_tool_defs: bool = False,
) -> tuple[V2ClassifyResult, _V2Inputs]:
    inputs = _v2_prepare(
        messages,
        routing_features,
        risk_tolerance,
        text_ctx=text_ctx,
        local_semantic=local_semantic,
        use_local_semantic=use_local_semantic,
        semantic_weight=semantic_weight,
        semantic_min_confidence=semantic_min_confidence,
        semantic_max_chars=semantic_max_chars,
        has_tool_defs=has_tool_defs,
    )
    v2 = _v2_ensemble(
        inputs,
        extra_vote=extra_vote,
        extra_vote_weight=extra_vote_weight,
        risk_tolerance=risk_tolerance,
        semantic_weight=semantic_weight,
    )
    return v2, inputs


def _v2_classify(
    messages: list[dict[str, Any]] | None,
    routing_features: RoutingFeatures | None,
    risk_tolerance: float = 0.5,
    extra_vote: TierVote | None = None,
    extra_vote_weight: float = 0.35,
    *,
    text_ctx: RoutingTextContext | None = None,
    local_semantic: SemanticLocalPrediction | None = None,
    use_local_semantic: bool = True,
    semantic_weight: float = 0.08,
    semantic_min_confidence: float = 0.30,
    semantic_max_chars: int = 16000,
    has_tool_defs: bool = False,
) -> V2ClassifyResult:
    """Run the v2 ensemble: A (metadata) + B (structural) + local semantic C + optional API C."""
    v2, _inputs = _v2_classify_with_inputs(
        messages,
        routing_features,
        risk_tolerance,
        extra_vote,
        extra_vote_weight,
        text_ctx=text_ctx,
        local_semantic=local_semantic,
        use_local_semantic=use_local_semantic,
        semantic_weight=semantic_weight,
        semantic_min_confidence=semantic_min_confidence,
        semantic_max_chars=semantic_max_chars,
        has_tool_defs=has_tool_defs,
    )
    return v2


def is_continuation_relay_local(text: str) -> bool:
    return is_continuation_relay(text)


def classify(
    messages: list[dict[str, Any]] | None,
    features: RoutingFeatures | None = None,
    *,
    max_output_tokens: int = _DEFAULT_MAX_OUTPUT_TOKENS,
    risk_tolerance: float = 0.5,
    extra_vote: TierVote | None = None,
    extra_vote_weight: float = 0.35,
    use_local_semantic: bool = True,
    semantic_weight: float = 0.08,
    semantic_asset_path: str | None = None,
    semantic_min_confidence: float = 0.30,
    semantic_max_chars: int = 16000,
    has_tool_defs: bool = False,
) -> RoutingClassification:
    """Extract routing features and run the signal ensemble, in one pass.

    ``route()`` does exactly this when not handed the result, so a caller that
    needs the ensemble's confidence or complexity before deciding (the judge
    gate) can classify once and pass it along instead of classifying twice.
    """
    return _classify_uncached(
        messages,
        features,
        max_output_tokens=max_output_tokens,
        risk_tolerance=risk_tolerance,
        extra_vote=extra_vote,
        extra_vote_weight=extra_vote_weight,
        use_local_semantic=use_local_semantic,
        semantic_weight=semantic_weight,
        semantic_asset_path=semantic_asset_path,
        semantic_min_confidence=semantic_min_confidence,
        semantic_max_chars=semantic_max_chars,
        has_tool_defs=has_tool_defs,
    )


def _classify_uncached(
    messages: list[dict[str, Any]] | None,
    features: RoutingFeatures | None,
    *,
    max_output_tokens: int,
    risk_tolerance: float,
    extra_vote: TierVote | None,
    extra_vote_weight: float,
    use_local_semantic: bool,
    semantic_weight: float,
    semantic_asset_path: str | None,
    semantic_min_confidence: float,
    semantic_max_chars: int,
    has_tool_defs: bool,
) -> RoutingClassification:
    text_ctx = RoutingTextContext.from_messages(messages, has_tool_defs=has_tool_defs)
    if features is None:
        features = extract_routing_features(messages, max_output_tokens=max_output_tokens)
    else:
        features = _enrich_features_from_messages(
            features,
            messages,
            max_output_tokens=max_output_tokens,
        )
    local_pred = (
        _local_semantic_predict(
            text_ctx,
            enabled=True,
            asset_path=semantic_asset_path,
            max_chars=semantic_max_chars,
            min_confidence=semantic_min_confidence,
        )
        if use_local_semantic
        else None
    )
    v2, inputs = _v2_classify_with_inputs(
        messages,
        features,
        risk_tolerance=risk_tolerance,
        extra_vote=extra_vote,
        extra_vote_weight=extra_vote_weight,
        text_ctx=text_ctx,
        local_semantic=local_pred,
        use_local_semantic=False,
        semantic_weight=semantic_weight,
        semantic_min_confidence=semantic_min_confidence,
        semantic_max_chars=semantic_max_chars,
        has_tool_defs=has_tool_defs,
    )
    return RoutingClassification(
        features=features,
        v2=v2,
        conversation_tokens=text_ctx.conversation_tokens,
        _v2_inputs=inputs,
    )


def route(
    messages: list[dict[str, Any]],
    features: RoutingFeatures | None,
    pool: CandidatePool,
    mode: RoutingMode,
    config: RoutingConfig | None = None,
    experience_store: object | None = None,
    previous_model: str | None = None,
    *,
    rng: random.Random | None = None,
    mode_weights: dict[str, float] | None = None,
    classification: RoutingClassification | None = None,
    judge: JudgeConsultation | None = None,
    degrade: bool = False,
    constraints: RoutingConstraints | None = None,
    requires_tools: bool = False,
    provider_stats: object | None = None,
    stream: bool = False,
    use_capabilities: bool = True,
    use_escalation_prob: bool = True,
    task_weight: float = TASK_QUALITY_WEIGHT,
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
    session_state: SessionRoutingState | None = None,
) -> RoutingDecision:
    """Route a request to the best model via the v2 multi-signal ensemble.

    Chain: features/text context → Signals A/B + local semantic C (+ optional API C)
    → probability/calibrated ensemble → tier floor/cap heuristics →
    ``_apply_tier_bounds`` → ``select_from_pool`` (task priors, TTFT, experience,
    joint model/effort arms).
    ``previous_model`` earns a
    stickiness bonus to preserve provider-side prompt caching across turns; a
    judge verdict that owns the tier replaces the ensemble's complexity before
    floors/caps apply, so it can never lift above a cap or drop below a floor
    and never votes as a fourth signal (ADR-0018); shadow consultations are
    recorded and ignored. ``classification`` reuses a prior :func:`classify`
    result; ``degrade`` enables the graceful-degradation ladder instead of
    refusing.
    """
    cfg = config or DEFAULT_CONFIG
    constraints = constraints or RoutingConstraints()
    classification = classification or classify(messages, features)
    features = classification.features
    mode = mode if isinstance(mode, RoutingMode) else RoutingMode(mode)
    effective_max_output_tokens = features.requested_max_output_tokens or _DEFAULT_MAX_OUTPUT_TOKENS

    prompt = _derive_prompt(messages)
    estimated_tokens = classification.conversation_tokens or _estimate_conversation_tokens(messages)

    v2 = classification.v2

    # A judge verdict carries a task type and escalation probability as well
    # as its tier. Shadow consultations record only, and a non-specific
    # ``"general"`` task never clobbers a useful local classification.
    verdict = judge.verdict if judge is not None else None
    judge_task_type: str | None = None
    judge_task_probs: dict[str, float] | None = None
    judge_escalation_prob: float | None = None
    if judge is not None and verdict is not None and not judge.plan.shadow:
        raw_task_type = verdict.task_type
        if isinstance(raw_task_type, str) and raw_task_type.strip():
            candidate_task = raw_task_type.strip().lower()
            if candidate_task != "general" or not v2.task_type:
                judge_task_type = candidate_task
                if verdict.task_type_probabilities:
                    judge_task_probs = dict(verdict.task_type_probabilities)
        raw_escalation = verdict.escalation_probability
        if isinstance(raw_escalation, int | float) and not isinstance(raw_escalation, bool):
            judge_escalation_prob = max(0.0, min(1.0, float(raw_escalation)))
    effective_task_type = judge_task_type if judge_task_type is not None else v2.task_type
    effective_task_probs = judge_task_probs if judge_task_type is not None else v2.task_probs
    effective_escalation_prob = (
        judge_escalation_prob if judge_escalation_prob is not None else v2.escalation_prob
    )

    # Skipped judge turns inherit the session's last verdict context so long
    # tool loops and short relays do not reset task priors to a generic label.
    session_inherit_notes: list[str] = []
    session_base_tier: Tier | None = None
    judge_not_consulted = judge is None or not judge.plan.consult
    if session_state is not None and judge_not_consulted:
        current_user_text = _derive_prompt(messages)
        is_continuation_or_tool = (not is_human_turn_start(messages)) or is_continuation_relay(
            current_user_text
        )
        topic_shifted = not is_continuation_or_tool and is_topic_shift(
            current_user_text,
            reference_user_text(messages, session_state.last_user_text),
        )
        if not topic_shifted:
            judged_session = session_state.judge_calls > 0
            if session_state.task_type and v2.task_type in (None, "general"):
                effective_task_type = session_state.task_type
                if session_state.task_probs:
                    effective_task_probs = dict(session_state.task_probs)
                session_inherit_notes.append(f"session-inherited=task:{effective_task_type}")
            if session_state.escalation_prob is not None and (
                effective_escalation_prob is None or is_continuation_or_tool or judged_session
            ):
                effective_escalation_prob = session_state.escalation_prob
            if session_state.base_tier is not None and (is_continuation_or_tool or judged_session):
                session_base_tier = session_state.base_tier
            if not session_inherit_notes and session_base_tier is not None:
                session_inherit_notes.append(f"session-inherited=tier:{session_base_tier.value}")

    signal_votes: dict[str, Any] = {
        "metadata": {"tier_id": v2.vote_a.tier_id, "confidence": v2.vote_a.confidence},
        "structural": {"tier_id": v2.vote_b.tier_id, "confidence": v2.vote_b.confidence},
    }
    if v2.vote_c is not None and not v2.vote_c.abstained:
        signal_votes["embedding_api"] = {
            "tier_id": v2.vote_c.tier_id,
            "confidence": v2.vote_c.confidence,
        }
    if v2.local_vote is not None and not v2.local_vote.abstained:
        signal_votes["semantic_local"] = {
            "tier_id": v2.local_vote.tier_id,
            "confidence": v2.local_vote.confidence,
        }
    if effective_task_type is not None:
        signal_votes["task_type"] = effective_task_type
    if effective_task_probs:
        signal_votes["task_probs"] = {
            k: round(float(v), 4) for k, v in effective_task_probs.items() if float(v) >= 0.01
        }
    if effective_escalation_prob is not None:
        signal_votes["escalation_prob"] = round(effective_escalation_prob, 4)

    sel_weights = get_selection_weights(cfg, mode)
    bc = get_bandit_config(cfg, mode)
    candidates = pool.available_models
    effective_pricing = pool.pricing
    routing_assignments = getattr(pool, "routing_assignments", None)

    media_demand = _message_media_demand(messages)

    if previous_model:
        features = replace(features, previous_model=previous_model)
        prev_quality = pool.served_qualities.get(previous_model)
        if prev_quality is not None and features.previous_served_quality is None:
            features = replace(features, previous_served_quality=prev_quality)

    effective_tier_floor = features.tier_floor
    effective_tier_cap = features.tier_cap
    feature_bound_notes: list[str] = []
    early_semantic_failure_cap_applied = False
    pressure_rescue_floor: Tier | None = None
    pressure_floor_note: str | None = None

    # Agent-only floor/cap branches (design §7.2); non-agent chat skips them
    # entirely, the non-agent floors below still run.
    agent_active = features.has_tools or features.agent_step_count > 0

    if agent_active:
        contextual_followup_floor = messages_contextual_followup_floor(messages)
        if contextual_followup_floor is not None and (
            effective_tier_floor is None
            or _TIER_ORDER[effective_tier_floor] < _TIER_ORDER[contextual_followup_floor]
        ):
            effective_tier_floor = contextual_followup_floor
            feature_bound_notes.append(f"context-followup-floor={contextual_followup_floor.value}")

    if _row_has_structured_system_prompt({"messages": messages or []}) and (
        effective_tier_floor is None or _TIER_ORDER[effective_tier_floor] < _TIER_ORDER[Tier.MEDIUM]
    ):
        effective_tier_floor = Tier.MEDIUM
        feature_bound_notes.append("structured-output-floor=MEDIUM")
    if _messages_need_vision_analysis_floor(messages) and (
        effective_tier_floor is None or _TIER_ORDER[effective_tier_floor] < _TIER_ORDER[Tier.MEDIUM]
    ):
        effective_tier_floor = Tier.MEDIUM
        feature_bound_notes.append("vision-floor=MEDIUM")

    if agent_active:
        if (
            features.verification_failed
            and _messages_have_explicit_final_verification_failure(messages)
            and (
                effective_tier_floor is None
                or _TIER_ORDER[effective_tier_floor] < _TIER_ORDER[Tier.COMPLEX]
            )
        ):
            effective_tier_floor = Tier.COMPLEX
            effective_tier_cap = None
            feature_bound_notes.append("final-verification-floor=COMPLEX")
        elif (
            features.verification_failed
            and features.agent_pressure < 0.55
            and effective_tier_cap is None
        ):
            effective_tier_cap = Tier.MEDIUM
            early_semantic_failure_cap_applied = True
            feature_bound_notes.append("early-semantic-failure-cap=MEDIUM")
        if (
            str(features.step_risk or "").strip().lower() == "low"
            and features.tier_cap_reason == "routine-success"
            and not features.verification_failed
            and features.agent_pressure < 0.35
        ):
            effective_tier_cap = Tier.SIMPLE
            feature_bound_notes.append("routine-success-cap=SIMPLE")
        pressure_rescue_floor, pressure_floor_note_candidate = _pressure_rescue_tier_floor(
            v2, features
        )
        if pressure_rescue_floor is not None and (
            effective_tier_floor is None
            or _TIER_ORDER[effective_tier_floor] < _TIER_ORDER[pressure_rescue_floor]
        ):
            effective_tier_floor = pressure_rescue_floor
            pressure_floor_note = pressure_floor_note_candidate

    # _soften_tier_cap_for_agent_state self-no-ops when the cap is None (the
    # non-agent case), so it is safe to run unconditionally.
    effective_tier_cap, cap_softened_note = _soften_tier_cap_for_agent_state(
        v2,
        features,
        effective_tier_cap,
        pressure_rescue_floor,
    )
    if early_semantic_failure_cap_applied and cap_softened_note:
        effective_tier_cap = Tier.MEDIUM
        cap_softened_note = "tier-cap-preserved(early-semantic-failure)"
    # The substitution happens below the floor/cap machinery and above
    # ``_apply_tier_bounds``, which is what keeps the judge from overruling a
    # floor or a cap. The ensemble's vote stays visible in ``signals_text`` and
    # ``signal_votes``, so disagreement stays measurable.
    judge_meta: dict[str, Any] | None = None
    judge_note: str | None = None
    base_complexity = v2.complexity
    if session_base_tier is not None:
        # Floor-only continuity: current higher complexity and hard caps still win.
        base_complexity = max(base_complexity, _PUBLIC_TIER_COMPLEXITY[session_base_tier])
    if judge is not None:
        judge_meta = judge.as_meta()
        if judge.owns_tier and verdict is not None and verdict.tier is not None:
            base_complexity = _PUBLIC_TIER_COMPLEXITY[verdict.tier]
            judge_note = f"judge={verdict.tier.value}({judge.plan.reason})"
        elif judge.plan.shadow:
            shadow_tier = verdict.tier.value if verdict is not None and verdict.tier else "abstain"
            judge_note = f"judge-shadow={shadow_tier}({judge.plan.reason})"
        elif verdict is not None and verdict.tier is not None:
            # A consulted verdict that cleared no consumption bar: recorded in
            # full, but the ensemble's tier stands (ADR-0029). Distinct from an
            # abstention so the log tells "no answer" from "an answer not
            # confident enough to obey".
            judge_note = f"judge-held={verdict.tier.value}({judge.plan.reason})"
        else:
            judge_note = f"judge=abstained({judge.error or 'ambiguous'})"

    bounded_complexity, bound_notes = _apply_tier_bounds(
        base_complexity,
        tier_floor=effective_tier_floor,
        tier_cap=effective_tier_cap,
    )

    confidence = v2.confidence
    reasoning_parts = list(v2.signals_text)
    if judge_note:
        reasoning_parts.append(judge_note)
    reasoning_parts.extend(session_inherit_notes)
    if pressure_floor_note:
        reasoning_parts.append(pressure_floor_note)
    if cap_softened_note:
        reasoning_parts.append(cap_softened_note)
    reasoning_parts.extend(feature_bound_notes)
    reasoning_parts.extend(bound_notes)
    reasoning = ", ".join(reasoning_parts)

    decision = select_from_pool(
        complexity=bounded_complexity,
        mode=mode,
        confidence=confidence,
        reasoning_text=reasoning,
        available_models=candidates,
        estimated_input_tokens=estimated_tokens,
        max_output_tokens=effective_max_output_tokens,
        prompt=prompt,
        pricing=effective_pricing,
        constraints=constraints,
        routing_features=features,
        selection_weights=sel_weights,
        bandit_config=bc,
        model_experience=experience_store,
        rng=rng,
        routing_assignments=routing_assignments,
        mode_weights=mode_weights,
        served_qualities=pool.served_qualities,
        media_inputs=pool.media_inputs,
        media_demand=media_demand,
        tool_support=getattr(pool, "tool_support", None),
        requires_tools=requires_tools,
        context_lengths=getattr(pool, "context_lengths", None),
        signal_votes=signal_votes,
        degrade=degrade,
        task_capabilities=getattr(pool, "task_capabilities", None) if use_capabilities else None,
        explicit_task_capabilities=(
            getattr(pool, "explicit_task_capabilities", None) if use_capabilities else None
        ),
        agentic_priors=getattr(pool, "agentic_priors", None) if use_capabilities else None,
        task_type=effective_task_type if use_capabilities else None,
        task_probs=effective_task_probs if use_capabilities else None,
        quality_priors=getattr(pool, "quality_priors", None) if use_capabilities else None,
        provider_mapping_keys=getattr(pool, "provider_mapping_keys", None),
        provider_stats=provider_stats,
        stream=stream,
        escalation_prob=effective_escalation_prob if use_escalation_prob else None,
        task_weight=task_weight,
        effort_by_tier=getattr(pool, "effort_by_tier", None),
        joint_effort=joint_effort,
        step_effort_scaling=step_effort_scaling,
        effort_cost_multipliers=effort_cost_multipliers,
        effort_quality_lifts=effort_quality_lifts,
        cache_stickiness=cache_stickiness,
        soft_lanes=soft_lanes,
        soft_lane_alignment_scale=soft_lane_alignment_scale,
        soft_lane_cost_gamma=soft_lane_cost_gamma,
        marginal_gain_prior=marginal_gain_prior,
        marginal_gain_scale=marginal_gain_scale,
    )
    if constraints.tags():
        decision = replace(decision, constraints=constraints)

    if not decision.reasoning_effort:
        effort_by_tier = getattr(pool, "effort_by_tier", None) or {}
        model_efforts = effort_by_tier.get(decision.model)
        resolved_effort = (
            model_efforts.get(decision.tier.value.lower())
            if isinstance(model_efforts, dict)
            else None
        )
        if resolved_effort:
            notes = [*decision.guardrail_notes, f"reasoning-effort={resolved_effort}"]
            decision = replace(
                decision,
                reasoning_effort=resolved_effort,
                guardrail_notes=notes,
            )

    if judge_meta is None:
        return decision
    return replace(decision, judge=judge_meta)
