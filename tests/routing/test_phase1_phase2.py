"""Tests for Phase 1 & Phase 2 smart-routing upgrades:
- API-key allowlist & explicit tool-support hard constraints
- Cache-retention incumbent preservation across tier switches
- Multi-turn human judge gating and parallel task_type telemetry
- Native (model, reasoning_effort) joint routing across protocols
- Flywheel both_wrong / probability-margin tiebreak / active sampling / asymmetric training
- Optional API-backed Signal C (pure-Python probe + LRU cache)
"""

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError
from services_helpers import services_for

from llm_proxy.config.types.auth import ProxyAuthConfig
from llm_proxy.config.types.main import ProxyConfig, ServerParams
from llm_proxy.config.types.model import ModelConfig, ModelProviderConfig
from llm_proxy.config.types.provider import ProviderConfig
from llm_proxy.config.types.smart_routing import (
    RoutingEmbeddingSignalConfig,
    RoutingJudgeConfig,
    SmartRoutingConfig,
)
from llm_proxy.core.internal_call import InternalEmbeddingOutcome
from llm_proxy.core.processing.stages.parameter_override import merge_routing_effort_override
from llm_proxy.models.embedding import EmbeddingData, InternalEmbeddingResponse
from llm_proxy.routing.api import classify, route
from llm_proxy.routing.config import DEFAULT_CONFIG
from llm_proxy.routing.decision.calibration import (
    PlattCalibrator,
    load_calibration_temperature,
    save_calibrator,
)
from llm_proxy.routing.flywheel.pairs import (
    CHOICE_BOTH_WRONG,
    VoteOutcome,
    resolve_pair,
)
from llm_proxy.routing.flywheel.sources import iter_request_log_prompts
from llm_proxy.routing.flywheel.store import LabelRecord
from llm_proxy.routing.flywheel.train import (
    AveragedPerceptronTrainer,
    Example,
    compute_class_weights,
    train_and_gate,
)
from llm_proxy.routing.judge.policy import (
    JudgeConsultation,
    JudgeConsultPlan,
    is_human_turn_start,
    plan_judge_consult,
)
from llm_proxy.routing.judge.rubric import (
    TASK_TYPE_OPTIONS,
    TASK_TYPE_QUESTION,
    TIER_QUESTION,
    build_judge_questions,
    parse_judge_answers,
)
from llm_proxy.routing.model_experience import ModelExperienceStore
from llm_proxy.routing.pool import build_candidate_pool
from llm_proxy.routing.resolver import resolve_virtual_model
from llm_proxy.routing.selector import select_from_pool
from llm_proxy.routing.signals.embedding_api import (
    EmbeddingProbe,
    fit_centroid_probe,
    predict_embedding_vote,
)
from llm_proxy.routing.types import (
    CandidatePool,
    ModelPricing,
    RoutingConstraints,
    RoutingDecision,
    RoutingFailureCode,
    RoutingFeatures,
    RoutingInfeasibleError,
    RoutingMode,
    ServedQuality,
    Tier,
)


def _model_cfg(
    *,
    quality_tier: str = "BALANCED",
    input_cost: float = 1.0,
    output_cost: float = 4.0,
    cached_read: float | None = None,
    supports_tools: bool | None = None,
    routing_effort_by_tier: dict[str, str] | None = None,
    supports_embedding: bool = False,
) -> ModelConfig:
    return ModelConfig(
        providers=[
            ModelProviderConfig(
                provider="p1",
                priority=0,
                provider_model_name="up",
                input_cost_per_1m=input_cost,
                output_cost_per_1m=output_cost,
                cached_read_cost_per_1m=cached_read,
            )
        ],
        auto_eligible=not supports_embedding,
        quality_tier=quality_tier,
        supports_tools=supports_tools,
        routing_effort_by_tier=routing_effort_by_tier,
        supports_embedding=supports_embedding,
    )


def _proxy_cfg(
    models: dict[str, ModelConfig],
    *,
    smart_routing: SmartRoutingConfig | None = None,
) -> ProxyConfig:
    return ProxyConfig(
        server_params=ServerParams(auth=ProxyAuthConfig(jwt_secret="test-secret")),
        provider_configs={"p1": ProviderConfig(name="p1", type="openai")},
        models=models,
        smart_routing=smart_routing or SmartRoutingConfig(enabled=True),
    )


# ─── Phase 1.1: allowlist + tool constraints ───


@pytest.mark.asyncio
async def test_allowlist_filters_candidates_before_selection():
    cfg = _proxy_cfg(
        {
            "econ": _model_cfg(quality_tier="ECONOMY", input_cost=0.1, output_cost=0.4),
            "bal": _model_cfg(quality_tier="BALANCED", input_cost=1.0, output_cost=4.0),
        }
    )
    decision = await resolve_virtual_model(
        mode=RoutingMode.AUTO,
        messages=[{"role": "user", "content": "hi"}],
        request=SimpleNamespace(tools=None, background=False),
        config=cfg,
        config_manager=MagicMock(),
        services=services_for(),
        allowed_models=["auto", "bal"],
    )
    assert decision.model == "bal"


@pytest.mark.asyncio
async def test_exhausted_allowlist_fails_before_judge_consult(monkeypatch):
    judge_called = False

    async def _fail_if_called(*args, **kwargs):
        nonlocal judge_called
        judge_called = True
        raise AssertionError("judge must not be consulted when allowlist is exhausted")

    monkeypatch.setattr("llm_proxy.routing.resolver.consult_judge", _fail_if_called)

    cfg = _proxy_cfg(
        {"econ": _model_cfg(quality_tier="ECONOMY")},
        smart_routing=SmartRoutingConfig(
            enabled=True,
            judge=RoutingJudgeConfig(enabled=True, model="judge", always=True, shadow=False),
        ),
    )
    for allowlist in ([], ["auto"], ["other-model"]):
        with pytest.raises(RoutingInfeasibleError) as exc_info:
            await resolve_virtual_model(
                mode=RoutingMode.AUTO,
                messages=[{"role": "user", "content": "hi"}],
                request=SimpleNamespace(tools=None, background=False),
                config=cfg,
                config_manager=MagicMock(),
                services=services_for(),
                allowed_models=allowlist,
            )
        assert exc_info.value.infeasibility.code is RoutingFailureCode.ALLOWLIST_EXHAUSTED
    assert judge_called is False


def test_tool_support_excludes_non_tool_models_when_tools_requested():
    cfg = _proxy_cfg(
        {
            "no-tools": _model_cfg(
                quality_tier="ECONOMY", input_cost=0.05, output_cost=0.1, supports_tools=False
            ),
            "with-tools": _model_cfg(
                quality_tier="ECONOMY", input_cost=0.5, output_cost=1.0, supports_tools=True
            ),
        }
    )
    pool = build_candidate_pool(cfg)
    assert pool.tool_support == {"no-tools": False, "with-tools": True}

    dec_tools = route(
        messages=[{"role": "user", "content": "hi"}],
        features=None,
        pool=pool,
        mode=RoutingMode.AUTO,
        config=DEFAULT_CONFIG,
        experience_store=ModelExperienceStore(),
        requires_tools=True,
    )
    assert dec_tools.model == "with-tools"

    # Non-tool requests can still use the cheaper non-tool model.
    dec_plain = route(
        messages=[{"role": "user", "content": "hi"}],
        features=None,
        pool=pool,
        mode=RoutingMode.AUTO,
        config=DEFAULT_CONFIG,
        experience_store=ModelExperienceStore(),
        requires_tools=False,
    )
    assert dec_plain.model == "no-tools"

    # If no candidate supports tools, even graceful degradation must refuse.
    only_no_tools = CandidatePool(
        available_models=["no-tools"],
        pricing={"no-tools": ModelPricing(0.05, 0.1)},
        served_qualities={"no-tools": ServedQuality.ECONOMY},
        routing_assignments={},
        tool_support={"no-tools": False},
    )
    with pytest.raises(RoutingInfeasibleError) as exc_info:
        route(
            messages=[{"role": "user", "content": "hi"}],
            features=None,
            pool=only_no_tools,
            mode=RoutingMode.AUTO,
            config=DEFAULT_CONFIG,
            degrade=True,
            requires_tools=True,
        )
    assert exc_info.value.infeasibility.code is RoutingFailureCode.NO_AVAILABLE_MODELS


# ─── Phase 1.2: cache-aware incumbent retention across tier switches ───


def test_cache_warm_incumbent_survives_tier_downgrade_when_cheaper():
    store = ModelExperienceStore()
    # Warm cache affinity on the incumbent premium model (90% hit rate).
    for _ in range(10):
        store.observe("prem", success=True, latency_ms=200, cache_hit=True)
        store.observe("bal", success=True, latency_ms=200, cache_hit=False)

    # Premium is $3/1M input with $0.30/1M cached read (0.1x); balanced is $1/1M full prefill.
    # At 80k input tokens and 90% cache affinity, staying on prem costs less than switching.
    decision = select_from_pool(
        complexity=0.40,  # MEDIUM -> target BALANCED
        mode=RoutingMode.AUTO,
        confidence=0.8,
        reasoning_text="test",
        available_models=["bal", "prem"],
        estimated_input_tokens=80_000,
        max_output_tokens=200,
        prompt="short follow-up",
        pricing={
            "bal": ModelPricing(input_price=1.0, output_price=4.0, cached_read_price=0.5),
            "prem": ModelPricing(input_price=3.0, output_price=12.0, cached_read_price=0.3),
        },
        routing_features=RoutingFeatures(
            previous_model="prem",
            previous_served_quality=ServedQuality.PREMIUM,
        ),
        model_experience=store,
        served_qualities={"bal": ServedQuality.BALANCED, "prem": ServedQuality.PREMIUM},
    )
    assert decision.model == "prem"
    assert any("cache-retention-incumbent=prem" in note for note in decision.guardrail_notes)


def test_cold_previous_model_is_not_retained_across_tiers():
    # With zero samples, no cache is proven, so exact tier filtering still drops premium.
    decision = select_from_pool(
        complexity=0.40,
        mode=RoutingMode.AUTO,
        confidence=0.8,
        reasoning_text="test",
        available_models=["bal", "prem"],
        estimated_input_tokens=80_000,
        max_output_tokens=200,
        prompt="short follow-up",
        pricing={
            "bal": ModelPricing(input_price=1.0, output_price=4.0),
            "prem": ModelPricing(input_price=3.0, output_price=12.0, cached_read_price=0.3),
        },
        routing_features=RoutingFeatures(
            previous_model="prem",
            previous_served_quality=ServedQuality.PREMIUM,
        ),
        model_experience=ModelExperienceStore(),
        served_qualities={"bal": ServedQuality.BALANCED, "prem": ServedQuality.PREMIUM},
    )
    assert decision.model == "bal"


# ─── Phase 1.3: multi-turn human judge gating + task_type ───


@pytest.mark.parametrize(
    ("messages", "expected"),
    [
        ([{"role": "user", "content": "hi"}], True),
        (
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": "design a Raft consensus algorithm"},
            ],
            True,
        ),
        (
            [
                {"role": "user", "content": "run tests"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]},
                {"role": "tool", "tool_call_id": "1", "content": "ok"},
                {"role": "assistant", "content": "All tests passed."},
                {"role": "user", "content": "now refactor the auth layer"},
            ],
            True,
        ),
        (
            [
                {"role": "user", "content": "run tests"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]},
                {"role": "tool", "tool_call_id": "1", "content": "ok"},
            ],
            False,
        ),
        (
            [
                {"role": "user", "content": "run tests"},
                {"role": "user", "content": [{"type": "tool_result", "content": "ok"}]},
            ],
            False,
        ),
        ([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}], False),
    ],
)
def test_is_human_turn_start_allows_followups_and_skips_tool_steps(messages, expected):
    assert is_human_turn_start(messages) is expected


def test_plan_judge_consult_allows_human_followup_and_skips_tool_step():
    judge = RoutingJudgeConfig(enabled=True, model="judge", always=True)
    followup = plan_judge_consult(
        judge,
        mode=RoutingMode.AUTO,
        messages=[
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "prove Fermat's little theorem"},
        ],
        confidence=0.6,
        complexity=0.4,
        sample=0.99,
    )
    assert followup.consult is True
    assert followup.reason == "gate:open"

    tool_step = plan_judge_consult(
        judge,
        mode=RoutingMode.AUTO,
        messages=[
            {"role": "user", "content": "check file"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "t1"}]},
            {"role": "tool", "tool_call_id": "t1", "content": "contents"},
        ],
        confidence=0.6,
        complexity=0.4,
        sample=0.99,
    )
    assert tool_step.consult is False
    assert tool_step.reason == "tool-loop-step"


def test_judge_rubric_and_meta_include_task_type():
    questions = build_judge_questions()
    assert TASK_TYPE_QUESTION in questions
    assert set(questions[TASK_TYPE_QUESTION]["criteria"]) == set(TASK_TYPE_OPTIONS)

    verdict = parse_judge_answers(
        {
            TIER_QUESTION: {"choice": "complex", "probabilities": {"complex": 0.9, "medium": 0.1}},
            TASK_TYPE_QUESTION: {
                "choice": "coding",
                "probabilities": {"coding": 0.85, "general": 0.15},
            },
        }
    )
    assert verdict.task_type == "coding"
    assert verdict.task_type_probabilities == {"coding": 0.85, "general": 0.15}

    consultation = JudgeConsultation(
        plan=JudgeConsultPlan(consult=True, reason="gate:open"),
        model="judge",
        verdict=verdict,
    )
    meta = consultation.as_meta()
    assert meta["task_type"] == "coding"
    assert meta["task_type_probabilities"] == {"coding": 0.85, "general": 0.15}

    unknown_task = parse_judge_answers({TASK_TYPE_QUESTION: {"choice": "made_up"}})
    assert unknown_task.task_type is None


# ─── Phase 2.5: native (model, reasoning_effort) joint routing ───


def test_routing_effort_by_tier_validation_and_resolution():
    cfg = _proxy_cfg(
        {
            "smart-one": _model_cfg(
                quality_tier="BALANCED",
                routing_effort_by_tier={"SIMPLE": "LOW", "medium": "medium", "COMPLEX": "high"},
            )
        }
    )
    assert cfg.models["smart-one"].routing_effort_by_tier == {
        "simple": "low",
        "medium": "medium",
        "complex": "high",
    }

    with pytest.raises(ValidationError):
        _model_cfg(routing_effort_by_tier={"invalid_tier": "low"})

    with pytest.raises(ValidationError):
        _model_cfg(routing_effort_by_tier={"simple": "turbo"})

    pool = build_candidate_pool(cfg)
    dec = route(
        messages=[{"role": "user", "content": "hi"}],
        features=None,
        pool=pool,
        mode=RoutingMode.AUTO,
        config=DEFAULT_CONFIG,
        experience_store=ModelExperienceStore(),
    )
    assert dec.model == "smart-one"
    assert dec.tier is Tier.SIMPLE
    assert dec.reasoning_effort == "low"
    assert "reasoning-effort=low" in dec.guardrail_notes


def test_merge_routing_effort_override_respects_protocol_and_precedence():
    decision = RoutingDecision(model="m", tier=Tier.COMPLEX, reasoning_effort="high")

    # Chat Completions / Anthropic -> top-level reasoning_effort
    assert merge_routing_effort_override({}, decision, {"model": "auto"}, "openai") == {
        "reasoning_effort": "high"
    }
    # OpenResponses -> nested reasoning.effort
    assert merge_routing_effort_override({}, decision, {"model": "auto"}, "openresponses") == {
        "reasoning": {"effort": "high"}
    }
    # Client explicit thinking/reasoning parameters win
    assert (
        merge_routing_effort_override(
            {}, decision, {"model": "auto", "reasoning_effort": "low"}, "openai"
        )
        == {}
    )
    assert (
        merge_routing_effort_override(
            {}, decision, {"model": "auto", "thinking": {"type": "disabled"}}, "anthropic"
        )
        == {}
    )
    assert (
        merge_routing_effort_override(
            {}, decision, {"model": "auto", "output_config": {"effort": "low"}}, "anthropic"
        )
        == {}
    )
    # Explicit provider/model parameter_overrides win
    assert merge_routing_effort_override(
        {"reasoning_effort": "max"}, decision, {"model": "auto"}, "openai"
    ) == {"reasoning_effort": "max"}


# ─── Phase 2.4: flywheel upgrades + online calibration hot-swap ───


def test_flywheel_both_wrong_and_probability_margin_tiebreak():
    # both_wrong always abstains, never mislabeled as a SIMPLE tie.
    assert resolve_pair(VoteOutcome(CHOICE_BOTH_WRONG), VoteOutcome(CHOICE_BOTH_WRONG)) == "abstain"
    assert (
        resolve_pair(
            VoteOutcome("tie", probabilities={"tie": 0.4, "both_wrong": 0.5, "a": 0.1}),
            VoteOutcome("a", probabilities={"a": 0.4, "both_wrong": 0.4, "b": 0.2}),
            prob_margin=0.1,
        )
        == "abstain"
    )

    # Swap disagreement broken cleanly when position-averaged probabilities favor high role.
    v1 = VoteOutcome("a", probabilities={"a": 0.75, "tie": 0.20, "b": 0.05})
    v2 = VoteOutcome("tie", probabilities={"b": 0.45, "tie": 0.50, "a": 0.05})
    # Strict mode abstains
    assert resolve_pair(v1, v2, prob_margin=0.0) == "abstain"
    # Soft margin: high=(0.75+0.45)/2=0.60, tie=(0.20+0.50)/2=0.35 -> margin 0.25 >= 0.15 -> "a"
    assert resolve_pair(v1, v2, prob_margin=0.15) == "a"


def test_active_sampling_prioritizes_hard_log_rows(tmp_path: Path):
    db_path = tmp_path / "logs.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE request_logs ("
        "request_id TEXT, endpoint TEXT, status_code INT, "
        "request_body TEXT, log_metadata TEXT, timestamp REAL)"
    )
    rows = [
        (
            "easy-new",
            "/v1/chat/completions",
            200,
            json.dumps({"messages": [{"role": "user", "content": "What is 2 + 2 please tell me"}]}),
            json.dumps({"routing": {"tier": "SIMPLE", "judge": {"escalation_probability": 0.02}}}),
            200.0,
        ),
        (
            "hard-old",
            "/v1/chat/completions",
            200,
            json.dumps(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": "Design a lock-free concurrent B+ tree with crash recovery",
                        }
                    ]
                }
            ),
            json.dumps(
                {
                    "routing": {
                        "tier": "COMPLEX",
                        "reasoning": {"text": "judge-held=COMPLEX(gate:open)"},
                        "judge": {"escalation_probability": 0.92},
                    }
                }
            ),
            100.0,
        ),
    ]
    conn.executemany("INSERT INTO request_logs VALUES (?, ?, ?, ?, ?, ?)", rows)
    conn.commit()
    conn.close()

    normal = list(iter_request_log_prompts(db_path, limit=2, prioritize_hard=False))
    assert [item.source_id for item in normal] == ["easy-new", "hard-old"]

    prioritized = list(iter_request_log_prompts(db_path, limit=2, prioritize_hard=True))
    assert [item.source_id for item in prioritized] == ["hard-old", "easy-new"]


def test_cost_sensitive_trainer_and_support_gate():
    examples = [
        Example(features={"s_a": 1.0}, tier="SIMPLE", source="t", source_id=f"s{i}")
        for i in range(10)
    ] + [
        Example(features={"s_c": 1.0}, tier="COMPLEX", source="t", source_id=f"c{i}")
        for i in range(2)
    ]
    weights = compute_class_weights(examples)
    assert weights["COMPLEX"] > weights["SIMPLE"]

    trainer = AveragedPerceptronTrainer(under_tier_penalty=2.5, class_weights=weights)
    assert trainer._mistake_scale("COMPLEX", "SIMPLE") == pytest.approx(2.5 * weights["COMPLEX"])
    assert trainer._mistake_scale("SIMPLE", "COMPLEX") == pytest.approx(weights["SIMPLE"])

    # min_tier_support blocks the gate when COMPLEX support is below threshold.
    records = [
        LabelRecord(
            source="test",
            source_id=f"r{i}",
            messages=[{"role": "user", "content": f"Prompt text number {i} for routing test"}],
            verdict_tier="SIMPLE" if i < 38 else ("MEDIUM" if i < 48 else "COMPLEX"),
        )
        for i in range(50)
    ]
    report = train_and_gate(records, min_tier_support=10)
    assert report.support_gate_failed is True
    assert report.gate_passed is False


def test_online_calibration_hot_swap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    online_path = tmp_path / "calibration_params_online.json"
    save_calibrator(PlattCalibrator(temperature=1.85), online_path)
    monkeypatch.setattr(
        "llm_proxy.routing.decision.calibration._get_online_calibration_path",
        lambda: online_path,
    )
    assert load_calibration_temperature() == pytest.approx(1.85)


# ─── Phase 2.6: optional API-embedding Signal C ───


def test_embedding_probe_centroid_fit_roundtrip_and_scoring(tmp_path: Path):
    probe = fit_centroid_probe(
        [
            ("SIMPLE", [1.0, 0.0, 0.0]),
            ("SIMPLE", [0.95, 0.05, 0.0]),
            ("MEDIUM", [0.0, 1.0, 0.0]),
            ("COMPLEX", [0.0, 0.0, 1.0]),
        ],
        model="text-embed",
    )
    path = tmp_path / "embedding_probe.json"
    probe.save(path)
    loaded = EmbeddingProbe.load(path)
    assert loaded is not None

    vote = loaded.score([0.0, 0.0, 0.99], min_confidence=0.5)
    assert vote.tier_id == 2
    assert vote.confidence > 0.9

    # Dimension mismatch abstains safely.
    assert loaded.score([1.0, 0.0]).abstained is True


@pytest.mark.asyncio
async def test_predict_embedding_vote_caches_and_feeds_ensemble(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    services = services_for()
    probe = fit_centroid_probe(
        [
            ("SIMPLE", [1.0, 0.0, 0.0]),
            ("MEDIUM", [0.0, 1.0, 0.0]),
            ("COMPLEX", [0.0, 0.0, 1.0]),
        ],
        model="embed-1",
    )
    probe_path = tmp_path / "embedding_probe.json"
    probe.save(probe_path)

    calls = 0

    async def fake_call_embedding(req, **kwargs):
        nonlocal calls
        calls += 1
        return InternalEmbeddingOutcome(
            response=InternalEmbeddingResponse(
                model=req.model,
                data=[EmbeddingData(index=0, embedding=[0.0, 0.0, 1.0])],
            )
        )

    monkeypatch.setattr(
        "llm_proxy.routing.signals.embedding_api.call_embedding", fake_call_embedding
    )

    emb_cfg = RoutingEmbeddingSignalConfig(
        enabled=True,
        model="embed-1",
        probe_path=str(probe_path),
        weight=0.45,
        min_confidence=0.5,
    )
    cfg = _proxy_cfg(
        {
            "embed-1": _model_cfg(supports_embedding=True),
            "econ": _model_cfg(quality_tier="ECONOMY", input_cost=0.1, output_cost=0.4),
            "prem": _model_cfg(quality_tier="PREMIUM", input_cost=5.0, output_cost=20.0),
        },
        smart_routing=SmartRoutingConfig(enabled=True, embedding_signal=emb_cfg),
    )
    messages = [{"role": "user", "content": "Explain the trade-offs of Paxos vs Raft."}]

    vote1 = await predict_embedding_vote(
        messages, signal_config=emb_cfg, config=cfg, services=services
    )
    vote2 = await predict_embedding_vote(
        messages, signal_config=emb_cfg, config=cfg, services=services
    )
    assert vote1.tier_id == 2
    assert vote2 == vote1
    assert calls == 1  # second call served from LRU cache

    classification = classify(messages, None, extra_vote=vote1, extra_vote_weight=0.45)
    assert classification.v2.vote_c == vote1
    dec = route(
        messages=messages,
        features=None,
        pool=build_candidate_pool(cfg),
        mode=RoutingMode.AUTO,
        config=DEFAULT_CONFIG,
        classification=classification,
        constraints=RoutingConstraints(allowed_models=("econ", "prem")),
    )
    assert dec.signal_votes["embedding_api"]["tier_id"] == 2
