"""Session judge budgets, cooldowns, verdict inheritance, and pivotal tool steps."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from starlette.datastructures import State

from llm_proxy.config.types.main import ProxyConfig
from llm_proxy.config.types.model import ModelConfig, ModelProviderConfig
from llm_proxy.config.types.provider import ProviderConfig
from llm_proxy.config.types.server import ProxyAuthConfig, ServerParams
from llm_proxy.config.types.smart_routing import (
    RoutingImplicitFeedbackConfig,
    RoutingJudgeConfig,
    RoutingLocalSemanticConfig,
    SmartRoutingConfig,
)
from llm_proxy.core.request_type import RequestType
from llm_proxy.routing import orchestrator as orch
from llm_proxy.routing.api import classify, route
from llm_proxy.routing.config import DEFAULT_CONFIG
from llm_proxy.routing.judge.policy import (
    JudgeConsultation,
    is_topic_shift,
    plan_judge_consult,
)
from llm_proxy.routing.judge.rubric import JudgeVerdict, build_judge_state
from llm_proxy.routing.model_experience import ModelExperienceStore
from llm_proxy.routing.orchestrator import ConversationSessionCache
from llm_proxy.routing.resolver import resolve_virtual_model
from llm_proxy.routing.session_state import SessionRoutingState
from llm_proxy.routing.types import (
    CandidatePool,
    ModelPricing,
    RoutingMode,
    ServedQuality,
    Tier,
)
from llm_proxy.services import RuntimeServices

VERDICT = JudgeVerdict(
    tier=Tier.COMPLEX,
    probabilities={"simple": 0.05, "medium": 0.15, "complex": 0.80},
    escalation_probability=0.77,
    task_type="coding",
    task_type_probabilities={"coding": 0.85, "general": 0.15},
)


def _judge(**overrides) -> RoutingJudgeConfig:
    kwargs = {
        "enabled": True,
        "model": "judge",
        "shadow": False,
        "always": True,
        "shadow_sample_rate": 0.0,
    }
    kwargs.update(overrides)
    return RoutingJudgeConfig(**kwargs)


def _proxy_config(judge: RoutingJudgeConfig) -> ProxyConfig:
    def _model(quality: str, *, auto_eligible: bool = True, systemone: bool = False):
        return ModelConfig(
            providers=[
                ModelProviderConfig(
                    provider="p1",
                    priority=0,
                    provider_model_name="up",
                    input_cost_per_1m=1.0,
                    output_cost_per_1m=4.0,
                )
            ],
            auto_eligible=auto_eligible,
            quality_tier=quality,
            supports_tools=True,
            supports_systemone=systemone,
        )

    return ProxyConfig(
        server_params=ServerParams(auth=ProxyAuthConfig(jwt_secret="a" * 32)),
        provider_configs={"p1": ProviderConfig(name="p1", type="openai")},
        models={
            "cheap": _model("ECONOMY"),
            "strong": _model("BALANCED"),
            "judge": _model("BALANCED", auto_eligible=False, systemone=True),
        },
        smart_routing=SmartRoutingConfig(
            enabled=True,
            judge=judge,
            semantic_signal=RoutingLocalSemanticConfig(enabled=False),
            implicit_feedback=RoutingImplicitFeedbackConfig(enabled=False),
        ),
    )


def _patch_judge(monkeypatch, verdict: JudgeVerdict | None = VERDICT) -> list[tuple]:
    calls: list[tuple] = []

    async def fake_consult(plan, **kwargs):
        calls.append((plan, kwargs))
        judge_cfg: RoutingJudgeConfig = kwargs["judge"]
        return JudgeConsultation(
            plan=plan,
            model="judge",
            verdict=verdict,
            apply_min_confidence=judge_cfg.apply_min_confidence,
            apply_min_escalation=judge_cfg.apply_min_escalation,
        )

    monkeypatch.setattr("llm_proxy.routing.resolver.consult_judge", fake_consult)
    return calls


class _ConfigManager:
    def __init__(self, smart: SmartRoutingConfig) -> None:
        self._smart = smart

    async def get_smart_routing_config(self) -> SmartRoutingConfig:
        return self._smart


def _services() -> RuntimeServices:
    return RuntimeServices(State())


async def _orchestrate(config, services, messages, *, session="conv-budget", redis=None):
    smart = config.smart_routing
    return await orch.orchestrate_smart_routing(
        model_name="auto",
        request=SimpleNamespace(
            messages=messages,
            params=None,
            tools=None,
            background=False,
            stream=False,
        ),
        request_type=RequestType.CHAT,
        config=config,
        config_manager=_ConfigManager(smart),  # type: ignore[arg-type]
        services=services,
        request_id="req-test",
        session_id=session,
        redis=redis,
        header_session_id=session,
    )


def _session_key(session: str) -> str:
    return f"routing:conv:{session}:last_model"


# ─── Config & cache contracts ───


def test_judge_session_budget_defaults_and_bounds():
    defaults = RoutingJudgeConfig()
    assert defaults.max_consults_per_session == 2
    assert defaults.min_steps_between_consults == 6
    assert defaults.pivotal_step_consult is True
    with pytest.raises(ValueError):
        RoutingJudgeConfig(max_consults_per_session=-1)
    with pytest.raises(ValueError):
        RoutingJudgeConfig(min_steps_between_consults=201)


def test_session_cache_preserves_legacy_model_methods_and_state():
    cache = ConversationSessionCache()
    key = "routing:conv:c1:last_model"
    assert cache.get(key) is None
    assert cache.get_state(key) is None

    cache.put(key, "m1")
    assert cache.get(key) == "m1"
    cache.put_state(
        key,
        SessionRoutingState(
            model="m1",
            task_type="coding",
            task_probs={"coding": 0.9},
            base_tier=Tier.COMPLEX,
            judge_calls=1,
        ),
    )
    assert cache.get(key) == "m1"
    state = cache.get_state(key)
    assert state is not None
    assert state.task_type == "coding"
    assert state.judge_calls == 1

    # Legacy put() and cascade model stickiness update model only.
    cache.put(key, "m2")
    after_put = cache.get_state(key)
    assert after_put is not None
    assert after_put.model == "m2"
    assert after_put.task_type == "coding"
    assert after_put.judge_calls == 1

    updated = cache.update_state(key, model="m3", judge_calls=2)
    assert updated is not None and updated.judge_calls == 2 and updated.model == "m3"
    assert updated.task_probs == {"coding": 0.9}

    services = _services()
    cache2 = services.routing_session_cache()
    assert isinstance(cache2, ConversationSessionCache)
    cache2.put_state(key, state)
    orch.remember_session_model("c1", "m4", services=services)
    remembered = cache2.get_state(key)
    assert cache2.get(key) == "m4"
    assert remembered is not None
    assert remembered.model == "m4"
    assert remembered.task_type == "coding"
    assert remembered.judge_calls == 1


def test_orchestrator_reexports_session_types():
    from llm_proxy.routing.orchestrator import SessionRoutingState as ReExported

    assert ReExported is SessionRoutingState
    assert orch.ConversationSessionCache is ConversationSessionCache


# ─── Policy budget, cooldown, continuation, and pivotal rules ───


def _policy(judge: RoutingJudgeConfig, messages: list[dict], **kwargs):
    params = {
        "mode": RoutingMode.AUTO,
        "messages": messages,
        "confidence": 0.6,
        "complexity": 0.5,
        "sample": 0.99,
    }
    params.update(kwargs)
    return plan_judge_consult(judge, **params)


def _tool_messages(tool_text: str = "ok") -> list[dict]:
    return [
        {"role": "user", "content": "Refactor the parser module to support streaming tokens."},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "t1"}]},
        {"role": "tool", "tool_call_id": "t1", "content": tool_text},
    ]


def test_policy_budget_and_zero_unlimited():
    budget_judge = _judge(max_consults_per_session=1)
    followup = [
        {"role": "user", "content": "Design a distributed consensus protocol with Raft."},
        {"role": "assistant", "content": "Here is a design."},
        {"role": "user", "content": "Compare Raft against Paxos for network partitions"},
    ]
    blocked = _policy(budget_judge, followup, session_judge_calls=1)
    assert blocked.consult is False
    assert blocked.reason == "session-budget-exhausted"

    unlimited = _judge(max_consults_per_session=0)
    allowed = _policy(
        unlimited,
        followup,
        session_judge_calls=40,
        steps_since_last_judge=50,
    )
    assert allowed.consult is True


def test_policy_cooldown_and_genuine_topic_shift():
    judge = _judge(min_steps_between_consults=6)
    followup = [
        {"role": "user", "content": "Implement OAuth refresh token rotation in auth.py"},
        {"role": "assistant", "content": "Done."},
        {"role": "user", "content": "Add unit tests for the refresh token rotation"},
    ]
    cooled = _policy(
        judge,
        followup,
        session_judge_calls=1,
        steps_since_last_judge=2,
        last_judged_user_text="Implement OAuth refresh token rotation in auth.py",
    )
    assert cooled.consult is False
    assert cooled.reason == "session-cooldown"

    shifted = _policy(
        judge,
        [
            *followup[:-1],
            {"role": "user", "content": "Write a haiku about autumn leaves falling gently"},
        ],
        session_judge_calls=1,
        steps_since_last_judge=2,
        last_judged_user_text="Implement OAuth refresh token rotation in auth.py",
    )
    assert shifted.consult is True


def test_policy_continuation_followups_and_legacy_followup_compatibility():
    judge = _judge()
    for text in ("Continue", "继续", "继续吧"):
        msgs = [
            {"role": "user", "content": "Build a REST API for inventory management"},
            {"role": "assistant", "content": "Implemented endpoints."},
            {"role": "user", "content": text},
        ]
        plan = _policy(
            judge,
            msgs,
            session_judge_calls=1,
            steps_since_last_judge=1,
            last_judged_user_text="Build a REST API for inventory management",
        )
        assert plan.consult is False
        assert plan.reason == "continuation-followup"

    nudge = [
        {"role": "user", "content": "Build a REST API for inventory management"},
        {"role": "assistant", "content": "Implemented endpoints."},
        {"role": "user", "content": "sounds good, go"},
    ]
    plan = _policy(
        judge,
        nudge,
        session_judge_calls=1,
        steps_since_last_judge=20,
        last_judged_user_text="Build a REST API for inventory management",
    )
    assert plan.consult is False and plan.reason == "continuation-followup"

    # Callers without session context keep the legacy follow-up gate behavior.
    legacy = _policy(
        judge,
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "prove Fermat's little theorem"},
        ],
    )
    assert legacy.consult is True and legacy.reason == "gate:open"


def test_policy_pivotal_tool_step_budget_cooldown_and_shadow():
    judge = _judge(pivotal_step_consult=True, shadow=True)
    msgs = _tool_messages("FAILED tests/test_a.py - AssertionError")
    pivotal = _policy(
        judge,
        msgs,
        session_judge_calls=1,
        steps_since_last_judge=10,
        is_pivotal_tool_step=True,
        pivotal_reason="verification-failed",
    )
    assert pivotal.consult is True
    assert pivotal.reason == "pivotal:verification-failed"
    assert pivotal.shadow is True

    default_reason = _policy(
        judge,
        msgs,
        steps_since_last_judge=10,
        is_pivotal_tool_step=True,
    )
    assert default_reason.reason == "pivotal:tool-loop"

    cooled = _policy(
        judge,
        msgs,
        session_judge_calls=1,
        steps_since_last_judge=3,
        is_pivotal_tool_step=True,
    )
    assert cooled.consult is False and cooled.reason == "session-cooldown"

    exhausted = _policy(
        judge,
        msgs,
        session_judge_calls=2,
        steps_since_last_judge=20,
        is_pivotal_tool_step=True,
    )
    assert exhausted.consult is False and exhausted.reason == "session-budget-exhausted"

    disabled_pivotal = _judge(pivotal_step_consult=False)
    skipped = _policy(
        disabled_pivotal,
        msgs,
        steps_since_last_judge=20,
        is_pivotal_tool_step=True,
    )
    assert skipped.consult is False and skipped.reason == "tool-loop-step"


# ─── Judge state trajectory summary ───


def test_build_judge_state_trajectory_summary_omitted_by_default_and_bounded():
    plain = build_judge_state([{"role": "user", "content": "hi"}])
    assert "trajectory_summary" not in plain

    state = build_judge_state(
        _tool_messages("err"),
        trajectory_summary={
            "tool_steps": 14,
            "consecutive_failures": 3,
            "failure_kind": "semantic",
            "recent_tools": ["a", "b", "c", "d", "e", "f", "g"],
            "latest_error_excerpt": "x" * 5000,
        },
    )
    summary = state["trajectory_summary"]
    assert summary["tool_steps"] == 14
    assert summary["consecutive_failures"] == 3
    assert summary["failure_kind"] == "semantic"
    assert summary["recent_tools"] == ["a", "b", "c", "d", "e"]
    assert len(summary["latest_error_excerpt"]) == 600


async def test_consult_judge_threads_trajectory_summary_into_state(monkeypatch):
    from llm_proxy.core.internal_call import InternalCallOutcome
    from llm_proxy.models.systemone import InternalSystemOneResponse
    from llm_proxy.routing.judge.consult import consult_judge

    captured: dict = {}

    async def fake_call(request, **kwargs):
        captured["request"] = request
        return InternalCallOutcome(
            response=InternalSystemOneResponse(
                model="judge",
                answers={"tier": {"choice": "medium", "probabilities": {"medium": 1.0}}},
            ),
            latency_ms=10.0,
            provider_name="p1",
        )

    monkeypatch.setattr("llm_proxy.routing.judge.consult.call_systemone", fake_call)
    consultation = await consult_judge(
        _policy(_judge(), _tool_messages(), is_pivotal_tool_step=True),
        messages=_tool_messages(),
        judge=_judge(),
        model_config=ModelConfig(
            providers=[ModelProviderConfig(provider="p1", priority=0)],
            supports_systemone=True,
        ),
        provider_configs={},
        trajectory_summary={"tool_steps": 9, "consecutive_failures": 2, "recent_tools": ["bash"]},
    )
    assert consultation.verdict is not None
    summary = captured["request"].state["trajectory_summary"]
    assert summary["tool_steps"] == 9
    assert summary["consecutive_failures"] == 2
    assert summary["recent_tools"] == ["bash"]


# ─── 100-turn loops through the orchestrator ───


async def test_100_turn_standard_tool_loop_stays_within_judge_budget(monkeypatch):
    judge = _judge(max_consults_per_session=2, min_steps_between_consults=6)
    config = _proxy_config(judge)
    services = _services()
    calls = _patch_judge(monkeypatch)

    messages: list[dict] = [
        {"role": "user", "content": "Implement a streaming parser and verify it with tests."}
    ]
    first = await _orchestrate(config, services, messages)
    assert first is not None and first.routing_decision.judge is not None
    assert len(calls) == 1

    for step in range(1, 100):
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"t{step}",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{}"},
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": f"t{step}",
                "content": f"line {step}: routine observation output",
            }
        )
        result = await _orchestrate(config, services, messages)
        assert result is not None

    assert len(calls) <= judge.max_consults_per_session
    state = services.routing_session_cache().get_state(_session_key("conv-budget"))
    assert state is not None
    assert state.step_count == 100
    assert state.judge_calls <= judge.max_consults_per_session


async def test_100_turn_synthetic_user_continuation_loop_bounded_by_budget_and_filters(
    monkeypatch,
):
    judge = _judge(max_consults_per_session=2, min_steps_between_consults=6)
    config = _proxy_config(judge)
    services = _services()
    calls = _patch_judge(monkeypatch)

    messages: list[dict] = [
        {
            "role": "user",
            "content": "Refactor the database connection pool to support async replication.",
        }
    ]
    nudges = [
        "Continue",
        "继续",
        "keep going",
        "继续吧",
        "sounds good",
        "next step for our database connection pool refactor please",
        "Proceed",
    ]
    first = await _orchestrate(config, services, messages)
    assert first is not None
    for turn in range(1, 100):
        messages.append({"role": "assistant", "content": f"Completed chunk {turn}."})
        messages.append({"role": "user", "content": nudges[turn % len(nudges)]})
        result = await _orchestrate(config, services, messages)
        assert result is not None

    assert len(calls) <= 2
    state = services.routing_session_cache().get_state(_session_key("conv-budget"))
    assert state is not None
    assert state.step_count == 100
    assert state.judge_calls <= 2

    # A single-consult session never fires again after turn one.
    config_one = _proxy_config(_judge(max_consults_per_session=1))
    services_one = _services()
    calls_one = _patch_judge(monkeypatch)
    msgs_one = [{"role": "user", "content": "Design a sharding strategy for tenant metadata."}]
    for turn in range(99):
        if turn:
            msgs_one.append({"role": "assistant", "content": "ok"})
            msgs_one.append(
                {"role": "user", "content": f"Continue step {turn} with more detail please"}
            )
        await _orchestrate(config_one, services_one, msgs_one, session="conv-one")
    assert len(calls_one) == 1


# ─── Verdict inheritance and pivotal consultations on the real resolver ───


async def test_turn1_judge_verdict_inherited_across_turns_2_to_10(monkeypatch):
    judge = _judge(max_consults_per_session=1)
    config = _proxy_config(judge)
    services = _services()
    calls = _patch_judge(monkeypatch)

    messages: list[dict] = [
        {
            "role": "user",
            "content": "Implement an AST optimizer for constant folding in our compiler.",
        }
    ]
    first = await _orchestrate(config, services, messages, session="conv-inherit")
    assert first is not None
    assert first.routing_decision.task_type == "coding"
    assert first.routing_decision.escalation_prob == pytest.approx(0.77)

    for turn in range(2, 11):
        messages.append({"role": "assistant", "content": f"Progress {turn}"})
        # Mix continuation relays and non-gated short nudges that skip the judge.
        messages.append({"role": "user", "content": "Continue" if turn % 2 == 0 else "ok"})
        result = await _orchestrate(config, services, messages, session="conv-inherit")
        assert result is not None
        decision = result.routing_decision
        assert decision.task_type == "coding"
        assert decision.signal_votes["task_type"] == "coding"
        assert decision.signal_votes["task_probs"].get("coding") == pytest.approx(0.85)
        assert decision.escalation_prob == pytest.approx(0.77, abs=1e-4)
        assert any("session-inherited=task:coding" in n for n in decision.guardrail_notes)

    assert len(calls) == 1
    state = services.routing_session_cache().get_state(_session_key("conv-inherit"))
    assert state is not None
    assert state.task_type == "coding"
    assert state.task_probs is not None and state.task_probs.get("coding") == 0.85
    assert state.judge_calls == 1


def _pool() -> CandidatePool:
    models = ["econ", "bal", "prem"]
    return CandidatePool(
        available_models=models,
        pricing={
            "econ": ModelPricing(0.15, 0.6),
            "bal": ModelPricing(1.0, 4.0),
            "prem": ModelPricing(5.0, 25.0),
        },
        served_qualities={
            "econ": ServedQuality.ECONOMY,
            "bal": ServedQuality.BALANCED,
            "prem": ServedQuality.PREMIUM,
        },
        routing_assignments={},
        media_inputs={m: frozenset({"image"}) for m in models},
    )


def _simple_turn2_classification(messages: list[dict]):
    cls = classify(messages, None, use_local_semantic=False)
    return replace(
        cls,
        v2=replace(
            cls.v2,
            complexity=0.05,
            tier_id=0,
            escalation_prob=0.08,
            task_type="general",
            task_probs=None,
        ),
    )


def test_unjudged_complex_turn1_does_not_ratchet_simple_human_turn2():
    messages = [
        {"role": "user", "content": "Design a distributed Raft consensus scheduler across zones"},
        {"role": "assistant", "content": "Implemented the scheduler."},
        {"role": "user", "content": "Summarize the scheduler status in one line"},
    ]
    assert is_topic_shift(messages[-1]["content"], messages[0]["content"]) is False
    cls = _simple_turn2_classification(messages)
    unjudged_state = SessionRoutingState(
        model="bal",
        task_type="coding",
        base_tier=Tier.COMPLEX,
        escalation_prob=0.82,
        judge_calls=0,
        last_judge_step=-1,
        step_count=1,
        last_user_text=messages[0]["content"],
    )

    simple_dec = route(
        messages,
        None,
        _pool(),
        RoutingMode.AUTO,
        config=DEFAULT_CONFIG,
        experience_store=ModelExperienceStore(),
        classification=cls,
        session_state=unjudged_state,
    )
    assert simple_dec.tier == Tier.SIMPLE
    assert simple_dec.complexity == pytest.approx(0.05)
    assert simple_dec.escalation_prob == pytest.approx(0.08)
    assert not any(
        note.startswith("session-inherited=tier:") for note in simple_dec.guardrail_notes
    )

    # A judged session still inherits its verdict tier floor and escalation prior.
    judged_dec = route(
        messages,
        None,
        _pool(),
        RoutingMode.AUTO,
        config=DEFAULT_CONFIG,
        experience_store=ModelExperienceStore(),
        classification=cls,
        session_state=replace(unjudged_state, judge_calls=1, last_judge_step=0),
    )
    assert judged_dec.tier == Tier.COMPLEX
    assert judged_dec.escalation_prob == pytest.approx(0.82)

    # Bare relays in an unjudged session also keep continuity.
    relay_messages = [*messages[:-1], {"role": "user", "content": "Continue"}]
    relay_dec = route(
        relay_messages,
        None,
        _pool(),
        RoutingMode.AUTO,
        config=DEFAULT_CONFIG,
        experience_store=ModelExperienceStore(),
        classification=_simple_turn2_classification(relay_messages),
        session_state=unjudged_state,
    )
    assert relay_dec.tier == Tier.COMPLEX


def test_long_cjk_followup_without_spaces_not_skipped_as_continuation():
    judge = _judge(always=True, min_steps_between_consults=0)
    prior = "请帮我实现用户登录接口"
    long_cjk = (
        "请重新设计用户登录接口的证书轮换策略并补充完整的单元测试覆盖所有异常边界条件和并发重试场景"
        "确保服务在长期高负载运行下依然稳定可靠"
    )
    assert len(long_cjk) > 24
    assert len(long_cjk.split()) == 1
    assert is_topic_shift(long_cjk, prior) is False

    messages = [
        {"role": "user", "content": prior},
        {"role": "assistant", "content": "初版接口已完成。"},
        {"role": "user", "content": long_cjk},
    ]
    plan = _policy(
        judge,
        messages,
        session_judge_calls=1,
        steps_since_last_judge=20,
        last_judged_user_text=prior,
    )
    assert plan.consult is True
    assert plan.reason != "continuation-followup"

    for relay in ("继续", "Continue"):
        relay_plan = _policy(
            judge,
            [*messages[:-1], {"role": "user", "content": relay}],
            session_judge_calls=1,
            steps_since_last_judge=1,
            last_judged_user_text=prior,
        )
        assert relay_plan.consult is False
        assert relay_plan.reason == "continuation-followup"


async def test_topic_shift_does_not_inherit_unrelated_session_task(monkeypatch):
    judge = _judge(max_consults_per_session=1)
    config = _proxy_config(judge)
    state = SessionRoutingState(
        task_type="coding",
        task_probs={"coding": 0.85},
        base_tier=Tier.COMPLEX,
        escalation_prob=0.77,
        judge_calls=1,
        last_judge_step=0,
        step_count=2,
        last_user_text="Implement an AST optimizer for constant folding",
    )
    decision = await resolve_virtual_model(
        mode=RoutingMode.AUTO,
        messages=[
            {"role": "user", "content": "Implement an AST optimizer for constant folding"},
            {"role": "assistant", "content": "Done"},
            {
                "role": "user",
                "content": "Translate this haiku into French verse with elegant imagery",
            },
        ],
        request=SimpleNamespace(tools=None, background=False, stream=False),
        config=config,
        config_manager=None,
        services=_services(),
        session_state=state,
    )
    assert "session-inherited=task:coding" not in decision.guardrail_notes


async def test_pivotal_tool_loop_consult_carries_trajectory_summary_and_respects_budget(
    monkeypatch,
):
    judge = _judge(max_consults_per_session=2, min_steps_between_consults=6)
    config = _proxy_config(judge)
    calls = _patch_judge(monkeypatch)

    failing_messages = [
        {"role": "user", "content": "Fix the failing parser tests in tests/test_parser.py"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "t1", "type": "function", "function": {"name": "pytest", "arguments": "{}"}}
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "t1",
            "is_error": True,
            "content": "pytest FAILED tests/test_parser.py - AssertionError: expected AST node "
            + "e" * 900,
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "t2", "type": "function", "function": {"name": "pytest", "arguments": "{}"}}
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "t2",
            "is_error": True,
            "content": "pytest FAILED tests/test_parser.py - AssertionError: still failing",
        },
    ]

    ready_state = SessionRoutingState(
        model="cheap",
        task_type="coding",
        judge_calls=1,
        last_judge_step=0,
        step_count=8,
        last_user_text=failing_messages[0]["content"],
    )
    decision = await resolve_virtual_model(
        mode=RoutingMode.AUTO,
        messages=failing_messages,
        request=SimpleNamespace(tools=None, background=False, stream=False),
        config=config,
        config_manager=None,
        services=_services(),
        session_state=ready_state,
    )
    assert len(calls) == 1
    plan, kwargs = calls[0]
    assert plan.reason.startswith("pivotal:")
    assert plan.shadow is judge.shadow
    summary = kwargs["trajectory_summary"]
    assert summary is not None
    assert summary["consecutive_failures"] >= 2
    assert summary["recent_tools"][-1] == "pytest"
    assert len(summary["recent_tools"]) <= 5
    assert len(summary["latest_error_excerpt"]) <= 600
    assert decision.judge is not None and decision.judge["gate"].startswith("pivotal:")

    # Same pivotal failure with an exhausted budget is not sent to the judge.
    calls.clear()
    exhausted_state = SessionRoutingState(
        model="cheap",
        task_type="coding",
        judge_calls=2,
        last_judge_step=0,
        step_count=8,
        last_user_text=failing_messages[0]["content"],
    )
    blocked_decision = await resolve_virtual_model(
        mode=RoutingMode.AUTO,
        messages=failing_messages,
        request=SimpleNamespace(tools=None, background=False, stream=False),
        config=config,
        config_manager=None,
        services=_services(),
        session_state=exhausted_state,
    )
    assert calls == []
    assert blocked_decision.judge is None

    # Cooldown also blocks a pivotal step right after a previous judge call.
    cooldown_state = SessionRoutingState(
        model="cheap",
        judge_calls=1,
        last_judge_step=6,
        step_count=8,
        last_user_text=failing_messages[0]["content"],
    )
    await resolve_virtual_model(
        mode=RoutingMode.AUTO,
        messages=failing_messages,
        request=SimpleNamespace(tools=None, background=False, stream=False),
        config=config,
        config_manager=None,
        services=_services(),
        session_state=cooldown_state,
    )
    assert calls == []


async def test_orchestrator_preserves_session_verdict_when_redis_and_model_writes_happen(
    monkeypatch,
):
    judge = _judge(max_consults_per_session=1)
    config = _proxy_config(judge)
    services = _services()
    _patch_judge(monkeypatch)

    class _Redis:
        def __init__(self):
            self.store: dict[str, str] = {}
            self.sets: list[tuple] = []

        async def get(self, key):
            return self.store.get(key)

        async def setex(self, key, ttl, value):
            self.sets.append((key, ttl, value))
            self.store[key] = value

    redis = _Redis()
    messages = [{"role": "user", "content": "Write a Rust concurrent LRU cache with tests"}]
    await _orchestrate(config, services, messages, session="conv-redis", redis=redis)
    if services.background_tasks():
        import asyncio

        await asyncio.gather(*services.background_tasks())

    key = "routing:conv:conv-redis:last_model"
    assert redis.sets and redis.sets[0][0] == key and redis.sets[0][1] == 1800
    orch.remember_session_model("conv-redis", "escalated-model", services=services, redis=redis)
    if services.background_tasks():
        import asyncio

        await asyncio.gather(*services.background_tasks())

    state = services.routing_session_cache().get_state(key)
    assert services.routing_session_cache().get(key) == "escalated-model"
    assert state is not None and state.model == "escalated-model"
    assert state.task_type == "coding"
    assert state.judge_calls == 1
