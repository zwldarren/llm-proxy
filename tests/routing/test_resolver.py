import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from services_helpers import services_for

from llm_proxy.routing.resolver import resolve_virtual_model
from llm_proxy.routing.types import RoutingMode


@pytest.mark.asyncio
async def test_resolve_returns_decision(monkeypatch):
    # Fake config with one eligible model.
    fake_config = MagicMock()
    fake_config.models = {
        "good": MagicMock(
            auto_eligible=True,
            quality_tier="BALANCED",
            providers=[
                MagicMock(
                    priority=0,
                    provider_model_name="up",
                    input_cost_per_1m=1.0,
                    output_cost_per_1m=4.0,
                    cached_read_cost_per_1m=None,
                    cached_write_cost_per_1m=None,
                )
            ],
            input_cost_per_1m=None,
            output_cost_per_1m=None,
            cached_read_cost_per_1m=None,
            cached_write_cost_per_1m=None,
        ),
    }
    fake_config.provider_configs = {}

    cm = MagicMock()
    cm.get_smart_routing_config = AsyncMock(return_value=MagicMock(enabled=True))

    # Stub route() to a fixed decision.
    from llm_proxy.routing import api as routing_api

    monkeypatch.setattr(
        routing_api,
        "route",
        lambda **kw: MagicMock(
            model="good",
            tier=MagicMock(),
            complexity=0.4,
            confidence=0.7,
            reasoning={"method": "test"},
            cost_estimate=0.001,
            savings=0.0,
            fallback_chain=["good"],
            candidate_scores={"good": 1.0},
        ),
    )

    decision = await resolve_virtual_model(
        mode=RoutingMode.AUTO,
        messages=[{"role": "user", "content": "hi"}],
        request=MagicMock(),
        config=fake_config,
        config_manager=cm,
        services=services_for(),
    )
    assert decision.model == "good"


@pytest.mark.asyncio
async def test_resolve_raises_when_pool_empty():
    fake_config = MagicMock()
    fake_config.models = {}
    fake_config.provider_configs = {}
    cm = MagicMock()
    cm.get_smart_routing_config = AsyncMock(return_value=MagicMock(enabled=True))
    from llm_proxy.core.exceptions import ConfigurationError

    with pytest.raises(ConfigurationError):
        await resolve_virtual_model(
            mode=RoutingMode.AUTO,
            messages=[{"role": "user", "content": "hi"}],
            request=MagicMock(),
            config=fake_config,
            config_manager=cm,
            services=services_for(),
        )


# ─── The judge gate on the request path (ADR-0018) ───


def _judge_ready_config(judge):
    """A MagicMock config whose smart-routing block and policies are real values."""

    def _model(name: str, *, auto_eligible: bool) -> MagicMock:
        return MagicMock(
            name=name,
            auto_eligible=auto_eligible,
            quality_tier="BALANCED",
            providers=[
                MagicMock(
                    priority=0,
                    provider_model_name=f"up-{name}",
                    input_cost_per_1m=1.0,
                    output_cost_per_1m=4.0,
                    cached_read_cost_per_1m=None,
                    cached_write_cost_per_1m=None,
                )
            ],
            input_cost_per_1m=None,
            output_cost_per_1m=None,
            cached_read_cost_per_1m=None,
            cached_write_cost_per_1m=None,
        )

    from llm_proxy.config.types.smart_routing import SmartRoutingConfig

    fake = MagicMock()
    fake.models = {
        "good": _model("good", auto_eligible=True),
        "judge": _model("judge", auto_eligible=False),
    }
    fake.provider_configs = {}
    fake.server_params = MagicMock(unknown_fields_policy="drop", unsupported_block_policy="error")
    fake.smart_routing = SmartRoutingConfig(enabled=True, judge=judge)
    return fake


def _stub_route(monkeypatch, captured):
    """Replace route() with a recorder returning a decision-shaped result."""
    from llm_proxy.routing import api as routing_api

    def fake_route(**kwargs):
        captured.update(kwargs)
        return MagicMock(
            model="good",
            tier=MagicMock(),
            complexity=0.4,
            confidence=0.7,
            reasoning={"method": "test"},
            cost_estimate=0.001,
            savings=0.0,
            candidate_scores={"good": 1.0},
            judge=kwargs.get("judge"),
        )

    monkeypatch.setattr(routing_api, "route", fake_route)


async def _resolve(config, messages=None, rng=None, request=None, services_override=None):
    return await resolve_virtual_model(
        mode=RoutingMode.AUTO,
        messages=messages or [{"role": "user", "content": "hi"}],
        request=request if request is not None else MagicMock(),
        config=config,
        config_manager=MagicMock(),
        services=services_for(experience_store=services_override)
        if services_override is not None
        else services_for(),
        rng=rng,
    )


@pytest.mark.asyncio
async def test_a_gated_first_turn_is_sent_to_the_judge(monkeypatch):
    from llm_proxy.config.types.smart_routing import RoutingJudgeConfig
    from llm_proxy.routing.judge.policy import JudgeConsultation, JudgeConsultPlan

    judge = RoutingJudgeConfig(enabled=True, model="judge", shadow=False, confidence_below=0.9)
    config = _judge_ready_config(judge)
    captured: dict = {}
    _stub_route(monkeypatch, captured)
    calls: list = []
    sentinel = JudgeConsultation(
        plan=JudgeConsultPlan(consult=True, reason="gate:confidence"), model="judge"
    )

    async def fake_consult(plan, **kwargs):
        calls.append((plan, kwargs))
        return sentinel

    monkeypatch.setattr("llm_proxy.routing.resolver.consult_judge", fake_consult)

    await _resolve(config)

    assert len(calls) == 1
    plan, kwargs = calls[0]
    assert isinstance(plan, JudgeConsultPlan) and plan.consult is True
    assert plan.reason.startswith("gate:confidence")
    # The judge model and its providers come from the proxy config, by name.
    assert kwargs["model_config"] is config.models["judge"]
    assert kwargs["provider_configs"] is config.provider_configs
    # The classification the gate read is the one the decision is made from.
    assert captured["classification"].v2.confidence < 0.9
    assert captured["judge"] is sentinel


@pytest.mark.asyncio
async def test_an_ungated_turn_is_not_sent_to_the_judge(monkeypatch):
    from llm_proxy.config.types.smart_routing import RoutingJudgeConfig

    judge = RoutingJudgeConfig(enabled=True, model="judge", shadow=False, confidence_below=0.0)
    captured: dict = {}
    _stub_route(monkeypatch, captured)

    async def fail(*args, **kwargs):  # pragma: no cover - must not run
        raise AssertionError("the judge must not be consulted")

    monkeypatch.setattr("llm_proxy.routing.resolver.consult_judge", fail)

    await _resolve(_judge_ready_config(judge))

    assert captured["judge"] is None


@pytest.mark.asyncio
async def test_the_default_gate_leaves_a_trivial_ask_alone(monkeypatch):
    """The shipped default (``not_low_anchor``, ADR-0028) skips the SIMPLE anchor."""
    from types import SimpleNamespace

    from llm_proxy.config.types.smart_routing import RoutingJudgeConfig

    judge = RoutingJudgeConfig(enabled=True, model="judge", shadow=False)  # default predicates
    captured: dict = {}
    _stub_route(monkeypatch, captured)

    async def fail(*args, **kwargs):  # pragma: no cover - must not run
        raise AssertionError("the default gate must not consult on a trivial placement")

    monkeypatch.setattr("llm_proxy.routing.resolver.consult_judge", fail)

    await _resolve(
        _judge_ready_config(judge),
        request=SimpleNamespace(background=False),
    )

    assert captured["judge"] is None


@pytest.mark.asyncio
async def test_a_follow_up_turn_is_not_sent_to_the_judge(monkeypatch):
    """The judge cannot see assistant/tool state, so the ensemble keeps those turns."""
    from llm_proxy.config.types.smart_routing import RoutingJudgeConfig

    judge = RoutingJudgeConfig(enabled=True, model="judge", shadow=False)
    captured: dict = {}
    _stub_route(monkeypatch, captured)

    async def fail(*args, **kwargs):  # pragma: no cover - must not run
        raise AssertionError("the judge must not be consulted on a follow-up turn")

    monkeypatch.setattr("llm_proxy.routing.resolver.consult_judge", fail)

    await _resolve(
        _judge_ready_config(judge),
        messages=[
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "again"},
        ],
    )

    assert captured["judge"] is None


@pytest.mark.asyncio
async def test_a_background_call_is_not_sent_to_the_judge(monkeypatch):
    """An OpenResponses ``background=true`` request is polled, not awaited, so no
    client is waiting and the ADR's gate excludes it whatever the predicate says."""
    from types import SimpleNamespace

    from llm_proxy.config.types.smart_routing import RoutingJudgeConfig

    judge = RoutingJudgeConfig(enabled=True, model="judge", shadow=False)
    captured: dict = {}
    _stub_route(monkeypatch, captured)

    async def fail(*args, **kwargs):  # pragma: no cover - must not run
        raise AssertionError("the judge must not be consulted on a background call")

    monkeypatch.setattr("llm_proxy.routing.resolver.consult_judge", fail)

    await _resolve(_judge_ready_config(judge), request=SimpleNamespace(background=True))

    assert captured["judge"] is None


@pytest.mark.asyncio
async def test_a_foreground_request_still_reaches_the_gate(monkeypatch):
    """``background=False`` (or absent) is the normal foreground case: the gate runs."""
    from types import SimpleNamespace

    from llm_proxy.config.types.smart_routing import RoutingJudgeConfig

    # An always-firing band keeps the gate predicate out of this test's way: the
    # background flag above is what it isolates.
    judge = RoutingJudgeConfig(
        enabled=True,
        model="judge",
        shadow=False,
        not_low_anchor=False,
        complexity_between=(0.0, 1.0),
    )
    captured: dict = {}
    _stub_route(monkeypatch, captured)
    calls: list = []

    async def fake_consult(plan, **kwargs):
        calls.append(plan)
        return None

    monkeypatch.setattr("llm_proxy.routing.resolver.consult_judge", fake_consult)

    await _resolve(_judge_ready_config(judge), request=SimpleNamespace(background=False))

    assert len(calls) == 1
    assert calls[0].reason.startswith("gate:complexity(")


@pytest.mark.asyncio
async def test_the_shadow_sampler_decides_whether_the_judge_runs(monkeypatch):
    """A seeded rng makes the shadow window reproducible in a test, and in a run."""
    import random as random_module

    from llm_proxy.config.types.smart_routing import RoutingJudgeConfig

    judge = RoutingJudgeConfig(
        enabled=True, model="judge", confidence_below=0.0, shadow=True, shadow_sample_rate=0.5
    )
    captured: dict = {}
    _stub_route(monkeypatch, captured)
    calls: list = []

    async def fake_consult(plan, **kwargs):
        calls.append(plan)
        return None

    monkeypatch.setattr("llm_proxy.routing.resolver.consult_judge", fake_consult)

    rng = random_module.Random(1)  # 0.134... < 0.5: this turn is sampled
    await _resolve(_judge_ready_config(judge), rng=rng)

    assert len(calls) == 1
    assert calls[0].reason == "shadow-sample"
    assert calls[0].shadow is True

    calls.clear()
    await _resolve(_judge_ready_config(judge), rng=random_module.Random(0))  # 0.844... > 0.5

    assert calls == []


@pytest.mark.asyncio
async def test_the_judge_is_wired_against_the_real_config_schema(monkeypatch):
    """Build a real ProxyConfig: a MagicMock config cannot catch a renamed field."""
    from llm_proxy.config.types.main import ProxyConfig
    from llm_proxy.config.types.model import ModelConfig, ModelProviderConfig
    from llm_proxy.config.types.provider import ProviderConfig
    from llm_proxy.config.types.server import ProxyAuthConfig, ServerParams
    from llm_proxy.config.types.smart_routing import RoutingJudgeConfig, SmartRoutingConfig
    from llm_proxy.routing.judge.policy import JudgeConsultation, JudgeConsultPlan

    config = ProxyConfig(
        server_params=ServerParams(auth=ProxyAuthConfig(jwt_secret="a" * 32)),
        provider_configs={
            "local": ProviderConfig(name="local", type="ollama", base_url="http://localhost:11434")
        },
        models={
            "chat": ModelConfig(
                providers=[
                    ModelProviderConfig(provider="local", priority=0, provider_model_name="chat")
                ],
                auto_eligible=True,
                quality_tier="BALANCED",
            ),
            "judge": ModelConfig(
                providers=[
                    ModelProviderConfig(provider="local", priority=0, provider_model_name="judge")
                ],
                auto_eligible=False,
                supports_systemone=True,
            ),
        },
        smart_routing=SmartRoutingConfig(
            enabled=True,
            judge=RoutingJudgeConfig(
                enabled=True,
                model="judge",
                shadow=False,
                not_low_anchor=False,
                complexity_between=(0.0, 1.0),
            ),
        ),
    )
    captured: dict = {}
    _stub_route(monkeypatch, captured)
    sentinel = JudgeConsultation(
        plan=JudgeConsultPlan(consult=True, reason="gate:open"), model="judge"
    )
    seen: dict = {}

    async def fake_consult(plan, **kwargs):
        seen.update(kwargs)
        return sentinel

    monkeypatch.setattr("llm_proxy.routing.resolver.consult_judge", fake_consult)

    await _resolve(config)

    assert seen["model_config"] is config.models["judge"]
    assert seen["provider_configs"] is config.provider_configs
    assert seen["unknown_fields_policy"] == config.server_params.unknown_fields_policy
    assert seen["unsupported_block_policy"] == config.server_params.unsupported_block_policy
    assert captured["judge"] is sentinel


# ─── The experience store comes from the process-lifetime services ───


@pytest.mark.asyncio
async def test_resolution_reads_the_shared_experience_store(monkeypatch):
    """The store the decision is made from is the services one, not a fresh
    per-request store — its warm cache is what makes persisted EWMAs count."""
    from llm_proxy.config.types.smart_routing import RoutingJudgeConfig
    from llm_proxy.routing.model_experience import ModelExperienceStore

    store = ModelExperienceStore()
    store.observe("good", success=True, latency_ms=100)
    captured: dict = {}
    _stub_route(monkeypatch, captured)

    await _resolve(_judge_ready_config(RoutingJudgeConfig(enabled=False)), services_override=store)

    assert captured["experience_store"] is store


@pytest.mark.asyncio
async def test_orchestrate_uses_sticky_header_session_id(monkeypatch):
    from types import SimpleNamespace

    from starlette.datastructures import State

    from llm_proxy.config.types.smart_routing import RoutingJudgeConfig
    from llm_proxy.core.request_type import RequestType
    from llm_proxy.routing import orchestrator as orch
    from llm_proxy.routing.types import RoutingDecision, RoutingMode, Tier
    from llm_proxy.services import RuntimeServices

    captured: dict = {}

    async def fake_resolve(**kwargs):
        captured.update(kwargs)
        return RoutingDecision(
            model="m1",
            tier=Tier.MEDIUM,
            complexity=0.4,
            confidence=0.8,
            reasoning={"text": "ok"},
            cost_estimate=0.0,
            savings=0.0,
            conversation_key=kwargs["conversation_key"],
        )

    class _FakeConfigManager:
        async def get_smart_routing_config(self):
            return SimpleNamespace(enabled=True, mode_weights={"auto": 0.65})

    class _FakeRedis:
        def __init__(self):
            self.gets: list[str] = []
            self.sets: list[tuple[str, int, str]] = []

        async def get(self, key: str):
            self.gets.append(key)
            return b"prev-model"

        async def setex(self, key: str, ttl: int, value: str):
            self.sets.append((key, ttl, value))

    monkeypatch.setattr(orch, "resolve_virtual_model", fake_resolve)
    monkeypatch.setattr(
        orch, "extract_messages_for_routing", lambda _req: [{"role": "user", "content": "hi"}]
    )

    services = RuntimeServices(State())
    redis = _FakeRedis()
    result = await orch.orchestrate_smart_routing(
        model_name=RoutingMode.AUTO.value,
        request=SimpleNamespace(),
        request_type=RequestType.CHAT,
        config=_judge_ready_config(RoutingJudgeConfig(enabled=False)),
        config_manager=_FakeConfigManager(),  # type: ignore[arg-type]
        services=services,
        request_id="req-1",
        session_id="proxy-sess",
        redis=redis,
        header_session_id="client-hdr-sess",
    )
    await asyncio.gather(*services.background_tasks())

    assert result is not None
    assert captured["conversation_key"] == "client-hdr-sess"
    assert captured["previous_model"] == "prev-model"
    assert redis.gets == ["routing:conv:client-hdr-sess:last_model"]
    assert redis.sets == [("routing:conv:client-hdr-sess:last_model", 1800, "m1")]


@pytest.mark.asyncio
async def test_resolver_threads_capability_and_semantic_config(monkeypatch):
    from llm_proxy.config.types.smart_routing import (
        RoutingCapabilityConfig,
        RoutingJudgeConfig,
        RoutingLocalSemanticConfig,
        SmartRoutingConfig,
    )
    from llm_proxy.routing import api as routing_api

    config = _judge_ready_config(RoutingJudgeConfig())
    config.smart_routing = SmartRoutingConfig(
        enabled=True,
        capabilities=RoutingCapabilityConfig(task_weight=0.8),
        semantic_signal=RoutingLocalSemanticConfig(min_confidence=0.42, max_chars=1234),
    )
    captured: dict = {}
    orig_classify = routing_api.classify
    classify_kwargs: dict = {}

    def spy_classify(messages, features=None, **kwargs):
        classify_kwargs.update(kwargs)
        return orig_classify(messages, features, **kwargs)

    monkeypatch.setattr(routing_api, "classify", spy_classify)
    _stub_route(monkeypatch, captured)
    await _resolve(config)
    assert classify_kwargs["semantic_min_confidence"] == 0.42
    assert classify_kwargs["semantic_max_chars"] == 1234
    assert captured["task_weight"] == 0.8


@pytest.mark.asyncio
async def test_embedding_extra_vote_merges_without_recomputing_signals(monkeypatch):
    from llm_proxy.config.types.smart_routing import (
        RoutingEmbeddingSignalConfig,
        RoutingJudgeConfig,
        SmartRoutingConfig,
    )
    from llm_proxy.routing import api as routing_api
    from llm_proxy.routing import resolver
    from llm_proxy.routing.types import TierVote

    config = _judge_ready_config(RoutingJudgeConfig())
    config.smart_routing = SmartRoutingConfig(
        enabled=True,
        embedding_signal=RoutingEmbeddingSignalConfig(enabled=True, model="embed", weight=0.4),
    )
    captured: dict = {}
    _stub_route(monkeypatch, captured)
    extra_vote = TierVote(0, 0.9)

    async def fake_embed(messages, **kwargs):
        return extra_vote

    monkeypatch.setattr(resolver, "predict_embedding_vote", fake_embed)
    monkeypatch.setattr(resolver, "_embedding_signal_warranted", lambda m, c: True)

    calls = {"prepare": 0, "features": 0, "sig_b": 0, "local": 0}
    orig_prepare = routing_api._v2_prepare

    def spy_prepare(*args, **kwargs):
        calls["prepare"] += 1
        return orig_prepare(*args, **kwargs)

    orig_features = routing_api.extract_routing_features

    def spy_features(*args, **kwargs):
        calls["features"] += 1
        return orig_features(*args, **kwargs)

    orig_sig_b = routing_api._get_sig_b

    def spy_sig_b():
        calls["sig_b"] += 1
        return orig_sig_b()

    orig_local = routing_api._local_semantic_predict

    def spy_local(*args, **kwargs):
        calls["local"] += 1
        return orig_local(*args, **kwargs)

    monkeypatch.setattr(routing_api, "_v2_prepare", spy_prepare)
    monkeypatch.setattr(routing_api, "extract_routing_features", spy_features)
    monkeypatch.setattr(routing_api, "_get_sig_b", spy_sig_b)
    monkeypatch.setattr(routing_api, "_local_semantic_predict", spy_local)

    messages = [
        {"role": "user", "content": "Explain the trade-offs of Paxos versus Raft consensus."}
    ]
    await _resolve(config, messages=messages)
    assert calls == {"prepare": 1, "features": 1, "sig_b": 1, "local": 1}
    assert captured["classification"].v2.vote_c == extra_vote


@pytest.mark.asyncio
async def test_resolve_threads_cache_stickiness_config(monkeypatch):
    from llm_proxy.config.types.smart_routing import (
        RoutingCacheStickinessConfig,
        RoutingJudgeConfig,
    )

    config = _judge_ready_config(RoutingJudgeConfig(enabled=False))
    stickiness = RoutingCacheStickinessConfig(enabled=False, base_stickiness=0.31)
    config.smart_routing.cache_stickiness = stickiness
    captured: dict = {}
    _stub_route(monkeypatch, captured)

    await _resolve(config)

    assert captured["cache_stickiness"] is stickiness
