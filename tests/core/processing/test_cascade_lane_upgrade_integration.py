"""Integration tests for lane-based cascade upgrades and unfinished-text truncation.

Cascade must step up a below-premium served-quality lane even when the classifier
tier is COMPLEX, and an unfinished plain-text ``finish_reason='length'`` response
must trigger the upgraded model call through the non-streaming executor.
"""

from contextlib import AsyncExitStack

import pytest

from llm_proxy.config.types.auth import ProxyAuthConfig
from llm_proxy.config.types.main import ProxyConfig
from llm_proxy.config.types.model import (
    ModelConfig,
    ModelProviderConfig,
    ProviderSelectionStrategy,
)
from llm_proxy.config.types.provider import ProviderConfig
from llm_proxy.config.types.server import ServerParams
from llm_proxy.config.types.smart_routing import RoutingCascadeConfig, SmartRoutingConfig
from llm_proxy.core.circuit_breaker import CircuitBreakerStore
from llm_proxy.core.processing.base import RequestContext, ServiceDependencies
from llm_proxy.core.processing.stages.base import PipelineState
from llm_proxy.core.processing.stages.parameter_override import ParameterOverrideService
from llm_proxy.core.processing.stages.request_execution import RetryExecutor
from llm_proxy.core.provider_keys import ProviderKeyRuntime
from llm_proxy.core.provider_selector import create_provider_selector
from llm_proxy.models import InternalResponse, TextBlock
from llm_proxy.observability.event_context import EventContext
from llm_proxy.protocols.registry import get_protocol_serializer
from llm_proxy.routing.cascade import inspect_response, plan_target_model
from llm_proxy.routing.types import (
    CandidatePool,
    ModelPricing,
    RoutingDecision,
    ServedQuality,
    Tier,
)


def _model(wire: str, quality: str, *, auto_eligible: bool = True) -> ModelConfig:
    return ModelConfig(
        providers=[ModelProviderConfig(provider="p", priority=1, provider_model_name=wire)],
        quality_tier=quality,
        auto_eligible=auto_eligible,
        input_cost_per_1m=1.0,
        output_cost_per_1m=1.0,
        supports_tools=True,
    )


def _config(cascade: RoutingCascadeConfig | None = None) -> ProxyConfig:
    config = ProxyConfig(
        server_params=ServerParams(auth=ProxyAuthConfig(jwt_secret="test-secret")),
        provider_configs={
            "p": ProviderConfig(
                name="p", type="openai-compatible", api_key="k", base_url="http://up.test/v1"
            )
        },
        models={
            "cheap": _model("cheap-wire", "economy"),
            "mid": _model("mid-wire", "balanced"),
            "premium": _model("premium-wire", "premium"),
        },
    )
    config.smart_routing = SmartRoutingConfig(
        enabled=True,
        cascade=cascade or RoutingCascadeConfig(enabled=True, streaming=False, max_escalations=1),
    )
    return config


def _request():
    return get_protocol_serializer("openai").parse_request(
        {"model": "auto", "messages": [{"role": "user", "content": "hello"}]}
    )


def _pool(*, include_mid: bool = True) -> CandidatePool:
    models = ["cheap", "mid", "premium"] if include_mid else ["cheap", "premium"]
    qualities = {
        "cheap": ServedQuality.ECONOMY,
        "mid": ServedQuality.BALANCED,
        "premium": ServedQuality.PREMIUM,
    }
    pricing = {
        "cheap": ModelPricing(1, 1),
        "mid": ModelPricing(3, 3),
        "premium": ModelPricing(20, 20),
    }
    return CandidatePool(
        available_models=models,
        pricing={name: pricing[name] for name in models},
        served_qualities={name: qualities[name] for name in models},
        routing_assignments={},
        tool_support={},
    )


class TestLaneUpgradePlanning:
    def test_balanced_lane_complex_tier_with_medium_ceiling_upgrades_to_premium(self):
        config = _config()
        target = plan_target_model(
            cfg=config.smart_routing.cascade,
            decision=RoutingDecision(model="mid", tier=Tier.COMPLEX),
            request=_request(),
            requested_model="auto",
            allowed_models=None,
            config=config,
            current_model="mid",
            tried_models={"mid"},
            escalations=0,
        )

        assert target == "premium"

    def test_premium_lane_complex_tier_does_not_escalate(self):
        config = _config()
        target = plan_target_model(
            cfg=config.smart_routing.cascade,
            decision=RoutingDecision(model="premium", tier=Tier.COMPLEX),
            request=_request(),
            requested_model="auto",
            allowed_models=None,
            config=config,
            current_model="premium",
            tried_models={"premium"},
            escalations=0,
        )

        assert target is None

    @pytest.mark.parametrize("tier", (Tier.SIMPLE, Tier.MEDIUM, Tier.COMPLEX))
    def test_pool_none_and_config_none_returns_none_without_raising(self, tier):
        target = plan_target_model(
            cfg=RoutingCascadeConfig(enabled=True),
            decision=RoutingDecision(model="mid", tier=tier),
            request=_request(),
            requested_model="auto",
            allowed_models=None,
            config=None,
            current_model="mid",
            tried_models={"mid"},
            escalations=0,
        )

        assert target is None

    def test_supplied_pool_with_config_none_still_drives_lane_upgrade(self):
        # Eval-harness path (pareto.simulate_turn): config=None, pool supplied.
        target = plan_target_model(
            cfg=RoutingCascadeConfig(enabled=True),
            decision=RoutingDecision(model="mid", tier=Tier.COMPLEX),
            request=_request(),
            requested_model="auto",
            allowed_models=None,
            config=None,
            current_model="mid",
            tried_models={"mid"},
            escalations=0,
            pool=_pool(),
        )

        assert target == "premium"

    def test_config_without_auto_eligible_models_returns_none(self):
        config = _config()
        config.models = {
            "cheap": _model("cheap-wire", "economy", auto_eligible=False),
            "mid": _model("mid-wire", "balanced", auto_eligible=False),
            "premium": _model("premium-wire", "premium", auto_eligible=False),
        }
        target = plan_target_model(
            cfg=config.smart_routing.cascade,
            decision=RoutingDecision(model="mid", tier=Tier.COMPLEX),
            request=_request(),
            requested_model="auto",
            allowed_models=None,
            config=config,
            current_model="mid",
            tried_models={"mid"},
            escalations=0,
        )

        assert target is None

    def test_model_missing_from_served_qualities_keeps_tier_ceiling(self):
        # Unknown lane falls back to the classifier tier guard: COMPLEX is blocked,
        # MEDIUM passes and picks the next strictly higher lane.
        cfg = RoutingCascadeConfig(enabled=True)
        complex_target = plan_target_model(
            cfg=cfg,
            decision=RoutingDecision(model="mid", tier=Tier.COMPLEX),
            request=_request(),
            requested_model="auto",
            allowed_models=None,
            config=None,
            current_model="mid",
            tried_models={"mid"},
            escalations=0,
            pool=_pool(include_mid=False),
        )
        medium_target = plan_target_model(
            cfg=cfg,
            decision=RoutingDecision(model="mid", tier=Tier.MEDIUM),
            request=_request(),
            requested_model="auto",
            allowed_models=None,
            config=None,
            current_model="mid",
            tried_models={"mid"},
            escalations=0,
            pool=_pool(include_mid=False),
        )

        assert complex_target is None
        assert medium_target == "premium"


class TestUnfinishedResponseTruncation:
    def _inspect(self, text: str, *, finish_reason: str = "length", **cfg_overrides):
        response = InternalResponse(
            id="r", model="mid", output=[TextBlock(text=text)], finish_reason=finish_reason
        )
        cfg = RoutingCascadeConfig(enabled=True, **cfg_overrides)
        return inspect_response(response, request=_request(), cfg=cfg)

    @pytest.mark.parametrize(
        "text",
        (
            "Let dp[i] = max(dp[i-1], w_i + dp[i]) ... dp[4] = max(3",
            "Here is the code:\n```python\nprint(1)",
        ),
    )
    def test_unfinished_length_response_triggers_truncated_response(self, text):
        assert self._inspect(text) == "truncated_response"

    def test_complete_boxed_answer_does_not_trigger_truncation(self):
        assert self._inspect("\\boxed{125}") is None

    def test_non_length_finish_reason_never_triggers_on_unfinished_text(self):
        assert (
            self._inspect(
                "Let dp[i] = max(dp[i-1], w_i + dp[i]) ... dp[4] = max(3",
                finish_reason="stop",
            )
            is None
        )


class _FakeAdapter:
    def __init__(self, provider_name: str, wire: str):
        self.provider_name = provider_name
        self._adapter_type = "openai-compatible"
        self.wire = wire
        self.closed = False
        self.retry_recorder = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        await self.close()

    async def close(self):
        self.closed = True

    def set_retry_recorder(self, recorder):
        self.retry_recorder = recorder

    def resolve_provider_wire(self, request):
        return getattr(request, "provider_dialect", None)


class _FakeStrategy:
    """Stands in for the adapter call, returning mocked upstream response bodies."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    async def execute(self, request, adapter, context):
        self.calls.append((request.model, adapter.wire))
        return self._responses.pop(0)


class _ConfigManager:
    def __init__(self, config):
        self._config = config

    async def get_config(self):
        return self._config


async def _run_stage(strategy):
    config = _config()
    selector = create_provider_selector(
        model_config=config.models["mid"],
        provider_configs=config.provider_configs,
        key_runtime=ProviderKeyRuntime(),
        circuit_breaker=CircuitBreakerStore(),
        strategy=ProviderSelectionStrategy.RANDOM,
        model_name="mid",
    )
    selection = selector.select_next_provider()
    assert selection is not None
    adapters: list[_FakeAdapter] = []

    async def factory(_req, sel):
        adapter = _FakeAdapter(sel.provider_name, sel.provider_model_name or "")
        adapters.append(adapter)
        return adapter

    initial_adapter = await factory(None, selection)
    raw = {"model": "auto", "messages": [{"role": "user", "content": "hello"}]}
    request = get_protocol_serializer("openai").parse_request(raw)
    request.model = selection.provider_model_name or "mid-wire"
    request.user_facing_model = "auto"
    event_context = EventContext(
        request_id="req-1", trace_id="t", model="auto", internal_model="mid"
    )
    event_context.metadata["routing"] = {
        "resolved_model": "mid",
        "reasoning": {"text": "r"},
        "guardrail_notes": [],
    }
    context = RequestContext(
        orchestrator=selector,
        services=ServiceDependencies(
            adapter_factory=factory, config_manager=_ConfigManager(config)
        ),
        requested_model="auto",
        verbose_routing_logs=True,
    )
    context.event_context = event_context
    context.routing_decision = RoutingDecision(
        model="mid",
        tier=Tier.COMPLEX,
        reasoning={"text": "initial", "parts": ("initial",)},
        guardrail_notes=["initial"],
    )
    req = type("Req", (), {"state": type("State", (), {})()})()
    exit_stack = AsyncExitStack()
    await exit_stack.enter_async_context(initial_adapter)
    state = PipelineState(
        raw_data=raw,
        unified_request=request,
        req=req,
        strategy=strategy,
        trace_id="t",
        event_context=event_context,
        exit_stack=exit_stack,
        adapter=initial_adapter,
        selection=selection,
        original_raw_data=raw,
    )
    executor = RetryExecutor(
        param_override_service=ParameterOverrideService(get_protocol_serializer("openai"))
    )
    return executor, state, context


@pytest.mark.asyncio
async def test_unfinished_length_response_escalates_and_returns_upgraded_body():
    truncated_body = "Let dp[i] = max(dp[i-1], w_i + dp[i]) ... dp[4] = max(3"
    strategy = _FakeStrategy(
        [
            InternalResponse(
                id="r1",
                model="mid",
                output=[TextBlock(text=truncated_body)],
                finish_reason="length",
            ),
            InternalResponse(
                id="r2",
                model="premium",
                output=[TextBlock(text="\\boxed{125}")],
                finish_reason="stop",
            ),
        ]
    )
    executor, state, context = await _run_stage(strategy)

    result, error = await executor.execute(state, context)

    assert error is None
    assert isinstance(result, InternalResponse)
    # The truncated mid-lane attempt is followed by a second call to premium.
    assert [call[1] for call in strategy.calls] == ["mid-wire", "premium-wire"]
    text = "".join(block.text for block in result.output if isinstance(block, TextBlock))
    assert text == "\\boxed{125}"
    assert context.routing_decision.model == "premium"
    assert "cascade:truncated_response->premium" in context.routing_decision.guardrail_notes
    assert state.event_context.internal_model == "premium"
    assert state.event_context.provider_model_name == "premium-wire"
