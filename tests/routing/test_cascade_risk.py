"""Tests for cascade risk/cost triggers, expected-cost policy and conformal gates."""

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
from llm_proxy.config.types.smart_routing import RoutingCascadeConfig
from llm_proxy.core.circuit_breaker import CircuitBreakerStore
from llm_proxy.core.processing.base import RequestContext, ServiceDependencies
from llm_proxy.core.processing.stages.base import PipelineState
from llm_proxy.core.processing.stages.parameter_override import ParameterOverrideService
from llm_proxy.core.processing.stages.request_execution import RetryExecutor
from llm_proxy.core.processing.strategies.chunk_parser import OpenAIStreamChunkParser
from llm_proxy.core.provider_keys import ProviderKeyRuntime
from llm_proxy.core.provider_selector import create_provider_selector
from llm_proxy.models import (
    ChoiceLogprobs,
    InternalRequest,
    InternalResponse,
    TextBlock,
    TokenLogprob,
    ToolUseBlock,
)
from llm_proxy.models.types import ResponseFormat
from llm_proxy.observability.event_context import EventContext
from llm_proxy.protocols.registry import get_protocol_serializer
from llm_proxy.routing.cascade import (
    choose_direct_strong_vs_cascade,
    conformal_escalation_threshold,
    detect_repetition,
    expected_cascade_cost,
    inspect_response,
    inspect_stream_chunks,
    mean_negative_log_likelihood,
    model_turn_cost,
    plan_expected_cost_direct_strong,
)
from llm_proxy.routing.conformal import (
    ConformalCalibrator,
    calibrate_escalation_threshold,
    clopper_pearson_upper,
    risk_control_threshold,
    split_conformal_quantile,
)
from llm_proxy.routing.types import (
    ModelPricing,
    RoutingDecision,
    Tier,
)


def _request(*, schema: dict | None = None, json_object: bool = False) -> InternalRequest:
    request = get_protocol_serializer("openai").parse_request(
        {"model": "auto", "messages": [{"role": "user", "content": "hello"}]}
    )
    if schema is not None:
        request.params.response_format = ResponseFormat(
            type="json_schema", json_schema={"name": "s", "schema": schema}
        )
    elif json_object:
        request.params.response_format = ResponseFormat(type="json_object")
    else:
        request.params.response_format = None
    return request


def _cfg(**overrides) -> RoutingCascadeConfig:
    values: dict = {"enabled": True}
    values.update(overrides)
    return RoutingCascadeConfig(**values)


def _response(*blocks, finish_reason: str | None = None, logprobs=None) -> InternalResponse:
    return InternalResponse(
        id="r",
        model="cheap",
        output=list(blocks),
        finish_reason=finish_reason,
        logprobs=logprobs,
    )


class TestTruncationTrigger:
    def test_structured_truncation_fires_on_length_and_max_tokens(self):
        schema = {"type": "object", "required": ["a"], "properties": {"a": {"type": "string"}}}
        for finish in ("length", "max_tokens"):
            response = _response(TextBlock(text='{"a": "'), finish_reason=finish)
            assert (
                inspect_response(response, request=_request(schema=schema), cfg=_cfg())
                == "truncated_response"
            )

    def test_plain_text_truncation_defaults_off(self):
        response = _response(TextBlock(text="a long prose answer"), finish_reason="length")
        assert inspect_response(response, request=_request(), cfg=_cfg()) is None

    def test_plain_text_truncation_can_be_enabled(self):
        response = _response(TextBlock(text="a long prose answer"), finish_reason="length")
        cfg = _cfg(escalate_on_plain_text_length=True)
        assert inspect_response(response, request=_request(), cfg=cfg) == "truncated_response"

    def test_truncated_tool_call_with_incomplete_arguments_fires(self):
        block = ToolUseBlock(id="1", name="f", input={}, extra={"raw_arguments": '{"x":'})
        response = _response(block, finish_reason="length")
        assert inspect_response(response, request=_request(), cfg=_cfg()) == "truncated_response"

    def test_truncation_can_be_disabled(self):
        schema = {"type": "object", "required": ["a"]}
        response = _response(TextBlock(text='{"a": "x"}'), finish_reason="length")
        cfg = _cfg(on_truncation=False)
        assert inspect_response(response, request=_request(schema=schema), cfg=cfg) is None


class TestRepetitionTrigger:
    def test_pathological_repetition_flags(self):
        text = "foo bar baz " * 200
        assert detect_repetition(text) is True
        assert (
            inspect_response(_response(TextBlock(text=text)), request=_request(), cfg=_cfg())
            == "repetition_loop"
        )

    def test_normal_code_and_json_not_flagged(self):
        code = "\n".join(
            f"def handler_{i}(value):\n    return value + {i}  # step {i}" for i in range(40)
        )
        assert len(code.split()) >= 120
        assert detect_repetition(code) is False

        items = ", ".join(f'{{"id": {i}, "name": "item-{i}", "ok": true}}' for i in range(40))
        payload = "[" + items + "]"
        assert len(payload.split()) >= 120
        assert detect_repetition(payload) is False

        prose = " ".join(f"word{i % 97} sentence{i}" for i in range(150))
        assert detect_repetition(prose) is False

    def test_short_text_is_skipped(self):
        assert detect_repetition("foo bar baz " * 10) is False

    def test_consecutive_loop_triggers(self):
        prefix = " ".join(f"token{i}" for i in range(130))
        text = prefix + " " + " ".join(["loop phrase here now"] * 12)
        assert detect_repetition(text, min_tokens=120) is True

    def test_repetition_can_be_disabled(self):
        text = "foo bar baz " * 200
        cfg = _cfg(on_repetition=False)
        assert (
            inspect_response(_response(TextBlock(text=text)), request=_request(), cfg=cfg) is None
        )


class TestLogprobUncertainty:
    def test_mean_nll_math(self):
        assert mean_negative_log_likelihood([-0.1, -0.5]) == pytest.approx((0.3, 2))
        assert mean_negative_log_likelihood([]) is None

    def _logprobs(self, count: int, logprob: float) -> ChoiceLogprobs:
        return ChoiceLogprobs(
            content=[TokenLogprob(token=f"t{i}", logprob=logprob) for i in range(count)]
        )

    def test_low_confidence_triggers_when_configured(self):
        response = _response(TextBlock(text="maybe answer"), logprobs=self._logprobs(16, -3.0))
        cfg = _cfg(max_mean_nll=2.5, min_logprob_tokens=16)
        assert inspect_response(response, request=_request(), cfg=cfg) == "low_confidence"

    def test_opt_in_threshold_default_does_nothing(self):
        response = _response(TextBlock(text="maybe answer"), logprobs=self._logprobs(16, -3.0))
        assert inspect_response(response, request=_request(), cfg=_cfg()) is None

    def test_too_few_tokens_and_toggle_off(self):
        response = _response(TextBlock(text="maybe answer"), logprobs=self._logprobs(5, -3.0))
        cfg = _cfg(max_mean_nll=2.5, min_logprob_tokens=16)
        assert inspect_response(response, request=_request(), cfg=cfg) is None

        response = _response(TextBlock(text="maybe answer"), logprobs=self._logprobs(16, -3.0))
        cfg = _cfg(max_mean_nll=2.5, min_logprob_tokens=16, on_low_confidence=False)
        assert inspect_response(response, request=_request(), cfg=cfg) is None

    def test_response_without_logprobs_skips(self):
        response = _response(TextBlock(text="confident answer"))
        cfg = _cfg(max_mean_nll=2.5)
        assert inspect_response(response, request=_request(), cfg=cfg) is None


class TestExpectedCostPolicy:
    def test_expected_cost_formula_and_choices(self):
        assert expected_cascade_cost(1.0, 3.0, 0.1) == pytest.approx(1.3)
        assert choose_direct_strong_vs_cascade(1.0, 3.0, 0.05) is False
        assert choose_direct_strong_vs_cascade(1.0, 3.0, 0.9) is True
        assert choose_direct_strong_vs_cascade(1.0, 1.0, 0.5) is True
        assert choose_direct_strong_vs_cascade(1.0, 1.0, 0.0) is False
        assert choose_direct_strong_vs_cascade(1.0, 2.0, 0.8, min_savings=0.7) is False
        with pytest.raises(ValueError):
            choose_direct_strong_vs_cascade(1.0, 2.0, 1.5)
        with pytest.raises(ValueError):
            choose_direct_strong_vs_cascade(-1.0, 2.0, 0.5)

    def test_model_turn_cost_cache_nuance(self):
        pricing = ModelPricing(input_price=2.0, output_price=4.0, cached_read_price=0.5)
        plain = model_turn_cost(pricing, input_tokens=1000, output_tokens=500)
        cached = model_turn_cost(
            pricing, input_tokens=1000, output_tokens=500, cached_input_tokens=500
        )
        assert plain == pytest.approx((1000 * 2.0 + 500 * 4.0) / 1_000_000)
        assert cached < plain

    def test_plan_direct_strong_branches(self):
        config = _config(cheap_price=0.1, mid_price=1.0)
        cfg = config.smart_routing.cascade
        request = _request()
        low = plan_expected_cost_direct_strong(
            cfg=cfg,
            decision=RoutingDecision(model="cheap", tier=Tier.SIMPLE, escalation_prob=0.05),
            request=request,
            requested_model="auto",
            allowed_models=None,
            config=config,
            current_model="cheap",
        )
        high = plan_expected_cost_direct_strong(
            cfg=cfg,
            decision=RoutingDecision(model="cheap", tier=Tier.SIMPLE, escalation_prob=0.95),
            request=request,
            requested_model="auto",
            allowed_models=None,
            config=config,
            current_model="cheap",
        )
        assert low is None
        assert high == "mid"


class TestConformalMath:
    def test_quantile_exact_finite_sample(self):
        scores = list(range(99))
        assert split_conformal_quantile(scores, 0.05) == 94.0
        assert calibrate_escalation_threshold(scores, 0.05) == 94.0
        assert float("inf") == split_conformal_quantile(list(range(10)), 0.01)
        assert split_conformal_quantile(list(range(10)), 0.01, fallback=7.0) == 7.0
        with pytest.raises(ValueError):
            split_conformal_quantile([], 0.1)
        with pytest.raises(ValueError):
            split_conformal_quantile([1.0], 0.0)
        with pytest.raises(ValueError):
            split_conformal_quantile([1.0], 1.0)

    def test_empirical_miscoverage_respects_alpha(self):
        import random

        exceed = 0
        total = 0
        for seed in range(100):
            rng = random.Random(seed)
            calibration = [rng.random() for _ in range(200)]
            threshold = split_conformal_quantile(calibration, 0.1)
            for _ in range(100):
                total += 1
                if rng.random() > threshold:
                    exceed += 1
        assert exceed / total <= 0.1 + 0.01

    def test_clopper_pearson_and_risk_control(self):
        assert clopper_pearson_upper(0, 10, 0.05) == pytest.approx(1.0 - 0.05 ** (1 / 10), abs=1e-6)
        assert clopper_pearson_upper(10, 10, 0.05) == 1.0
        with pytest.raises(ValueError):
            clopper_pearson_upper(11, 10, 0.05)

        scores = [i / 100 for i in range(100)]
        high_alpha = risk_control_threshold(scores, 0.2, delta=0.1)
        low_alpha = risk_control_threshold(scores, 0.05, delta=0.1)
        assert high_alpha <= low_alpha
        with pytest.raises(ValueError):
            risk_control_threshold([], 0.1)

    def test_calibrator_register_changes_threshold(self):
        cal = ConformalCalibrator(alpha=0.2)
        cal.register_many([i / 10 for i in range(10)])
        assert cal.threshold() == pytest.approx(0.8)
        cal.register(0.95)
        assert cal.threshold() != 0.8


class TestConformalGateWiring:
    def test_threshold_and_gate_on_risk_trigger(self):
        text = "foo bar baz " * 200
        scores = [i / 10 for i in range(10)]
        cfg = _cfg(conformal_alpha=0.2, conformal_calibration_scores=scores)
        response = _response(TextBlock(text=text))
        low = RoutingDecision(model="cheap", tier=Tier.SIMPLE, escalation_prob=0.5)
        high = RoutingDecision(model="cheap", tier=Tier.SIMPLE, escalation_prob=0.9)
        assert conformal_escalation_threshold(cfg) == pytest.approx(0.8)
        assert inspect_response(response, request=_request(), cfg=cfg, decision=low) is None
        assert (
            inspect_response(response, request=_request(), cfg=cfg, decision=high)
            == "repetition_loop"
        )
        looser = _cfg(conformal_alpha=0.5, conformal_calibration_scores=scores)
        assert conformal_escalation_threshold(looser) == pytest.approx(0.5)
        assert (
            inspect_response(response, request=_request(), cfg=looser, decision=low)
            == "repetition_loop"
        )

    def test_insufficient_calibration_blocks_risk_escalation_not_unbounded(self):
        text = "foo bar baz " * 200
        cfg = _cfg(conformal_alpha=0.01, conformal_calibration_scores=[0.9] * 10)
        threshold = conformal_escalation_threshold(cfg)
        assert threshold is not None and threshold == float("inf")
        decision = RoutingDecision(model="cheap", tier=Tier.SIMPLE, escalation_prob=1.0)
        response = _response(TextBlock(text=text))
        assert inspect_response(response, request=_request(), cfg=cfg, decision=decision) is None

    def test_deterministic_defects_ignore_conformal_gate(self):
        cfg = _cfg(conformal_alpha=0.2, conformal_calibration_scores=[i / 10 for i in range(10)])
        decision = RoutingDecision(model="cheap", tier=Tier.SIMPLE, escalation_prob=0.01)
        response = _response(TextBlock(text=" "))
        assert inspect_response(response, request=_request(), cfg=cfg, decision=decision) == "empty"

    def test_missing_escalation_prob_blocks_risk_escalation(self):
        text = "foo bar baz " * 200
        cfg = _cfg(conformal_alpha=0.2, conformal_calibration_scores=[i / 10 for i in range(10)])
        decision = RoutingDecision(model="cheap", tier=Tier.SIMPLE)
        response = _response(TextBlock(text=text))
        assert inspect_response(response, request=_request(), cfg=cfg, decision=decision) is None


class TestStreamingSignals:
    def _parser(self) -> OpenAIStreamChunkParser:
        return OpenAIStreamChunkParser()

    def _chunk(self, *, content: str | None = None, finish_reason=None, logprobs=None):
        delta: dict = {}
        choice: dict = {"index": 0, "delta": delta, "finish_reason": finish_reason}
        if content is not None:
            delta["content"] = content
        if logprobs is not None:
            choice["logprobs"] = logprobs
        return {"choices": [choice]}

    def test_streaming_structured_length_within_prefetch_window(self):
        schema = {"type": "object", "required": ["a"]}
        chunks = [self._chunk(content='{"a": "', finish_reason="length")]
        assert (
            inspect_stream_chunks(
                chunks, self._parser(), _request(schema=schema), _cfg(), stream_started=True
            )
            == "truncated_response"
        )

    def test_streaming_plain_text_length_defaults_off(self):
        chunks = [self._chunk(content="long prose", finish_reason="length")]
        assert (
            inspect_stream_chunks(chunks, self._parser(), _request(), _cfg(), stream_started=True)
            is None
        )

    def test_streaming_repetition_and_low_confidence(self):
        repeated = "foo bar baz " * 200
        chunks = [self._chunk(content=repeated, finish_reason="stop")]
        assert (
            inspect_stream_chunks(chunks, self._parser(), _request(), _cfg(), stream_started=True)
            == "repetition_loop"
        )

        logprobs = {"content": [{"logprob": -3.0} for _ in range(16)]}
        chunks = [self._chunk(content="answer text", finish_reason="stop", logprobs=logprobs)]
        cfg = _cfg(max_mean_nll=2.5, min_logprob_tokens=16)
        assert (
            inspect_stream_chunks(chunks, self._parser(), _request(), cfg, stream_started=True)
            == "low_confidence"
        )


def _model(wire: str, quality: str, price: float) -> ModelConfig:
    return ModelConfig(
        providers=[ModelProviderConfig(provider="p", priority=1, provider_model_name=wire)],
        quality_tier=quality,
        auto_eligible=True,
        input_cost_per_1m=price,
        output_cost_per_1m=price,
        supports_tools=True,
    )


def _config(*, cheap_price: float = 1.0, mid_price: float = 1.0) -> ProxyConfig:
    config = ProxyConfig(
        server_params=ServerParams(auth=ProxyAuthConfig(jwt_secret="test-secret")),
        provider_configs={
            "p": ProviderConfig(
                name="p", type="openai-compatible", api_key="k", base_url="http://up.test/v1"
            )
        },
        models={
            "cheap": _model("cheap-wire", "economy", cheap_price),
            "mid": _model("mid-wire", "balanced", mid_price),
            "premium": _model("premium-wire", "premium", mid_price),
        },
    )
    config.smart_routing.cascade = RoutingCascadeConfig(
        enabled=True, streaming=False, expected_cost_gate=True
    )
    return config


class _FakeAdapter:
    def __init__(self, provider_name: str, wire: str):
        self.provider_name = provider_name
        self._adapter_type = "openai-compatible"
        self.wire = wire

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None

    async def close(self):
        return None

    def set_retry_recorder(self, recorder):
        return None

    def resolve_provider_wire(self, request):
        return None


class _FakeStrategy:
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


async def _run_stage(*, config: ProxyConfig, decision: RoutingDecision, strategy):
    selector = create_provider_selector(
        model_config=config.models["cheap"],
        provider_configs=config.provider_configs,
        key_runtime=ProviderKeyRuntime(),
        circuit_breaker=CircuitBreakerStore(),
        strategy=ProviderSelectionStrategy.RANDOM,
        model_name="cheap",
    )
    selection = selector.select_next_provider()
    adapters: list[_FakeAdapter] = []

    async def factory(_req, sel):
        adapter = _FakeAdapter(sel.provider_name, sel.provider_model_name or "")
        adapters.append(adapter)
        return adapter

    initial_adapter = await factory(None, selection)
    raw = {"model": "auto", "messages": [{"role": "user", "content": "hello"}]}
    request = get_protocol_serializer("openai").parse_request(raw)
    request.model = selection.provider_model_name or "cheap-wire"
    request.user_facing_model = "auto"
    event_context = EventContext(
        request_id="req-1", trace_id="t", model="auto", internal_model="cheap"
    )
    event_context.metadata["routing"] = {
        "resolved_model": "cheap",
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
    context.routing_decision = decision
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
async def test_expected_cost_direct_strong_skips_weak_attempt():
    config = _config(cheap_price=0.1, mid_price=1.0)
    decision = RoutingDecision(
        model="cheap",
        tier=Tier.SIMPLE,
        escalation_prob=0.95,
        reasoning={"text": "initial", "parts": ("initial",)},
        guardrail_notes=["initial"],
    )
    strategy = _FakeStrategy([_response(TextBlock(text="strong answer"))])
    executor, state, context = await _run_stage(config=config, decision=decision, strategy=strategy)
    result, error = await executor.execute(state, context)
    assert error is None and isinstance(result, InternalResponse)
    assert [call[1] for call in strategy.calls] == ["mid-wire"]
    assert context.routing_decision.model == "mid"
    assert any(
        note == "cascade:expected_cost->mid" for note in context.routing_decision.guardrail_notes
    )


@pytest.mark.asyncio
async def test_expected_cost_low_failure_keeps_weak_first():
    config = _config(cheap_price=0.1, mid_price=1.0)
    decision = RoutingDecision(
        model="cheap",
        tier=Tier.SIMPLE,
        escalation_prob=0.05,
        reasoning={"text": "initial", "parts": ("initial",)},
        guardrail_notes=["initial"],
    )
    strategy = _FakeStrategy([_response(TextBlock(text="cheap answer"))])
    executor, state, context = await _run_stage(config=config, decision=decision, strategy=strategy)
    result, error = await executor.execute(state, context)
    assert error is None and isinstance(result, InternalResponse)
    assert [call[1] for call in strategy.calls] == ["cheap-wire"]
