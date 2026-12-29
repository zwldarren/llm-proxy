"""Unit tests for the deterministic cascade detectors, guards and retry hook."""

import asyncio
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
from llm_proxy.core.request_facts import facts_for
from llm_proxy.models import (
    InternalRequest,
    InternalResponse,
    Message,
    TextBlock,
    ToolUseBlock,
)
from llm_proxy.models.content_blocks import CustomToolUseBlock, ImageBlock
from llm_proxy.models.types import ImageSource, ResponseFormat
from llm_proxy.protocols.registry import get_protocol_serializer
from llm_proxy.routing.cascade import (
    can_cascade,
    inspect_response,
    inspect_stream_chunks,
    load_cascade_config,
    plan_target_model,
    request_has_tool_results,
    select_escalation_target,
    validate_json_schema,
)
from llm_proxy.routing.types import (
    CandidatePool,
    ModelPricing,
    RoutingDecision,
    ServedQuality,
    Tier,
)


def _request(
    *, schema: dict | None = None, messages: list[Message] | None = None
) -> InternalRequest:
    request = get_protocol_serializer("openai").parse_request(
        {"model": "auto", "messages": [{"role": "user", "content": "hello"}]}
    )
    request.params.response_format = (
        ResponseFormat(type="json_schema", json_schema={"name": "s", "schema": schema})
        if schema is not None
        else None
    )
    if messages is not None:
        request.conversation.messages = [*request.conversation.messages, *messages]
    return request


def _response(*blocks) -> InternalResponse:
    return InternalResponse(id="r", model="m", output=list(blocks))


def _cfg(**overrides) -> RoutingCascadeConfig:
    values = {"enabled": True}
    values.update(overrides)
    return RoutingCascadeConfig(**values)


class TestDetectors:
    def test_empty_whitespace_response_is_empty(self):
        assert (
            inspect_response(_response(TextBlock(text="  ")), request=_request(), cfg=_cfg())
            == "empty"
        )

    def test_valid_text_is_not_defective(self):
        assert (
            inspect_response(_response(TextBlock(text=" answer ")), request=_request(), cfg=_cfg())
            is None
        )

    def test_valid_tool_call_is_not_empty(self):
        block = ToolUseBlock(id="1", name="f", input={"x": 1})
        assert inspect_response(_response(block), request=_request(), cfg=_cfg()) is None

    def test_raw_invalid_tool_arguments(self):
        block = ToolUseBlock(id="1", name="f", input={}, extra={"raw_arguments": "{broken"})
        assert (
            inspect_response(_response(block), request=_request(), cfg=_cfg())
            == "invalid_tool_args"
        )

    def test_non_object_tool_arguments(self):
        block = ToolUseBlock(id="1", name="f", input=[1, 2])
        assert (
            inspect_response(_response(block), request=_request(), cfg=_cfg())
            == "invalid_tool_args"
        )

    def test_custom_tool_freeform_input_is_valid(self):
        block = CustomToolUseBlock(id="1", name="c", input="not json at all")
        assert inspect_response(_response(block), request=_request(), cfg=_cfg()) is None

    def test_invalid_tool_args_can_be_disabled(self):
        block = ToolUseBlock(id="1", name="f", input="not json")
        cfg = _cfg(on_invalid_tool_args=False)
        assert inspect_response(_response(block), request=_request(), cfg=cfg) is None

    def test_schema_violation_missing_required(self):
        schema = {"type": "object", "required": ["a"], "properties": {"a": {"type": "string"}}}
        cfg = _cfg()
        assert (
            inspect_response(
                _response(TextBlock(text='{"b": 1}')), request=_request(schema=schema), cfg=cfg
            )
            == "schema_violation"
        )
        assert (
            inspect_response(
                _response(TextBlock(text='{"a": 1}')), request=_request(schema=schema), cfg=cfg
            )
            == "schema_violation"
        )

    def test_schema_valid_and_fenced_json(self):
        schema = {"type": "object", "required": ["a"], "properties": {"a": {"enum": ["x", "y"]}}}
        cfg = _cfg()
        assert (
            inspect_response(
                _response(TextBlock(text='```json\n{"a": "x"}\n```')),
                request=_request(schema=schema),
                cfg=cfg,
            )
            is None
        )

    def test_schema_additional_properties_false(self):
        schema = {
            "type": "object",
            "properties": {"a": {"type": "string"}},
            "additionalProperties": False,
        }
        cfg = _cfg()
        assert (
            inspect_response(
                _response(TextBlock(text='{"a":"ok","b":1}')),
                request=_request(schema=schema),
                cfg=cfg,
            )
            == "schema_violation"
        )

    def test_schema_violation_can_be_disabled(self):
        schema = {"type": "object", "required": ["a"]}
        cfg = _cfg(on_schema_violation=False)
        assert (
            inspect_response(
                _response(TextBlock(text="{}")), request=_request(schema=schema), cfg=cfg
            )
            is None
        )

    def test_refusal_is_off_by_default(self):
        from types import SimpleNamespace

        from llm_proxy.routing.cascade import RoutingCascadeConfig as _Cfg

        text = "I'm sorry, but I cannot assist with that."
        assert (
            inspect_response(_response(TextBlock(text=text)), request=_request(), cfg=_Cfg())
            is None
        )
        cfg = SimpleNamespace(
            enabled=True,
            on_empty=True,
            on_invalid_tool_args=True,
            on_schema_violation=True,
            on_refusal=True,
        )
        assert (
            inspect_response(_response(TextBlock(text=text)), request=_request(), cfg=cfg)
            == "refusal"
        )


class TestSchemaValidator:
    def test_types_required_items_enum(self):
        schema = {
            "type": "object",
            "required": ["xs"],
            "properties": {"xs": {"type": "array", "items": {"type": "integer", "enum": [1, 2]}}},
        }
        assert validate_json_schema({"xs": [1, 2]}, schema) == []
        errors = validate_json_schema({"xs": [1, 3]}, schema)
        assert errors
        assert validate_json_schema({"xs": [True]}, schema)


class TestStreamDetector:
    def _chunk(self, payload: dict) -> str:
        import orjson

        return f"data: {orjson.dumps(payload).decode()}\n\n"

    def test_empty_stream_when_not_started(self):
        cfg = _cfg()
        assert (
            inspect_stream_chunks(
                [], OpenAIStreamChunkParser(), _request(), cfg, stream_started=False
            )
            == "empty"
        )
        assert (
            inspect_stream_chunks(
                [],
                OpenAIStreamChunkParser(),
                _request(),
                cfg,
                stream_started=False,
            )
            == "empty"
        )

    def test_complete_invalid_tool_args(self):
        payload = {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "1",
                                "function": {"name": "f", "arguments": "not json"},
                            }
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        }
        cfg = _cfg()
        assert (
            inspect_stream_chunks(
                [self._chunk(payload)], OpenAIStreamChunkParser(), _request(), cfg
            )
            == "invalid_tool_args"
        )

    def test_partial_tool_args_do_not_fire(self):
        payload = {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "1",
                                "function": {"name": "f", "arguments": '{"a": '},
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ]
        }
        assert (
            inspect_stream_chunks(
                [self._chunk(payload)], OpenAIStreamChunkParser(), _request(), _cfg()
            )
            is None
        )

    def test_complete_schema_response(self):
        schema = {"type": "object", "required": ["a"]}
        good = {"choices": [{"index": 0, "delta": {"content": '{"a":1}'}, "finish_reason": "stop"}]}
        bad = {"choices": [{"index": 0, "delta": {"content": "{}"}, "finish_reason": "stop"}]}
        cfg = _cfg()
        assert (
            inspect_stream_chunks(
                [self._chunk(good)], OpenAIStreamChunkParser(), _request(schema=schema), cfg
            )
            is None
        )
        assert (
            inspect_stream_chunks(
                [self._chunk(bad)], OpenAIStreamChunkParser(), _request(schema=schema), cfg
            )
            == "schema_violation"
        )

    def test_non_openai_chunks_are_ignored(self):
        chunk = 'event: message_stop\ndata: {"type":"message_stop"}\n\n'
        assert inspect_stream_chunks([chunk], OpenAIStreamChunkParser(), _request(), _cfg()) is None


def _pool() -> CandidatePool:
    return CandidatePool(
        available_models=["cheap", "mid", "mid2", "premium"],
        pricing={
            "cheap": ModelPricing(1, 1),
            "mid": ModelPricing(5, 5),
            "mid2": ModelPricing(3, 3),
            "premium": ModelPricing(20, 20),
        },
        served_qualities={
            "cheap": ServedQuality.ECONOMY,
            "mid": ServedQuality.BALANCED,
            "mid2": ServedQuality.BALANCED,
            "premium": ServedQuality.PREMIUM,
        },
        routing_assignments={},
        tool_support={"mid": False},
    )


class TestTargetSelection:
    def test_picks_cheapest_next_lane_supporting_tools(self):
        assert (
            select_escalation_target(current_model="cheap", pool=_pool(), requires_tools=True)
            == "mid2"
        )

    def test_premium_layer_has_no_higher_target(self):
        assert select_escalation_target(current_model="premium", pool=_pool()) is None

    def test_tried_models_are_skipped(self):
        assert (
            select_escalation_target(current_model="cheap", pool=_pool(), tried_models={"mid2"})
            == "mid"
        )

    def test_mode_assignment_filters_candidates(self):
        pool = _pool()
        pool.routing_assignments = {"mid": ["auto"], "mid2": ["best"], "premium": ["best"]}
        assert select_escalation_target(current_model="cheap", pool=pool, mode="fast") is None


class TestGuards:
    def _decision(self, tier=Tier.SIMPLE, **kwargs):
        return RoutingDecision(model="cheap", tier=tier, **kwargs)

    def test_complex_and_best_are_not_cascaded(self):
        request = _request()
        cfg = _cfg()
        assert not can_cascade(
            cfg=cfg,
            decision=self._decision(Tier.COMPLEX),
            request=request,
            requested_model="auto",
            tried_models=set(),
            escalations=0,
        )
        assert not can_cascade(
            cfg=cfg,
            decision=self._decision(),
            request=request,
            requested_model="best",
            tried_models=set(),
            escalations=0,
        )
        assert not can_cascade(
            cfg=cfg,
            decision=self._decision(),
            request=request,
            requested_model="pinned-model",
            tried_models=set(),
            escalations=0,
        )

    def test_allowlist_tool_loop_and_media_block_cascade(self):
        cfg = _cfg()
        request = _request()
        assert not can_cascade(
            cfg=cfg,
            decision=self._decision(),
            request=request,
            requested_model="auto",
            tried_models=set(),
            escalations=0,
            allowed_models=["cheap", "mid"],
        )
        tool_loop = _request(messages=[Message(role="tool", content=[TextBlock(text="result")])])
        assert request_has_tool_results(tool_loop)
        assert not can_cascade(
            cfg=cfg,
            decision=self._decision(),
            request=tool_loop,
            requested_model="auto",
            tried_models=set(),
            escalations=0,
        )
        vision = _request(
            messages=[
                Message(
                    role="user",
                    content=[ImageBlock(source=ImageSource(type="url", data="http://x"))],
                )
            ]
        )
        assert not can_cascade(
            cfg=cfg,
            decision=self._decision(),
            request=vision,
            requested_model="auto",
            tried_models=set(),
            escalations=0,
        )
        from llm_proxy.routing.types import RoutingConstraints

        budget = self._decision(constraints=RoutingConstraints(max_cost=1.0))
        assert not can_cascade(
            cfg=cfg,
            decision=budget,
            request=request,
            requested_model="auto",
            tried_models=set(),
            escalations=0,
        )

    def test_max_escalations_and_max_initial_tier(self):
        request = _request()
        decision = self._decision(Tier.MEDIUM)
        assert can_cascade(
            cfg=_cfg(),
            decision=decision,
            request=request,
            requested_model="auto",
            tried_models=set(),
            escalations=0,
        )
        assert not can_cascade(
            cfg=_cfg(max_escalations=1),
            decision=decision,
            request=request,
            requested_model="auto",
            tried_models=set(),
            escalations=1,
        )
        assert not can_cascade(
            cfg=_cfg(max_initial_tier="SIMPLE"),
            decision=decision,
            request=request,
            requested_model="auto",
            tried_models=set(),
            escalations=0,
        )


def _model(wire: str, quality: str, provider: str = "p") -> ModelConfig:
    return ModelConfig(
        providers=[ModelProviderConfig(provider=provider, priority=1, provider_model_name=wire)],
        quality_tier=quality,
        auto_eligible=True,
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
    config.smart_routing.cascade = cascade or RoutingCascadeConfig(
        enabled=True, streaming=False, max_escalations=1
    )
    return config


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


async def _run_stage(
    requested_model="auto", strategy=None, allowed=None, messages=None, cascade=None
):
    config = _config(cascade)
    selector = create_provider_selector(
        model_config=config.models["cheap"],
        provider_configs=config.provider_configs,
        key_runtime=ProviderKeyRuntime(),
        circuit_breaker=CircuitBreakerStore(),
        strategy=ProviderSelectionStrategy.RANDOM,
        model_name="cheap",
    )
    selection = selector.select_next_provider()
    assert selection is not None
    adapters: list[_FakeAdapter] = []

    async def factory(_req, sel):
        wire = sel.provider_model_name or ""
        adapter = _FakeAdapter(sel.provider_name, wire)
        adapters.append(adapter)
        return adapter

    initial_adapter = await factory(None, selection)
    raw = {"model": "auto", "messages": [{"role": "user", "content": "hello"}]}
    request = get_protocol_serializer("openai").parse_request(raw)
    request.model = selection.provider_model_name or "cheap-wire"
    request.user_facing_model = "auto"
    if messages:
        request.conversation.messages.extend(messages)
    event_context = type(
        "EC",
        (),
        {},
    )()
    from llm_proxy.observability.event_context import EventContext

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
        requested_model=requested_model,
        verbose_routing_logs=True,
    )
    context.event_context = event_context
    context.routing_decision = RoutingDecision(
        model="cheap",
        tier=Tier.SIMPLE,
        reasoning={"text": "initial", "parts": ("initial",)},
        guardrail_notes=["initial"],
    )
    req = type("Req", (), {"state": type("State", (), {})()})()
    if allowed is not None:
        facts_for(req).allowed_models = allowed
    exit_stack = AsyncExitStack()
    await exit_stack.enter_async_context(initial_adapter)
    state = PipelineState(
        raw_data=raw,
        unified_request=request,
        req=req,
        strategy=strategy or _FakeStrategy([_response(TextBlock(text="ok"))]),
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
    return executor, state, context, adapters


@pytest.mark.asyncio
async def test_cascade_escalates_empty_response_and_records_reason():
    strategy = _FakeStrategy([_response(TextBlock(text=" ")), _response(TextBlock(text="good"))])
    executor, state, context, adapters = await _run_stage(strategy=strategy)

    result, error = await executor.execute(state, context)

    assert error is None and isinstance(result, InternalResponse)
    assert [call[1] for call in strategy.calls] == ["cheap-wire", "mid-wire"]
    assert context.routing_decision.model == "mid"
    assert any(note == "cascade:empty->mid" for note in context.routing_decision.guardrail_notes)
    assert context.routing_decision.reasoning["text"].endswith("cascade:empty->mid")
    assert state.event_context.internal_model == "mid"
    assert state.event_context.provider_model_name == "mid-wire"
    assert state.event_context.metadata["routing"]["resolved_model"] == "mid"


@pytest.mark.asyncio
async def test_cascade_respects_max_escalations():
    strategy = _FakeStrategy(
        [
            _response(TextBlock(text=" ")),
            _response(TextBlock(text=" ")),
            _response(TextBlock(text="good")),
        ]
    )
    executor, state, context, _ = await _run_stage(
        strategy=strategy,
        cascade=RoutingCascadeConfig(enabled=True, streaming=False, max_escalations=1),
    )

    result, error = await executor.execute(state, context)

    assert error is None and isinstance(result, InternalResponse)
    assert len(strategy.calls) == 2


@pytest.mark.asyncio
async def test_cascade_skips_pinned_allowlisted_and_tool_loops():
    for kwargs in (
        {"requested_model": "pinned-model"},
        {"allowed": ["cheap", "mid"]},
        {"messages": [Message(role="tool", content=[TextBlock(text="r")])]},
    ):
        strategy = _FakeStrategy([_response(TextBlock(text=" "))])
        executor, state, context, _ = await _run_stage(strategy=strategy, **kwargs)
        result, error = await executor.execute(state, context)
        assert error is None
        assert len(strategy.calls) == 1


@pytest.mark.asyncio
async def test_plan_target_model_builds_pool_from_config():
    config = _config()
    cfg = config.smart_routing.cascade
    request = _request()
    decision = RoutingDecision(model="cheap", tier=Tier.SIMPLE)
    target = plan_target_model(
        cfg=cfg,
        decision=decision,
        request=request,
        requested_model="auto",
        allowed_models=None,
        config=config,
        current_model="cheap",
        tried_models={"cheap"},
        escalations=0,
    )
    assert target == "mid"


@pytest.mark.asyncio
async def test_load_cascade_config_requires_enabled_true():
    class CM:
        async def get_config(self):
            return _config(RoutingCascadeConfig(enabled=False))

    class Ctx:
        config_manager = CM()

    assert await load_cascade_config(Ctx()) is None


@pytest.mark.asyncio
async def test_cascade_escalation_syncs_session_feedback_and_experience():
    from llm_proxy.routing.model_experience import ModelExperienceStore
    from llm_proxy.services import runtime_services

    store = ModelExperienceStore()

    class _Redis:
        def __init__(self) -> None:
            self.writes: list[tuple[str, int, str]] = []

        async def setex(self, key: str, ttl: int, value: str) -> None:
            self.writes.append((key, ttl, value))

    redis = _Redis()
    strategy = _FakeStrategy([_response(TextBlock(text=" ")), _response(TextBlock(text="good"))])
    executor, state, context, _ = await _run_stage(strategy=strategy)
    state.req.state.experience_store = store
    context.routing_decision.conversation_key = "conv-cascade"
    context.routing_decision.task_type = "coding"
    context.orchestrator.redis = redis

    result, error = await executor.execute(state, context)

    assert error is None and isinstance(result, InternalResponse)
    assert context.routing_decision.model == "mid"
    key = "routing:conv:conv-cascade:last_model"
    services = runtime_services(state.req)
    await asyncio.gather(*services.background_tasks())
    assert services.routing_session_cache().get(key) == "mid"
    assert redis.writes == [(key, 1800, "mid")]
    tracked = services.implicit_feedback_tracker().get(
        "conv-cascade", now=__import__("time").monotonic()
    )
    assert tracked is not None
    assert tracked.model == "mid"
    assert tracked.tier == "simple"
    assert tracked.task_type == "coding"
    source = store.get("cheap")
    assert source.samples == 0
    assert source.quality_samples == 1
    assert source.reward_mean < 0.5
    assert store._buckets[("cheap", "tier", "simple")].quality_samples == 1
    assert store._buckets[("cheap", "task", "coding")].quality_samples == 1
    assert ("cheap", "tier", "simple") in store._dirty_buckets
