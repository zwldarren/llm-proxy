"""Soft plain-text truncation detection and lane-based cascade eligibility."""

import pytest
from pydantic import ValidationError

from llm_proxy.config.types.auth import ProxyAuthConfig
from llm_proxy.config.types.main import ProxyConfig
from llm_proxy.config.types.model import ModelConfig, ModelProviderConfig
from llm_proxy.config.types.provider import ProviderConfig
from llm_proxy.config.types.server import ServerParams
from llm_proxy.config.types.smart_routing import (
    RoutingCascadeConfig,
    RoutingEmbeddingSignalConfig,
    RoutingJudgeConfig,
)
from llm_proxy.core.processing.strategies.chunk_parser import OpenAIStreamChunkParser
from llm_proxy.models import InternalResponse, TextBlock
from llm_proxy.models.types import ResponseFormat
from llm_proxy.protocols.registry import get_protocol_serializer
from llm_proxy.routing.cascade import (
    _looks_unfinished_text,
    _stream_truncation_reason,
    _truncation_reason,
    can_cascade,
    inspect_response,
    inspect_stream_chunks,
    plan_target_model,
)
from llm_proxy.routing.types import (
    CandidatePool,
    ModelPricing,
    RoutingDecision,
    ServedQuality,
    Tier,
)

REAL_UNFINISHED = (
    "Now $v_",
    "$dp[4]$: max(3",
    "### Case 1: $v_{13}$ \\in S$\n\nThe neighbors of $v_{13}$ are $v_2, v_5, v",
)


def _request(*, schema: dict | None = None):
    request = get_protocol_serializer("openai").parse_request(
        {"model": "auto", "messages": [{"role": "user", "content": "hello"}]}
    )
    request.params.response_format = (
        ResponseFormat(type="json_schema", json_schema={"name": "s", "schema": schema})
        if schema is not None
        else None
    )
    return request


def _response(*blocks, finish_reason: str | None = None):
    return InternalResponse(id="r", model="cheap", output=list(blocks), finish_reason=finish_reason)


def _cfg(**overrides) -> RoutingCascadeConfig:
    values = {"enabled": True}
    values.update(overrides)
    return RoutingCascadeConfig(**values)


def _chunk(content: str, finish_reason: str | None) -> dict:
    return {
        "choices": [
            {
                "index": 0,
                "delta": {"content": content},
                "finish_reason": finish_reason,
            }
        ]
    }


class TestLooksUnfinishedText:
    @pytest.mark.parametrize("text", REAL_UNFINISHED)
    def test_real_truncated_examples_are_unfinished(self, text):
        assert _looks_unfinished_text(text) is True

    @pytest.mark.parametrize(
        "text",
        (
            "out = 1 +",
            "Here is the code:\n```python\nprint(1)",
            "The remaining value is approximately",
            "首先我们需要分析这个分布式系统的核心瓶颈在于",
        ),
    )
    def test_open_operator_fence_and_long_partial_word(self, text):
        assert _looks_unfinished_text(text) is True

    @pytest.mark.parametrize(
        "text",
        (
            "The optimal value is 42. Answer: 42",
            "\\boxed{125}",
            "```python\nprint(1)\n```",
            "a long prose answer",
            "Total cost is $50",
            "最终答案是 42。",
            "北京",
            "",
            "   ",
        ),
    )
    def test_complete_or_short_text_is_not_flagged(self, text):
        assert _looks_unfinished_text(text) is False


class TestResponseTruncation:
    def test_unfinished_plain_text_escalates_without_opt_in(self):
        for finish in ("length", "max_tokens"):
            for text in REAL_UNFINISHED:
                response = _response(TextBlock(text=text), finish_reason=finish)
                assert (
                    inspect_response(response, request=_request(), cfg=_cfg())
                    == "truncated_response"
                )

    def test_complete_plain_text_stays_pass_through_by_default(self):
        for text in ("The optimal value is 42. Answer: 42", "\\boxed{125}"):
            response = _response(TextBlock(text=text), finish_reason="length")
            assert inspect_response(response, request=_request(), cfg=_cfg()) is None

    def test_opt_in_still_escalates_complete_plain_text(self):
        response = _response(
            TextBlock(text="The optimal value is 42. Answer: 42"), finish_reason="length"
        )
        cfg = _cfg(escalate_on_plain_text_length=True)
        assert inspect_response(response, request=_request(), cfg=cfg) == "truncated_response"

    def test_on_truncation_false_suppresses_unfinished_plain_text(self):
        response = _response(TextBlock(text="Now $v_"), finish_reason="length")
        cfg = _cfg(on_truncation=False)
        assert inspect_response(response, request=_request(), cfg=cfg) is None

    def test_non_truncated_finish_reason_never_flags_unfinished_text(self):
        response = _response(TextBlock(text="Now $v_"), finish_reason="stop")
        assert inspect_response(response, request=_request(), cfg=_cfg()) is None

    def test_structured_output_still_always_escalates(self):
        schema = {"type": "object", "required": ["a"]}
        response = _response(TextBlock(text='{"a": "x"}'), finish_reason="length")
        assert (
            inspect_response(response, request=_request(schema=schema), cfg=_cfg())
            == "truncated_response"
        )

    def test_truncation_reason_derives_text_when_text_is_omitted(self):
        blocks = [TextBlock(text="Now $v_")]
        assert _truncation_reason(blocks, _request(), _cfg(), False) == "truncated_response"


class TestStreamTruncation:
    def _parser(self) -> OpenAIStreamChunkParser:
        return OpenAIStreamChunkParser()

    def test_accumulated_unfinished_stream_text_escalates(self):
        chunks = [_chunk("Now $v", None), _chunk("_", "length")]
        assert (
            inspect_stream_chunks(chunks, self._parser(), _request(), _cfg(), stream_started=True)
            == "truncated_response"
        )

    def test_complete_stream_text_stays_pass_through_by_default(self):
        chunks = [_chunk("The optimal value is 42. Answer: 42", "length")]
        assert (
            inspect_stream_chunks(chunks, self._parser(), _request(), _cfg(), stream_started=True)
            is None
        )

    def test_stream_opt_in_and_disable_toggles(self):
        chunks = [_chunk("The optimal value is 42. Answer: 42", "length")]
        enabled = _cfg(escalate_on_plain_text_length=True)
        assert (
            inspect_stream_chunks(chunks, self._parser(), _request(), enabled, stream_started=True)
            == "truncated_response"
        )
        unfinished = [_chunk("Now $v_", "length")]
        disabled = _cfg(on_truncation=False)
        assert (
            inspect_stream_chunks(
                unfinished, self._parser(), _request(), disabled, stream_started=True
            )
            is None
        )

    def test_stream_truncation_reason_text_parameter_is_optional(self):
        assert _stream_truncation_reason(_request(), _cfg(), {}, False) is None
        assert (
            _stream_truncation_reason(_request(), _cfg(), {}, False, text="Now $v_")
            == "truncated_response"
        )


def _pool() -> CandidatePool:
    return CandidatePool(
        available_models=["cheap", "mid", "premium"],
        pricing={
            "cheap": ModelPricing(1, 1),
            "mid": ModelPricing(3, 3),
            "premium": ModelPricing(20, 20),
        },
        served_qualities={
            "cheap": ServedQuality.ECONOMY,
            "mid": ServedQuality.BALANCED,
            "premium": ServedQuality.PREMIUM,
        },
        routing_assignments={},
        tool_support={},
    )


class TestLaneBasedEligibility:
    def _can(self, *, model: str, tier: Tier, pool: CandidatePool | None, **cfg):
        return can_cascade(
            cfg=_cfg(**cfg),
            decision=RoutingDecision(model=model, tier=tier),
            request=_request(),
            requested_model="auto",
            tried_models=set(),
            escalations=0,
            pool=pool,
        )

    def test_complex_tier_below_premium_lane_can_cascade(self):
        assert self._can(model="cheap", tier=Tier.COMPLEX, pool=_pool()) is True
        assert self._can(model="mid", tier=Tier.COMPLEX, pool=_pool()) is True

    def test_premium_lane_still_enforces_max_initial_tier(self):
        assert self._can(model="premium", tier=Tier.COMPLEX, pool=_pool()) is False
        assert (
            self._can(
                model="premium",
                tier=Tier.MEDIUM,
                pool=_pool(),
                max_initial_tier="SIMPLE",
            )
            is False
        )
        assert self._can(model="premium", tier=Tier.MEDIUM, pool=_pool()) is True

    def test_pool_none_and_unknown_lane_keep_tier_guard(self):
        assert self._can(model="cheap", tier=Tier.COMPLEX, pool=None) is False
        assert self._can(model="unlisted", tier=Tier.COMPLEX, pool=_pool()) is False
        assert self._can(model="unlisted", tier=Tier.MEDIUM, pool=_pool()) is True


def _model(wire: str, quality: str) -> ModelConfig:
    return ModelConfig(
        providers=[ModelProviderConfig(provider="p", priority=1, provider_model_name=wire)],
        quality_tier=quality,
        auto_eligible=True,
        input_cost_per_1m=1.0,
        output_cost_per_1m=1.0,
        supports_tools=True,
    )


def _config() -> ProxyConfig:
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
    config.smart_routing.cascade = RoutingCascadeConfig(
        enabled=True, streaming=False, max_escalations=1
    )
    return config


class TestPlannedCascadeTargets:
    def _plan(self, model: str, tier: Tier):
        config = _config()
        return plan_target_model(
            cfg=config.smart_routing.cascade,
            decision=RoutingDecision(model=model, tier=tier),
            request=_request(),
            requested_model="auto",
            allowed_models=None,
            config=config,
            current_model=model,
            tried_models={model},
            escalations=0,
        )

    def test_balanced_complex_decision_upgrades_to_premium(self):
        assert self._plan("mid", Tier.COMPLEX) == "premium"

    def test_premium_complex_decision_has_no_cascade(self):
        assert self._plan("premium", Tier.COMPLEX) is None


class TestDefaults:
    def test_judge_deadline_defaults_to_two_seconds_within_bound(self):
        judge = RoutingJudgeConfig()
        assert judge.deadline_s == 2.0
        assert RoutingJudgeConfig(deadline_s=2.0).deadline_s == 2.0
        with pytest.raises(ValidationError):
            RoutingJudgeConfig(deadline_s=2.01)

    def test_embedding_signal_deadline_default_is_unchanged(self):
        assert RoutingEmbeddingSignalConfig().deadline_s == 0.25

    def test_plain_text_opt_in_default_remains_false(self):
        assert RoutingCascadeConfig().escalate_on_plain_text_length is False

    def test_expected_cost_gate_defaults_to_opt_in_false(self):
        assert RoutingCascadeConfig().expected_cost_gate is False
