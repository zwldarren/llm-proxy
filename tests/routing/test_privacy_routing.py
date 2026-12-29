"""Tests for privacy/secret conditional routing to private models."""

import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError
from services_helpers import services_for

from llm_proxy.config.types.auth import ProxyAuthConfig
from llm_proxy.config.types.main import ProxyConfig
from llm_proxy.config.types.model import ModelConfig, ModelProviderConfig
from llm_proxy.config.types.provider import ProviderConfig
from llm_proxy.config.types.server import ServerParams
from llm_proxy.config.types.smart_routing import (
    RoutingCascadeConfig,
    RoutingEmbeddingSignalConfig,
    RoutingJudgeConfig,
    RoutingLocalSemanticConfig,
    RoutingPrivacyConfig,
    SmartRoutingConfig,
)
from llm_proxy.routing import resolver as resolver_module
from llm_proxy.routing.cascade import allowed_models_for, plan_target_model
from llm_proxy.routing.privacy import (
    PrivacyMatch,
    detect_privacy,
    detect_request_privacy,
    private_compliant_models,
)
from llm_proxy.routing.resolver import resolve_virtual_model
from llm_proxy.routing.types import (
    RoutingFailureCode,
    RoutingInfeasibleError,
    RoutingMode,
)

PII_PROMPT = [{"role": "user", "content": "Reach me at alice@example.com please."}]
NON_PII_PROMPT = [{"role": "user", "content": "What is the capital of France?"}]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("contact alice@example.com now", ("email",)),
        ("token " + "a" * 70 + "@example.com", ()),
        ("call 13812345678", ("phone",)),
        ("call +1 (555) 123-4567", ("phone",)),
        ("version 1.2.3", ()),
        ("value 0.12345678901", ()),
        ("id 11010519491231002X end", ("cn_id_card",)),
        ("id 110105194913310021 end", ()),
        ("key AKIAIOSFODNN7EXAMPLE x", ("api_key",)),
        ("-----BEGIN RSA PRIVATE KEY-----abc", ("api_key",)),
        ("sk-abcdefghijklmnopqrstuvwx", ("api_key",)),
        ("ghp_" + "a" * 30, ("api_key",)),
        ("xoxb-1234567890-abcdef", ("api_key",)),
        ("Authorization: Bearer abcdefghijklmnopqrstuvwxyz123456", ("api_key",)),
        ("Bearer abcdefghijklmnopqrstuvwxyz", ()),
        ("addr 10.1.2.3", ("private_ip",)),
        ("addr 172.16.0.1", ("private_ip",)),
        ("addr 192.168.1.5", ("private_ip",)),
        ("addr fd12:3456::1", ("private_ip",)),
        ("version 10.0", ()),
        ("192.168.1", ()),
        ("card 4111 1111 1111 1111", ("credit_card",)),
        ("card 4111111111111112", ()),
    ],
)
def test_builtin_detectors_positive_and_negative_cases(text, expected):
    cfg = RoutingPrivacyConfig(enabled=True)
    assert detect_privacy(text, cfg) == expected


def test_detected_rule_ids_never_include_matched_secret_text():
    cfg = RoutingPrivacyConfig(enabled=True)
    rules = detect_privacy(
        "alice@example.com 4111 1111 1111 1111 AKIAIOSFODNN7EXAMPLE",
        cfg,
    )
    assert rules == ("api_key", "credit_card", "email")
    for rule in rules:
        assert "alice" not in rule
        assert "4111" not in rule
        assert "AKIA" not in rule


def test_detector_toggles_disable_individual_groups():
    cfg = RoutingPrivacyConfig(enabled=True, detect_email=False)
    assert detect_privacy("alice@example.com", cfg) == ()
    assert detect_privacy("call 13812345678", cfg) == ("phone",)


def test_custom_pattern_compiles_and_invalid_regex_fails_validation():
    cfg = RoutingPrivacyConfig(enabled=True, custom_patterns=[r"SECRET-[0-9]{4}"])
    assert detect_privacy("token SECRET-1234 supplied", cfg) == ("custom_0",)
    assert "SECRET-1234" not in str(detect_privacy("token SECRET-1234 supplied", cfg))

    with pytest.raises(ValidationError):
        RoutingPrivacyConfig(enabled=True, custom_patterns=["("])
    with pytest.raises(ValidationError):
        RoutingPrivacyConfig(enabled=True, custom_patterns=["x" * 201])
    with pytest.raises(ValidationError):
        RoutingPrivacyConfig(enabled=True, custom_patterns=[r"x"] * 33)
    with pytest.raises(ValidationError):
        RoutingPrivacyConfig(enabled=True, max_scan_chars=100)


def test_scan_text_honors_scan_all_user_turns_and_char_bound():
    cfg = RoutingPrivacyConfig(enabled=True, scan_all_user_turns=False)
    messages = [
        {"role": "user", "content": "alice@example.com"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": [{"type": "text", "text": "call 13812345678"}]},
    ]
    assert detect_request_privacy(messages, cfg) == ("phone",)

    cfg_all = RoutingPrivacyConfig(enabled=True, scan_all_user_turns=True)
    assert detect_request_privacy(messages, cfg_all) == ("email", "phone")

    bounded = RoutingPrivacyConfig(enabled=True, max_scan_chars=1000)
    tail = "x" * 1000 + " alice@example.com"
    assert detect_privacy(tail[:1000], bounded) == ()


def test_private_match_has_no_secret_field():
    match = PrivacyMatch(rule_id="api_key", span_start=4)
    assert match.rule_id == "api_key"
    assert match.span_start == 4


def test_scan_twenty_thousand_chars_is_fast():
    cfg = RoutingPrivacyConfig(enabled=True)
    text = ("lorem ipsum dolor sit amet 12345 " * 600)[:20_000]
    start = time.perf_counter()
    result = detect_privacy(text, cfg)
    elapsed = time.perf_counter() - start
    assert result == ()
    assert elapsed < 0.05


def _model(name: str, quality: str, provider: str, cost: float) -> ModelConfig:
    return ModelConfig(
        providers=[
            ModelProviderConfig(
                provider=provider,
                priority=1,
                provider_model_name=f"wire-{name}",
            )
        ],
        quality_tier=quality,
        auto_eligible=True,
        input_cost_per_1m=cost,
        output_cost_per_1m=cost,
        supports_tools=True,
    )


def _config(
    *,
    privacy: RoutingPrivacyConfig | None = None,
    include_local: bool = True,
    graceful_degradation: bool = False,
    judge: RoutingJudgeConfig | None = None,
    embedding: RoutingEmbeddingSignalConfig | None = None,
) -> ProxyConfig:
    provider_configs = {"cloud": ProviderConfig(type="openai", api_key="k")}
    models = {"cloud": _model("cloud", "PREMIUM", "cloud", 10.0)}
    if include_local:
        provider_configs["local"] = ProviderConfig(type="ollama")
        models["local"] = _model("local", "ECONOMY", "local", 0.1)
    return ProxyConfig(
        server_params=ServerParams(auth=ProxyAuthConfig(jwt_secret="test-secret")),
        provider_configs=provider_configs,
        models=models,
        smart_routing=SmartRoutingConfig(
            enabled=True,
            graceful_degradation=graceful_degradation,
            semantic_signal=RoutingLocalSemanticConfig(enabled=False),
            judge=judge or RoutingJudgeConfig(enabled=False),
            embedding_signal=embedding or RoutingEmbeddingSignalConfig(enabled=False),
            cascade=RoutingCascadeConfig(enabled=True, streaming=False, max_escalations=1),
            privacy=privacy or RoutingPrivacyConfig(enabled=True),
        ),
    )


async def _resolve(
    config: ProxyConfig,
    messages: list[dict],
    *,
    allowed_models: list[str] | None = None,
):
    request = SimpleNamespace(stream=False, tools=None, background=False)
    return await resolve_virtual_model(
        mode=RoutingMode.AUTO,
        messages=messages,
        request=request,
        config=config,
        config_manager=MagicMock(),
        services=services_for(),
        allowed_models=allowed_models,
    )


def test_private_compliant_models_maps_provider_type_and_explicit_names():
    config = _config()
    cfg = RoutingPrivacyConfig(enabled=True, private_models=["cloud"])
    assert private_compliant_models(config, ["cloud", "local"], cfg) == ("cloud", "local")
    provider_only = RoutingPrivacyConfig(enabled=True, private_providers=["ollama"])
    assert private_compliant_models(config, ["cloud", "local"], provider_only) == ("local",)


@pytest.mark.asyncio
async def test_pii_prompt_routes_to_private_model_with_restricted_constraint():
    config = _config(privacy=RoutingPrivacyConfig(enabled=True))
    decision = await _resolve(config, PII_PROMPT)

    assert decision.model == "local"
    assert decision.constraints.allowed_models == ("local",)
    assert set(decision.candidate_scores) == {"local"}
    notes = " ".join(decision.guardrail_notes)
    assert "privacy=restricted(email)" in notes
    assert "alice@example.com" not in notes
    assert "alice@example.com" not in str(decision.reasoning)


@pytest.mark.asyncio
async def test_non_pii_prompt_is_unrestricted_when_privacy_enabled():
    config = _config(privacy=RoutingPrivacyConfig(enabled=True))
    decision = await _resolve(config, NON_PII_PROMPT)

    assert getattr(decision, "constraints", None) is None
    assert not any(note.startswith("privacy=") for note in decision.guardrail_notes)
    assert decision.model in {"cloud", "local"}


@pytest.mark.asyncio
async def test_disabled_privacy_leaves_pii_prompt_unrestricted():
    config = _config(privacy=RoutingPrivacyConfig(enabled=False))
    decision = await _resolve(config, PII_PROMPT)

    assert getattr(decision, "constraints", None) is None
    assert not any(note.startswith("privacy=") for note in decision.guardrail_notes)
    assert decision.model in {"cloud", "local"}


@pytest.mark.asyncio
async def test_missing_private_model_fails_closed_before_judge_or_embedding(monkeypatch):
    config = _config(
        privacy=RoutingPrivacyConfig(enabled=True),
        include_local=False,
        graceful_degradation=True,
        judge=RoutingJudgeConfig(enabled=True, model="cloud", shadow=False, confidence_below=0.99),
        embedding=RoutingEmbeddingSignalConfig(enabled=True, model="cloud"),
    )
    judge_spy = AsyncMock()
    embedding_spy = AsyncMock()
    monkeypatch.setattr(resolver_module, "consult_judge", judge_spy)
    monkeypatch.setattr(resolver_module, "predict_embedding_vote", embedding_spy)

    with pytest.raises(RoutingInfeasibleError) as exc_info:
        await _resolve(config, PII_PROMPT)

    infeasibility = exc_info.value.infeasibility
    assert infeasibility.code is RoutingFailureCode.ALLOWLIST_EXHAUSTED
    assert "email" in infeasibility.message
    assert "alice@example.com" not in infeasibility.message
    judge_spy.assert_not_called()
    embedding_spy.assert_not_called()


@pytest.mark.asyncio
async def test_api_allowlist_intersects_with_privacy_constraint():
    config = _config(privacy=RoutingPrivacyConfig(enabled=True))
    decision = await _resolve(config, PII_PROMPT, allowed_models=["cloud", "local"])
    assert decision.model == "local"
    assert decision.constraints.allowed_models == ("local",)

    with pytest.raises(RoutingInfeasibleError) as exc_info:
        await _resolve(config, PII_PROMPT, allowed_models=["cloud"])
    assert exc_info.value.infeasibility.code is RoutingFailureCode.ALLOWLIST_EXHAUSTED


@pytest.mark.asyncio
async def test_cascade_cannot_escalate_privacy_decision_to_cloud_model():
    config = _config(privacy=RoutingPrivacyConfig(enabled=True))
    decision = await _resolve(config, PII_PROMPT)
    assert decision.model == "local"

    context = SimpleNamespace(allowed_models=None)
    allowed = allowed_models_for(context, None, decision)
    assert allowed == ["local"]

    request = SimpleNamespace(tools=None, messages=[])
    target = plan_target_model(
        cfg=config.smart_routing.cascade,
        decision=decision,
        request=request,
        requested_model="auto",
        allowed_models=allowed,
        config=config,
        current_model=decision.model,
        tried_models={decision.model},
        escalations=0,
    )
    assert target != "cloud"
    assert target is None

    target_without_allowlist = plan_target_model(
        cfg=config.smart_routing.cascade,
        decision=decision,
        request=request,
        requested_model="auto",
        allowed_models=None,
        config=config,
        current_model=decision.model,
        tried_models={decision.model},
        escalations=0,
    )
    assert target_without_allowlist != "cloud"
    assert target_without_allowlist is None
