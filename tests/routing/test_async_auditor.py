"""Tests for the background post-response System One quality auditor."""

import asyncio
import random
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from starlette.datastructures import State

from llm_proxy.config.types.smart_routing import RoutingAsyncAuditorConfig
from llm_proxy.core.internal_call import InternalCallOutcome
from llm_proxy.models.systemone import InternalSystemOneResponse
from llm_proxy.routing.async_auditor import (
    QUALITY_QUESTION,
    _reset_semaphores,
    build_audit_questions,
    build_audit_state,
    parse_audit_verdict,
    schedule_async_audit,
)
from llm_proxy.services import RuntimeServices


@pytest.fixture(autouse=True)
def _clean_semaphores():
    _reset_semaphores()
    yield
    _reset_semaphores()


def _config(**overrides) -> SimpleNamespace:
    auditor = RoutingAsyncAuditorConfig(**overrides)
    auditor_model_cfg = SimpleNamespace(supports_systemone=True)
    return SimpleNamespace(
        smart_routing=SimpleNamespace(async_auditor=auditor),
        models={auditor.model.strip(): auditor_model_cfg},
        provider_configs={},
        server_params=SimpleNamespace(
            unknown_fields_policy="ignore",
            unsupported_block_policy="ignore",
        ),
    )


def _services(*, store=None, circuit_breaker=None) -> RuntimeServices:
    services = RuntimeServices(State())
    if store is not None:
        services.install_experience_store(store)
    if circuit_breaker is not None:
        services.install_circuit_breaker(circuit_breaker)
    return services


def _decision() -> SimpleNamespace:
    return SimpleNamespace(model="served-flash", tier="medium", task_type="coding")


def _verdict_response(choice: str) -> InternalCallOutcome:
    return InternalCallOutcome(
        response=InternalSystemOneResponse(
            model="judge-model",
            answers={QUALITY_QUESTION: {"choice": choice, "probabilities": {choice: 0.9}}},
        )
    )


# ── pure rubric & parser ──


def test_build_audit_questions_and_state_truncation():
    questions = build_audit_questions()
    q = questions[QUALITY_QUESTION]
    assert q["type"] == "choice"
    assert set(q["criteria"]) == {"adequate", "partial", "failed", "uncertain"}

    state = build_audit_state("p" * 1000, "r" * 1000, max_prompt_chars=300, max_response_chars=300)
    assert len(state["prompt"]) <= 320  # budget + short truncation marker tolerance
    assert len(state["prompt"]) < 400
    assert len(state["response"]) < 400
    assert build_audit_state("hi", "there") == {"prompt": "hi", "response": "there"}


def test_parse_audit_verdict_scores_and_abstention():
    assert parse_audit_verdict({QUALITY_QUESTION: {"choice": "adequate"}}) == 0.90
    assert parse_audit_verdict({QUALITY_QUESTION: {"choice": "partial"}}) == 0.45
    assert parse_audit_verdict({QUALITY_QUESTION: {"choice": "failed"}}) == 0.10
    assert parse_audit_verdict({QUALITY_QUESTION: {"choice": " Adequate "}}) == 0.90
    assert parse_audit_verdict({QUALITY_QUESTION: {"choice": "uncertain"}}) is None
    assert parse_audit_verdict({QUALITY_QUESTION: {"choice": "bogus"}}) is None
    assert parse_audit_verdict({QUALITY_QUESTION: {}}) is None
    assert parse_audit_verdict({}) is None
    assert parse_audit_verdict(None) is None
    assert parse_audit_verdict("adequate") is None


# ── scheduling gates & sampling ──


@pytest.mark.asyncio
async def test_disabled_or_unconfigured_is_noop(monkeypatch):
    spy = AsyncMock(return_value=_verdict_response("adequate"))
    monkeypatch.setattr("llm_proxy.routing.async_auditor.call_systemone", spy)

    services = _services(store=MagicMock())
    for cfg in (_config(enabled=False, model="jev"), _config(enabled=True, model="")):
        assert (
            schedule_async_audit(
                config=cfg,
                decision=_decision(),
                prompt="p",
                response_text="r",
                services=services,
            )
            is None
        )
    await asyncio.sleep(0)
    assert spy.await_count == 0
    assert services.background_tasks() == set()


@pytest.mark.asyncio
async def test_requires_supports_systemone_model(monkeypatch):
    spy = AsyncMock(return_value=_verdict_response("adequate"))
    monkeypatch.setattr("llm_proxy.routing.async_auditor.call_systemone", spy)
    cfg = _config(enabled=True, model="chat-model")
    cfg.models["chat-model"] = SimpleNamespace(supports_systemone=False)

    assert (
        schedule_async_audit(
            config=cfg,
            decision=_decision(),
            prompt="p",
            response_text="r",
            services=_services(store=MagicMock()),
        )
        is None
    )
    cfg2 = _config(enabled=True, model="missing-model")
    cfg2.models.clear()
    assert (
        schedule_async_audit(
            config=cfg2,
            decision=_decision(),
            prompt="p",
            response_text="r",
            services=_services(store=MagicMock()),
        )
        is None
    )
    assert spy.await_count == 0


@pytest.mark.asyncio
async def test_sampling_rate_and_rng(monkeypatch):
    spy = AsyncMock(return_value=_verdict_response("adequate"))
    monkeypatch.setattr("llm_proxy.routing.async_auditor.call_systemone", spy)
    store = MagicMock()
    services = _services(store=store)

    assert (
        schedule_async_audit(
            config=_config(enabled=True, model="jev", sample_rate=0.0),
            decision=_decision(),
            prompt="p",
            response_text="r",
            services=services,
        )
        is None
    )

    # Draw above sample rate skips, below schedules.
    low = schedule_async_audit(
        config=_config(enabled=True, model="jev", sample_rate=0.5),
        decision=_decision(),
        prompt="p",
        response_text="r",
        services=services,
        rng=random.Random(1),  # first draw 0.134 < 0.5
    )
    assert low is not None
    await low
    high = schedule_async_audit(
        config=_config(enabled=True, model="jev", sample_rate=0.5),
        decision=_decision(),
        prompt="p",
        response_text="r",
        services=services,
        rng=lambda: 0.99,
    )
    assert high is None
    assert spy.await_count == 1


@pytest.mark.asyncio
async def test_implicit_anomaly_trigger_bypasses_sampling(monkeypatch):
    spy = AsyncMock(return_value=_verdict_response("partial"))
    monkeypatch.setattr("llm_proxy.routing.async_auditor.call_systemone", spy)
    store = MagicMock()
    services = _services(store=store)

    task = schedule_async_audit(
        config=_config(enabled=True, model="jev", sample_rate=0.0),
        decision=_decision(),
        prompt="p",
        response_text="r",
        services=services,
        implicit_anomaly=True,
    )
    assert task is not None
    assert task in services.background_tasks()
    await task
    assert task not in services.background_tasks()
    store.apply_implicit_signal.assert_called_once_with(
        "served-flash", 0.45, tier="medium", task_type="coding"
    )

    # Anomaly trigger respects audit_on_implicit_anomaly=False.
    assert (
        schedule_async_audit(
            config=_config(
                enabled=True, model="jev", sample_rate=0.0, audit_on_implicit_anomaly=False
            ),
            decision=_decision(),
            prompt="p",
            response_text="r",
            services=services,
            implicit_anomaly=True,
        )
        is None
    )


# ── verdicts, call arguments, caps, fail-open ──


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("choice", "expected"),
    [("adequate", 0.90), ("partial", 0.45), ("failed", 0.10), ("uncertain", None)],
)
async def test_verdicts_feed_experience_store(monkeypatch, choice, expected):
    spy = AsyncMock(return_value=_verdict_response(choice))
    monkeypatch.setattr("llm_proxy.routing.async_auditor.call_systemone", spy)
    store = MagicMock()
    cb = MagicMock()
    services = _services(store=store, circuit_breaker=cb)

    task = schedule_async_audit(
        config=_config(enabled=True, model="jev", sample_rate=1.0, deadline_s=4.5),
        decision=_decision(),
        prompt="solve 2+2",
        response_text="4",
        services=services,
    )
    assert task is not None
    await task

    if expected is None:
        store.apply_implicit_signal.assert_not_called()
    else:
        store.apply_implicit_signal.assert_called_once_with(
            "served-flash", expected, tier="medium", task_type="coding"
        )
    kwargs = spy.await_args.kwargs
    assert kwargs["circuit_breaker"] is cb
    assert kwargs["deadline_s"] == 4.5
    assert kwargs["model_config"].supports_systemone is True
    req = spy.await_args.args[0]
    assert req.model == "jev"
    assert req.state["prompt"] == "solve 2+2"
    assert req.state["response"] == "4"
    cb.record_failure.assert_not_called()
    cb.record_success.assert_not_called()


@pytest.mark.asyncio
async def test_concurrency_cap_drops_without_queueing(monkeypatch):
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def _slow_call(*args, **kwargs):
        nonlocal calls
        calls += 1
        entered.set()
        await release.wait()
        return _verdict_response("adequate")

    monkeypatch.setattr("llm_proxy.routing.async_auditor.call_systemone", _slow_call)
    store = MagicMock()
    services = _services(store=store)
    cfg = _config(enabled=True, model="jev", sample_rate=1.0, max_concurrent=1)

    first = schedule_async_audit(
        config=cfg,
        decision=_decision(),
        prompt="p1",
        response_text="r1",
        services=services,
    )
    assert first is not None
    await asyncio.wait_for(entered.wait(), timeout=1.0)

    # Saturated semaphore -> immediate drop, no task spawned, nothing queued.
    second = schedule_async_audit(
        config=cfg,
        decision=_decision(),
        prompt="p2",
        response_text="r2",
        services=services,
    )
    assert second is None
    assert len(services.background_tasks()) == 1

    release.set()
    await first
    await asyncio.sleep(0)
    assert calls == 1
    store.apply_implicit_signal.assert_called_once()

    # Slot released -> a subsequent audit runs again.
    third = schedule_async_audit(
        config=cfg,
        decision=_decision(),
        prompt="p3",
        response_text="r3",
        services=services,
    )
    assert third is not None
    release.set()
    await third


@pytest.mark.asyncio
async def test_timeout_fails_open_and_releases_capacity(monkeypatch):
    async def _hanging_call(*args, **kwargs):
        await asyncio.sleep(10)
        return _verdict_response("adequate")

    monkeypatch.setattr("llm_proxy.routing.async_auditor.call_systemone", _hanging_call)
    store = MagicMock()
    cb = MagicMock()
    services = _services(store=store, circuit_breaker=cb)
    cfg = _config(enabled=True, model="jev", sample_rate=1.0, deadline_s=0.05, max_concurrent=1)

    task = schedule_async_audit(
        config=cfg,
        decision=_decision(),
        prompt="p",
        response_text="r",
        services=services,
    )
    assert task is not None
    await asyncio.wait_for(task, timeout=1.0)
    store.apply_implicit_signal.assert_not_called()
    cb.record_failure.assert_not_called()

    # Capacity was released after the timeout.
    monkeypatch.setattr(
        "llm_proxy.routing.async_auditor.call_systemone",
        AsyncMock(return_value=_verdict_response("adequate")),
    )
    next_task = schedule_async_audit(
        config=cfg,
        decision=_decision(),
        prompt="p",
        response_text="r",
        services=services,
    )
    assert next_task is not None
    await next_task
    assert store.apply_implicit_signal.call_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["raise", "outcome_error"])
async def test_error_outcomes_fail_open_without_breaker_writes(monkeypatch, mode):
    if mode == "raise":

        async def _boom(*args, **kwargs):
            raise RuntimeError("provider exploded")

        fn = _boom
    else:
        fn = AsyncMock(return_value=InternalCallOutcome(error="deadline exceeded (5s)"))

    monkeypatch.setattr("llm_proxy.routing.async_auditor.call_systemone", fn)
    store = MagicMock()
    cb = MagicMock()
    services = _services(store=store, circuit_breaker=cb)

    task = schedule_async_audit(
        config=_config(enabled=True, model="jev", sample_rate=1.0),
        decision=_decision(),
        prompt="p",
        response_text="r",
        services=services,
    )
    assert task is not None
    await task  # never raises
    store.apply_implicit_signal.assert_not_called()
    cb.record_failure.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prompt", "response_text"),
    [
        ("", "answer"),
        ("   \n", "answer"),
        ("prompt", ""),
        ("prompt", " \t "),
        (None, "r"),
        ("p", None),
    ],
)
async def test_empty_prompt_or_response_skips_audit(monkeypatch, prompt, response_text):
    spy = AsyncMock(return_value=_verdict_response("adequate"))
    monkeypatch.setattr("llm_proxy.routing.async_auditor.call_systemone", spy)
    store = MagicMock()
    services = _services(store=store)
    cfg = _config(enabled=True, model="jev", sample_rate=1.0, audit_on_implicit_anomaly=True)

    assert (
        schedule_async_audit(
            config=cfg,
            decision=_decision(),
            prompt=prompt,
            response_text=response_text,
            services=services,
            implicit_anomaly=True,  # anomaly trigger must not bypass the guard either
        )
        is None
    )
    await asyncio.sleep(0)
    assert spy.await_count == 0
    store.apply_implicit_signal.assert_not_called()


@pytest.mark.asyncio
async def test_context_observe_completion_wires_implicit_anomaly(monkeypatch):
    from fastapi import FastAPI, Request

    from llm_proxy.api.context import _build_request_context

    notes_cases = [
        (["implicit-feedback:tool-thrashing"], True),
        (["implicit-feedback:client-abort-retry", "implicit-feedback:clean-verification"], True),
        (
            [
                "implicit-feedback:clean-verification",
                "implicit-feedback:error-to-clean-verification",
            ],
            False,
        ),
        (None, False),
    ]
    for notes, expected_anomaly in notes_cases:
        app = FastAPI()
        req = Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/v1/chat/completions",
                "headers": [],
                "client": ("127.0.0.1", 12345),
                "app": app,
            }
        )
        from llm_proxy.core.provider_keys import ProviderKeyRuntime
        from llm_proxy.services import runtime_services

        services = runtime_services(req)
        store = MagicMock()
        services.install_experience_store(store)
        services.install_provider_keys(ProviderKeyRuntime())

        config = SimpleNamespace(
            smart_routing=SimpleNamespace(
                async_auditor=RoutingAsyncAuditorConfig(enabled=True, model="jev")
            ),
            provider_selection=SimpleNamespace(strategy="random"),
            provider_configs={},
            server_params=SimpleNamespace(
                max_fallback_attempts=1,
                max_retries=0,
                verbose_routing_logs=False,
                logging=SimpleNamespace(verbose_routing_logs=False),
                web_search=None,
            ),
        )
        config_manager = SimpleNamespace(
            get_config=AsyncMock(return_value=config),
            get_model_config=AsyncMock(return_value=SimpleNamespace(supports_systemone=False)),
        )
        decision = SimpleNamespace(
            model="served-model",
            conversation_key=f"conv-{len(notes or [])}",
            tier="medium",
            task_type="coding",
            guardrail_notes=notes,
        )
        orchestrator = SimpleNamespace(
            state=SimpleNamespace(last_selected_key=None, current_mapping_key=None),
            prepare=AsyncMock(),
        )
        monkeypatch.setattr(
            "llm_proxy.api.context.get_config_manager", lambda r, cm=config_manager: cm
        )
        monkeypatch.setattr(
            "llm_proxy.api.context.orchestrate_smart_routing",
            AsyncMock(
                return_value=SimpleNamespace(
                    routing_decision=decision,
                    requested_model="auto",
                    resolved_model="served-model",
                )
            ),
        )
        monkeypatch.setattr(
            "llm_proxy.core.provider_selector.create_provider_selector",
            lambda _o=orchestrator, **kwargs: _o,
        )
        monkeypatch.setattr(
            "llm_proxy.web_search.runtime.ensure_web_search_interceptor",
            AsyncMock(return_value=None),
        )
        monkeypatch.setattr(
            "llm_proxy.routing.model_experience.observe_model_experience",
            AsyncMock(),
        )
        audit_mock = MagicMock(return_value=None)
        monkeypatch.setattr("llm_proxy.routing.async_auditor.schedule_async_audit", audit_mock)

        ctx = await _build_request_context(
            SimpleNamespace(model="auto", messages=[{"role": "user", "content": "hello"}]),
            req,
        )
        assert ctx.on_request_completed is not None
        event_context = SimpleNamespace(
            response_text="a response",
            request_body={"messages": [{"role": "user", "content": "hello"}]},
        )
        await ctx.on_request_completed(event_context, True)
        assert audit_mock.call_count == 1
        assert audit_mock.call_args.kwargs["implicit_anomaly"] is expected_anomaly
        assert audit_mock.call_args.kwargs["prompt"] == "hello"
        assert audit_mock.call_args.kwargs["response_text"] == "a response"


@pytest.mark.asyncio
async def test_never_raises_when_services_broken():
    broken = SimpleNamespace()  # missing every method
    task = schedule_async_audit(
        config=_config(enabled=True, model="jev", sample_rate=1.0),
        decision=_decision(),
        prompt="p",
        response_text="r",
        services=broken,
    )
    assert task is None
