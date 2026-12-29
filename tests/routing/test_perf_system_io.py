"""Focused tests for routing process-I/O performance upgrades."""

import asyncio
import time
from types import SimpleNamespace

import pytest
from starlette.datastructures import State

from llm_proxy.core.request_type import RequestType
from llm_proxy.routing import orchestrator as orch
from llm_proxy.routing.model_experience import (
    ModelExperienceStore,
    observe_model_experience,
)
from llm_proxy.services import RuntimeServices


class _FakeConfigManager:
    async def get_smart_routing_config(self):
        return SimpleNamespace(enabled=True, mode_weights={"auto": 0.65})


def _fake_request() -> SimpleNamespace:
    return SimpleNamespace(messages=[{"role": "user", "content": "hello there"}], params=None)


@pytest.mark.asyncio
async def test_local_lru_fills_previous_model_without_redis(monkeypatch):
    services = RuntimeServices(State())
    calls: list[str | None] = []
    from llm_proxy.routing.types import RoutingDecision, Tier

    async def fake_resolve_ok(**kwargs):
        calls.append(kwargs["previous_model"])
        return RoutingDecision(
            model="m1",
            tier=Tier.SIMPLE,
            conversation_key=kwargs.get("conversation_key"),
        )

    monkeypatch.setattr(orch, "resolve_virtual_model", fake_resolve_ok)
    monkeypatch.setattr(
        orch,
        "extract_messages_for_routing",
        lambda _req: [{"role": "user", "content": "hello there"}],
    )
    config = SimpleNamespace(models={}, smart_routing=SimpleNamespace())
    kwargs = dict(
        model_name="auto",
        request=_fake_request(),
        request_type=RequestType.CHAT,
        config=config,
        config_manager=_FakeConfigManager(),
        services=services,
        request_id="r1",
        session_id="sess-lru",
        redis=None,
    )
    first = await orch.orchestrate_smart_routing(**kwargs)
    second = await orch.orchestrate_smart_routing(**kwargs)

    assert first is not None and second is not None
    assert calls == [None, "m1"]


@pytest.mark.asyncio
async def test_slow_redis_setex_does_not_delay_orchestrate(monkeypatch):
    services = RuntimeServices(State())
    from llm_proxy.routing.types import RoutingDecision, Tier

    async def fake_resolve(**kwargs):
        return RoutingDecision(
            model="m1", tier=Tier.SIMPLE, conversation_key=kwargs.get("conversation_key")
        )

    monkeypatch.setattr(orch, "resolve_virtual_model", fake_resolve)
    monkeypatch.setattr(
        orch,
        "extract_messages_for_routing",
        lambda _req: [{"role": "user", "content": "hello there"}],
    )

    started = asyncio.Event()
    release = asyncio.Event()

    class _SlowRedis:
        async def get(self, key):
            return None

        async def setex(self, key, ttl, value):
            started.set()
            await release.wait()

    redis = _SlowRedis()
    t0 = time.perf_counter()
    result = await orch.orchestrate_smart_routing(
        model_name="auto",
        request=_fake_request(),
        request_type=RequestType.CHAT,
        config=SimpleNamespace(models={}, smart_routing=SimpleNamespace()),
        config_manager=_FakeConfigManager(),
        services=services,
        request_id="r2",
        session_id="sess-slow",
        redis=redis,
    )
    elapsed = time.perf_counter() - t0
    assert result is not None
    assert elapsed < 0.5
    await asyncio.sleep(0)
    assert started.is_set()

    # Clean up the fire-and-forget write task owned by the services seam.
    pending = list(services.background_tasks())
    for task in pending:
        task.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)


def test_observe_separates_reliability_from_quality_reward():
    store = ModelExperienceStore()
    store.observe("m", success=False, latency_ms=100, quality_signal=0.8)
    exp = store.get("m")
    assert exp.reliability == pytest.approx(0.7)
    assert exp.reward_mean == pytest.approx(0.59)
    assert exp.quality_reward == pytest.approx(0.59)


def test_bucket_blending_and_get_experience():
    store = ModelExperienceStore()
    store.observe("m", success=True, latency_ms=100)
    model_reward = store.get("m").reward_mean
    store.observe_bucket("m", tier="COMPLEX", success=True, quality_signal=0.9)
    store.observe_bucket("m", tier="complex", success=True, quality_signal=0.9)
    bucket = store._buckets[("m", "tier", "complex")]
    assert bucket.samples == 2
    expected = (3.0 * model_reward + 2.0 * bucket.reward_mean) / 5.0

    tier_view = store.get_bucket("m", tier="COMPLEX")
    assert tier_view.samples == 2
    assert tier_view.reward_mean == pytest.approx(expected)
    assert tier_view.reliability == store.get("m").reliability

    via_experience = store.get_experience("m", tier="Complex")
    assert via_experience.samples == 2
    assert via_experience.reward_mean == pytest.approx(expected)

    for _ in range(3):
        store.observe_bucket("m", task_type="coding", quality_signal=0.95)
    task_view = store.get_experience("m", tier="COMPLEX", task_type="coding")
    assert task_view.samples == 3
    expected_task = (
        3.0 * expected + 3.0 * store._buckets[("m", "task", "coding")].reward_mean
    ) / 6.0
    assert task_view.reward_mean == pytest.approx(expected_task)


@pytest.mark.asyncio
async def test_no_session_observation_and_dirty_batch_flush():
    store = ModelExperienceStore()

    class _Result:
        def scalars(self):
            return self

        def all(self):
            return []

    class _Session:
        def __init__(self, state):
            self.state = state

        async def execute(self, stmt):
            self.state["executes"] += 1
            return _Result()

        def add(self, row):
            self.state["added"].append(row)

        async def commit(self):
            self.state["commits"] += 1

    state = {"opens": 0, "commits": 0, "executes": 0, "added": []}

    class _Factory:
        def __init__(self):
            self._session = _Session(state)

        def __call__(self):
            state["opens"] += 1
            session = self._session

            class _Ctx:
                async def __aenter__(self):
                    return session

                async def __aexit__(self, *exc):
                    return False

            return _Ctx()

    factory = _Factory()
    await store.observe_async("a", success=True, latency_ms=100, session=None)
    await store.observe_async("b", success=False, latency_ms=200, session=None)
    store.observe_bucket("a", tier="simple", quality_signal=0.9)
    store.observe_bucket("a", tier="simple", quality_signal=0.9)
    assert store._dirty_models == {"a", "b"}
    assert ("a", "tier", "simple") in store._dirty_buckets

    await store.flush_pending(factory)
    assert state["opens"] == 1
    assert state["commits"] == 1
    added_types = {type(row).__name__ for row in state["added"]}
    assert added_types == {"ModelExperienceRecord", "ModelExperienceBucketRecord"}
    assert store._dirty_models == set()
    assert store._dirty_buckets == set()

    # Clean flush is a no-op (no session opened).
    await store.flush_pending(factory)
    assert state["opens"] == 1


@pytest.mark.asyncio
async def test_flush_failure_keeps_dirty_state():
    store = ModelExperienceStore()
    store.observe("m", success=True, latency_ms=100)

    class _BrokenFactory:
        def __call__(self):
            raise RuntimeError("db down")

    await store.flush_pending(_BrokenFactory())
    assert store._dirty_models == {"m"}

    class _GoodFactory:
        def __call__(self):
            class _Session:
                async def execute(self, stmt):
                    return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: []))

                def add(self, row):
                    pass

                async def commit(self):
                    pass

            class _Ctx:
                async def __aenter__(self):
                    return _Session()

                async def __aexit__(self, *exc):
                    return False

            return _Ctx()

    await store.flush_pending(_GoodFactory())
    assert store._dirty_models == set()


@pytest.mark.asyncio
async def test_observe_model_experience_ttft_scaling_no_db_session(monkeypatch):
    from llm_proxy.routing.types import Tier

    async def fail_session(*args, **kwargs):
        raise AssertionError("request path must not open a database session")

    monkeypatch.setattr("llm_proxy.database.connection.get_async_session_context", fail_session)
    store = ModelExperienceStore()
    event_context = SimpleNamespace(latency_ms=150.0, ttft_ms=400.0, usage=None)
    context = SimpleNamespace(
        routing_decision=SimpleNamespace(model="m", tier=Tier.COMPLEX, task_type=None)
    )
    await observe_model_experience(store, event_context, context, success=True)
    exp = store.get("m")
    assert exp.samples == 1
    # TTFT normalized against 2000ms: 400/2000 = 0.2; EWMA from 0 with alpha .3.
    assert exp.latency == pytest.approx(0.06)
    assert "m" in store._dirty_models
    assert ("m", "tier", "complex") in store._dirty_buckets
