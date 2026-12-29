from llm_proxy.routing.model_experience import ModelExperienceStore


def test_default_experience_for_unknown_model():
    store = ModelExperienceStore()
    exp = store.get("never-seen")
    assert exp.samples == 0
    assert 0.0 <= exp.reward_mean <= 1.0


def test_observe_updates_transport_without_touching_quality():
    store = ModelExperienceStore()
    store.observe("m1", success=True, latency_ms=120)
    store.observe("m1", success=True, latency_ms=80)
    exp = store.get("m1")
    assert exp.samples == 2
    assert exp.quality_samples == 0
    # HTTP 200 alone is reliability, never a quality signal.
    assert exp.reward_mean == 0.5
    assert exp.quality_reward == 0.5
    assert exp.reliability > 0.5
    assert exp.latency >= 0.0


def test_observe_failure_lowers_reliability_not_quality():
    store = ModelExperienceStore()
    store.observe("m2", success=True, latency_ms=50)
    store.observe("m2", success=False, latency_ms=50)
    exp = store.get("m2")
    assert exp.reliability < 1.0
    assert exp.reward_mean == 0.5
    assert exp.quality_samples == 0


def test_record_feedback_ok_raises_reward_and_preference():
    store = ModelExperienceStore()
    store.record_feedback("m1", "ok")
    exp = store.get("m1")
    # reward_mean: EWMA(0.5, 0.9, alpha=0.3) = 0.62
    assert exp.reward_mean == 0.62
    assert exp.preference_ewma == 0.14
    assert exp.feedback == 0.5 + 0.14 * 0.5


def test_record_feedback_weak_lowers_reward_and_preference():
    store = ModelExperienceStore()
    store.record_feedback("m1", "weak")
    exp = store.get("m1")
    # reward_mean: EWMA(0.5, 0.15, alpha=0.3) = 0.395
    assert exp.reward_mean < 0.5
    assert exp.preference_ewma == -0.22
    assert exp.feedback == 0.5 - 0.22 * 0.5


def test_record_feedback_strong_is_negative_but_milder_than_weak():
    store = ModelExperienceStore()
    store.record_feedback("m1", "strong")
    exp = store.get("m1")
    assert exp.preference_ewma == -0.10
    assert exp.feedback < 0.5


def test_record_feedback_unknown_signal_rejected():
    store = ModelExperienceStore()
    try:
        store.record_feedback("m1", "bogus")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def test_record_feedback_clamps_preference_and_feedback():
    store = ModelExperienceStore()
    for _ in range(50):
        store.record_feedback("m1", "weak")
    exp = store.get("m1")
    assert exp.preference_ewma == -1.0
    assert exp.feedback == 0.0


import pytest  # noqa: E402


@pytest.mark.asyncio
async def test_record_feedback_async_persists_and_hydrates(tmp_path):
    """feedback persists to the DB row; a hydrated store reads it back."""
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from llm_proxy.database.tables import Base

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/exp.db")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)

    async with factory() as session:
        store = ModelExperienceStore()
        await store.record_feedback_async("m1", "weak", session=session)
        await session.commit()

    async with factory() as session:
        fresh = ModelExperienceStore()
        hydrated = await fresh.hydrate(session)
        assert hydrated == 1
        exp = fresh.get("m1")
        assert exp.feedback == pytest.approx(0.5 - 0.22 * 0.5)
        # preference is derived from the persisted feedback projection.
        assert exp.preference_ewma == pytest.approx(-0.22)
        assert exp.reward_mean == pytest.approx(0.395)

    await engine.dispose()


@pytest.mark.asyncio
async def test_observe_async_without_session_updates_memory_only():
    """No session passed: the observation stays in memory, nothing persists."""
    store = ModelExperienceStore()
    await store.observe_async("m1", success=True, latency_ms=100)
    assert store.get("m1").samples == 1


@pytest.mark.asyncio
async def test_observe_persist_failure_reverts_in_memory_state(tmp_path):
    """A failed persist reverts the cache entry to its pre-observe state."""
    from unittest.mock import AsyncMock, patch

    store = ModelExperienceStore()
    store.observe("m1", success=True, latency_ms=100)
    before = store.get("m1").samples

    with (
        patch.object(store, "_persist", new=AsyncMock(side_effect=RuntimeError("db down"))),
        pytest.raises(RuntimeError),
    ):
        await store.observe_async("m1", success=True, latency_ms=100, session=object())

    assert store.get("m1").samples == before


@pytest.mark.asyncio
async def test_hydrate_reads_every_row(tmp_path):
    """hydrate() loads all persisted rows, including the preference projection."""
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from llm_proxy.database.tables import Base

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/exp.db")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)

    async with factory() as session:
        store = ModelExperienceStore()
        store.observe("a", success=True, latency_ms=100)
        await store.observe_async("a", success=True, latency_ms=100, session=session)
        await store.record_feedback_async("b", "ok", session=session)
        await session.commit()

    async with factory() as session:
        fresh = ModelExperienceStore()
        assert await fresh.hydrate(session) == 2
        assert fresh.get("a").samples == 2
        assert fresh.get("b").preference_ewma == pytest.approx(0.14)

    await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "usage,expected_hit",
    [
        ("anthropic", True),
        ("openai", True),
        ("miss", False),
    ],
)
async def test_observe_model_experience_reads_cache_hit_from_event_usage(
    tmp_path, monkeypatch, usage, expected_hit
):
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from llm_proxy.database.tables import Base
    from llm_proxy.models.types import PromptTokensDetails, Usage
    from llm_proxy.routing.model_experience import observe_model_experience

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/exp.db")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)

    @asynccontextmanager
    async def _fake_session_ctx():
        async with factory() as session:
            yield session

    monkeypatch.setattr(
        "llm_proxy.database.connection.get_async_session_context", _fake_session_ctx
    )

    usage_record = (
        Usage(input_tokens=100, output_tokens=10, cache_read_input_tokens=80)
        if usage == "anthropic"
        else Usage(
            input_tokens=100,
            output_tokens=10,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=80),
        )
        if usage == "openai"
        else Usage(input_tokens=100, output_tokens=10)
    )
    event_context = SimpleNamespace(latency_ms=150.0, usage=usage_record)
    ctx = SimpleNamespace(routing_decision=SimpleNamespace(model="m1"))

    store = ModelExperienceStore()
    await observe_model_experience(store, event_context, ctx, success=True)

    # Default cache_affinity is 0.0; EWMA(0.0, hit, alpha=0.3) -> 0.3 on hit, 0.0 on miss.
    expected_affinity = 0.3 if expected_hit else 0.0
    assert store.get("m1").cache_affinity == pytest.approx(expected_affinity)
    await engine.dispose()
