"""Quality-signal accounting: HTTP observations never dilute quality evidence."""

import pytest

from llm_proxy.routing.model_experience import ModelExperienceStore
from llm_proxy.routing.selector import select_from_pool
from llm_proxy.routing.types import (
    BanditConfig,
    ModelPricing,
    RoutingMode,
    ServedQuality,
)


def _predicted_quality(store: ModelExperienceStore) -> float:
    dec = select_from_pool(
        complexity=0.5,
        mode=RoutingMode.BEST,
        confidence=0.8,
        reasoning_text="",
        available_models=["m"],
        estimated_input_tokens=100,
        max_output_tokens=100,
        prompt="hi",
        pricing={"m": ModelPricing(1.0, 2.0)},
        model_experience=store,
        bandit_config=BanditConfig(enabled=False),
        served_qualities={"m": ServedQuality.BALANCED},
        quality_priors={"m": 0.9},
    )
    return float(dec.candidate_scorecards[0]["predicted_quality"])


def test_http_200_updates_only_transport_fields():
    store = ModelExperienceStore()
    for _ in range(20):
        store.observe("m", success=True, latency_ms=100, cache_hit=True)
    exp = store.get("m")
    assert exp.samples == 20
    assert exp.quality_samples == 0
    assert exp.reward_mean == 0.5
    assert exp.quality_reward == 0.5
    assert exp.reliability > 0.5
    assert exp.latency > 0.0
    assert exp.cache_affinity > 0.0


def test_http_200s_never_dilute_a_negative_quality_signal():
    store = ModelExperienceStore()
    store.observe("m", success=True, latency_ms=100, quality_signal=0.05)
    exp = store.get("m")
    first_reward = exp.reward_mean
    assert exp.quality_samples == 1
    assert first_reward == pytest.approx(0.5 + 0.3 * (0.05 - 0.5))
    for _ in range(100):
        store.observe("m", success=True, latency_ms=100)
    assert exp.reward_mean == first_reward
    assert exp.quality_reward == first_reward
    assert exp.quality_samples == 1
    # Prior shrinkage uses quality_samples=1, not the 101 HTTP samples.
    expected = (5.0 * 0.9 + 1 * first_reward) / 6.0
    assert _predicted_quality(store) == pytest.approx(expected)


def test_selector_base_quality_stays_anchored_after_many_http_200s():
    store = ModelExperienceStore()
    for _ in range(50):
        store.observe("m", success=True, latency_ms=100)
    assert _predicted_quality(store) == pytest.approx(0.9)


def test_bucket_quality_counts_are_independent_of_request_samples():
    store = ModelExperienceStore()
    store.observe("m", success=True, latency_ms=100)
    store.observe_bucket("m", tier="complex", success=True)
    store.observe_bucket("m", tier="complex", success=False)
    key = ("m", "tier", "complex")
    bucket = store._buckets[key]
    assert bucket.samples == 2
    assert bucket.quality_samples == 0
    assert bucket.reward_mean == 0.5
    assert bucket.reliability < 1.0
    # Two HTTP observations alone cannot activate bucket shrinkage.
    assert store.get_bucket("m", tier="complex").quality_samples == 0

    store.observe_bucket("m", tier="complex", quality_signal=0.1)
    store.observe_bucket("m", tier="complex", quality_signal=0.9)
    assert bucket.quality_samples == 2
    assert bucket.samples == 4
    view = store.get_bucket("m", tier="complex")
    assert view.samples == 4
    assert view.quality_samples == 2
    expected = (3.0 * 0.5 + 2.0 * bucket.reward_mean) / 5.0
    assert view.reward_mean == pytest.approx(expected)


def test_record_feedback_increments_quality_samples_and_survives_http_200s():
    store = ModelExperienceStore()
    store.record_feedback("m", "weak")
    exp = store.get("m")
    reward = exp.reward_mean
    assert exp.quality_samples == 1
    for _ in range(30):
        store.observe("m", success=True, latency_ms=100)
    assert exp.reward_mean == reward
    assert exp.quality_samples == 1


@pytest.mark.asyncio
async def test_quality_samples_persist_through_flush_and_hydrate(tmp_path):
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from llm_proxy.database.tables import Base

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/exp.db")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)

    store = ModelExperienceStore()
    await store.observe_async("m", success=True, latency_ms=100, quality_signal=0.8)
    store.observe_bucket("m", tier="simple", quality_signal=0.8)
    await store.flush_pending(factory)

    async with factory() as session:
        fresh = ModelExperienceStore()
        assert await fresh.hydrate(session) == 1
        assert fresh.get("m").quality_samples == 1
        assert fresh.get("m").samples == 1
        bucket = fresh._buckets[("m", "tier", "simple")]
        assert bucket.quality_samples == 1
        assert bucket.samples == 1
    await engine.dispose()
