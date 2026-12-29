"""Online task-bucket priors, benchmark-sync config, and sync-loop lifecycle."""

import asyncio
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from starlette.datastructures import State

from llm_proxy.api.lifecycle import shutdown_benchmark_sync, startup_benchmark_sync
from llm_proxy.config.types.smart_routing import RoutingCapabilityConfig, SmartRoutingConfig
from llm_proxy.routing.model_experience import BUCKET_PRIOR_N, ModelExperienceStore
from llm_proxy.routing.selector import select_from_pool
from llm_proxy.routing.types import (
    BanditConfig,
    ModelPricing,
    RoutingMode,
    ServedQuality,
)
from llm_proxy.services import runtime_services

PRIOR_N = BanditConfig().prior_n
MODELS = ["weak/factual", "strong/prior"]
PRIORS = {"weak/factual": 0.78, "strong/prior": 0.86}


def _weak_factual_store() -> ModelExperienceStore:
    """Build a model with a decent global EWMA but failing factual_qa history."""
    store = ModelExperienceStore()
    for _ in range(20):
        for _ in range(4):
            store.apply_implicit_signal("weak/factual", 0.9, tier="medium", task_type="coding")
        store.apply_implicit_signal("weak/factual", 0.05, tier="medium", task_type="factual_qa")
    return store


def _select(
    store: ModelExperienceStore,
    *,
    soft_lanes: bool,
    mode: RoutingMode = RoutingMode.AUTO,
):
    return select_from_pool(
        complexity=0.5,
        mode=mode,
        confidence=0.8,
        reasoning_text="test",
        available_models=list(MODELS),
        estimated_input_tokens=1000,
        max_output_tokens=100,
        prompt="What is the capital of France?",
        task_type="factual_qa",
        pricing={model: ModelPricing(1.0, 2.0) for model in MODELS},
        served_qualities={model: ServedQuality.BALANCED for model in MODELS},
        quality_priors=PRIORS,
        model_experience=store,
        bandit_config=BanditConfig(enabled=False),
        soft_lanes=soft_lanes,
        marginal_gain_prior=False,
    )


def _cards(decision) -> dict[str, dict]:
    return {card["model"]: card for card in decision.candidate_scorecards}


class TestBenchmarkSyncConfig:
    def test_defaults_and_bounds(self):
        config = RoutingCapabilityConfig()
        assert config.auto_sync_benchmarks is True
        assert config.benchmark_refresh_interval_s == 21600
        assert config.benchmark_url == "https://openrouter.ai/api/v1/models"
        with pytest.raises(ValidationError):
            RoutingCapabilityConfig(benchmark_refresh_interval_s=59)
        with pytest.raises(ValidationError):
            RoutingCapabilityConfig(benchmark_refresh_interval_s=604801)

    def test_round_trip_and_older_rows_use_defaults(self):
        config = SmartRoutingConfig(
            enabled=True,
            capabilities=RoutingCapabilityConfig(
                auto_sync_benchmarks=False,
                benchmark_refresh_interval_s=900,
                benchmark_url="https://example.test/models",
            ),
        )
        restored = SmartRoutingConfig.from_row(config.to_row())
        assert restored == config
        assert restored.capabilities.auto_sync_benchmarks is False
        assert restored.capabilities.benchmark_refresh_interval_s == 900
        assert restored.capabilities.benchmark_url == "https://example.test/models"

        older = SmartRoutingConfig.from_row({"enabled": True, "capabilities": {"task_weight": 0.4}})
        assert older.capabilities.task_weight == 0.4
        assert older.capabilities.auto_sync_benchmarks is True
        assert older.capabilities.benchmark_refresh_interval_s == 21600
        assert older.capabilities.benchmark_url == "https://openrouter.ai/api/v1/models"


class TestOnlineTaskBucketBlending:
    def test_get_experience_exposes_raw_bucket_beside_legacy_reward(self):
        store = _weak_factual_store()
        model = store.get("weak/factual")
        tier = store._buckets[("weak/factual", "tier", "medium")]
        task = store._buckets[("weak/factual", "task", "factual_qa")]
        exp = store.get_experience("weak/factual", tier="medium", task_type="factual_qa")

        assert exp.model_reward_mean == pytest.approx(model.reward_mean)
        assert exp.bucket_reward_mean == pytest.approx(task.reward_mean)
        assert exp.bucket_quality_samples == task.quality_samples == 20
        assert exp.model_reward_mean > 0.55
        assert exp.bucket_reward_mean < 0.1

        # The legacy returned estimate keeps its tier->task shrinkage chain.
        tier_estimate = (
            BUCKET_PRIOR_N * model.reward_mean + tier.quality_samples * tier.reward_mean
        ) / (BUCKET_PRIOR_N + tier.quality_samples)
        legacy = (BUCKET_PRIOR_N * tier_estimate + task.quality_samples * task.reward_mean) / (
            BUCKET_PRIOR_N + task.quality_samples
        )
        assert exp.reward_mean == pytest.approx(legacy)
        assert exp.quality_samples == 20

    def test_soft_lane_auto_blends_static_prior_model_and_bucket_once(self):
        store = _weak_factual_store()
        exp = store.get_experience("weak/factual", tier="medium", task_type="factual_qa")
        assert exp.bucket_reward_mean is not None and exp.model_reward_mean is not None

        decision = _select(store, soft_lanes=True)
        cards = _cards(decision)
        expected = (
            PRIOR_N * PRIORS["weak/factual"]
            + BUCKET_PRIOR_N * exp.model_reward_mean
            + exp.bucket_quality_samples * exp.bucket_reward_mean
        ) / (PRIOR_N + BUCKET_PRIOR_N + exp.bucket_quality_samples)
        legacy = (PRIOR_N * PRIORS["weak/factual"] + exp.quality_samples * exp.reward_mean) / (
            PRIOR_N + exp.quality_samples
        )

        assert decision.model == "strong/prior"
        assert cards["weak/factual"]["predicted_quality"] == pytest.approx(expected)
        assert cards["weak/factual"]["predicted_quality"] < legacy
        assert cards["strong/prior"]["predicted_quality"] == pytest.approx(PRIORS["strong/prior"])

    def test_low_sample_bucket_stays_shrunk_toward_model_ewma(self):
        store = ModelExperienceStore()
        store.observe_bucket("weak/factual", task_type="factual_qa", quality_signal=1.0)
        store.observe_bucket("weak/factual", task_type="factual_qa", quality_signal=1.0)
        exp = store.get_experience("weak/factual", task_type="factual_qa")
        assert exp.bucket_quality_samples == 2
        assert exp.bucket_reward_mean is not None

        decision = _select(store, soft_lanes=True)
        cards = _cards(decision)
        expected = (
            PRIOR_N * PRIORS["weak/factual"] + BUCKET_PRIOR_N * 0.5 + 2 * exp.bucket_reward_mean
        ) / (PRIOR_N + BUCKET_PRIOR_N + 2)

        assert cards["weak/factual"]["predicted_quality"] == pytest.approx(expected)
        assert cards["weak/factual"]["predicted_quality"] < 0.8
        assert cards["weak/factual"]["predicted_quality"] < 1.0

    @pytest.mark.parametrize(
        ("soft_lanes", "mode"),
        [(False, RoutingMode.AUTO), (True, RoutingMode.BEST)],
    )
    def test_legacy_blend_outside_soft_lane_auto(self, soft_lanes, mode):
        store = _weak_factual_store()
        exp = store.get_experience("weak/factual", tier="medium", task_type="factual_qa")
        decision = _select(store, soft_lanes=soft_lanes, mode=mode)
        legacy = (PRIOR_N * PRIORS["weak/factual"] + exp.quality_samples * exp.reward_mean) / (
            PRIOR_N + exp.quality_samples
        )
        assert _cards(decision)["weak/factual"]["predicted_quality"] == pytest.approx(legacy)


class TestBenchmarkSyncLifecycle:
    def _app(self):
        app = SimpleNamespace(state=State())
        services = runtime_services(app)
        services.install_config_manager(SimpleNamespace())
        services.install_http_client(SimpleNamespace(client=object()))
        return app, services

    @pytest.mark.asyncio
    async def test_lifecycle_starts_and_stops_sync_task(self, monkeypatch):
        import llm_proxy.routing.benchmark_sync as benchmark_sync

        app, services = self._app()
        started = asyncio.Event()
        stopped = asyncio.Event()
        observed: dict[str, object] = {}

        async def fake_loop(config_manager, http_client_getter, stop_event):
            observed["config_manager"] = config_manager
            observed["client"] = await http_client_getter()
            started.set()
            await stop_event.wait()
            stopped.set()

        monkeypatch.setattr(benchmark_sync, "benchmark_sync_loop", fake_loop)
        task, stop_event = await startup_benchmark_sync(app)
        await asyncio.wait_for(started.wait(), timeout=1.0)
        assert observed["config_manager"] is services.config_manager()
        assert observed["client"] is services.http_client().client
        assert not task.done()

        await shutdown_benchmark_sync(task, stop_event)
        assert stop_event.is_set()
        assert stopped.is_set()
        assert task.done()

    @pytest.mark.asyncio
    async def test_sync_failure_is_contained_by_the_task(self, monkeypatch):
        import llm_proxy.routing.benchmark_sync as benchmark_sync

        async def failing_loop(config_manager, http_client_getter, stop_event):
            raise RuntimeError("benchmark endpoint unreachable")

        monkeypatch.setattr(benchmark_sync, "benchmark_sync_loop", failing_loop)
        app, _ = self._app()
        task, stop_event = await startup_benchmark_sync(app)
        await shutdown_benchmark_sync(task, stop_event)
        assert task.done()

    @pytest.mark.asyncio
    async def test_shutdown_cancels_a_task_that_ignores_stop_event(self, monkeypatch):
        import llm_proxy.routing.benchmark_sync as benchmark_sync

        async def stubborn_loop(config_manager, http_client_getter, stop_event):
            await asyncio.Event().wait()

        monkeypatch.setattr(benchmark_sync, "benchmark_sync_loop", stubborn_loop)
        app, _ = self._app()
        task, stop_event = await startup_benchmark_sync(app)
        task.cancel()
        await shutdown_benchmark_sync(task, stop_event)
        assert stop_event.is_set()
        assert task.cancelled()


class TestExperienceDecaySummaryAndReset:
    def test_stale_negative_bucket_decays_over_time(self):
        import time

        store = ModelExperienceStore()
        for _ in range(10):
            store.apply_implicit_signal("m1", 0.05, tier="medium", task_type="factual_qa")
        fresh = store.get_experience("m1", tier="medium", task_type="factual_qa")
        assert fresh.bucket_quality_samples == 10

        # Age the task bucket by 15 days (1 day grace + 14 days = 2 half-lives -> ~25% weight).
        bucket = store._buckets[("m1", "task", "factual_qa")]
        bucket.updated_at = time.time() - (15 * 86_400)
        aged = store.get_experience("m1", tier="medium", task_type="factual_qa")
        assert aged.bucket_quality_samples < fresh.bucket_quality_samples
        assert aged.bucket_quality_samples <= 3

    @pytest.mark.asyncio
    async def test_summary_and_reset_single_and_all(self):
        store = ModelExperienceStore()
        store.observe("m1", success=True, latency_ms=200, quality_signal=0.9)
        store.observe_bucket("m1", task_type="coding", quality_signal=0.85)
        store.observe("m2", success=True, latency_ms=300, quality_signal=0.6)

        rows = store.summary()
        assert {row["model"] for row in rows} == {"m1", "m2"}
        m1_row = next(row for row in rows if row["model"] == "m1")
        assert len(m1_row["buckets"]) == 1
        assert m1_row["buckets"][0]["bucket"] == "coding"

        cleared_one = await store.reset("m1")
        assert cleared_one == 1
        assert [row["model"] for row in store.summary()] == ["m2"]

        cleared_all = await store.reset()
        assert cleared_all == 1
        assert store.summary() == []


class TestSmartRoutingAdminEndpoints:
    def test_status_sync_and_experience_reset_endpoints(self):
        from unittest.mock import AsyncMock

        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from llm_proxy.api.dependencies import get_async_session_dep, require_admin_role
        from llm_proxy.api.routers.config.server import router as server_router
        from llm_proxy.config.types.auth import ProxyAuthConfig
        from llm_proxy.config.types.main import ProxyConfig, ServerParams
        from llm_proxy.config.types.model import ModelConfig, ModelProviderConfig
        from llm_proxy.routing.benchmark_sync import BenchmarkPriorStore

        config = ProxyConfig(
            server_params=ServerParams(auth=ProxyAuthConfig(jwt_secret="test-secret")),
            models={
                "ds-flash": ModelConfig(
                    providers=[
                        ModelProviderConfig(
                            provider="openrouter",
                            priority=0,
                            provider_model_name="deepseek/deepseek-v4.1-flash",
                            input_cost_per_1m=0.1,
                            output_cost_per_1m=0.4,
                        )
                    ],
                    auto_eligible=True,
                ),
            },
        )
        config_manager = SimpleNamespace(get_config=AsyncMock(return_value=config))
        exp_store = ModelExperienceStore()
        exp_store.observe("ds-flash", success=True, latency_ms=120, quality_signal=0.8)
        bench_store = BenchmarkPriorStore()

        class _Resp:
            def raise_for_status(self):
                pass

            def json(self):
                return {
                    "data": [
                        {
                            "id": "deepseek/deepseek-v4.1-flash-1214",
                            "benchmarks": {"artificial_analysis": {"intelligence_index": 40}},
                        }
                    ]
                }

        fake_http = SimpleNamespace(client=SimpleNamespace(get=AsyncMock(return_value=_Resp())))
        fake_session = SimpleNamespace(
            execute=AsyncMock(),
            flush=AsyncMock(),
            commit=AsyncMock(),
        )

        app = FastAPI()
        app.include_router(server_router, prefix="/api/config")
        app.dependency_overrides[require_admin_role] = lambda: None
        app.dependency_overrides[get_async_session_dep.dependency] = lambda: fake_session
        services = runtime_services(app)
        services.install_config_manager(config_manager)
        services.install_http_client(fake_http)
        services.install_experience_store(exp_store)
        services.install_benchmark_store(bench_store)

        client = TestClient(app)

        status = client.get("/api/config/server/smart-routing/status")
        assert status.status_code == 200
        body = status.json()
        assert body["benchmarks"]["total_auto_eligible"] == 1
        assert "ds-flash" in body["profiles"]
        assert body["experience"][0]["model"] == "ds-flash"

        synced = client.post("/api/config/server/smart-routing/benchmarks/sync")
        assert synced.status_code == 200
        synced_body = synced.json()
        assert synced_body["benchmarks"]["matched_count"] == 1
        assert synced_body["benchmarks"]["last_synced_at"] is not None

        reset_res = client.post(
            "/api/config/server/smart-routing/experience/reset",
            json={"model": "ds-flash"},
        )
        assert reset_res.status_code == 200
        assert reset_res.json() == {"cleared": 1, "model": "ds-flash"}
        assert exp_store.summary() == []
