"""Offline tests for AA benchmark sync and its merge into the routing pool."""

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from llm_proxy.config.types.auth import ProxyAuthConfig
from llm_proxy.config.types.main import ProxyConfig, ServerParams
from llm_proxy.config.types.model import ModelConfig, ModelProviderConfig
from llm_proxy.routing.benchmark_sync import (
    DEFAULT_BENCHMARK_URL,
    DEFAULT_FETCH_TIMEOUT_S,
    BenchmarkPriorStore,
    benchmark_sync_loop,
    collect_benchmark_priors,
    extract_benchmark_prior,
    fetch_openrouter_models,
    get_benchmark_store,
    match_models,
)
from llm_proxy.routing.pool import StaticPoolCache, build_candidate_pool
from llm_proxy.routing.types import TASK_TYPES, ServedQuality


@pytest.fixture(autouse=True)
def _clear_benchmark_store():
    store = get_benchmark_store()
    store.clear()
    yield
    store.clear()


def _or_model(model_id: str, **indices: Any) -> dict[str, Any]:
    return {
        "id": model_id,
        "benchmarks": {"artificial_analysis": indices} if indices else {},
    }


def _provider(
    upstream: str | None = "up",
    *,
    input_cost: float = 1.0,
    output_cost: float = 2.0,
) -> ModelProviderConfig:
    return ModelProviderConfig(
        provider="p1",
        priority=0,
        provider_model_name=upstream,
        input_cost_per_1m=input_cost,
        output_cost_per_1m=output_cost,
    )


def _model(
    upstream: str | None = "up",
    *,
    input_cost: float = 1.0,
    output_cost: float = 2.0,
    auto_eligible: bool = True,
    quality_tier: str | None = None,
    routing_capabilities: dict[str, float] | None = None,
    routing_benchmark_slug: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> ModelConfig:
    return ModelConfig(
        providers=[_provider(upstream, input_cost=input_cost, output_cost=output_cost)],
        auto_eligible=auto_eligible,
        quality_tier=quality_tier,
        routing_capabilities=routing_capabilities,
        routing_benchmark_slug=routing_benchmark_slug,
        metadata=metadata or {},
    )


def _config(models: dict[str, ModelConfig]) -> ProxyConfig:
    return ProxyConfig(
        server_params=ServerParams(auth=ProxyAuthConfig(jwt_secret="test-secret")),
        models=models,
    )


def _seed_store(
    priors: dict[str, float],
    capabilities: dict[str, dict[str, float]] | None = None,
) -> None:
    caps = capabilities or {
        name: {
            "coding": overall,
            "math_reasoning": overall,
            "factual_qa": overall,
            "writing_translation": overall,
            "extraction_format": overall,
            "general": overall,
        }
        for name, overall in priors.items()
    }
    get_benchmark_store().replace(priors, caps)


class _FakeResponse:
    def __init__(
        self,
        payload: Any = None,
        *,
        status_code: int = 200,
        json_error: BaseException | None = None,
    ) -> None:
        self._payload = payload
        self.status_code = status_code
        self._json_error = json_error

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> Any:
        if self._json_error is not None:
            raise self._json_error
        return self._payload


class _FakeClient:
    def __init__(
        self,
        *responses: Any,
        stop_event: asyncio.Event | None = None,
        stop_after: int = 1,
    ) -> None:
        self._responses = list(responses)
        self._stop_event = stop_event
        self._stop_after = stop_after
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def get(self, url: str, **kwargs: Any) -> Any:
        self.calls.append((url, dict(kwargs)))
        if not self._responses:
            raise AssertionError("unexpected HTTP request")
        response = self._responses[0] if len(self._responses) == 1 else self._responses.pop(0)
        try:
            if isinstance(response, BaseException):
                raise response
            return response
        finally:
            if self._stop_event is not None and len(self.calls) >= self._stop_after:
                self._stop_event.set()


class _FakeConfigManager:
    def __init__(
        self,
        config: Any,
        *,
        stop_event: asyncio.Event | None = None,
        stop_after: int = 1,
    ) -> None:
        self._config = config
        self._stop_event = stop_event
        self._stop_after = stop_after
        self.calls = 0

    async def get_config(self) -> Any:
        self.calls += 1
        if self._stop_event is not None and self.calls >= self._stop_after:
            self._stop_event.set()
        return self._config


@pytest.mark.parametrize(
    ("local_name", "upstream", "or_id"),
    [
        (
            "deepseek-v4.1-flash",
            "deepseek/deepseek-v4.1-flash-1214",
            "deepseek/deepseek-v4.1-flash-1214",
        ),
        ("google/gemini-helium", None, "google/gemini-helium"),
    ],
)
def test_match_models_exact_slug(local_name, upstream, or_id):
    entry = _or_model(or_id, intelligence_index=40)
    matched = match_models({local_name: _model(upstream)}, [entry])

    assert matched == {local_name: entry}


def test_match_models_exact_basename_and_normalization():
    gemini = _or_model("google/gemini-helium", intelligence_index=55)
    normalized = _or_model("deepseek/deepseek-v4.1-flash", intelligence_index=40)

    matched = match_models(
        {
            "gemini-helium": _model(None),
            "deepseek_v4.1-flash": _model(None),
        },
        [gemini, normalized],
    )

    assert matched["gemini-helium"]["id"] == "google/gemini-helium"
    assert matched["deepseek_v4.1-flash"]["id"] == "deepseek/deepseek-v4.1-flash"


@pytest.mark.parametrize(
    "or_id",
    [
        "deepseek/deepseek-v4.1-flash-1214",
        "deepseek/deepseek-v4.1-flash-20261214",
        "deepseek/deepseek-v4.1-flash-2026",
        "deepseek/deepseek-v4.1-flash-2026-12-14",
    ],
)
def test_match_models_strips_revision_and_date_suffixes(or_id):
    entry = _or_model(or_id, intelligence_index=40)

    matched = match_models(
        {"deepseek-v4.1-flash": _model("deepseek-v4.1-flash")},
        [entry],
    )

    assert matched == {"deepseek-v4.1-flash": entry}


def test_match_models_rejects_unrelated_family_and_unmatched_model():
    unrelated = _or_model("deepseek/deepseek-v4.1-pro-1214", intelligence_index=40)

    matched = match_models(
        {
            "deepseek-v4.1-flash": _model("deepseek-v4.1-flash"),
            "nobody/model": _model("nobody/model"),
        },
        [unrelated],
    )

    assert matched == {}


def test_match_models_prefix_alias_requires_hyphen_boundary():
    entries = [
        _or_model("reflection/beamish-7b", intelligence_index=10),
        _or_model("reflection/beam-1.0-501b-a23b", intelligence_index=15),
    ]

    matched = match_models({"beam": _model("beam")}, entries)

    assert matched["beam"]["id"] == "reflection/beam-1.0-501b-a23b"


def test_match_models_prefers_exact_basename_over_prefix_and_is_deterministic():
    entries = [
        _or_model("reflection/beam-2.0-80b", intelligence_index=20),
        _or_model("reflection/beam", intelligence_index=None),
    ]

    exact = match_models({"beam": _model("beam")}, entries)
    assert exact["beam"]["id"] == "reflection/beam"

    ambiguous = [
        _or_model("reflection/beam-2.0-80b", intelligence_index=20),
        _or_model("reflection/beam-1.0-501b-a23b", intelligence_index=15),
    ]
    first = match_models({"beam": _model("beam")}, ambiguous)
    second = match_models({"beam": _model("beam")}, ambiguous)
    assert first == second
    assert first["beam"]["id"].startswith("reflection/beam-")


def test_match_models_accepts_dict_models_with_provider_mappings():
    entries = [
        _or_model("deepseek/deepseek-v4.1-flash-1214", intelligence_index=40),
        _or_model("google/gemini-helium", intelligence_index=55),
    ]
    local_models = {
        "flash": {
            "providers": {
                "openrouter": {"provider_model_name": "deepseek/deepseek-v4.1-flash-1214"},
            },
        },
        "gemini": {
            "name": "google/gemini-helium",
            "providers": [],
        },
    }

    matched = match_models(local_models, entries)

    assert matched["flash"]["id"] == "deepseek/deepseek-v4.1-flash-1214"
    assert matched["gemini"]["id"] == "google/gemini-helium"


def test_match_models_manual_benchmark_slug_override_wins_over_auto_match():
    alias = _or_model("deepseek/deepseek-v4.1-flash", intelligence_index=40)
    revision = _or_model("deepseek/deepseek-v4.1-flash-1214", intelligence_index=55)
    model = _model(
        "deepseek/deepseek-v4.1-flash",
        routing_benchmark_slug="deepseek/deepseek-v4.1-flash-1214",
    )

    matched = match_models({"deepseek-v4.1-flash": model}, [alias, revision])

    assert matched == {"deepseek-v4.1-flash": revision}


def test_match_models_manual_override_resolves_bare_basename_and_canonical_slug():
    revision = {
        **_or_model("vendor/model-alpha-1214", intelligence_index=55),
        "canonical_slug": "vendor/model-alpha",
    }
    canonical_match = match_models(
        {"alias-canonical": _model("other", routing_benchmark_slug="vendor/model-alpha")},
        [revision],
    )
    basename_match = match_models(
        {"alias-basename": _model("other", routing_benchmark_slug="model_alpha.1214")},
        [revision],
    )

    assert canonical_match == {"alias-canonical": revision}
    assert basename_match == {"alias-basename": revision}


def test_match_models_manual_override_does_not_fall_back_to_auto_match():
    entries = [
        _or_model("deepseek/deepseek-v4.1-flash", intelligence_index=40),
        _or_model("deepseek/deepseek-v4.1-flash-1214", intelligence_index=55),
    ]
    missing = _model(
        "deepseek/deepseek-v4.1-flash",
        routing_benchmark_slug="deepseek/missing-model",
    )
    wrong_vendor = _model(
        "deepseek/deepseek-v4.1-flash",
        routing_benchmark_slug="other/deepseek-v4.1-flash-1214",
    )

    assert match_models({"missing": missing, "wrong-vendor": wrong_vendor}, entries) == {}


def test_extract_benchmark_prior_maps_indices_to_unit_range():
    entry = _or_model(
        "google/gemini-helium",
        intelligence_index=55,
        coding_agent_index=50,
        multilingual_index=None,
    )

    result = extract_benchmark_prior(entry)

    assert result is not None
    overall, capabilities = result
    assert overall == pytest.approx(0.55)
    assert set(capabilities) == set(TASK_TYPES)
    assert capabilities["coding"] == pytest.approx(0.7 * 0.55 + 0.3 * 0.50)
    assert capabilities["math_reasoning"] == pytest.approx(0.55)
    assert capabilities["factual_qa"] == pytest.approx(0.55)
    assert capabilities["writing_translation"] == pytest.approx(0.55)
    assert capabilities["extraction_format"] == pytest.approx(0.55)
    assert capabilities["general"] == pytest.approx(0.55)
    assert all(0.0 <= value <= 1.0 for value in (overall, *capabilities.values()))


def test_extract_benchmark_prior_handles_missing_optional_indices():
    without_coding = extract_benchmark_prior(
        _or_model("m", intelligence_index=40, coding_agent_index=None)
    )
    assert without_coding is not None
    assert without_coding[1]["coding"] == pytest.approx(0.40)

    with_multilingual = extract_benchmark_prior(
        _or_model("m", intelligence_index=40, multilingual_index=89)
    )
    assert with_multilingual is not None
    assert with_multilingual[0] == pytest.approx(0.40)
    assert with_multilingual[1]["writing_translation"] == pytest.approx(0.89)
    assert with_multilingual[1]["factual_qa"] == pytest.approx(0.40)

    with_omniscience = extract_benchmark_prior(
        _or_model("m", intelligence_index=40, omniscience_index=70)
    )
    assert with_omniscience is not None
    assert with_omniscience[1]["factual_qa"] == pytest.approx(0.70)

    null_omniscience = extract_benchmark_prior(
        _or_model("m", intelligence_index=40, omniscience_index=None)
    )
    assert null_omniscience is not None
    assert null_omniscience[1]["factual_qa"] == pytest.approx(0.40)


def test_extract_benchmark_prior_falls_back_to_domain_index_mean():
    entry = _or_model(
        "m",
        intelligence_index=None,
        coding_agent_index=40,
        economics_index=60,
        multilingual_index=None,
    )

    result = extract_benchmark_prior(entry)

    assert result is not None
    overall, capabilities = result
    assert overall == pytest.approx(0.50)
    assert capabilities["coding"] == pytest.approx(0.7 * 0.50 + 0.3 * 0.40)
    assert capabilities["writing_translation"] == pytest.approx(0.50)


def test_extract_benchmark_prior_returns_none_without_usable_data():
    assert extract_benchmark_prior(_or_model("m")) is None
    assert extract_benchmark_prior(_or_model("m", intelligence_index=None)) is None
    assert (
        extract_benchmark_prior({"id": "m", "benchmarks": {"artificial_analysis": "nope"}}) is None
    )

    clamped = extract_benchmark_prior(
        _or_model("m", intelligence_index=150, coding_agent_index=-20)
    )
    assert clamped is not None
    overall, capabilities = clamped
    assert overall == pytest.approx(1.0)
    assert capabilities["coding"] == pytest.approx(0.7)


def test_collect_benchmark_priors_keys_by_local_name_and_skips_empty_entries():
    local_models = {
        "gemini": _model("google/gemini-helium"),
        "unmatched": _model("nobody/model"),
        "no-data": _model("empty/model"),
    }
    entries = [
        _or_model("google/gemini-helium", intelligence_index=55, coding_agent_index=50),
        _or_model("empty/model", intelligence_index=None),
    ]

    priors, capabilities = collect_benchmark_priors(local_models, entries)

    assert set(priors) == {"gemini"}
    assert priors["gemini"] == pytest.approx(0.55)
    assert set(capabilities) == {"gemini"}
    assert capabilities["gemini"]["coding"] == pytest.approx(0.535)


def test_store_replace_sanitizes_copies_and_bumps_version():
    store = BenchmarkPriorStore()
    initial_version = store.version

    store.replace(
        {"good": 0.5, "clamped": 1.5, "nan": float("nan")},
        {
            "good": {"coding": 0.4, "bogus": 0.2},
            "clamped": {"general": 2.0},
            "empty": {"not-a-task": 0.9},
        },
    )

    assert store.version == initial_version + 1
    assert store.prior_map() == {"good": 0.5, "clamped": 1.0}
    assert store.capabilities_map() == {
        "good": {"coding": 0.4},
        "clamped": {"general": 1.0},
    }

    prior_copy = store.prior_map()
    prior_copy["good"] = 0.0
    assert store.prior_map()["good"] == pytest.approx(0.5)
    capabilities_copy = store.capabilities_map()
    capabilities_copy["good"]["coding"] = 0.0
    assert store.capabilities_map()["good"]["coding"] == pytest.approx(0.4)

    version, snapshot_priors, snapshot_capabilities = store.snapshot()
    assert version == store.version
    assert snapshot_priors == {"good": 0.5, "clamped": 1.0}
    assert snapshot_capabilities["good"] == {"coding": 0.4}

    store.clear()
    assert store.prior_map() == {}
    assert store.capabilities_map() == {}
    assert store.version == initial_version + 2


@pytest.mark.asyncio
async def test_fetch_openrouter_models_parses_entries_and_passes_timeout():
    client = _FakeClient(_FakeResponse({"data": [{"id": "a"}, "junk", {"id": "b"}]}))

    entries = await fetch_openrouter_models(client, "https://example.test/models", timeout=3.5)

    assert entries == [{"id": "a"}, {"id": "b"}]
    assert client.calls == [("https://example.test/models", {"timeout": 3.5})]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("response", "error"),
    [
        (_FakeResponse(status_code=500), RuntimeError),
        (_FakeResponse({"data": "nope"}), ValueError),
        (_FakeResponse(["not", "an", "object"]), ValueError),
        (_FakeResponse(json_error=ValueError("bad json")), ValueError),
    ],
)
async def test_fetch_openrouter_models_rejects_failures(response, error):
    with pytest.raises(error):
        await fetch_openrouter_models(_FakeClient(response))


@pytest.mark.asyncio
async def test_sync_loop_fetches_immediately_and_updates_store():
    config = _config(
        {
            "gemini-helium": _model("google/gemini-helium"),
            "unknown": _model("nobody/unknown"),
        }
    )
    stop = asyncio.Event()
    payload = {
        "data": [
            _or_model("google/gemini-helium", intelligence_index=55, coding_agent_index=50),
            _or_model("other/model", intelligence_index=80),
        ]
    }
    client = _FakeClient(_FakeResponse(payload), stop_event=stop)
    manager = _FakeConfigManager(config)
    store = get_benchmark_store()
    before_version = store.version

    await asyncio.wait_for(benchmark_sync_loop(manager, lambda: client, stop), timeout=2)

    assert manager.calls == 1
    assert client.calls == [(DEFAULT_BENCHMARK_URL, {"timeout": DEFAULT_FETCH_TIMEOUT_S})]
    assert store.version == before_version + 1
    assert set(store.prior_map()) == {"gemini-helium"}
    assert store.prior_map()["gemini-helium"] == pytest.approx(0.55)
    assert set(store.capabilities_map()["gemini-helium"]) == set(TASK_TYPES)


@pytest.mark.asyncio
async def test_sync_loop_accepts_async_client_getter():
    config = _config({"gemini-helium": _model("google/gemini-helium")})
    stop = asyncio.Event()
    client = _FakeClient(
        _FakeResponse({"data": [_or_model("google/gemini-helium", intelligence_index=55)]}),
        stop_event=stop,
    )

    async def get_client():
        return client

    manager = _FakeConfigManager(config)
    await asyncio.wait_for(benchmark_sync_loop(manager, get_client, stop), timeout=2)

    assert get_benchmark_store().prior_map()["gemini-helium"] == pytest.approx(0.55)


@pytest.mark.asyncio
async def test_sync_loop_respects_disabled_flag():
    capabilities = SimpleNamespace(auto_sync_benchmarks=False)
    config = SimpleNamespace(
        models={"gemini-helium": _model("google/gemini-helium")},
        smart_routing=SimpleNamespace(capabilities=capabilities),
    )
    stop = asyncio.Event()
    client = _FakeClient(_FakeResponse({"data": []}), stop_event=stop)
    manager = _FakeConfigManager(config, stop_event=stop)

    await asyncio.wait_for(benchmark_sync_loop(manager, lambda: client, stop), timeout=2)

    assert manager.calls == 1
    assert client.calls == []
    assert get_benchmark_store().prior_map() == {}


@pytest.mark.asyncio
async def test_sync_loop_uses_custom_url_and_refresh_interval():
    capabilities = SimpleNamespace(
        auto_sync_benchmarks=True,
        benchmark_url="https://example.test/models",
        benchmark_refresh_interval_s=0.05,
    )
    config = SimpleNamespace(
        models={"gemini-helium": _model("google/gemini-helium")},
        smart_routing=SimpleNamespace(capabilities=capabilities),
    )
    stop = asyncio.Event()
    client = _FakeClient(
        _FakeResponse({"data": [_or_model("google/gemini-helium", intelligence_index=55)]}),
        stop_event=stop,
        stop_after=2,
    )
    manager = _FakeConfigManager(config)

    await asyncio.wait_for(benchmark_sync_loop(manager, lambda: client, stop), timeout=3)

    assert len(client.calls) == 2
    assert all(url == "https://example.test/models" for url, _ in client.calls)
    assert get_benchmark_store().prior_map()["gemini-helium"] == pytest.approx(0.55)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        _FakeResponse(status_code=500),
        _FakeResponse({"data": "not-a-list"}),
        _FakeResponse(json_error=ValueError("bad json")),
        RuntimeError("network down"),
    ],
)
async def test_sync_loop_failure_leaves_previous_store_state(failure):
    store = get_benchmark_store()
    store.replace({"old-model": 0.42}, {"old-model": {"general": 0.42}})
    before_version = store.version
    before_priors = store.prior_map()
    before_capabilities = store.capabilities_map()

    config = _config({"gemini-helium": _model("google/gemini-helium")})
    stop = asyncio.Event()
    client = _FakeClient(failure, stop_event=stop)
    manager = _FakeConfigManager(config)

    await asyncio.wait_for(benchmark_sync_loop(manager, lambda: client, stop), timeout=2)

    assert len(client.calls) == 1
    assert store.version == before_version
    assert store.prior_map() == before_priors
    assert store.capabilities_map() == before_capabilities


def test_pool_merges_synced_priors_with_explicit_overrides_per_key():
    _seed_store(
        {"gemini-helium": 0.55, "deepseek-v4.1-flash": 0.40},
        {
            "gemini-helium": {"coding": 0.535, "general": 0.55, "math_reasoning": 0.55},
            "deepseek-v4.1-flash": {"coding": 0.434, "general": 0.40},
        },
    )
    config = _config(
        {
            "gemini-helium": _model("google/gemini-helium", routing_capabilities={"coding": 0.99}),
            "deepseek-v4.1-flash": _model(
                "deepseek/deepseek-v4.1-flash-1214",
                routing_capabilities={"coding": 0.80, "overall": 0.90},
            ),
            "metadata-override": _model(
                "nobody/metadata",
                metadata={
                    "routing_capabilities": {"general": 0.11},
                    "quality_prior": 0.22,
                },
            ),
            "unsynced": _model("nobody/unsynced"),
        }
    )

    pool = build_candidate_pool(config)

    assert pool.task_capabilities["gemini-helium"] == {"coding": 0.99}
    assert pool.quality_priors["gemini-helium"] == pytest.approx(0.55)
    assert pool.task_capabilities["deepseek-v4.1-flash"] == {"coding": 0.80}
    assert pool.quality_priors["deepseek-v4.1-flash"] == pytest.approx(0.90)
    assert pool.task_capabilities["metadata-override"] == {"general": 0.11}
    assert pool.quality_priors["metadata-override"] == pytest.approx(0.22)
    assert "unsynced" not in pool.task_capabilities
    assert "unsynced" not in pool.quality_priors


def test_explicit_quality_tier_wins_over_benchmark_prior_lane():
    _seed_store(
        {
            "gemini-helium": 0.55,
            "deepseek-v4.1-flash": 0.40,
            "beam": 0.15,
        }
    )
    config = _config(
        {
            "gemini-helium": _model("google/gemini-helium", quality_tier="ECONOMY"),
            "deepseek-v4.1-flash": _model("deepseek/deepseek-v4.1-flash-1214"),
            "beam": _model("reflection/beam-1.0-501b-a23b"),
        }
    )

    pool = build_candidate_pool(config)

    assert pool.served_qualities["gemini-helium"] is ServedQuality.ECONOMY
    assert pool.served_qualities["beam"] is ServedQuality.ECONOMY
    assert pool.served_qualities["deepseek-v4.1-flash"] is ServedQuality.PREMIUM


def test_untagged_models_rank_by_benchmark_prior_not_price():
    _seed_store({"low-score": 0.15, "mid-score": 0.40, "high-score": 0.55})
    config = _config(
        {
            # Price order is the reverse of the benchmark overall order.
            "high-score": _model("a", input_cost=0.05, output_cost=0.10),
            "mid-score": _model("b", input_cost=0.10, output_cost=0.40),
            "low-score": _model("c", input_cost=5.0, output_cost=20.0),
        }
    )

    pool = build_candidate_pool(config)

    assert pool.served_qualities["low-score"] is ServedQuality.ECONOMY
    assert pool.served_qualities["mid-score"] is ServedQuality.BALANCED
    assert pool.served_qualities["high-score"] is ServedQuality.PREMIUM


def test_untagged_prior_ties_break_by_price():
    _seed_store({"cheap": 0.50, "pricey": 0.50})
    config = _config(
        {
            "pricey": _model("a", input_cost=5.0, output_cost=20.0),
            "cheap": _model("b", input_cost=0.05, output_cost=0.10),
        }
    )

    pool = build_candidate_pool(config)

    assert pool.served_qualities["cheap"] is ServedQuality.ECONOMY
    assert pool.served_qualities["pricey"] is ServedQuality.PREMIUM


def test_partial_priors_impute_missing_models_from_price_rank():
    _seed_store({"benchmarked-cheap": 0.90})
    config = _config(
        {
            # Price ascending: benchmarked-cheap, no-prior-mid, no-prior-pricey.
            "no-prior-pricey": _model("a", input_cost=4.0, output_cost=16.0),
            "benchmarked-cheap": _model("b", input_cost=0.05, output_cost=0.10),
            "no-prior-mid": _model("c", input_cost=0.50, output_cost=1.50),
        }
    )

    pool = build_candidate_pool(config)

    assert pool.served_qualities["no-prior-mid"] is ServedQuality.ECONOMY
    assert pool.served_qualities["no-prior-pricey"] is ServedQuality.BALANCED
    assert pool.served_qualities["benchmarked-cheap"] is ServedQuality.PREMIUM


def test_explicit_overall_overrides_synced_prior_for_lane_ranking():
    _seed_store({"low-score": 0.15, "high-score": 0.55})
    config = _config(
        {
            "low-score": _model(
                "a",
                input_cost=0.05,
                output_cost=0.10,
                routing_capabilities={"overall": 0.95},
            ),
            "high-score": _model("b", input_cost=5.0, output_cost=20.0),
        }
    )

    pool = build_candidate_pool(config)

    assert pool.quality_priors["low-score"] == pytest.approx(0.95)
    assert pool.served_qualities["high-score"] is ServedQuality.ECONOMY
    assert pool.served_qualities["low-score"] is ServedQuality.PREMIUM


def test_store_version_bump_rebuilds_cached_pool_priors_and_lanes():
    config = _config(
        {
            "deepseek-v4.1-flash": _model(
                "deepseek/deepseek-v4.1-flash-1214",
                input_cost=5.0,
                output_cost=20.0,
            ),
            "beam": _model(
                "reflection/beam-1.0-501b-a23b",
                input_cost=0.05,
                output_cost=0.10,
            ),
        }
    )
    cache = StaticPoolCache()
    store = get_benchmark_store()

    before = build_candidate_pool(config, static_cache=cache)
    entry_before = cache.for_models(config.models)
    assert before.quality_priors == {}
    assert before.served_qualities == {
        "deepseek-v4.1-flash": ServedQuality.PREMIUM,
        "beam": ServedQuality.ECONOMY,
    }

    store.replace(
        {"deepseek-v4.1-flash": 0.40, "beam": 0.15},
        {
            "deepseek-v4.1-flash": {"coding": 0.45, "general": 0.40},
            "beam": {"coding": 0.15, "general": 0.15},
        },
    )

    after = build_candidate_pool(config, static_cache=cache)
    entry_after = cache.for_models(config.models)
    assert entry_after is not entry_before
    assert after.quality_priors == {
        "deepseek-v4.1-flash": pytest.approx(0.40),
        "beam": pytest.approx(0.15),
    }
    assert "beam" not in after.task_capabilities
    assert after.served_qualities == {
        "deepseek-v4.1-flash": ServedQuality.PREMIUM,
        "beam": ServedQuality.ECONOMY,
    }
    assert len(cache) == 1
    assert cache.for_models(config.models) is entry_after

    store.replace(
        {"deepseek-v4.1-flash": 0.10, "beam": 0.90},
        {"beam": {"general": 0.90}},
    )

    updated = build_candidate_pool(config, static_cache=cache)
    assert updated.quality_priors["beam"] == pytest.approx(0.90)
    assert "beam" not in updated.task_capabilities
    assert updated.served_qualities == {
        "beam": ServedQuality.PREMIUM,
        "deepseek-v4.1-flash": ServedQuality.ECONOMY,
    }
    assert len(cache) == 1


def test_unversioned_local_name_prefers_newest_scored_revision_over_floating_alias():
    entries = [
        _or_model("deepseek/deepseek-v4.1-flash", intelligence_index=None),
        _or_model("deepseek/deepseek-v4.1-flash-1017", intelligence_index=31),
        _or_model("deepseek/deepseek-v4.1-flash-1214", intelligence_index=40),
    ]
    matched = match_models({"deepseek-v4.1-flash": _model("deepseek-v4.1-flash")}, entries)
    assert matched["deepseek-v4.1-flash"]["id"] == "deepseek/deepseek-v4.1-flash-1214"
    assert extract_benchmark_prior(matched["deepseek-v4.1-flash"])[0] == pytest.approx(0.40)


def test_exact_openrouter_floating_slug_falls_back_to_newest_scored_revision():
    entries = [
        {
            **_or_model("deepseek/deepseek-v4.1-flash", intelligence_index=None),
            "created": 1700000000,
        },
        {
            **_or_model("deepseek/deepseek-v4.1-flash-20250101", intelligence_index=31),
            "created": 1735689600,
        },
        {
            **_or_model("deepseek/deepseek-v4.1-flash-1214", intelligence_index=40),
            "created": 1765670400,
        },
        {
            **_or_model("other/deepseek-v4.1-flash-1231", intelligence_index=50),
            "created": 1767139200,
        },
    ]
    matched = match_models(
        {"ds-or": _model("deepseek/deepseek-v4.1-flash")},
        entries,
    )
    assert matched["ds-or"]["id"] == "deepseek/deepseek-v4.1-flash-1214"


def test_revision_strip_does_not_strip_non_date_four_digit_tags():
    entries = [_or_model("vendor/model-alpha", intelligence_index=50)]
    matched = match_models({"model-alpha-4096": _model("vendor/model-alpha-4096")}, entries)
    assert matched == {}


def test_disabling_auto_sync_bypasses_store_and_new_models_rematch_from_cache():
    from llm_proxy.routing.pool import describe_pool_routing_profiles

    store = get_benchmark_store()
    catalog = [
        _or_model("google/gemini-helium", intelligence_index=55, coding_agent_index=50),
        _or_model("deepseek/deepseek-v4.1-flash-1214", intelligence_index=40),
    ]
    store.replace(
        {"gemini-helium": 0.55},
        {"gemini-helium": {"coding": 0.535, "general": 0.55}},
        matched_slugs={"gemini-helium": "google/gemini-helium"},
        catalog=catalog,
        synced_at=1700000000.0,
    )

    config = _config(
        {
            "gemini-helium": _model("google/gemini-helium", input_cost=1.5, output_cost=7.5),
            "ds-new": _model("deepseek/deepseek-v4.1-flash-1214", input_cost=0.1, output_cost=0.4),
        }
    )
    cache = StaticPoolCache()
    pool_on = build_candidate_pool(config, static_cache=cache)
    # Newly added ds-new matched immediately from cached catalog without network I/O.
    assert pool_on.quality_priors["ds-new"] == pytest.approx(0.40)

    profiles = describe_pool_routing_profiles(config)
    assert profiles["ds-new"]["quality_tier_source"] == "benchmark"
    assert profiles["ds-new"]["matched_slug"] == "deepseek/deepseek-v4.1-flash-1214"

    # Disabling auto_sync_benchmarks takes effect immediately even with cached pool.
    config.smart_routing.capabilities.auto_sync_benchmarks = False
    pool_off = build_candidate_pool(config, static_cache=cache)
    assert pool_off.quality_priors == {}
    profiles_off = describe_pool_routing_profiles(config)
    assert profiles_off["ds-new"]["quality_tier_source"] == "price"


def test_manual_benchmark_override_rematches_from_cached_catalog_on_config_change():
    from llm_proxy.routing.pool import describe_pool_routing_profiles

    store = BenchmarkPriorStore()
    catalog = [
        _or_model("deepseek/deepseek-v4.1-flash", intelligence_index=40),
        _or_model("deepseek/deepseek-v4.1-flash-1214", intelligence_index=55),
    ]
    store.replace({}, {}, catalog=catalog)
    config = _config({"deepseek-v4.1-flash": _model("deepseek/deepseek-v4.1-flash")})

    profiles = describe_pool_routing_profiles(config, store=store)
    profile = profiles["deepseek-v4.1-flash"]
    assert profile["matched_slug"] == "deepseek/deepseek-v4.1-flash"
    assert profile["synced_overall_prior"] == pytest.approx(0.40)
    assert profile["benchmark_slug_override"] is None
    before_override_version = store.version

    config.models = {
        "deepseek-v4.1-flash": _model(
            "deepseek/deepseek-v4.1-flash",
            routing_benchmark_slug="deepseek/deepseek-v4.1-flash-1214",
        )
    }
    profiles = describe_pool_routing_profiles(config, store=store)
    profile = profiles["deepseek-v4.1-flash"]

    assert profile["matched_slug"] == "deepseek/deepseek-v4.1-flash-1214"
    assert profile["synced_overall_prior"] == pytest.approx(0.55)
    assert profile["benchmark_slug_override"] == "deepseek/deepseek-v4.1-flash-1214"
    assert store.version > before_override_version

    config.models = {
        "deepseek-v4.1-flash": _model(
            "deepseek/deepseek-v4.1-flash",
            routing_benchmark_slug="deepseek/missing-model",
        )
    }
    profiles = describe_pool_routing_profiles(config, store=store)
    profile = profiles["deepseek-v4.1-flash"]

    assert profile["matched_slug"] is None
    assert profile["synced_overall_prior"] is None
    assert profile["benchmark_slug_override"] == "deepseek/missing-model"


@pytest.mark.asyncio
async def test_sync_loop_clears_store_when_disabled():
    store = get_benchmark_store()
    store.replace({"gemini-helium": 0.55}, synced_at=1700000000.0)
    capabilities = SimpleNamespace(auto_sync_benchmarks=False)
    config = SimpleNamespace(
        models={"gemini-helium": _model("google/gemini-helium")},
        smart_routing=SimpleNamespace(capabilities=capabilities),
    )
    stop = asyncio.Event()
    client = _FakeClient(_FakeResponse({"data": []}), stop_event=stop)
    manager = _FakeConfigManager(config, stop_event=stop)

    await asyncio.wait_for(benchmark_sync_loop(manager, lambda: client, stop), timeout=2)

    assert client.calls == []
    assert store.prior_map() == {}
    assert store.last_synced_at is None
