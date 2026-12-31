"""Tests for the shared models.dev catalog fetcher (core/models_dev.py)."""

from unittest.mock import MagicMock

import httpx2
import pytest

from llm_proxy.core import models_dev
from llm_proxy.core.models_dev import (
    clear_models_dev_cache,
    fetch_models_dev_data,
    rank_sources,
)


@pytest.fixture(autouse=True)
def _fresh_cache():
    clear_models_dev_cache()
    yield
    clear_models_dev_cache()


class TestFetchModelsDevData:
    async def test_fetches_and_caches(self, monkeypatch):
        calls = 0

        async def fake_fetch_json(client, url):
            nonlocal calls
            calls += 1
            return {"openai": {"models": {}}}

        monkeypatch.setattr(models_dev, "fetch_json", fake_fetch_json)

        first = await fetch_models_dev_data(MagicMock())
        second = await fetch_models_dev_data(MagicMock())

        assert first == {"openai": {"models": {}}}
        assert second is first
        assert calls == 1

    async def test_expired_cache_refetches(self, monkeypatch):
        calls = 0

        async def fake_fetch_json(client, url):
            nonlocal calls
            calls += 1
            return {"n": calls}

        monkeypatch.setattr(models_dev, "fetch_json", fake_fetch_json)
        monkeypatch.setattr(models_dev, "_CACHE_TTL_SECONDS", 0.0)

        await fetch_models_dev_data(MagicMock())
        second = await fetch_models_dev_data(MagicMock())

        assert second == {"n": 2}
        assert calls == 2

    async def test_cleared_cache_refetches(self, monkeypatch):
        calls = 0

        async def fake_fetch_json(client, url):
            nonlocal calls
            calls += 1
            return {"n": calls}

        monkeypatch.setattr(models_dev, "fetch_json", fake_fetch_json)

        await fetch_models_dev_data(MagicMock())
        clear_models_dev_cache()
        second = await fetch_models_dev_data(MagicMock())

        assert second == {"n": 2}
        assert calls == 2

    async def test_serves_stale_cache_on_fetch_error(self, monkeypatch):
        async def fake_fetch_json(client, url):
            return {"openai": {"models": {}}}

        monkeypatch.setattr(models_dev, "fetch_json", fake_fetch_json)
        cached = await fetch_models_dev_data(MagicMock())

        # Expire the cache, then make the network fail: the stale copy wins.
        monkeypatch.setattr(models_dev, "_cache_expires_at", 0.0)

        async def boom(client, url):
            raise httpx2.RequestError("network down")

        monkeypatch.setattr(models_dev, "fetch_json", boom)
        served = await fetch_models_dev_data(MagicMock())

        assert served == cached

    async def test_error_propagates_without_cache(self, monkeypatch):
        async def boom(client, url):
            raise httpx2.RequestError("network down")

        monkeypatch.setattr(models_dev, "fetch_json", boom)

        with pytest.raises(httpx2.RequestError):
            await fetch_models_dev_data(MagicMock())

    async def test_concurrent_calls_share_one_fetch(self, monkeypatch):
        import asyncio

        calls = 0

        async def fake_fetch_json(client, url):
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.05)
            return {"openai": {"models": {}}}

        monkeypatch.setattr(models_dev, "fetch_json", fake_fetch_json)

        results = await asyncio.gather(
            fetch_models_dev_data(MagicMock()),
            fetch_models_dev_data(MagicMock()),
            fetch_models_dev_data(MagicMock()),
        )

        assert calls == 1
        assert all(r == {"openai": {"models": {}}} for r in results)


def _provider_block(key, *, name=None, npm=None, env=None, canon_self=True, models=None):
    """Build a minimal models.dev provider block with realistic metadata."""
    entries = {}
    for mid, canonical in (models or {}).items():
        entries[mid] = {
            "id": mid,
            "canonical_model_id": canonical or f"{key}/{mid}",
            "cost": {"input": 1, "output": 2},
        }
    return {
        "id": key,
        "name": name or key.title(),
        "npm": npm or f"@ai-sdk/{key}",
        "env": env or [f"{key.upper()}_API_KEY"],
        "models": entries,
    }


@pytest.fixture
def mini_catalog() -> dict:
    """Synthetic catalog exercising catalog-derived (non-hardcoded) signals."""
    return {
        "google": _provider_block(
            "google",
            env=["GOOGLE_API_KEY", "GEMINI_API_KEY"],
            models={"nova-pro": "google/nova-pro"},
        ),
        "openai": _provider_block(
            "openai", models={"stellar-1": "openai/stellar-1", "whispr": "openai/whispr"}
        ),
        "groq": _provider_block("groq", models={"whispr": "openai/whispr"}),
        "acme-corp": _provider_block(
            "acme-corp",
            name="Acme Corp",
            env=["ACME_API_KEY"],
            models={"acme-7b": "acme-corp/acme-7b"},
        ),
        "aihubmix": _provider_block(
            "aihubmix",
            npm="@aihubmix/ai-sdk-provider",
            env=["AIHUBMIX_API_KEY"],
            canon_self=False,
            models={
                "nova-pro": "google/nova-pro",
                "stellar-1": "openai/stellar-1",
                "acme-7b": "acme-corp/acme-7b",
            },
        ),
        "302ai": _provider_block(
            "302ai",
            npm="@ai-sdk/openai-compatible",
            env=["302AI_API_KEY"],
            canon_self=False,
            models={
                "nova-pro": "google/nova-pro",
                "stellar-1": "openai/stellar-1",
                "acme-7b": "acme-corp/acme-7b",
            },
        ),
    }


class TestRankSources:
    """Source ranking learns origin and provider aliases from catalog metadata."""

    def test_unknown_brand_model_picks_official_source_via_canonical_consensus(self, mini_catalog):
        # `nova-pro` is not in any hardcoded prefix list; its origin comes from
        # `canonical_model_id` votes across the catalog.
        sources = ["aihubmix", "302ai", "google"]
        ranked = rank_sources(sources, model_names=["nova-pro"], catalog_data=mini_catalog)
        assert ranked[0] == "google"

    def test_gemini_provider_alias_resolves_via_env_stem(self, mini_catalog):
        # Local adapter type `gemini` matches `google`'s `GEMINI_API_KEY` env var.
        ranked = rank_sources(
            ["302ai", "google"],
            provider_hints=["gemini", "gemini"],
            model_names=["nova-pro"],
            catalog_data=mini_catalog,
        )
        assert ranked[0] == "google"

    def test_acme_env_stem_learns_alias_without_hardcoded_map(self, mini_catalog):
        ranked = rank_sources(
            ["aihubmix", "acme-corp"],
            provider_hints=["acme", "openai"],
            model_names=["unrelated-id"],
            catalog_data=mini_catalog,
        )
        assert ranked[0] == "acme-corp"

    def test_pricing_prefers_channel_provider_over_model_origin(self, mini_catalog):
        # Model `whispr` originates at `openai`, but when served by `groq` its
        # price should come from `groq`'s own price sheet.
        ranked = rank_sources(
            ["openai", "groq", "aihubmix"],
            model_names=["whispr"],
            provider_hints=["groq", "openai"],
            catalog_data=mini_catalog,
            prefer_official_origin=False,
        )
        assert ranked[0] == "groq"

    def test_metadata_prefers_model_origin_over_channel_provider(self, mini_catalog):
        ranked = rank_sources(
            ["openai", "groq", "aihubmix"],
            model_names=["whispr"],
            provider_hints=["groq", "openai"],
            catalog_data=mini_catalog,
            prefer_official_origin=True,
        )
        assert ranked[0] == "openai"

    def test_generic_openai_protocol_type_does_not_outrank_channel_name(self, mini_catalog):
        ranked = rank_sources(
            ["openai", "groq"],
            model_names=["whispr"],
            provider_hints=["my-groq", "openai"],
            catalog_data=mini_catalog,
            prefer_official_origin=False,
        )
        assert ranked[0] == "groq"

    def test_without_catalog_data_falls_back_deterministically(self):
        ranked = rank_sources(["b", "a", "a"])
        assert ranked == ["a", "b"]
