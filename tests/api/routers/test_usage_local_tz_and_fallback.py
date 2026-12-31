"""Local-timezone usage bucketing, exact bucket_start, and fallback summary counts."""

from collections.abc import AsyncIterator
from datetime import datetime
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from llm_proxy.api.dependencies import get_async_session, require_authenticated
from llm_proxy.api.routers import logs as logs_router
from llm_proxy.api.routers.logs import router
from llm_proxy.database.repositories import base_usage
from llm_proxy.database.tables import Base, RequestLog, UsageRecord


def _ts(iso: str) -> float:
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()


@pytest.fixture
async def usage_app(tmp_path, monkeypatch) -> AsyncIterator[tuple[FastAPI, async_sessionmaker]]:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/usage_tz.db")
    async with engine.begin() as conn:
        await conn.run_sync(
            Base.metadata.create_all,
            tables=[RequestLog.__table__, UsageRecord.__table__],
        )
    maker = async_sessionmaker(engine, expire_on_commit=False)

    monkeypatch.setattr(base_usage, "is_sqlite", lambda: True)
    monkeypatch.setattr(logs_router, "get_session_factory", lambda: maker)
    monkeypatch.setattr(logs_router, "_get_user_filter", AsyncMock(return_value=None))

    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[require_authenticated] = lambda: None

    async def _session_override() -> AsyncIterator:
        async with maker() as session:
            yield session

    app.dependency_overrides[get_async_session] = _session_override

    yield app, maker
    await engine.dispose()


async def _seed_tz_rows(maker: async_sessionmaker) -> None:
    rows = [
        # UTC-8 wall times: 2026-12-28 16:30, 23:30; 2026-12-29 00:15, 16:30.
        UsageRecord(
            timestamp=_ts("2026-12-29T00:30:00Z"),
            model="m1",
            provider="p1",
            prompt_tokens=10,
            completion_tokens=5,
            cost_usd=0.1,
            log_type="endpoint",
            status_code=200,
        ),
        UsageRecord(
            timestamp=_ts("2026-12-29T07:30:00Z"),
            model="m1",
            provider="p1",
            prompt_tokens=10,
            completion_tokens=5,
            cost_usd=0.1,
            log_type="endpoint",
            status_code=200,
        ),
        UsageRecord(
            timestamp=_ts("2026-12-29T08:15:00Z"),
            model="m2",
            provider="p1",
            prompt_tokens=20,
            completion_tokens=10,
            cost_usd=0.2,
            log_type="endpoint",
            status_code=200,
        ),
        UsageRecord(
            timestamp=_ts("2026-12-30T00:30:00Z"),
            model="m2",
            provider="p1",
            prompt_tokens=30,
            completion_tokens=15,
            cost_usd=0.3,
            log_type="endpoint",
            status_code=200,
        ),
        # IST (UTC+5:30) 2026-12-30 00:15 == 2026-12-29 18:45 UTC.
        UsageRecord(
            timestamp=_ts("2026-12-29T18:45:00Z"),
            model="m1",
            provider="p1",
            prompt_tokens=5,
            completion_tokens=5,
            cost_usd=0.05,
            log_type="endpoint",
            status_code=200,
        ),
    ]
    async with maker() as session:
        session.add_all(rows)
        await session.commit()


@pytest.mark.asyncio
async def test_negative_offset_buckets_by_local_day_and_hour(usage_app) -> None:
    app, maker = usage_app
    await _seed_tz_rows(maker)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        daily = await client.get(
            "/api/logs/usage-stats",
            params={
                "start_date": "2026-12-28T00:00:00.000-08:00",
                "end_date": "2026-12-29T23:59:59.999-08:00",
                "tz_offset_minutes": -480,
            },
        )
        assert daily.status_code == 200
        by_date = {d["date"]: d["requests"] for d in daily.json()["daily_usage"]}
        # 2026-12-28 holds 16:30 and 23:30 local; 2026-12-29 holds 00:15, 10:45 (IST row)
        # and 16:30 local.
        assert by_date["2026-12-28"] == 2
        assert by_date["2026-12-29"] == 3
        assert "2026-12-30" not in by_date

        hourly = await client.get(
            "/api/logs/usage-stats/hourly",
            params={
                "start_date": "2026-12-29T00:00:00.000-08:00",
                "end_date": "2026-12-29T23:59:59.999-08:00",
                "tz_offset_minutes": -480,
            },
        )
        assert hourly.status_code == 200
        buckets = {b["bucket"]: b for b in hourly.json()["buckets"]}
        assert "2026-12-29 00:00" in buckets
        assert "2026-12-29 16:00" in buckets
        assert buckets["2026-12-29 00:00"]["requests"] == 1
        assert buckets["2026-12-29 16:00"]["requests"] == 1
        assert buckets["2026-12-29 16:00"]["bucket_start"] == "2026-12-30T00:00:00Z"
        assert buckets["2026-12-29 00:00"]["bucket_start"] == "2026-12-29T08:00:00Z"
        # Zero-filled hours also carry exact UTC starts.
        assert buckets["2026-12-29 12:00"]["requests"] == 0
        assert buckets["2026-12-29 12:00"]["bucket_start"] == "2026-12-29T20:00:00Z"


@pytest.mark.asyncio
async def test_default_bucketing_remains_utc(usage_app) -> None:
    app, maker = usage_app
    await _seed_tz_rows(maker)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get(
            "/api/logs/usage-stats",
            params={
                "start_date": "2026-12-29T00:00:00Z",
                "end_date": "2026-12-30T23:59:59Z",
            },
        )
        assert resp.status_code == 200
        by_date = {d["date"]: d["requests"] for d in resp.json()["daily_usage"]}
        assert by_date == {"2026-12-29": 4, "2026-12-30": 1}

        explicit_zero = await client.get(
            "/api/logs/usage-stats/hourly",
            params={
                "start_date": "2026-12-30T00:00:00Z",
                "end_date": "2026-12-30T01:00:00Z",
                "tz_offset_minutes": 0,
            },
        )
        assert explicit_zero.status_code == 200
        buckets = explicit_zero.json()["buckets"]
        assert buckets[0]["bucket"] == "2026-12-30 00:00"
        assert buckets[0]["bucket_start"] == "2026-12-30T00:00:00Z"


@pytest.mark.asyncio
async def test_half_hour_offset_shifts_day_boundary(usage_app) -> None:
    app, maker = usage_app
    await _seed_tz_rows(maker)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        daily = await client.get(
            "/api/logs/usage-stats",
            params={
                "start_date": "2026-12-30T00:00:00+05:30",
                "end_date": "2026-12-30T23:59:59+05:30",
                "tz_offset_minutes": 330,
            },
        )
        assert daily.status_code == 200
        by_date = {d["date"]: d["requests"] for d in daily.json()["daily_usage"]}
        # 18:45Z on Dec 29 is 00:15 IST on Dec 30; 00:30Z on Dec 30 is 06:00 IST.
        assert by_date.get("2026-12-30") == 2

        hourly = await client.get(
            "/api/logs/usage-stats/hourly",
            params={
                "start_date": "2026-12-30T00:00:00+05:30",
                "end_date": "2026-12-30T00:59:59+05:30",
                "tz_offset_minutes": 330,
            },
        )
        assert hourly.status_code == 200
        first = hourly.json()["buckets"][0]
        assert first["bucket"] == "2026-12-30 00:00"
        assert first["bucket_start"] == "2026-12-29T18:30:00Z"
        assert first["requests"] == 1


@pytest.mark.asyncio
async def test_tz_offset_validation_bounds(usage_app) -> None:
    app, _maker = usage_app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/logs/usage-stats", params={"tz_offset_minutes": 900})
        assert resp.status_code == 422
        resp = await client.get("/api/logs/usage-stats/hourly", params={"tz_offset_minutes": -900})
        assert resp.status_code == 422


@pytest.mark.asyncio
async def test_fallback_and_recorded_request_counts(usage_app, monkeypatch) -> None:
    app, maker = usage_app
    window_start = _ts("2026-12-28T00:00:00Z")

    log_rows = [
        # 2 fallback endpoint rows for m1, 1 for m2 (3 total for admin in window).
        RequestLog(
            timestamp=window_start + 100,
            request_id="f1",
            endpoint="/v1/chat/completions",
            method="POST",
            log_type="endpoint",
            fallback_count=2,
            model="m1",
            user_id=42,
            status_code=200,
        ),
        RequestLog(
            timestamp=window_start + 200,
            request_id="f2",
            endpoint="/v1/chat/completions",
            method="POST",
            log_type="endpoint",
            fallback_count=1,
            model="m1",
            user_id=42,
            status_code=200,
        ),
        RequestLog(
            timestamp=window_start + 300,
            request_id="f3",
            endpoint="/v1/chat/completions",
            method="POST",
            log_type="endpoint",
            fallback_count=1,
            model="m2",
            user_id=99,
            status_code=200,
        ),
        # Excluded: no fallback, NULL fallback, audit/judge rows, outside range.
        RequestLog(
            timestamp=window_start + 400,
            request_id="n1",
            endpoint="/v1/chat/completions",
            method="POST",
            log_type="endpoint",
            fallback_count=0,
            model="m1",
            user_id=42,
            status_code=200,
        ),
        RequestLog(
            timestamp=window_start + 500,
            request_id="n2",
            endpoint="/v1/chat/completions",
            method="POST",
            log_type="endpoint",
            fallback_count=None,
            model="m1",
            user_id=42,
            status_code=200,
        ),
        RequestLog(
            timestamp=window_start + 600,
            request_id="a1",
            endpoint="/v1/chat/completions",
            method="POST",
            log_type="audit",
            fallback_count=4,
            model="m1",
            user_id=42,
            status_code=200,
        ),
        RequestLog(
            timestamp=window_start + 700,
            request_id="j1",
            endpoint="/v1/chat/completions",
            method="POST",
            log_type="judge",
            fallback_count=3,
            model="m1",
            user_id=42,
            status_code=200,
        ),
        RequestLog(
            timestamp=window_start - 100,
            request_id="out1",
            endpoint="/v1/chat/completions",
            method="POST",
            log_type="endpoint",
            fallback_count=5,
            model="m1",
            user_id=42,
            status_code=200,
        ),
    ]
    # usage_records has 4 endpoint rows (plus 2 audit rows that must not be counted).
    usage_rows = [
        UsageRecord(
            timestamp=window_start + i * 60,
            model="m2" if i == 3 else "m1",
            provider="p1",
            prompt_tokens=10,
            completion_tokens=5,
            cost_usd=0.1,
            log_type="endpoint",
            status_code=200,
            user_id=42,
        )
        for i in range(4)
    ] + [
        UsageRecord(
            timestamp=window_start + 50,
            model="m1",
            provider="p1",
            prompt_tokens=10,
            completion_tokens=5,
            cost_usd=0.05,
            log_type="audit",
            status_code=200,
            user_id=42,
        )
        for _ in range(2)
    ]
    async with maker() as session:
        session.add_all(log_rows + usage_rows)
        await session.commit()

    params = {
        "start_date": "2026-12-28T00:00:00Z",
        "end_date": "2026-12-28T23:59:59Z",
    }
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/logs/usage-stats", params=params)
        assert resp.status_code == 200
        summary = resp.json()["summary"]
        assert summary["fallback_requests"] == 3
        assert summary["recorded_requests"] == 4
        # request_logs endpoint rows in window = 5 (f1, f2, f3, n1, n2), overriding total.
        assert summary["total_requests"] == 5

        by_model = await client.get("/api/logs/usage-stats", params={**params, "model": "m1"})
        m1_summary = by_model.json()["summary"]
        assert m1_summary["fallback_requests"] == 2
        assert m1_summary["recorded_requests"] == 3
        # request_logs has 4 m1 endpoint rows (f1, f2, n1, n2) vs 3 in usage_records:
        # total_requests must be filtered by model too, not reuse the unfiltered 5.
        assert m1_summary["total_requests"] == 4

    # Non-admin scoping filters fallback counts by user_id.
    monkeypatch.setattr(logs_router, "_get_user_filter", AsyncMock(return_value=42))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        scoped = await client.get("/api/logs/usage-stats", params=params)
        assert scoped.json()["summary"]["fallback_requests"] == 2


@pytest.mark.asyncio
async def test_hourly_spend_only_window_is_not_replaced_by_request_logs(usage_app) -> None:
    app, maker = usage_app
    window_start = _ts("2026-12-28T00:00:00Z")
    async with maker() as session:
        session.add(
            UsageRecord(
                timestamp=window_start + 100,
                model="m1",
                provider="p1",
                cost_usd=2.5,
                log_type="batch",
                status_code=200,
            )
        )
        await session.commit()

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get(
            "/api/logs/usage-stats/hourly",
            params={
                "start_date": "2026-12-28T00:00:00Z",
                "end_date": "2026-12-28T23:59:59Z",
                "log_type": "endpoint,judge,batch",
            },
        )

    assert resp.status_code == 200
    buckets = resp.json()["buckets"]
    assert buckets
    assert sum(bucket["requests"] for bucket in buckets) == 0
    assert sum(bucket["cost"] for bucket in buckets) == pytest.approx(2.5)


@pytest.mark.asyncio
async def test_hourly_falls_back_to_request_logs_when_usage_records_is_empty(usage_app) -> None:
    app, maker = usage_app
    window_start = _ts("2026-12-28T00:00:00Z")
    async with maker() as session:
        session.add(
            RequestLog(
                timestamp=window_start + 100,
                request_id="log-only",
                endpoint="/v1/chat/completions",
                method="POST",
                log_type="endpoint",
                model="m1",
                status_code=200,
            )
        )
        await session.commit()

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get(
            "/api/logs/usage-stats/hourly",
            params={
                "start_date": "2026-12-28T00:00:00Z",
                "end_date": "2026-12-28T23:59:59Z",
            },
        )

    assert resp.status_code == 200
    buckets = resp.json()["buckets"]
    assert sum(bucket["requests"] for bucket in buckets) == 1
    assert sum(bucket["cost"] for bucket in buckets) == 0.0


@pytest.mark.asyncio
async def test_hourly_empty_window_skips_request_log_fallback(usage_app, monkeypatch) -> None:
    app, _maker = usage_app

    async def fail_fallback(_self, **_kwargs):
        raise AssertionError("request_logs fallback must not run for an empty window")

    monkeypatch.setattr(logs_router.LogRepository, "get_hourly_usage", fail_fallback)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get(
            "/api/logs/usage-stats/hourly",
            params={
                "start_date": "2026-12-28T00:00:00Z",
                "end_date": "2026-12-28T23:59:59Z",
            },
        )

    assert resp.status_code == 200
    buckets = resp.json()["buckets"]
    assert buckets
    assert all(bucket["requests"] == 0 and bucket["cost"] == 0.0 for bucket in buckets)
