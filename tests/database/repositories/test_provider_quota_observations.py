"""Tests for provider quota observation persistence."""

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from llm_proxy.database.base import Base
from llm_proxy.database.repositories.provider_quota_observations import (
    ProviderQuotaObservationRepository,
)


@pytest.mark.asyncio
async def test_insert_deduplicates_and_lists_reactively():
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    try:
        async with session_factory() as session:
            repo = ProviderQuotaObservationRepository(session)
            assert (
                await repo.insert_observation(
                    "p",
                    "five_hour",
                    observed_at=100.0,
                    used_percent=10.0,
                    resets_at=500.0,
                    window_seconds=18000,
                    interval_usage=[],
                )
                is True
            )
            assert (
                await repo.insert_observation(
                    "p",
                    "five_hour",
                    observed_at=100.0,
                    used_percent=99.0,
                    resets_at=500.0,
                    window_seconds=18000,
                    interval_usage=[],
                )
                is False
            )
            assert (
                await repo.insert_observation(
                    "p",
                    "five_hour",
                    observed_at=200.0,
                    used_percent=20.0,
                    resets_at=500.0,
                    window_seconds=18000,
                    interval_usage=[
                        {"model": "m", "requests": 1, "total_tokens": 10, "cost_usd": 0.5}
                    ],
                )
                is True
            )
            latest = await repo.get_latest("p", "five_hour")
            assert latest is not None
            assert latest.observed_at == 200.0
            assert latest.used_percent == 20.0
            rows = await repo.list_recent("p", "five_hour")
            assert [row.observed_at for row in rows] == [100.0, 200.0]
            assert rows[0].used_percent == 10.0
            assert rows[1].interval_usage[0]["model"] == "m"
    finally:
        await engine.dispose()
