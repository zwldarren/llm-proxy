"""Per-key spend summary computes all-time and window spend in one grouped query."""

from collections.abc import AsyncIterator

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from llm_proxy.database.repositories.usage_repository import UsageRepository
from llm_proxy.database.tables import UsageRecord


@pytest.fixture
async def session(tmp_path) -> AsyncIterator[AsyncSession]:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/spend.db")
    async with engine.begin() as conn:
        await conn.run_sync(UsageRecord.__table__.create)
    maker = async_sessionmaker(engine, expire_on_commit=False)
    async with maker() as session:
        yield session
    await engine.dispose()


async def _seed(session: AsyncSession) -> None:
    session.add_all(
        [
            UsageRecord(
                timestamp=50.0,
                api_key_name="k1",
                log_type="endpoint",
                cost_usd=1.0,
                user_id=7,
            ),
            UsageRecord(
                timestamp=150.0,
                api_key_name="k1",
                log_type="endpoint",
                cost_usd=2.0,
                user_id=7,
            ),
            UsageRecord(
                timestamp=250.0,
                api_key_name="k1",
                log_type="judge",
                cost_usd=0.5,
                user_id=7,
            ),
            UsageRecord(
                timestamp=50.0,
                api_key_name="k2",
                log_type="batch",
                cost_usd=3.0,
                user_id=7,
            ),
            UsageRecord(
                timestamp=250.0,
                api_key_name="k2",
                log_type="endpoint",
                cost_usd=4.0,
                user_id=7,
            ),
            UsageRecord(
                timestamp=150.0,
                api_key_name="k3",
                log_type="endpoint",
                cost_usd=5.0,
                user_id=7,
            ),
            UsageRecord(
                timestamp=250.0,
                api_key_name="k1",
                log_type="endpoint",
                cost_usd=9.0,
                user_id=8,
            ),
        ]
    )
    await session.commit()


@pytest.mark.asyncio
async def test_period_windows_are_computed_in_the_same_grouped_query(session):
    await _seed(session)
    rows = await UsageRepository(session).get_spend_by_api_key(
        user_id=7,
        period_windows={"k1": 100.0, "k2": 200.0},
    )

    by_name = {row["api_key_name"]: row for row in rows}
    assert set(by_name) == {"k1", "k2", "k3"}
    assert by_name["k1"] == {
        "api_key_name": "k1",
        "requests": 2,
        "cost": 3.5,
        "period_cost": 2.5,
    }
    assert by_name["k2"] == {
        "api_key_name": "k2",
        "requests": 1,
        "cost": 7.0,
        "period_cost": 4.0,
    }
    # A key outside period_windows still reports totals and a zero window spend.
    assert by_name["k3"] == {
        "api_key_name": "k3",
        "requests": 1,
        "cost": 5.0,
        "period_cost": 0.0,
    }


@pytest.mark.asyncio
async def test_spend_summary_omits_period_cost_without_windows(session):
    await _seed(session)
    rows = await UsageRepository(session).get_spend_by_api_key(user_id=7)

    assert rows
    assert all("period_cost" not in row for row in rows)
