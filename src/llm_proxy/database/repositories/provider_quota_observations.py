"""Persistence for upstream quota percentage observations."""

from typing import Any

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from llm_proxy.database.repositories.base import BaseRepository
from llm_proxy.database.tables import ProviderQuotaObservation


class ProviderQuotaObservationRepository(BaseRepository):
    """Store and read per-window percentage observations for calibration."""

    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session)

    async def get_latest(
        self, provider_name: str, window_id: str
    ) -> ProviderQuotaObservation | None:
        """The newest observation for one provider window, if any."""
        stmt = (
            select(ProviderQuotaObservation)
            .where(
                ProviderQuotaObservation.provider_name == provider_name,
                ProviderQuotaObservation.window_id == window_id,
            )
            .order_by(ProviderQuotaObservation.observed_at.desc())
            .limit(1)
        )
        result = await self.session.execute(stmt)
        return result.scalars().first()

    async def list_recent(
        self,
        provider_name: str,
        window_id: str,
        *,
        limit: int = 200,
    ) -> list[ProviderQuotaObservation]:
        """Up to ``limit`` recent observations in ascending time order."""
        stmt = (
            select(ProviderQuotaObservation)
            .where(
                ProviderQuotaObservation.provider_name == provider_name,
                ProviderQuotaObservation.window_id == window_id,
            )
            .order_by(ProviderQuotaObservation.observed_at.desc())
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        rows = list(result.scalars().all())
        rows.reverse()
        return rows

    async def insert_observation(
        self,
        provider_name: str,
        window_id: str,
        *,
        observed_at: float,
        used_percent: float,
        resets_at: float | None,
        window_seconds: int | None,
        interval_usage: list[dict[str, Any]],
    ) -> bool:
        """Insert one observation, ignoring an existing duplicate timestamp."""
        values = {
            "provider_name": provider_name,
            "window_id": window_id,
            "observed_at": observed_at,
            "used_percent": used_percent,
            "resets_at": resets_at,
            "window_seconds": window_seconds,
            "interval_usage": interval_usage,
        }
        dialect_name = self.session.bind.dialect.name if self.session.bind else "sqlite"
        if dialect_name == "postgresql":
            stmt = pg_insert(ProviderQuotaObservation).values(values)
            stmt = stmt.on_conflict_do_nothing(
                index_elements=["provider_name", "window_id", "observed_at"]
            )
        else:
            stmt = sqlite_insert(ProviderQuotaObservation).values(values)
            stmt = stmt.on_conflict_do_nothing()
        result = await self.session.execute(stmt)
        return bool(getattr(result, "rowcount", 0))


__all__ = ["ProviderQuotaObservationRepository"]
