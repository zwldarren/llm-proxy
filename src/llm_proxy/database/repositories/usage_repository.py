from collections.abc import Sequence
from typing import Any

from sqlalchemy import case, func, or_, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from llm_proxy.database.repositories.base_usage import BaseUsageRepository
from llm_proxy.database.tables import UsageRecord

#: Log types whose cost is real spend on a key's/user's behalf, so it belongs
#: in a budget window. ``judge`` is the routing judge's own row (ADR-0018),
#: billed to the key like any other call. ``batch`` is the aggregate row a batch
#: job writes at materialization (ADR-0058); it lands after the fact, so it
#: consumes budget from the next request on rather than gating the batch.
#: Request *counts* stay ``endpoint``-only: neither a judge call nor a batch is
#: a request the client made, so counting either would inflate volume.
BILLABLE_SPEND_LOG_TYPES = ("endpoint", "judge", "batch")


class UsageRepository(BaseUsageRepository):
    """CRUD and statistics queries over ``usage_records``, stored separately
    from request logs."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, UsageRecord)

    async def create_usage_bulk(self, values: list[dict[str, Any]]) -> int:
        """Persist multiple usage rows from pre-built INSERT values."""
        if not values:
            return 0

        dialect_name = self.session.bind.dialect.name if self.session.bind else "sqlite"

        # Pass the dicts as executemany parameters instead of
        # ``.values(list_of_dicts)``: a multi-row VALUES clause bakes the row
        # count into the statement's cache key, so every distinct batch size
        # recompiled the full INSERT (a measurable CPU hotspot under load).
        # The single-row form compiles once and is reused for any batch size.
        if dialect_name == "postgresql":
            stmt = pg_insert(UsageRecord)
        else:
            stmt = sqlite_insert(UsageRecord)

        await self.session.execute(stmt, values)
        return len(values)

    async def get_provider_usage_breakdown(
        self,
        provider_name: str,
        *,
        start_ts: float | None = None,
        end_ts: float | None = None,
    ) -> list[dict[str, Any]]:
        """Per-model usage for one provider, separating rows without a stored cost.

        Callers value the unpriced token counts with current model pricing, while
        rows that already carry ``cost_usd`` keep their request-time estimate.
        """
        price_missing = UsageRecord.cost_usd.is_(None)
        token_filters = [
            UsageRecord.provider == provider_name,
            or_(UsageRecord.log_type.is_(None), UsageRecord.log_type.in_(BILLABLE_SPEND_LOG_TYPES)),
        ]
        if start_ts is not None:
            token_filters.append(UsageRecord.timestamp >= start_ts)
        if end_ts is not None:
            token_filters.append(UsageRecord.timestamp <= end_ts)

        def token_sum(column: Any, label: str) -> Any:
            return func.coalesce(
                func.sum(case((price_missing, func.coalesce(column, 0)), else_=0)), 0
            ).label(label)

        request_row = or_(UsageRecord.log_type == "endpoint", UsageRecord.log_type.is_(None))
        stmt = (
            select(
                UsageRecord.model.label("model"),
                func.count().label("rows"),
                func.coalesce(func.sum(case((request_row, 1), else_=0)), 0).label("requests"),
                func.coalesce(func.sum(UsageRecord.prompt_tokens), 0).label("prompt_tokens"),
                func.coalesce(func.sum(UsageRecord.completion_tokens), 0).label(
                    "completion_tokens"
                ),
                func.coalesce(func.sum(UsageRecord.total_tokens), 0).label("total_tokens"),
                func.coalesce(func.sum(UsageRecord.cost_usd), 0.0).label("cost_usd"),
                func.coalesce(func.sum(case((price_missing, 1), else_=0)), 0).label(
                    "unpriced_requests"
                ),
                token_sum(UsageRecord.prompt_tokens, "unpriced_prompt_tokens"),
                token_sum(UsageRecord.completion_tokens, "unpriced_completion_tokens"),
                token_sum(UsageRecord.total_tokens, "unpriced_total_tokens"),
                token_sum(
                    UsageRecord.cache_creation_input_tokens, "unpriced_cache_creation_tokens"
                ),
                token_sum(UsageRecord.cache_read_input_tokens, "unpriced_cache_read_tokens"),
                token_sum(UsageRecord.cached_prompt_tokens, "unpriced_cached_prompt_tokens"),
                token_sum(UsageRecord.audio_input_tokens, "unpriced_audio_input_tokens"),
                token_sum(UsageRecord.audio_output_tokens, "unpriced_audio_output_tokens"),
            )
            .where(*token_filters)
            .group_by(UsageRecord.model)
            .order_by(UsageRecord.model)
        )
        result = await self.session.execute(stmt)
        rows: list[dict[str, Any]] = []
        for row in result.all():
            columns = row._mapping
            rows.append(
                {
                    "model": columns["model"],
                    "rows": int(columns["rows"] or 0),
                    "requests": int(columns["requests"] or 0),
                    "prompt_tokens": int(columns["prompt_tokens"] or 0),
                    "completion_tokens": int(columns["completion_tokens"] or 0),
                    "total_tokens": int(columns["total_tokens"] or 0),
                    "cost_usd": float(columns["cost_usd"] or 0.0),
                    "unpriced_requests": int(columns["unpriced_requests"] or 0),
                    "unpriced_prompt_tokens": int(columns["unpriced_prompt_tokens"] or 0),
                    "unpriced_completion_tokens": int(columns["unpriced_completion_tokens"] or 0),
                    "unpriced_total_tokens": int(columns["unpriced_total_tokens"] or 0),
                    "unpriced_cache_creation_tokens": int(
                        columns["unpriced_cache_creation_tokens"] or 0
                    ),
                    "unpriced_cache_read_tokens": int(columns["unpriced_cache_read_tokens"] or 0),
                    "unpriced_cached_prompt_tokens": int(
                        columns["unpriced_cached_prompt_tokens"] or 0
                    ),
                    "unpriced_audio_input_tokens": int(columns["unpriced_audio_input_tokens"] or 0),
                    "unpriced_audio_output_tokens": int(
                        columns["unpriced_audio_output_tokens"] or 0
                    ),
                }
            )
        return rows

    async def delete_old_usage(self, *, older_than_ts: float) -> int:
        """Delete usage records older than the given timestamp; returns rowcount.

        Runs in bounded batches (see ``_delete_in_batches``): ``usage_records``
        is the larger of the two writers, so one unbounded sweep would hold the
        write lock for the whole backlog.
        """
        return await self._delete_in_batches([UsageRecord.timestamp < older_than_ts])

    async def get_usage_stats(
        self,
        *,
        start_ts: float | None = None,
        end_ts: float | None = None,
        log_type: str | Sequence[str] | None = "endpoint",
        include_ttft: bool = True,
        user_id: int | None = None,
        api_key_name: str | None = None,
        model: str | None = None,
        tz_offset_minutes: int = 0,
    ) -> dict[str, float | int | None]:
        return await super().get_usage_stats(
            start_ts=start_ts,
            end_ts=end_ts,
            log_type=log_type,
            include_ttft=include_ttft,
            user_id=user_id,
            api_key_name=api_key_name,
            model=model,
            tz_offset_minutes=tz_offset_minutes,
        )

    async def get_usage_by_provider(
        self,
        *,
        start_ts: float | None = None,
        end_ts: float | None = None,
        log_type: str | Sequence[str] | None = "endpoint",
        include_ttft: bool = True,
        user_id: int | None = None,
        api_key_name: str | None = None,
        model: str | None = None,
    ) -> list[dict[str, Any]]:
        return await super().get_usage_by_provider(
            start_ts=start_ts,
            end_ts=end_ts,
            log_type=log_type,
            include_ttft=include_ttft,
            user_id=user_id,
            api_key_name=api_key_name,
            model=model,
        )

    async def get_usage_by_model(
        self,
        *,
        start_ts: float | None = None,
        end_ts: float | None = None,
        log_type: str | Sequence[str] | None = "endpoint",
        include_ttft: bool = True,
        user_id: int | None = None,
        api_key_name: str | None = None,
        model: str | None = None,
    ) -> list[dict[str, Any]]:
        return await super().get_usage_by_model(
            start_ts=start_ts,
            end_ts=end_ts,
            log_type=log_type,
            include_ttft=include_ttft,
            user_id=user_id,
            api_key_name=api_key_name,
            model=model,
        )

    async def get_daily_usage(
        self,
        *,
        start_ts: float | None = None,
        end_ts: float | None = None,
        log_type: str | Sequence[str] | None = "endpoint",
        user_id: int | None = None,
        api_key_name: str | None = None,
        model: str | None = None,
        tz_offset_minutes: int = 0,
    ) -> list[dict[str, Any]]:
        return await super().get_daily_usage(
            start_ts=start_ts,
            end_ts=end_ts,
            log_type=log_type,
            user_id=user_id,
            api_key_name=api_key_name,
            model=model,
            tz_offset_minutes=tz_offset_minutes,
        )

    async def get_hourly_usage(
        self,
        *,
        start_ts: float | None = None,
        end_ts: float | None = None,
        log_type: str | Sequence[str] | None = "endpoint",
        user_id: int | None = None,
        api_key_name: str | None = None,
        model: str | None = None,
        tz_offset_minutes: int = 0,
    ) -> list[dict[str, Any]]:
        return await super().get_hourly_usage(
            start_ts=start_ts,
            end_ts=end_ts,
            log_type=log_type,
            user_id=user_id,
            api_key_name=api_key_name,
            model=model,
            tz_offset_minutes=tz_offset_minutes,
        )

    async def get_spend_by_api_key(
        self,
        *,
        user_id: int | None = None,
        start_ts: float | None = None,
        end_ts: float | None = None,
    ) -> list[dict[str, Any]]:
        """Spend and request counts grouped by API key name (named keys only).

        ``cost`` sums endpoint and judge spend (both are real spend on the key's
        behalf); ``requests`` counts endpoint rows only, since a judge call is
        not a client request. ``user_id`` scopes the result to one owner's keys.
        """
        from sqlalchemy import case, func, select

        filters = [
            self.model.log_type.in_(BILLABLE_SPEND_LOG_TYPES),
            self.model.api_key_name.isnot(None),
        ]
        if user_id is not None:
            filters.append(self.model.user_id == user_id)
        if start_ts is not None:
            filters.append(self.model.timestamp >= start_ts)
        if end_ts is not None:
            filters.append(self.model.timestamp <= end_ts)

        stmt = (
            select(
                self.model.api_key_name,
                func.coalesce(
                    func.sum(
                        case((self.model.log_type == "endpoint", 1), else_=0),
                    ),
                    0,
                ).label("requests"),
                func.coalesce(func.sum(self.model.cost_usd), 0.0).label("cost"),
            )
            .where(*filters)
            .group_by(self.model.api_key_name)
        )
        result = await self.session.execute(stmt)
        return [
            {"api_key_name": row[0], "requests": int(row[1]), "cost": float(row[2] or 0.0)}
            for row in result.all()
        ]

    async def get_key_spend_since(
        self, api_key_name: str, since_ts: float, *, user_id: int | None = None
    ) -> float:
        """Total billable spend (USD) for one key at or after ``since_ts``, for
        budget enforcement. Judge rows count: a judge call is spend the key
        caused, so a budget must see it. Returns 0.0 with no recorded usage;
        ``user_id`` scopes recycled key names to their current owner.
        """
        from sqlalchemy import func, select

        stmt = select(func.coalesce(func.sum(self.model.cost_usd), 0.0)).where(
            self.model.api_key_name == api_key_name,
            self.model.log_type.in_(BILLABLE_SPEND_LOG_TYPES),
            self.model.timestamp >= since_ts,
        )
        if user_id is not None:
            stmt = stmt.where(self.model.user_id == user_id)
        result = await self.session.execute(stmt)
        return float(result.scalar_one() or 0.0)

    async def get_spend_since_by_api_key(
        self, windows: dict[str, float], *, user_id: int | None = None
    ) -> dict[str, float]:
        """Per-key billable spend (USD) at or after each key's own window start.

        ``windows`` maps API key name -> window start; all keys are summarized
        in a single grouped query (see :data:`BILLABLE_SPEND_LOG_TYPES`). Keys
        with no usage at or after the earliest window start are absent; callers
        should default missing keys to 0.0.
        """
        if not windows:
            return {}
        from sqlalchemy import case, func, select

        window_start = case(
            *((self.model.api_key_name == name, start) for name, start in windows.items()),
        )
        in_window_spend = case(
            (self.model.timestamp >= window_start, self.model.cost_usd),
            else_=0.0,
        )
        stmt = (
            select(
                self.model.api_key_name,
                func.coalesce(func.sum(in_window_spend), 0.0).label("cost"),
            )
            .where(
                self.model.log_type.in_(BILLABLE_SPEND_LOG_TYPES),
                self.model.api_key_name.in_(list(windows)),
                # Cheap pre-filter: only rows new enough to fall into at least
                # one key's window need the per-key CASE evaluation.
                self.model.timestamp >= min(windows.values()),
            )
            .group_by(self.model.api_key_name)
        )
        if user_id is not None:
            stmt = stmt.where(self.model.user_id == user_id)
        result = await self.session.execute(stmt)
        return {str(row[0]): float(row[1] or 0.0) for row in result.all()}

    async def get_user_spend_since(self, user_id: int, since_ts: float) -> float:
        """Total billable spend (USD) for one user at or after ``since_ts``, for
        user-level budget enforcement; aggregates across all of the user's API
        keys, endpoint and judge rows alike (a judge call is spend the user's
        request caused).
        """
        from sqlalchemy import func, select

        stmt = select(func.coalesce(func.sum(self.model.cost_usd), 0.0)).where(
            self.model.user_id == user_id,
            self.model.log_type.in_(BILLABLE_SPEND_LOG_TYPES),
            self.model.timestamp >= since_ts,
        )
        result = await self.session.execute(stmt)
        return float(result.scalar_one() or 0.0)

    async def get_spend_since_by_user(self, windows: dict[int, float]) -> dict[int, float]:
        """Per-user billable spend (USD) at or after each user's own window start.

        ``windows`` maps user id -> window start; all users are summarized in a
        single grouped query. Users with no usage at or after the earliest
        window start are absent; callers should default missing users to 0.0.
        """
        if not windows:
            return {}
        from sqlalchemy import case, func, select

        window_start = case(
            *((self.model.user_id == user_id, start) for user_id, start in windows.items()),
        )
        in_window_spend = case(
            (self.model.timestamp >= window_start, self.model.cost_usd),
            else_=0.0,
        )
        stmt = (
            select(
                self.model.user_id,
                func.coalesce(func.sum(in_window_spend), 0.0).label("cost"),
            )
            .where(
                self.model.log_type.in_(BILLABLE_SPEND_LOG_TYPES),
                self.model.user_id.in_(list(windows)),
                # Cheap pre-filter: only rows new enough to fall into at least
                # one user's window need the per-user CASE evaluation.
                self.model.timestamp >= min(windows.values()),
            )
            .group_by(self.model.user_id)
        )
        result = await self.session.execute(stmt)
        return {int(row[0]): float(row[1] or 0.0) for row in result.all()}
