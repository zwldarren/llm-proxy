from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import Date, and_, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql import case

from llm_proxy.database import is_sqlite
from llm_proxy.database.repositories.base import BaseRepository

#: HTTP status the proxy logs when the client disconnects before a response
#: completes. It is counted as a request but not as a failure.
CANCELLED_STATUS_CODE = 499


class BaseUsageRepository(BaseRepository):
    """Shared usage query logic for LogRepository and UsageRepository, parameterized
    by ``model_class``, which must expose the timestamp/provider/model/log_type,
    token/cost/cache, response_time_ms and status_code columns used below
    (``ttft_ms`` only with ``include_ttft=True``).
    """

    # Zero-filling only helps chart-scale windows. A wider range returns its
    # sparse buckets instead of allocating thousands of synthetic rows.
    _MAX_FILL_BUCKETS = 24 * 62

    def __init__(self, session: AsyncSession, model_class: Any):
        super().__init__(session)
        self.model = model_class

    #: Rows removed per statement by :meth:`_delete_in_batches`. Rows here carry
    #: request/response bodies, so this bounds both the freed-page volume a
    #: single transaction has to journal (SQLite WAL) and the time the write
    #: lock is held on a store that has grown to many GB.
    DELETE_BATCH_SIZE = 2000

    #: The log type a row must carry to count as a *request*. See
    #: :meth:`_requests_aggregate`.
    REQUEST_LOG_TYPE = "endpoint"

    #: Spend-bearing kinds that are never requests: a judge row is a routing
    #: decision and a batch row is one aggregate standing for many requests.
    NON_REQUEST_LOG_TYPES: frozenset[str] = frozenset({"judge", "batch"})

    async def _delete_in_batches(self, conditions: list[Any]) -> int:
        """Thin delegation to the shared batch deleter; smaller batches here because
        these rows carry request/response bodies."""
        return await super().delete_in_batches(self.model, conditions, size=self.DELETE_BATCH_SIZE)

    def _build_time_filters(
        self,
        *,
        start_ts: float | None,
        end_ts: float | None,
        log_type: str | Sequence[str] | None,
        user_id: int | None = None,
        api_key_name: str | None = None,
        model: str | None = None,
    ) -> list[Any]:
        """``log_type`` accepts a sequence so one view can aggregate several row
        kinds without pretending they are the same (e.g. a key's spend spans
        ``endpoint`` and ``judge`` records).
        """
        filters: list[Any] = []
        if start_ts is not None:
            filters.append(self.model.timestamp >= start_ts)
        if end_ts is not None:
            filters.append(self.model.timestamp <= end_ts)
        if isinstance(log_type, str):
            filters.append(self.model.log_type == log_type)
        elif log_type is not None:
            # An empty sequence means "no log type filter", the same as ``None``.
            # ``in_(())`` compiles to an always-false predicate, which would
            # silently return no rows instead.
            log_types = tuple(log_type)
            if log_types:
                filters.append(self.model.log_type.in_(log_types))
        if user_id is not None:
            filters.append(self.model.user_id == user_id)
        if api_key_name is not None:
            filters.append(self.model.api_key_name == api_key_name)
        if model is not None:
            filters.append(self.model.model == model)
        return filters

    def _counts_only_endpoint_rows(self, log_type: str | Sequence[str] | None) -> bool:
        """Whether request counts must include only ``endpoint`` rows.

        Spend views (``endpoint``, ``judge``, ``batch``) and single non-request
        kinds do: those rows carry cost without being client-requested work.
        """
        if isinstance(log_type, str):
            return log_type in self.NON_REQUEST_LOG_TYPES
        return log_type is not None and bool(log_type)

    def _requests_aggregate(self, log_type: str | Sequence[str] | None) -> Any:
        """The ``requests`` aggregate for the query's log-type filter.

        A homogeneous view counts its rows; a spend view or non-request-only
        view counts only ``endpoint`` rows, since the others carry cost without
        being client-requested work (ADR-0018, ADR-0058).
        """
        if not self._counts_only_endpoint_rows(log_type):
            return func.count()
        return func.coalesce(
            func.sum(
                case(
                    (self.model.log_type == self.REQUEST_LOG_TYPE, 1),
                    else_=0,
                )
            ),
            0,
        )

    def _request_row_conditions(self, log_type: str | Sequence[str] | None) -> list[Any]:
        """Conditions that narrow a status aggregate the way request counts are."""
        if self._counts_only_endpoint_rows(log_type):
            return [self.model.log_type == self.REQUEST_LOG_TYPE]
        return []

    def _success_aggregate(self, log_type: str | Sequence[str] | None) -> Any:
        """The ``success_count`` aggregate, narrowed the same way requests are."""
        conditions: list[Any] = [
            self.model.status_code >= 200,
            self.model.status_code < 300,
            *self._request_row_conditions(log_type),
        ]
        return func.coalesce(func.sum(case((and_(*conditions), 1), else_=0)), 0)

    def _cancelled_aggregate(self, log_type: str | Sequence[str] | None) -> Any:
        """The ``cancelled_count`` aggregate: client disconnects (499), narrowed
        the same way requests are so they stay in the same denominator family."""
        conditions: list[Any] = [
            self.model.status_code == CANCELLED_STATUS_CODE,
            *self._request_row_conditions(log_type),
        ]
        return func.coalesce(func.sum(case((and_(*conditions), 1), else_=0)), 0)

    def _usage_aggregates(self, log_type: str | Sequence[str] | None = "endpoint") -> list[Any]:
        """Per-group aggregates shared by every grouped usage query; ``log_type``
        filters through :meth:`_requests_aggregate` because the count depends on it.
        """
        aggregates = {
            "requests": self._requests_aggregate(log_type),
            "cost": func.coalesce(func.sum(self.model.cost_usd), 0.0),
            "input_tokens": func.coalesce(func.sum(self.model.prompt_tokens), 0),
            "output_tokens": func.coalesce(func.sum(self.model.completion_tokens), 0),
            "cache_creation_tokens": func.coalesce(
                func.sum(self.model.cache_creation_input_tokens), 0
            ),
            "cache_read_tokens": func.coalesce(func.sum(self.model.cache_read_input_tokens), 0),
            "cached_prompt_tokens": func.coalesce(func.sum(self.model.cached_prompt_tokens), 0),
        }
        return [aggregate.label(label) for label, aggregate in aggregates.items()]

    @staticmethod
    def _usage_row(row: Any, *, key_name: str) -> dict[str, Any]:
        """Map one aggregate row onto a usage dict by column label, so the mapper
        stays independent of the order columns are selected in."""
        columns = row._mapping
        return {
            key_name: str(columns[key_name]),
            "requests": columns["requests"],
            "cost": float(columns["cost"] or 0.0),
            "input_tokens": int(columns["input_tokens"] or 0),
            "output_tokens": int(columns["output_tokens"] or 0),
            "cache_creation_tokens": int(columns["cache_creation_tokens"] or 0),
            "cache_read_tokens": int(columns["cache_read_tokens"] or 0),
            "cached_prompt_tokens": int(columns["cached_prompt_tokens"] or 0),
        }

    _METRIC_INT_FIELDS = (
        "requests",
        "input_tokens",
        "output_tokens",
        "cache_creation_tokens",
        "cache_read_tokens",
        "cached_prompt_tokens",
    )

    @classmethod
    def _extract_usage_metrics(cls, columns: Any) -> dict[str, int | float]:
        metrics: dict[str, int | float] = {
            field: int(columns[field] or 0) for field in cls._METRIC_INT_FIELDS
        }
        metrics["cost"] = float(columns["cost"] or 0.0)
        return metrics

    @staticmethod
    def _add_usage_metrics(target: dict[str, Any], metrics: dict[str, int | float]) -> None:
        for field, value in metrics.items():
            target[field] += value

    @staticmethod
    def _empty_usage_row(key_name: str, key: str) -> dict[str, Any]:
        """A zeroed row for a bucket with no usage, so charts get a full axis."""
        return {
            key_name: key,
            "requests": 0,
            "cost": 0.0,
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_creation_tokens": 0,
            "cache_read_tokens": 0,
            "cached_prompt_tokens": 0,
        }

    async def _aggregate_by_bucket_and_model(
        self,
        bucket_expr: Any,
        key_name: str,
        filters: list[Any],
        log_type: str | Sequence[str] | None = "endpoint",
    ) -> dict[str, dict[str, Any]]:
        """Aggregate bucket totals and per-model breakdowns in one grouped query.

        Grouping by ``(bucket, model)`` without filtering out ``model IS NULL``
        preserves rows without a model in the bucket total while keeping them
        out of ``by_model``, avoiding a second full scan of the window.
        """
        stmt = select(
            bucket_expr.label(key_name),
            self.model.model.label("model"),
            *self._usage_aggregates(log_type),
        )
        if filters:
            stmt = stmt.where(*filters)
        stmt = stmt.group_by(key_name, "model").order_by(key_name, "model")

        results = await self.session.execute(stmt)
        data: dict[str, dict[str, Any]] = {}
        for row in results.all():
            columns = row._mapping
            bucket_key = str(columns[key_name])
            bucket = data.get(bucket_key)
            if bucket is None:
                bucket = self._empty_usage_row(key_name, bucket_key)
                bucket["by_model"] = []
                data[bucket_key] = bucket

            metrics = self._extract_usage_metrics(columns)
            self._add_usage_metrics(bucket, metrics)

            raw_model = columns["model"]
            model_name = str(raw_model) if raw_model is not None else ""
            if model_name:
                bucket["by_model"].append({"model": model_name, **metrics})
        return data

    def _day_bucket_expr(self, tz_offset_minutes: int = 0) -> Any:
        """The day bucket (``YYYY-MM-DD``) of a usage row in the given zone.

        Shifting the epoch before rendering in UTC keeps the bucket independent
        of both the server zone and the connection TimeZone. Offset 0 is UTC.
        """
        offset_seconds = tz_offset_minutes * 60
        if is_sqlite():
            ts = self.model.timestamp + offset_seconds if offset_seconds else self.model.timestamp
            return func.date(ts, "unixepoch")
        ts = self.model.timestamp + offset_seconds if offset_seconds else self.model.timestamp
        return func.date_trunc("day", func.timezone("UTC", func.to_timestamp(ts))).cast(Date)

    def _hour_bucket_expr(self, tz_offset_minutes: int = 0) -> Any:
        """The hour bucket (``YYYY-MM-DD HH:00``) of a usage row in the given zone."""
        offset_seconds = tz_offset_minutes * 60
        ts = self.model.timestamp + offset_seconds if offset_seconds else self.model.timestamp
        if is_sqlite():
            return func.strftime("%Y-%m-%d %H:00", ts, "unixepoch")
        return func.to_char(
            func.date_trunc(
                "hour",
                func.timezone("UTC", func.to_timestamp(ts)),
            ),
            "YYYY-MM-DD HH24:00",
        )

    @staticmethod
    def _fill_gaps(
        data: dict[str, dict[str, Any]],
        *,
        key_name: str,
        start_ts: float,
        end_ts: float,
        step: timedelta,
        key_format: str,
        tz_offset_minutes: int = 0,
    ) -> None:
        """Zero-fill every empty `step` between start_ts and end_ts.

        Keys are rendered at ``ts + tz_offset_minutes * 60`` in UTC so they
        match the shifted bucket expressions.
        """
        offset_seconds = tz_offset_minutes * 60
        current = datetime.fromtimestamp(start_ts + offset_seconds, tz=UTC).replace(
            minute=0, second=0, microsecond=0
        )
        last = datetime.fromtimestamp(end_ts + offset_seconds, tz=UTC).replace(
            minute=0, second=0, microsecond=0
        )
        if (last - current) / step >= BaseUsageRepository._MAX_FILL_BUCKETS:
            return

        while current <= last:
            key = current.strftime(key_format)
            if key not in data:
                data[key] = BaseUsageRepository._empty_usage_row(key_name, key)
            current += step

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
        """Aggregated usage statistics.

        ``total_requests``/``success_rate`` count only ``endpoint`` rows when the
        filter spans several row kinds: judge calls and batch aggregates carry
        cost but are not requests (ADR-0018, ADR-0058).

        ``cancelled_requests`` are the 499 rows among those requests. They stay
        in ``total_requests`` but are excluded from the success-rate denominator,
        so ``success_rate`` is ``None`` when no non-cancelled request remains.
        """
        filters = self._build_time_filters(
            start_ts=start_ts,
            end_ts=end_ts,
            log_type=log_type,
            user_id=user_id,
            api_key_name=api_key_name,
            model=model,
        )

        select_columns = [
            self._requests_aggregate(log_type).label("total_requests"),
            func.coalesce(func.sum(self.model.cost_usd), 0.0).label("total_cost"),
            func.coalesce(func.sum(self.model.prompt_tokens), 0).label("total_input_tokens"),
            func.coalesce(func.sum(self.model.completion_tokens), 0).label("total_output_tokens"),
            func.coalesce(func.avg(self.model.response_time_ms), 0.0).label("avg_response_time_ms"),
            self._success_aggregate(log_type).label("success_count"),
            self._cancelled_aggregate(log_type).label("cancelled_count"),
            func.coalesce(func.sum(self.model.cache_creation_input_tokens), 0).label(
                "total_cache_creation_tokens"
            ),
            func.coalesce(func.sum(self.model.cache_read_input_tokens), 0).label(
                "total_cache_read_tokens"
            ),
            func.coalesce(func.sum(self.model.cached_prompt_tokens), 0).label(
                "total_cached_prompt_tokens"
            ),
            func.coalesce(func.sum(self.model.cache_savings_usd), 0.0).label("cache_savings_usd"),
            func.coalesce(
                func.avg(
                    case(
                        (
                            and_(
                                self.model.response_time_ms > 0,
                                self.model.completion_tokens > 0,
                            ),
                            self.model.completion_tokens / (self.model.response_time_ms / 1000.0),
                        ),
                        else_=None,
                    )
                ),
                0.0,
            ).label("avg_tokens_per_second"),
        ]

        if include_ttft and hasattr(self.model, "ttft_ms"):
            select_columns.extend(
                [
                    func.coalesce(func.sum(self.model.ttft_ms), 0).label("total_ttft_ms"),
                    func.coalesce(
                        func.sum(
                            case(
                                (self.model.ttft_ms.isnot(None), 1),
                                else_=0,
                            )
                        ),
                        0,
                    ).label("ttft_count"),
                ]
            )

        base_query = select(*select_columns).select_from(self.model)

        if filters:
            base_query = base_query.where(*filters)

        result = await self.session.execute(base_query)
        row = result.one()

        total_requests = int(row.total_requests)
        total_cost = float(row.total_cost)
        total_input_tokens = int(row.total_input_tokens)
        total_output_tokens = int(row.total_output_tokens)
        avg_response_time_ms = float(row.avg_response_time_ms)
        success_count = int(row.success_count)
        cancelled_requests = int(row.cancelled_count)
        completed_requests = total_requests - cancelled_requests
        success_rate = (
            (success_count / completed_requests * 100) if completed_requests > 0 else None
        )
        total_cache_creation_tokens = int(row.total_cache_creation_tokens)
        total_cache_read_tokens = int(row.total_cache_read_tokens)
        total_cached_prompt_tokens = int(row.total_cached_prompt_tokens)
        cache_savings_usd = float(row.cache_savings_usd)
        avg_tokens_per_second = float(row.avg_tokens_per_second)

        response: dict[str, float | int | None] = {
            "total_cost": total_cost,
            "total_requests": total_requests,
            "cancelled_requests": cancelled_requests,
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
            "avg_response_time_ms": avg_response_time_ms,
            "success_rate": success_rate,
            "total_cache_creation_tokens": total_cache_creation_tokens,
            "total_cache_read_tokens": total_cache_read_tokens,
            "total_cached_prompt_tokens": total_cached_prompt_tokens,
            "cache_savings_usd": cache_savings_usd,
            "avg_tokens_per_second": avg_tokens_per_second,
        }

        if include_ttft and hasattr(self.model, "ttft_ms"):
            total_ttft_ms = int(row.total_ttft_ms)
            ttft_count = int(row.ttft_count)
            avg_ttft_ms = (total_ttft_ms / ttft_count) if ttft_count > 0 else 0.0
            response["avg_ttft_ms"] = avg_ttft_ms

        return response

    async def get_usage_by_provider(
        self,
        *,
        start_ts: float | None = None,
        end_ts: float | None = None,
        log_type: str | Sequence[str] | None = "endpoint",
        include_ttft: bool = False,
        user_id: int | None = None,
        api_key_name: str | None = None,
        model: str | None = None,
    ) -> list[dict[str, Any]]:
        filters = self._build_time_filters(
            start_ts=start_ts,
            end_ts=end_ts,
            log_type=log_type,
            user_id=user_id,
            api_key_name=api_key_name,
            model=model,
        )

        select_columns: list[Any] = [self.model.provider, *self._usage_aggregates(log_type)]

        if include_ttft and hasattr(self.model, "ttft_ms"):
            select_columns.append(
                func.coalesce(func.avg(self.model.ttft_ms), 0.0).label("avg_ttft_ms")
            )

        stmt = select(*select_columns).where(self.model.provider.isnot(None))
        if filters:
            stmt = stmt.where(*filters)
        stmt = stmt.group_by(self.model.provider).order_by(func.count().desc())

        results = await self.session.execute(stmt)
        rows = results.all()

        response = []
        for row in rows:
            item = self._usage_row(row, key_name="provider")
            if include_ttft and hasattr(self.model, "ttft_ms"):
                item["avg_ttft_ms"] = float(row._mapping["avg_ttft_ms"] or 0.0)
            response.append(item)

        return response

    async def get_usage_by_model(
        self,
        *,
        start_ts: float | None = None,
        end_ts: float | None = None,
        log_type: str | Sequence[str] | None = "endpoint",
        include_ttft: bool = False,
        user_id: int | None = None,
        api_key_name: str | None = None,
        model: str | None = None,
    ) -> list[dict[str, Any]]:

        filters = self._build_time_filters(
            start_ts=start_ts,
            end_ts=end_ts,
            log_type=log_type,
            user_id=user_id,
            api_key_name=api_key_name,
            model=model,
        )

        select_columns: list[Any] = [
            self.model.model,
            self.model.provider,
            *self._usage_aggregates(log_type),
        ]

        if include_ttft and hasattr(self.model, "ttft_ms"):
            select_columns.append(
                func.coalesce(func.avg(self.model.ttft_ms), 0.0).label("avg_ttft_ms")
            )

        stmt = select(*select_columns).where(
            self.model.model.isnot(None), self.model.provider.isnot(None)
        )
        if filters:
            stmt = stmt.where(*filters)
        stmt = stmt.group_by(self.model.model, self.model.provider).order_by(func.count().desc())

        results = await self.session.execute(stmt)
        rows = results.all()

        response = []
        for row in rows:
            item = self._usage_row(row, key_name="model")
            item["provider"] = row._mapping["provider"]
            if include_ttft and hasattr(self.model, "ttft_ms"):
                item["avg_ttft_ms"] = float(row._mapping["avg_ttft_ms"] or 0.0)
            response.append(item)

        return response

    async def get_usage_by_provider_and_model(
        self,
        *,
        start_ts: float | None = None,
        end_ts: float | None = None,
        log_type: str | Sequence[str] | None = "endpoint",
        user_id: int | None = None,
        api_key_name: str | None = None,
        model: str | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Compute both by-provider and by-model breakdowns in one grouped scan."""
        filters = self._build_time_filters(
            start_ts=start_ts,
            end_ts=end_ts,
            log_type=log_type,
            user_id=user_id,
            api_key_name=api_key_name,
            model=model,
        )

        stmt = (
            select(
                self.model.provider.label("provider"),
                self.model.model.label("model"),
                func.count().label("_row_count"),
                *self._usage_aggregates(log_type),
            )
            .where(self.model.provider.isnot(None))
            .group_by(self.model.provider, self.model.model)
            .order_by(func.count().desc())
        )
        if filters:
            stmt = stmt.where(*filters)

        results = await self.session.execute(stmt)
        by_provider_map: dict[str, dict[str, Any]] = {}
        provider_row_counts: dict[str, int] = {}
        by_model: list[dict[str, Any]] = []

        for row in results.all():
            columns = row._mapping
            provider_name = str(columns["provider"])
            row_count = int(columns["_row_count"] or 0)
            metrics = self._extract_usage_metrics(columns)

            provider_entry = by_provider_map.get(provider_name)
            if provider_entry is None:
                provider_entry = self._empty_usage_row("provider", provider_name)
                by_provider_map[provider_name] = provider_entry
                provider_row_counts[provider_name] = 0
            provider_row_counts[provider_name] += row_count
            self._add_usage_metrics(provider_entry, metrics)

            raw_model = columns["model"]
            if raw_model is not None:
                by_model.append({"model": str(raw_model), "provider": provider_name, **metrics})

        by_provider = sorted(
            by_provider_map.values(),
            key=lambda item: provider_row_counts[item["provider"]],
            reverse=True,
        )
        return by_provider, by_model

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

        filters = self._build_time_filters(
            start_ts=start_ts,
            end_ts=end_ts,
            log_type=log_type,
            user_id=user_id,
            api_key_name=api_key_name,
            model=model,
        )

        date_func = self._day_bucket_expr(tz_offset_minutes)
        data_by_date = await self._aggregate_by_bucket_and_model(
            date_func, "date", filters, log_type
        )

        has_range = start_ts is not None and end_ts is not None
        if has_range:
            self._fill_gaps(
                data_by_date,
                key_name="date",
                start_ts=start_ts,
                end_ts=end_ts,
                step=timedelta(days=1),
                key_format="%Y-%m-%d",
                tz_offset_minutes=tz_offset_minutes,
            )

        for day in data_by_date.values():
            day.setdefault("by_model", [])

        if has_range:
            return [data_by_date[key] for key in sorted(data_by_date)]

        return list(data_by_date.values())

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

        filters = self._build_time_filters(
            start_ts=start_ts,
            end_ts=end_ts,
            log_type=log_type,
            user_id=user_id,
            api_key_name=api_key_name,
            model=model,
        )

        hour_func = self._hour_bucket_expr(tz_offset_minutes)
        data_by_bucket = await self._aggregate_by_bucket_and_model(
            hour_func, "bucket", filters, log_type
        )

        has_range = start_ts is not None and end_ts is not None
        if has_range:
            self._fill_gaps(
                data_by_bucket,
                key_name="bucket",
                start_ts=start_ts,
                end_ts=end_ts,
                step=timedelta(hours=1),
                key_format="%Y-%m-%d %H:00",
                tz_offset_minutes=tz_offset_minutes,
            )

        for bucket in data_by_bucket.values():
            bucket.setdefault("by_model", [])

        if has_range:
            return [data_by_bucket[key] for key in sorted(data_by_bucket)]

        return list(data_by_bucket.values())
