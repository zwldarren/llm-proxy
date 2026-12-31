import asyncio
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from llm_proxy.api.dependencies import (
    get_async_session_dep,
    require_admin_role,
    require_authenticated,
)
from llm_proxy.api.schemas.logs import (
    DailyModelUsage,
    DailyUsage,
    HourlyUsage,
    HourlyUsageResponse,
    LogListItem,
    LogListResponse,
    LogRead,
    UsageByModel,
    UsageByProvider,
    UsageStatsResponse,
    UsageSummary,
)
from llm_proxy.config.manager import resolve_logging_config
from llm_proxy.core.exceptions import AuthenticationFailedError, NotFoundError, ValidationError
from llm_proxy.core.request_facts import get_request_identity
from llm_proxy.core.utils import coerce_float, safe_float, safe_int
from llm_proxy.database.connection import get_session_factory, reclaim_sqlite_space
from llm_proxy.database.repositories import (
    LogRepository,
    UsageRepository,
)
from llm_proxy.database.repositories.base_usage import BaseUsageRepository
from llm_proxy.database.repositories.log_repository import (
    _build_audit_content_hash_data,
    compute_chain_hash,
    compute_content_hash,
)
from llm_proxy.database.repositories.users import UserRepository
from llm_proxy.database.tables import RequestLog
from llm_proxy.observability.service import RequestLogService
from llm_proxy.observability.types import LogType
from llm_proxy.services import runtime_services


class UserRole(StrEnum):
    ADMIN = "admin"
    VIEWER = "viewer"


# In-memory TTL cache for the username -> (role, user_id, is_active, monotonic) map.
# Roles rarely change, so a short TTL keeps the logs auto-refresh cheap.
_user_role_cache: dict[str, tuple[str | None, int | None, bool, float]] = {}
_USER_ROLE_CACHE_TTL = 60  # seconds


def invalidate_user_role_cache(*usernames: str) -> None:
    """Drop cached role entries for the given usernames.

    The cache is keyed by username, so a rename without invalidation would let a
    recycled username inherit the previous owner's cached role and user_id.
    """
    for username in usernames:
        _user_role_cache.pop(username, None)


def clear_user_role_cache() -> None:
    """Drop the entire role cache.

    A config reload from a peer worker cannot name the affected usernames, so the
    whole cache goes when this worker adopts the new generation.
    """
    _user_role_cache.clear()


def _evict_expired_cache_entries() -> None:
    now = time.monotonic()
    expired = [k for k, v in _user_role_cache.items() if now - v[3] >= _USER_ROLE_CACHE_TTL]
    for k in expired:
        del _user_role_cache[k]


async def _get_user_role_cached(
    username: str, session: AsyncSession
) -> tuple[str | None, int | None, bool]:
    """Cached role, user_id and active flag; role/user_id are ``None`` if unknown."""
    now = time.monotonic()
    cached = _user_role_cache.get(username)
    if cached is not None and now - cached[3] < _USER_ROLE_CACHE_TTL:
        return cached[0], cached[1], cached[2]

    repo = UserRepository(session)
    user = await repo.get_by_username(username)
    role = user.role if user else None
    user_id = user.id if user else None
    is_active = user.is_active if user else False
    _user_role_cache[username] = (role, user_id, is_active, now)
    return role, user_id, is_active


router = APIRouter(prefix="/api/logs", tags=["logs"], dependencies=[Depends(require_authenticated)])


async def _get_user_filter(request: Request, session: AsyncSession) -> int | None:
    """Return user_id to filter logs by, or None if admin (see all)."""
    identity = get_request_identity(request)
    if not identity.user:
        raise AuthenticationFailedError(message="Authentication required")
    _evict_expired_cache_entries()
    role, user_id, is_active = await _get_user_role_cached(identity.user, session)
    if role is None:
        raise AuthenticationFailedError(message="User not found")
    if not is_active:
        raise AuthenticationFailedError(
            message="Account is disabled",
            code="forbidden",
            status_code=403,
        )
    if role == UserRole.ADMIN:
        return None
    return user_id


def _parse_log_type_filter(raw: str | None) -> str | tuple[str, ...] | None:
    """Turn the ``log_type`` query value into the filter the repositories take.

    One name stays a string (the exact-match path); several, for example
    ``endpoint,judge,batch``, become a tuple that compiles to ``IN``.
    """
    if not raw:
        return None
    names = tuple(part.strip() for part in raw.split(",") if part.strip())
    if not names:
        return None
    return names[0] if len(names) == 1 else names


def _parse_iso_datetime_to_ts(value: str | None, is_end_date: bool = False) -> float | None:
    """Parse an ISO8601 datetime or date-only string to a Unix timestamp.

    Date-only means the start of that UTC day, or its end when ``is_end_date``.
    """
    if not value:
        return None
    try:
        if len(value) == 10 and value.count("-") == 2:
            dt = datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=UTC)
            if is_end_date:
                dt = dt + timedelta(days=1, microseconds=-1)
        else:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
        return dt.timestamp()
    except ValueError as e:
        raise ValidationError(message=f"Invalid datetime: {value}") from e


@router.get("", response_model=LogListResponse)
async def list_logs(
    *,
    request: Request,
    session: AsyncSession = get_async_session_dep,
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=200),
    cursor: str | None = Query(None),
    before_cursor: str | None = Query(None),
    limit: int = Query(20, ge=1, le=200),
    search: str | None = Query(None),
    start_date: str | None = Query(None, description="ISO8601 start datetime"),
    end_date: str | None = Query(None, description="ISO8601 end datetime"),
    status_code: int | None = Query(None),
    status_code_from: int | None = Query(
        None, ge=100, le=599, description="Status code range start (inclusive)"
    ),
    status_code_to: int | None = Query(
        None, ge=100, le=599, description="Status code range end (inclusive)"
    ),
    model: str | None = Query(None),
    provider: str | None = Query(None),
    user: str | None = Query(None),
    api_key: str | None = Query(None, description="Filter by API key name"),
    endpoint: str | None = Query(None),
    log_type: str | None = Query(None, description="Filter by log type (audit, endpoint)"),
    trace_id: str | None = Query(
        None,
        description=(
            "Filter by trace id — the correlation id handed to the tracing "
            "backends. Use it to collect every row a trace produced. It is "
            "also the exported trace's id when it is a canonical 32-char hex "
            "id (the proxy's own, or a caller-supplied Langfuse id); for any "
            "other caller-supplied header the backend carries its own id, so "
            "the row is still found here but the export is not."
        ),
    ),
    had_fallback: bool | None = Query(
        None,
        description=(
            "Filter by whether the request needed a provider fallback: true = at least "
            "one provider failed before another served the request, false = no fallback "
            "recorded. Rows written before the fallback_count column existed are NULL "
            "(unknown) and match neither value."
        ),
    ),
    include_count: bool = Query(
        True,
        description="Compute total matching row count; set false for adjacent-page prefetches",
    ),
) -> LogListResponse:
    user_filter = await _get_user_filter(request, session)
    repo = LogRepository(session)
    start_ts = _parse_iso_datetime_to_ts(start_date)
    end_ts = _parse_iso_datetime_to_ts(end_date, is_end_date=True)

    status_code_min = None
    status_code_max = None
    single_status_code = None

    if status_code is not None:
        single_status_code = status_code
    elif status_code_from is not None or status_code_to is not None:
        status_code_min = status_code_from
        status_code_max = status_code_to

    if cursor is not None or before_cursor is not None:
        items, total, next_cursor = await repo.get_logs_cursor(
            cursor=cursor,
            before_cursor=before_cursor,
            limit=limit,
            start_ts=start_ts,
            end_ts=end_ts,
            status_code=single_status_code,
            status_code_min=status_code_min,
            status_code_max=status_code_max,
            model=model,
            provider=provider,
            user=user,
            api_key=api_key,
            endpoint=endpoint,
            log_type=log_type,
            search=search,
            trace_id=trace_id,
            include_count=False,
            user_id=user_filter,
            had_fallback=had_fallback,
        )

        has_more = next_cursor is not None

        return LogListResponse(
            items=[LogListItem.model_validate(item) for item in items],
            total=total,
            next_cursor=next_cursor,
            has_more=has_more,
        )

    items, total = await repo.get_logs_for_api(
        page=page,
        page_size=page_size,
        start_ts=start_ts,
        end_ts=end_ts,
        status_code=single_status_code,
        status_code_min=status_code_min,
        status_code_max=status_code_max,
        model=model,
        provider=provider,
        user=user,
        api_key=api_key,
        endpoint=endpoint,
        log_type=log_type,
        search=search,
        trace_id=trace_id,
        user_id=user_filter,
        had_fallback=had_fallback,
        include_count=include_count,
    )

    return LogListResponse(
        items=[LogListItem.model_validate(item) for item in items],
        total=total,
        page=page,
        page_size=page_size,
    )


class LogStatsResponse(BaseModel):
    latest_timestamp: float | None = None
    total: int | None = None
    has_logs: bool


@router.get("/stats", response_model=LogStatsResponse)
async def get_log_stats(
    *,
    request: Request,
    session: AsyncSession = get_async_session_dep,
    start_date: str | None = Query(None),
    end_date: str | None = Query(None),
    log_type: str | None = Query(None, description="Filter by log type (audit, endpoint)"),
    include_count: bool = Query(
        True, description="Include total matching count (set false for latest-timestamp polling)"
    ),
    exists_only: bool = Query(
        False, description="Only check whether at least one matching row exists (LIMIT 1)"
    ),
) -> LogStatsResponse:
    """Latest timestamp, existence, and optional total count for the logs and onboarding views."""
    user_filter = await _get_user_filter(request, session)
    repo = LogRepository(session)
    start_ts = _parse_iso_datetime_to_ts(start_date)
    end_ts = _parse_iso_datetime_to_ts(end_date, is_end_date=True)

    stats = await repo.get_log_stats(
        start_ts=start_ts,
        end_ts=end_ts,
        log_type=log_type,
        user_id=user_filter,
        include_count=include_count,
        exists_only=exists_only,
    )
    return LogStatsResponse.model_validate(stats)


async def run_on_session_factory[RepoT: BaseUsageRepository](
    factory: Callable[[], Any],
    repo_cls: Callable[[AsyncSession], RepoT],
    query: Callable[[RepoT], Awaitable[Any]],
) -> Any:
    """Run one repository query on a short-lived session from ``factory``."""
    async with factory() as session:
        return await query(repo_cls(session))


async def _on_own_session[RepoT: BaseUsageRepository](
    repo_cls: Callable[[AsyncSession], RepoT],
    query: Callable[[RepoT], Awaitable[Any]],
) -> Any:
    """Run one repository query on a short-lived session of its own.

    An AsyncSession proxies a single connection, so concurrent aggregations cannot
    share one.
    """
    return await run_on_session_factory(get_session_factory(), repo_cls, query)


async def _fetch_usage_from_repo(
    repo_cls: Callable[[AsyncSession], BaseUsageRepository],
    *,
    start_ts: float | None,
    end_ts: float | None,
    log_type: str | None,
    user_id: int | None,
    model: str | None = None,
    tz_offset_minutes: int = 0,
) -> tuple[dict, list[dict], list[dict], list[dict]]:
    """Fetch the usage summary, by-provider, by-model and daily aggregates.

    The four aggregations are independent, so they run concurrently.
    """
    filters: dict[str, Any] = {
        "start_ts": start_ts,
        "end_ts": end_ts,
        "log_type": log_type,
        "user_id": user_id,
        "model": model,
    }

    summary, (by_provider, by_model), daily_usage = await asyncio.gather(
        _on_own_session(repo_cls, lambda repo: repo.get_usage_stats(**filters)),
        _on_own_session(repo_cls, lambda repo: repo.get_usage_by_provider_and_model(**filters)),
        _on_own_session(
            repo_cls,
            lambda repo: repo.get_daily_usage(**filters, tz_offset_minutes=tz_offset_minutes),
        ),
    )
    return summary, by_provider, by_model, daily_usage


def _hourly_bucket_start_utc(bucket: str, tz_offset_minutes: int) -> str | None:
    """Return the exact UTC start instant of a rendered local bucket label."""
    try:
        local_start = datetime.strptime(bucket, "%Y-%m-%d %H:00").replace(tzinfo=UTC)
    except ValueError:
        return None
    return (local_start - timedelta(minutes=tz_offset_minutes)).isoformat().replace("+00:00", "Z")


_EMPTY_INT_METRICS = (
    "requests",
    "input_tokens",
    "output_tokens",
    "cache_creation_tokens",
    "cache_read_tokens",
    "cached_prompt_tokens",
)


def _metrics_are_empty(row: dict[str, Any], *, prefix: str = "") -> bool:
    return (
        all(safe_int(row.get(f"{prefix}{field}", 0)) == 0 for field in _EMPTY_INT_METRICS)
        and safe_float(row.get(f"{prefix}cost", 0.0)) == 0.0
    )


def _usage_summary_is_empty(summary: dict) -> bool:
    """Whether a usage aggregate carries no cost or token evidence at all.

    ``total_requests`` alone is not enough: on a spend view it is zero when the
    window holds only batch or judge rows, which still carry billable cost.
    """
    return _metrics_are_empty(summary, prefix="total_")


def _token_breakdown(item: dict) -> dict[str, int]:
    return {
        "input_tokens": safe_int(item.get("input_tokens", 0)),
        "output_tokens": safe_int(item.get("output_tokens", 0)),
        "cache_creation_tokens": safe_int(item.get("cache_creation_tokens", 0)),
        "cache_read_tokens": safe_int(item.get("cache_read_tokens", 0)),
        "cached_prompt_tokens": safe_int(item.get("cached_prompt_tokens", 0)),
    }


@router.get("/usage-stats", response_model=UsageStatsResponse)
async def get_usage_stats(
    *,
    request: Request,
    session: AsyncSession = get_async_session_dep,
    start_date: str | None = Query(None, description="ISO8601 start datetime"),
    end_date: str | None = Query(None, description="ISO8601 end datetime"),
    log_type: str | None = Query(
        "endpoint",
        description=(
            "Filter by log type (audit, endpoint), or a comma-separated list such as "
            "'endpoint,judge,batch' to aggregate spend across request, judge and batch "
            "rows. Requests are always counted from endpoint rows only"
        ),
    ),
    model: str | None = Query(None, description="Filter by model name"),
    tz_offset_minutes: int = Query(
        0,
        ge=-840,
        le=840,
        description="Local UTC offset in minutes for bucket boundaries (default 0 = UTC)",
    ),
) -> UsageStatsResponse:
    """Aggregated usage statistics: totals, costs and token usage.

    Data comes from ``usage_records``, which persists independently of request
    logs, so the stats survive log deletion or disabled logging. Buckets are UTC
    by default and follow the caller's local zone when ``tz_offset_minutes`` is
    non-zero.
    """
    user_filter = await _get_user_filter(request, session)
    start_ts = _parse_iso_datetime_to_ts(start_date)
    end_ts = _parse_iso_datetime_to_ts(end_date, is_end_date=True)
    log_types = _parse_log_type_filter(log_type)

    usage_filters: dict[str, Any] = {
        "start_ts": start_ts,
        "end_ts": end_ts,
        "log_type": log_types,
        "user_id": user_filter,
        "model": model,
        "tz_offset_minutes": tz_offset_minutes,
    }

    # The usage aggregations and the request_logs status/fallback counts are
    # independent; they run concurrently on short-lived sessions.
    (
        (summary_dict, by_provider_dicts, by_model_dicts, daily_usage_dicts),
        log_summary,
        fallback_count,
    ) = await asyncio.gather(
        _fetch_usage_from_repo(UsageRepository, **usage_filters),
        _on_own_session(
            LogRepository,
            lambda repo: repo.get_request_status_summary(
                start_ts=start_ts,
                end_ts=end_ts,
                log_type=log_types,
                user_id=user_filter,
                model=model,
            ),
        ),
        _on_own_session(
            LogRepository,
            lambda repo: repo.count_fallback_requests(
                start_ts=start_ts,
                end_ts=end_ts,
                user_id=user_filter,
                model=model,
            ),
        ),
    )

    recorded_requests = safe_int(summary_dict.get("total_requests", 0))

    # request_logs sees every HTTP request including failures, while usage_records is
    # written asynchronously and can miss error rows: take counts and success rate
    # from request_logs, cost and token metrics from usage_records.

    # Trust request_logs for counts and success rate when it has more rows.
    if safe_int(log_summary.get("total_requests", 0)) >= safe_int(
        summary_dict.get("total_requests", 0)
    ):
        summary_dict["total_requests"] = log_summary["total_requests"]
        summary_dict["cancelled_requests"] = log_summary.get("cancelled_requests", 0)
        summary_dict["success_rate"] = log_summary["success_rate"]

    # Fall back to request_logs when usage_records holds no cost or token evidence
    # for the window. A zero request count alone is not empty: batch and judge
    # spend carries no request, and request_logs cannot reproduce that cost. When
    # log_summary proves the window has no rows at all there is nothing to copy.
    if _usage_summary_is_empty(summary_dict) and log_summary.get("has_rows", True):
        (
            summary_dict,
            by_provider_dicts,
            by_model_dicts,
            daily_usage_dicts,
        ) = await _fetch_usage_from_repo(LogRepository, **usage_filters)

    return UsageStatsResponse(
        summary=UsageSummary(
            total_cost=safe_float(summary_dict.get("total_cost", 0.0)),
            total_requests=safe_int(summary_dict.get("total_requests", 0)),
            cancelled_requests=safe_int(summary_dict.get("cancelled_requests", 0)),
            total_input_tokens=safe_int(summary_dict.get("total_input_tokens", 0)),
            total_output_tokens=safe_int(summary_dict.get("total_output_tokens", 0)),
            avg_response_time_ms=safe_float(summary_dict.get("avg_response_time_ms", 0.0)),
            success_rate=coerce_float(summary_dict.get("success_rate")),
            avg_ttft_ms=safe_float(summary_dict.get("avg_ttft_ms", 0.0)),
            avg_tokens_per_second=safe_float(summary_dict.get("avg_tokens_per_second", 0.0)),
            total_cache_creation_tokens=safe_int(
                summary_dict.get("total_cache_creation_tokens", 0)
            ),
            total_cache_read_tokens=safe_int(summary_dict.get("total_cache_read_tokens", 0)),
            total_cached_prompt_tokens=safe_int(summary_dict.get("total_cached_prompt_tokens", 0)),
            cache_savings_usd=safe_float(summary_dict.get("cache_savings_usd", 0.0)),
            fallback_requests=safe_int(fallback_count),
            recorded_requests=recorded_requests,
        ),
        by_provider=[
            UsageByProvider(
                provider=item.get("provider", ""),
                requests=safe_int(item.get("requests", 0)),
                cost=safe_float(item.get("cost", 0.0)),
                **_token_breakdown(item),
            )
            for item in by_provider_dicts
        ],
        by_model=[
            UsageByModel(
                model=item.get("model", ""),
                provider=item.get("provider", ""),
                requests=safe_int(item.get("requests", 0)),
                cost=safe_float(item.get("cost", 0.0)),
                **_token_breakdown(item),
            )
            for item in by_model_dicts
        ],
        daily_usage=[
            DailyUsage(
                date=item.get("date", ""),
                requests=safe_int(item.get("requests", 0)),
                cost=safe_float(item.get("cost", 0.0)),
                **_token_breakdown(item),
                by_model=[
                    DailyModelUsage(
                        model=model.get("model", ""),
                        requests=safe_int(model.get("requests", 0)),
                        cost=safe_float(model.get("cost", 0.0)),
                        **_token_breakdown(model),
                    )
                    for model in item.get("by_model", [])
                ],
            )
            for item in daily_usage_dicts
        ],
    )


def _hourly_buckets_are_empty(buckets: list[dict[str, Any]]) -> bool:
    """Whether hourly aggregates carry no request, token, or cost evidence."""
    return all(_metrics_are_empty(bucket) for bucket in buckets)


@router.get("/usage-stats/hourly", response_model=HourlyUsageResponse)
async def get_hourly_usage_stats(
    *,
    request: Request,
    session: AsyncSession = get_async_session_dep,
    start_date: str | None = Query(None, description="ISO8601 start datetime"),
    end_date: str | None = Query(None, description="ISO8601 end datetime"),
    log_type: str | None = Query(
        "endpoint",
        description=(
            "Filter by log type (audit, endpoint), or a comma-separated list such as "
            "'endpoint,judge,batch' to aggregate spend across request, judge and batch "
            "rows. Requests are always counted from endpoint rows only"
        ),
    ),
    model: str | None = Query(None, description="Filter by model name"),
    tz_offset_minutes: int = Query(
        0,
        ge=-840,
        le=840,
        description="Local UTC offset in minutes for bucket boundaries (default 0 = UTC)",
    ),
) -> HourlyUsageResponse:
    """Usage statistics bucketed by hour, with the cache token breakdown.

    Powers the token breakdown chart. Buckets inside the range with no rows are
    zero-filled so the chart axis is continuous. Buckets are UTC by default and
    follow the caller's local zone when ``tz_offset_minutes`` is non-zero;
    ``bucket_start`` always carries the exact UTC instant of each bucket.
    """
    user_filter = await _get_user_filter(request, session)
    start_ts = _parse_iso_datetime_to_ts(start_date)
    end_ts = _parse_iso_datetime_to_ts(end_date, is_end_date=True)
    filters: dict[str, Any] = {
        "start_ts": start_ts,
        "end_ts": end_ts,
        "log_type": _parse_log_type_filter(log_type),
        "user_id": user_filter,
        "model": model,
        "tz_offset_minutes": tz_offset_minutes,
    }

    usage_repo = UsageRepository(session)
    buckets = await usage_repo.get_hourly_usage(**filters)
    log_repo = LogRepository(session)

    # Mirror /usage-stats: fall back to request_logs only when usage_records has
    # no evidence (a spend-only window with cost still must not be replaced) and
    # request_logs actually holds matching rows.
    if _hourly_buckets_are_empty(buckets) and await log_repo.has_matching_logs(
        start_ts=start_ts,
        end_ts=end_ts,
        log_type=filters["log_type"],
        user_id=user_filter,
        model=model,
    ):
        buckets = await log_repo.get_hourly_usage(**filters)

    return HourlyUsageResponse(
        buckets=[
            HourlyUsage(
                bucket=item.get("bucket", ""),
                bucket_start=_hourly_bucket_start_utc(item.get("bucket", ""), tz_offset_minutes),
                requests=safe_int(item.get("requests", 0)),
                cost=safe_float(item.get("cost", 0.0)),
                **_token_breakdown(item),
                by_model=[
                    DailyModelUsage(
                        model=model.get("model", ""),
                        requests=safe_int(model.get("requests", 0)),
                        cost=safe_float(model.get("cost", 0.0)),
                        **_token_breakdown(model),
                    )
                    for model in item.get("by_model", [])
                ],
            )
            for item in buckets
        ]
    )


#: Audit rows read per query during integrity verification, bounding both the
#: result set and the number of JSON bodies held in memory at once.
_AUDIT_VERIFY_BATCH_SIZE = 500


@router.get("/audit/verify-integrity", dependencies=[Depends(require_admin_role)])
async def verify_audit_integrity(
    *,
    session: AsyncSession = get_async_session_dep,
    start_sequence: int | None = Query(None, description="Starting sequence number"),
    end_sequence: int | None = Query(None, description="Ending sequence number"),
) -> dict[str, object]:
    """Verify the audit log hash chain.

    Each row's ``previous_hash`` must match the previous row's chain hash, and its
    ``content_hash`` must match its content. Returns ``valid``, ``verified_count``
    and the violations found.
    """
    errors: list[dict[str, object]] = []
    previous_chain_hash: str | None = None
    verified_count = 0
    last_sequence: int | None = None

    while True:
        stmt = (
            select(RequestLog)
            .where(RequestLog.log_type == LogType.AUDIT)
            .where(RequestLog.sequence_number.isnot(None))
        )
        if start_sequence is not None:
            stmt = stmt.where(RequestLog.sequence_number >= start_sequence)
        if end_sequence is not None:
            stmt = stmt.where(RequestLog.sequence_number <= end_sequence)
        if last_sequence is not None:
            stmt = stmt.where(RequestLog.sequence_number > last_sequence)
        stmt = stmt.order_by(RequestLog.sequence_number).limit(_AUDIT_VERIFY_BATCH_SIZE)

        result = await session.execute(stmt)
        logs = list(result.scalars().all())
        if not logs:
            break

        for log in logs:
            verified_count += 1
            if log.sequence_number is None or log.content_hash is None:
                errors.append(
                    {
                        "sequence": log.sequence_number,
                        "error": "Missing integrity fields",
                    }
                )
                continue

            # Sequence 1 chains from "GENESIS". A filtered range starts without the
            # previous chain hash, so its first row skips the chain check.
            if log.sequence_number == 1:
                expected_previous_hash = "GENESIS"
            elif previous_chain_hash is None:
                expected_previous_hash = None
            else:
                expected_previous_hash = previous_chain_hash

            if expected_previous_hash is not None and log.previous_hash != expected_previous_hash:
                errors.append(
                    {
                        "sequence": log.sequence_number,
                        "error": "Chain broken: previous_hash mismatch",
                        "expected": expected_previous_hash,
                        "actual": log.previous_hash,
                    }
                )

            expected_content_hash = compute_content_hash(_build_audit_content_hash_data(log))

            if log.content_hash != expected_content_hash:
                errors.append(
                    {
                        "sequence": log.sequence_number,
                        "error": "Content hash mismatch - possible tampering",
                    }
                )

            # This log's chain hash feeds the next iteration.
            previous_chain_hash = compute_chain_hash(
                log.sequence_number,
                log.content_hash,
                log.previous_hash,
            )

        next_sequence = logs[-1].sequence_number
        if next_sequence is None:
            break
        last_sequence = next_sequence
        # Drop this batch from the identity map so previous rows and their JSON
        # bodies are not retained while later batches are verified.
        session.expunge_all()

    return {
        "valid": len(errors) == 0,
        "verified_count": verified_count,
        "errors": errors,
    }


@router.get("/{request_id}", response_model=LogRead)
async def get_log(
    request_id: str,
    request: Request,
    session: AsyncSession = get_async_session_dep,
) -> LogRead:
    user_filter = await _get_user_filter(request, session)
    repo = LogRepository(session)
    log = await repo.get_log_by_request_id_for_api(request_id, user_id=user_filter)
    if not log:
        raise NotFoundError(message="Log not found")
    return LogRead.model_validate(log)


@router.delete("/cleanup", dependencies=[Depends(require_admin_role)])
async def delete_old_logs(
    request: Request,
    *,
    session: AsyncSession = get_async_session_dep,
    older_than_days: int | None = Query(
        None, ge=0, description="Delete logs and usage records older than N days"
    ),
    delete_all: bool = Query(
        False,
        description=(
            "Delete every request log and usage record, including today's, ignoring the age filter"
        ),
    ),
) -> dict[str, int]:
    """Delete request logs and usage records outside the retention window. Admin-only.

    Both tables share one window (ADR-0016), so a manual purge prunes them together;
    since budgets sum ``usage_records``, a purge also resets the spend they report.
    ``delete_all`` reaches rows the age filter cannot, today's included. Admin-only so
    members cannot destroy their own usage evidence.
    """
    logging_config = resolve_logging_config(runtime_services(request).config_manager_or_none())
    if delete_all:
        # No row can carry a timestamp past ``now``, so this cutoff matches everything
        # while reusing the retention sweep's ``timestamp <`` query.
        cutoff = time.time() + 1.0
    else:
        retention_days = (
            older_than_days if older_than_days is not None else logging_config.retention_days
        )
        if retention_days <= 0:
            return {"deleted": 0, "usage_deleted": 0}
        cutoff = datetime.now(tz=UTC).timestamp() - (retention_days * 24 * 60 * 60)

    service = RequestLogService(logging_config)
    deleted = await service.delete_old_logs(older_than_ts=cutoff, user_id=None)
    usage_deleted = await UsageRepository(session).delete_old_usage(older_than_ts=cutoff)
    if deleted or usage_deleted:
        # A manual cleanup is the one place an operator watches the database
        # size shrink; SQLite needs the explicit reclaim (PostgreSQL does not).
        await reclaim_sqlite_space(session)
    return {"deleted": deleted, "usage_deleted": usage_deleted}
