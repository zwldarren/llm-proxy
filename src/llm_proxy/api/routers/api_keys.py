import asyncio
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from llm_proxy.api.dependencies import (
    get_async_session_dep,
    publish_config_generation,
    require_authenticated,
    require_recent_auth_for_mutations,
)
from llm_proxy.api.middleware.api_key_cache import invalidate_api_key_cache
from llm_proxy.api.schemas.api_keys import (
    ApiKeyCreate,
    ApiKeyDeleteResponse,
    ApiKeyRead,
    ApiKeyResponse,
    ApiKeySpendSummary,
    ApiKeyUpdate,
    ApiKeyUpdateModels,
    ApiKeyUsageResponse,
)
from llm_proxy.api.schemas.logs import DailyUsage, UsageByModel, UsageSummary
from llm_proxy.core.budget import BudgetEnvelope
from llm_proxy.core.exceptions import (
    AuthenticationFailedError,
    ConflictError,
    ForbiddenError,
    NotFoundError,
    ValidationError,
)
from llm_proxy.core.request_facts import get_request_identity
from llm_proxy.core.utils import coerce_float, safe_float, safe_int
from llm_proxy.database import ApiKeyRepository, UserRepository
from llm_proxy.database.repositories.api_keys import _UNSET, ApiKeyRecord
from llm_proxy.database.repositories.usage_repository import (
    BILLABLE_SPEND_LOG_TYPES,
    UsageRepository,
)
from llm_proxy.database.tables import UserRecord
from llm_proxy.observability.logger import get_logger
from llm_proxy.security.passwords import generate_api_key, hash_api_key

logger = get_logger(__name__)

router = APIRouter(
    prefix="/api/api-keys",
    tags=["API Keys"],
    dependencies=[Depends(require_authenticated), Depends(require_recent_auth_for_mutations)],
)


def get_api_key_repository(session: AsyncSession) -> ApiKeyRepository:
    return ApiKeyRepository(session)


async def _get_current_user(
    request: Request, session: AsyncSession
) -> tuple[UserRecord | None, int | None]:
    identity = get_request_identity(request)
    if identity.user_id:
        repo = UserRepository(session)
        user = await repo.get_by_id(identity.user_id)
        return user, identity.user_id
    if identity.user:
        repo = UserRepository(session)
        user = await repo.get_by_username(identity.user)
        if user:
            return user, user.id
    return None, None


async def _get_current_user_id(request: Request, session: AsyncSession) -> int:
    _, user_id = await _get_current_user(request, session)
    if user_id is None:
        raise AuthenticationFailedError(message="User not found")
    return user_id


def _usage_session_factory(
    session: AsyncSession,
) -> async_sessionmaker[AsyncSession] | None:
    """Sessions for concurrent usage aggregations, or None for sequential mode.

    Only a real AsyncEngine can open concurrent connections; mock sessions and
    in-memory SQLite (one connection per database) must keep using the passed
    session so the three reads see the same database and test doubles.
    """
    bind = getattr(session, "bind", None)
    if not isinstance(bind, AsyncEngine):
        return None
    database = bind.url.database or ""
    if bind.url.get_backend_name() == "sqlite" and (
        database in ("", ":memory:") or database.startswith("file::memory:")
    ):
        return None
    return async_sessionmaker(bind=bind, expire_on_commit=False)


async def _invalidate_api_key_caches(request: Request) -> None:
    """Drop this worker's key caches and make peer workers drop theirs.

    The caches are process-local; ``publish_generation`` makes every other worker
    drop its snapshot in about a second instead of serving a revoked key until
    the 60-second TTL.
    """
    invalidate_api_key_cache()
    await publish_config_generation(request)


def _validate_models_within_user_allowlist(
    user: UserRecord | None,
    is_admin: bool,
    requested_models: list[str] | None,
) -> None:
    """Keep a non-admin's key within the owning user's model allowlist.

    A ``None`` request is always accepted: the effective permission is
    intersected with the user's allowlist at request time, so the key cannot
    exceed it regardless of what is stored.
    """
    if is_admin or user is None or user.allowed_models is None or requested_models is None:
        return
    disallowed = [m for m in requested_models if m not in user.allowed_models]
    if disallowed:
        allowed_display = ", ".join(user.allowed_models) or "(none)"
        raise ForbiddenError(
            message=(
                f"Models outside your account's allowlist: {', '.join(disallowed)}. "
                f"Your allowed models: {allowed_display}"
            )
        )


def _validate_rate_limit_admin_only(is_admin: bool, update_fields: dict) -> None:
    """The per-key rate limit is a quota tool: only admins may set or change it."""
    if not is_admin and "rate_limit_rpm" in update_fields:
        raise ForbiddenError(message="Setting a rate limit requires an admin.")


async def _check_key_ownership(
    name: str, request: Request, session: AsyncSession, repo: ApiKeyRepository
) -> ApiKeyRecord:
    """Get an API key and verify ownership; raises 404/403.

    Keys are strictly owner-managed, admins included: admins control other
    accounts through the team endpoints (account budget, model allowlist,
    activation), not by touching individual keys.
    """
    api_key = await repo.get_api_key_by_name(name)
    if not api_key:
        raise NotFoundError(message=f"API key '{name}' not found")
    user_id = await _get_current_user_id(request, session)
    if api_key.user_id != user_id:
        raise ForbiddenError(
            message="You can only manage your own API keys",
        )
    return api_key


@router.post("", response_model=ApiKeyResponse, status_code=201)
async def create_api_key(
    data: ApiKeyCreate,
    request: Request,
    session: AsyncSession = get_async_session_dep,
) -> ApiKeyResponse:
    """Create an API key; the plaintext key appears only in this response."""
    repo = get_api_key_repository(session)
    existing = await repo.get_api_key_by_name(data.name)
    if existing:
        raise ConflictError(message=f"API key with name '{data.name}' already exists")

    plain_key = generate_api_key()
    key_hash = hash_api_key(plain_key)
    user, user_id = await _get_current_user(request, session)
    if user_id is None:
        raise AuthenticationFailedError(message="User not found")
    is_admin = user is not None and user.role == "admin"
    create_fields = data.model_dump(exclude_unset=True)
    _validate_rate_limit_admin_only(is_admin, create_fields)
    # Non-admin keys must stay within the creator's user-level model allowlist;
    # budgets are allowed for non-admins on creation.
    if not is_admin:
        _validate_models_within_user_allowlist(user, is_admin, data.allowed_models)
    _, api_key = await repo.create_api_key(
        name=data.name,
        key_hash=key_hash,
        allowed_models=data.allowed_models,
        allowed_mcp_servers=data.allowed_mcp_servers,
        user_id=user_id,
        expires_at=data.expires_at,
        budget_usd=data.budget_usd,
        budget_period=data.budget_period,
        budget_reset_day=data.budget_reset_day,
        rate_limit_rpm=data.rate_limit_rpm if is_admin else None,
    )
    await session.commit()

    await _invalidate_api_key_caches(request)

    return ApiKeyResponse(
        name=api_key.name,
        key=plain_key,
        allowed_models=api_key.allowed_models,
        allowed_mcp_servers=api_key.allowed_mcp_servers,
        created_at=api_key.created_at,
        expires_at=api_key.expires_at,
        budget_usd=api_key.budget_usd,
        budget_period=api_key.budget_period,
        budget_reset_day=api_key.budget_reset_day,
        rate_limit_rpm=api_key.rate_limit_rpm,
    )


@router.get("", response_model=list[ApiKeyRead])
async def list_api_keys(
    request: Request,
    session: AsyncSession = get_async_session_dep,
) -> list[ApiKeyRead]:
    """List the caller's API keys, owner-scoped for admins too, without key values."""
    repo = get_api_key_repository(session)
    user_id = await _get_current_user_id(request, session)
    keys = await repo.list_api_keys_by_user(user_id)
    return [ApiKeyRead.model_validate(key) for key in keys]


@router.get("/spend/summary", response_model=list[ApiKeySpendSummary])
async def get_api_key_spend_summary(
    request: Request,
    session: AsyncSession = get_async_session_dep,
) -> list[ApiKeySpendSummary]:
    """Per-key spend: all-time totals plus current budget-window spend.

    Owner-scoped. Keys without a budget report ``period_spend_usd`` and
    ``period_start`` as null.
    """
    repo = get_api_key_repository(session)
    user_filter = await _get_current_user_id(request, session)
    keys = await repo.list_api_keys_by_user(user_filter)

    # Compute every budgeted key's window start up front, then fetch all-time
    # totals and current-window spend together in one grouped query instead of
    # scanning usage_records twice.
    window_starts: dict[str, float] = {}
    for key in keys:
        if key.budget_usd is not None:
            window_starts[key.name] = BudgetEnvelope.from_orm_fields(key).effective_start_ts()

    usage_repo = UsageRepository(session)
    totals = await usage_repo.get_spend_by_api_key(
        user_id=user_filter,
        period_windows=window_starts or None,
    )
    totals_by_name = {row["api_key_name"]: row for row in totals}

    summaries: list[ApiKeySpendSummary] = []
    for key in keys:
        row = totals_by_name.get(key.name, {})
        period_spend: float | None = None
        period_start = None
        if key.budget_usd is not None:
            start_ts = window_starts[key.name]
            period_start = datetime.fromtimestamp(start_ts, tz=UTC)
            period_spend = float(row.get("period_cost", 0.0))
        summaries.append(
            ApiKeySpendSummary(
                name=key.name,
                total_spend_usd=float(row.get("cost", 0.0)),
                total_requests=int(row.get("requests", 0)),
                period_spend_usd=period_spend,
                period_start=period_start,
                budget_usd=key.budget_usd,
                budget_period=key.budget_period,
                budget_reset_day=key.budget_reset_day,
            )
        )
    return summaries


@router.get("/{name}/usage", response_model=ApiKeyUsageResponse)
async def get_api_key_usage(
    name: str,
    request: Request,
    session: AsyncSession = get_async_session_dep,
    start_date: str | None = Query(None, description="ISO8601 start datetime"),
    end_date: str | None = Query(None, description="ISO8601 end datetime"),
) -> ApiKeyUsageResponse:
    """Detailed usage for one API key over a date range, defaulting to 30 days."""
    from llm_proxy.api.routers.logs import _parse_iso_datetime_to_ts, run_on_session_factory

    repo = get_api_key_repository(session)
    api_key = await _check_key_ownership(name, request, session, repo)

    start_ts = _parse_iso_datetime_to_ts(start_date)
    end_ts = _parse_iso_datetime_to_ts(end_date, is_end_date=True)

    # The view spans everything billed on the key's behalf (endpoint requests
    # plus the routing judge's own rows), scoped by owner because key names are
    # reusable after rename/delete while old rows keep the name.
    owner_id = api_key.user_id
    readonly_kwargs: dict[str, Any] = {
        "start_ts": start_ts,
        "end_ts": end_ts,
        "log_type": BILLABLE_SPEND_LOG_TYPES,
        "user_id": owner_id,
        "api_key_name": name,
    }
    factory = _usage_session_factory(session)

    async def _exec[T](query: Callable[[UsageRepository], Awaitable[T]]) -> T:
        if factory is None:
            return await query(UsageRepository(session))
        return await run_on_session_factory(factory, UsageRepository, query)

    async def _get_summary() -> dict[str, Any]:
        return await _exec(lambda repo: repo.get_usage_stats(**readonly_kwargs))

    async def _get_by_model() -> list[dict[str, Any]]:
        return await _exec(
            lambda repo: repo.get_usage_by_model(**readonly_kwargs, include_ttft=False)
        )

    async def _get_daily() -> list[dict[str, Any]]:
        return await _exec(lambda repo: repo.get_daily_usage(**readonly_kwargs))

    if factory is None:
        summary = await _get_summary()
        by_model = await _get_by_model()
        daily_usage = await _get_daily()
    else:
        summary, by_model, daily_usage = await asyncio.gather(
            _get_summary(), _get_by_model(), _get_daily()
        )

    return ApiKeyUsageResponse(
        summary=UsageSummary(
            total_cost=safe_float(summary.get("total_cost", 0.0)),
            total_requests=safe_int(summary.get("total_requests", 0)),
            cancelled_requests=safe_int(summary.get("cancelled_requests", 0)),
            total_input_tokens=safe_int(summary.get("total_input_tokens", 0)),
            total_output_tokens=safe_int(summary.get("total_output_tokens", 0)),
            avg_response_time_ms=safe_float(summary.get("avg_response_time_ms", 0.0)),
            success_rate=coerce_float(summary.get("success_rate")),
            total_cache_creation_tokens=safe_int(summary.get("total_cache_creation_tokens", 0)),
            total_cache_read_tokens=safe_int(summary.get("total_cache_read_tokens", 0)),
            total_cached_prompt_tokens=safe_int(summary.get("total_cached_prompt_tokens", 0)),
            cache_savings_usd=safe_float(summary.get("cache_savings_usd", 0.0)),
            avg_ttft_ms=safe_float(summary.get("avg_ttft_ms", 0.0)),
            avg_tokens_per_second=safe_float(summary.get("avg_tokens_per_second", 0.0)),
        ),
        by_model=[UsageByModel(**row) for row in by_model],
        daily_usage=[DailyUsage(**row) for row in daily_usage],
    )


@router.put("/{name}/models", response_model=ApiKeyRead)
async def update_api_key_models(
    name: str,
    data: ApiKeyUpdateModels,
    request: Request,
    session: AsyncSession = get_async_session_dep,
) -> ApiKeyRead:
    """Update the allowed models and/or MCP servers for an API key."""
    repo = get_api_key_repository(session)
    api_key = await _check_key_ownership(name, request, session, repo)
    user, _ = await _get_current_user(request, session)
    is_admin = user is not None and user.role == "admin"

    if not is_admin:
        _validate_models_within_user_allowlist(user, is_admin, data.allowed_models)

    # Only explicitly provided fields are forwarded: an omitted field keeps the
    # stored value, an explicit ``null`` means "allow all".
    update_fields = data.model_dump(exclude_unset=True)
    success = await repo.update_api_key_models(
        name,
        allowed_models=update_fields.get("allowed_models", _UNSET),
        allowed_mcp_servers=update_fields.get("allowed_mcp_servers", _UNSET),
    )
    if not success:
        logger.error(f"Failed to update API key models for '{name}'")
        raise NotFoundError(message=f"Failed to update API key models for '{name}'")
    await session.commit()

    await _invalidate_api_key_caches(request)

    return ApiKeyRead.model_validate(api_key)


@router.put("/{name}", response_model=ApiKeyRead)
async def update_api_key(
    name: str,
    data: ApiKeyUpdate,
    request: Request,
    session: AsyncSession = get_async_session_dep,
) -> ApiKeyRead:
    """Update an API key's name, restrictions, status, expiry, and/or budget.

    Only explicitly provided fields change; an explicit ``null`` for
    ``expires_at`` or ``budget_usd`` clears the expiry or budget.
    """
    repo = get_api_key_repository(session)
    stored = await _check_key_ownership(name, request, session, repo)
    user, _ = await _get_current_user(request, session)
    is_admin = user is not None and user.role == "admin"

    if not is_admin:
        _validate_models_within_user_allowlist(user, is_admin, data.allowed_models)

    # Only explicitly provided fields are forwarded: an omitted field keeps the
    # stored value, an explicit ``null`` means "allow all".
    update_fields = data.model_dump(exclude_unset=True)

    # Key-level budgets are purely self-service: the owner may raise, lower, or
    # clear them. Spend is bounded by the admin-set account budget on the user.
    _validate_rate_limit_admin_only(is_admin, update_fields)

    # A reset day is only meaningful with a monthly window: validate against the
    # effective period, where the request value wins over the stored one.
    new_budget_usd = update_fields.get("budget_usd", _UNSET)
    new_budget_period = update_fields.get("budget_period", _UNSET)
    new_reset_day = update_fields.get("budget_reset_day", _UNSET)
    if not isinstance(new_reset_day, sentinel) and new_reset_day is not None:
        effective_period = (
            new_budget_period
            if not isinstance(new_budget_period, sentinel)
            else stored.budget_period
        )
        if effective_period != "monthly":
            raise ValidationError(message="budget_reset_day requires a monthly budget_period")

    # A window without any cap in effect is contradictory (creation rejects the
    # same combination). The schema validator sees only the request body, so check
    # the effective cap here: request value wins over stored.
    effective_budget_usd = (
        new_budget_usd if not isinstance(new_budget_usd, sentinel) else stored.budget_usd
    )
    if (
        not isinstance(new_budget_period, sentinel)
        and new_budget_period is not None
        and effective_budget_usd is None
    ):
        raise ValidationError(message="budget_period requires budget_usd to be set")

    api_key = await repo.update_api_key(
        current_name=name,
        new_name=update_fields.get("name", _UNSET),
        allowed_models=update_fields.get("allowed_models", _UNSET),
        allowed_mcp_servers=update_fields.get("allowed_mcp_servers", _UNSET),
        is_active=update_fields.get("is_active", _UNSET),
        expires_at=update_fields.get("expires_at", _UNSET),
        budget_usd=new_budget_usd,
        budget_period=new_budget_period,
        budget_reset_day=new_reset_day,
        rate_limit_rpm=update_fields.get("rate_limit_rpm", _UNSET) if is_admin else _UNSET,
    )
    await session.commit()

    await _invalidate_api_key_caches(request)

    return ApiKeyRead.model_validate(api_key)


@router.post("/{name}/budget/reset", response_model=ApiKeyRead)
async def reset_api_key_budget(
    name: str,
    request: Request,
    session: AsyncSession = get_async_session_dep,
) -> ApiKeyRead:
    """Reset the current budget window's accumulated spend.

    Stamps ``budget_reset_at=now``, so period spend counts only usage from then
    on, which re-enables a key blocked for exceeding its budget. The admin-set
    account budget on the owning user is unaffected.
    """
    repo = get_api_key_repository(session)
    await _check_key_ownership(name, request, session, repo)
    api_key = await repo.reset_budget(name)
    if api_key is None:
        raise NotFoundError(message=f"API key '{name}' not found")
    await session.commit()

    await _invalidate_api_key_caches(request)

    return ApiKeyRead.model_validate(api_key)


@router.delete("/{name}", response_model=ApiKeyDeleteResponse)
async def delete_api_key(
    name: str,
    request: Request,
    session: AsyncSession = get_async_session_dep,
) -> ApiKeyDeleteResponse:
    repo = get_api_key_repository(session)
    await _check_key_ownership(name, request, session, repo)

    success = await repo.delete_api_key(name)
    if not success:
        logger.error(f"Failed to delete API key '{name}'")
        raise NotFoundError(message=f"Failed to delete API key '{name}'")
    await session.commit()

    await _invalidate_api_key_caches(request)

    return ApiKeyDeleteResponse(
        name=name,
        message=f"API key '{name}' has been permanently deleted",
    )
