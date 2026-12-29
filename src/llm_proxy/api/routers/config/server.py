"""Server configuration API, generated from the server settings registry.

One descriptor per UI-managed ``server_config`` key declares its path, verbs,
request model, write merge mode, and response shape (ADR-0026).
"""

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.ext.asyncio import AsyncSession

from llm_proxy.api.dependencies import (
    get_async_session_dep,
    get_config_from_state,
    require_admin_role,
    require_recent_auth_for_mutations,
)
from llm_proxy.api.middleware.rate_limiting import get_rate_limiter
from llm_proxy.api.routers.config.helpers import (
    commit_and_reload,
    get_config_repository,
)
from llm_proxy.api.schemas.common import validate_email
from llm_proxy.api.schemas.server_config import (
    BenchmarkSyncStatus,
    ExperienceResetRequest,
    ExperienceResetResponse,
    ModelExperienceSummaryRead,
    ModelRoutingProfileRead,
    SmartRoutingStatusResponse,
    WebSearchProviderDetails,
    WebSearchProvidersResponse,
)
from llm_proxy.config.server_settings import (
    SERVER_SETTINGS,
    ServerSetting,
    apply_write,
    build_response,
    request_model_for,
)
from llm_proxy.config.types.web_search import WEB_SEARCH_PROVIDERS
from llm_proxy.core.exceptions import ValidationError
from llm_proxy.http.client import ProviderHTTPClientManager
from llm_proxy.notifications.email import send_email
from llm_proxy.routing.benchmark_sync import (
    DEFAULT_BENCHMARK_URL,
    DEFAULT_FETCH_TIMEOUT_S,
    sync_benchmark_priors,
)
from llm_proxy.routing.pool import describe_pool_routing_profiles
from llm_proxy.services import runtime_services

router = APIRouter(
    prefix="/server", tags=["configuration"], dependencies=[Depends(require_admin_role)]
)
limiter = get_rate_limiter()


class TestEmailRequest(BaseModel):
    to: str = Field(..., max_length=320, description="Address that receives the test message")

    _validate_email = field_validator("to")(validate_email)


def _make_get_handler(setting: ServerSetting):
    async def get_server_setting(
        request: Request,
        session: AsyncSession = get_async_session_dep,
    ) -> dict:
        repo = get_config_repository(session)
        row = await repo.get_server_config(setting.key)
        return build_response(setting, row.value if row else None)

    get_server_setting.__name__ = f"get_server_setting_{setting.key}"
    get_server_setting.__doc__ = f"Get {setting.description}."
    return get_server_setting


def _make_put_handler(setting: ServerSetting):
    request_model = request_model_for(setting)

    async def put_server_setting(
        config_data: request_model,  # ty: ignore[invalid-type-form]
        request: Request,
        session: AsyncSession = get_async_session_dep,
    ) -> dict:
        if setting.validate is not None:
            try:
                setting.validate(config_data)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

        repo = get_config_repository(session)
        row = await repo.get_server_config(setting.key)
        stored = apply_write(setting, config_data, row.value if row else None)
        await repo.set_server_config(setting.key, stored, description=setting.description)
        await commit_and_reload(session, request)
        return build_response(setting, stored)

    put_server_setting.__name__ = f"put_server_setting_{setting.key}"
    put_server_setting.__doc__ = f"Update {setting.description}."
    return put_server_setting


def _make_delete_handler(setting: ServerSetting):
    async def delete_server_setting(
        request: Request,
        session: AsyncSession = get_async_session_dep,
    ) -> dict:
        repo = get_config_repository(session)
        await repo.delete_server_config(setting.key)
        await commit_and_reload(session, request)
        return {"message": setting.delete_message}

    delete_server_setting.__name__ = f"delete_server_setting_{setting.key}"
    delete_server_setting.__doc__ = f"Delete {setting.description}."
    return delete_server_setting


@router.get("/web-search/providers", response_model=WebSearchProvidersResponse)
async def list_web_search_providers() -> WebSearchProvidersResponse:
    """List the backend-owned provider form descriptors."""
    return WebSearchProvidersResponse(
        providers=[
            WebSearchProviderDetails.from_definition(definition)
            for definition in WEB_SEARCH_PROVIDERS.values()
        ]
    )


for _setting in SERVER_SETTINGS:
    if "GET" in _setting.verbs:
        router.add_api_route(
            _setting.path,
            _make_get_handler(_setting),
            methods=["GET"],
            name=f"Get {_setting.description}",
        )
    if "PUT" in _setting.verbs:
        router.add_api_route(
            _setting.path,
            _make_put_handler(_setting),
            methods=["PUT"],
            name=f"Update {_setting.description}",
            dependencies=(
                [Depends(require_recent_auth_for_mutations)] if _setting.sensitive else None
            ),
        )
    if "DELETE" in _setting.verbs:
        router.add_api_route(
            _setting.path,
            _make_delete_handler(_setting),
            methods=["DELETE"],
            name=f"Delete {_setting.description}",
        )


@router.post(
    "/console-auth/test-email",
    dependencies=[Depends(require_recent_auth_for_mutations)],
)
@limiter.limit("config.test_email")
async def send_console_auth_test_email(payload: TestEmailRequest, request: Request) -> dict:
    """Send one message through the configured email transport.

    Reads live runtime config, so the test exercises exactly what invitations,
    verification and password resets use. Step-up is required because sending
    uses the stored Resend key or SMTP password.
    """
    console_auth = (await get_config_from_state(request)).server_params.console_auth
    transport = console_auth.email_transport()
    if transport is None:
        raise ValidationError(
            message=(
                "No email transport is configured; enable SMTP or Resend with a "
                "complete set of fields and save first."
            ),
            code="email_transport_unconfigured",
            status_code=400,
        )
    sent = await send_email(
        transport,
        payload.to,
        "LLM Proxy test email",
        "This is a test message from the LLM Proxy console. Email delivery works.\n",
    )
    if not sent:
        raise HTTPException(
            status_code=502,
            detail={
                "message": (
                    f"{transport.kind.upper()} did not accept the test message; "
                    "check the saved credentials and sender address."
                ),
                "code": "email_test_failed",
            },
        )
    return {"sent": True, "transport": transport.kind}


def _build_smart_routing_status(request: Request, config) -> SmartRoutingStatusResponse:
    services = runtime_services(request)
    store = services.benchmark_store()
    profiles_raw = describe_pool_routing_profiles(config, store=store)
    bench_status = store.status_snapshot()
    cap_cfg = config.smart_routing.capabilities
    auto_eligible_names = {
        name for name, model in config.models.items() if getattr(model, "auto_eligible", False)
    }
    matched_auto = sum(1 for name in auto_eligible_names if name in bench_status["priors"])
    experience_store = services.experience_store()
    experience_rows = experience_store.summary() if experience_store is not None else []
    return SmartRoutingStatusResponse(
        benchmarks=BenchmarkSyncStatus(
            enabled=bool(cap_cfg.auto_sync_benchmarks),
            url=cap_cfg.benchmark_url,
            refresh_interval_s=cap_cfg.benchmark_refresh_interval_s,
            last_synced_at=bench_status["last_synced_at"],
            last_error=bench_status["last_error"],
            catalog_size=bench_status["catalog_size"],
            matched_count=matched_auto,
            total_auto_eligible=len(auto_eligible_names),
        ),
        profiles={name: ModelRoutingProfileRead(**data) for name, data in profiles_raw.items()},
        experience=[ModelExperienceSummaryRead(**row) for row in experience_rows],
    )


@router.get("/smart-routing/status", response_model=SmartRoutingStatusResponse)
async def get_smart_routing_status(request: Request) -> SmartRoutingStatusResponse:
    """Return live AA benchmark sync telemetry, inferred model tiers and online experience."""
    config = await get_config_from_state(request)
    return _build_smart_routing_status(request, config)


@router.post("/smart-routing/benchmarks/sync", response_model=SmartRoutingStatusResponse)
async def trigger_benchmark_sync(request: Request) -> SmartRoutingStatusResponse:
    """Trigger an immediate Artificial Analysis benchmark sync from the configured URL."""
    config = await get_config_from_state(request)
    services = runtime_services(request)
    http_manager = services.http_client_or_none()
    if http_manager is None:
        raise HTTPException(
            status_code=503,
            detail={"message": "HTTP client is not initialized", "code": "http_unavailable"},
        )
    client = (
        await http_manager.get_client("benchmark-sync")
        if isinstance(http_manager, ProviderHTTPClientManager)
        else http_manager.client
    )
    cap_cfg = config.smart_routing.capabilities
    url = (cap_cfg.benchmark_url or "").strip() or DEFAULT_BENCHMARK_URL
    try:
        await sync_benchmark_priors(
            config,
            client,
            url=url,
            timeout=DEFAULT_FETCH_TIMEOUT_S,
            store=services.benchmark_store(),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail={
                "message": f"Benchmark sync failed: {exc}",
                "code": "benchmark_sync_failed",
            },
        ) from exc
    return _build_smart_routing_status(request, config)


@router.post("/smart-routing/experience/reset", response_model=ExperienceResetResponse)
async def reset_smart_routing_experience(
    payload: ExperienceResetRequest,
    request: Request,
    session: AsyncSession = get_async_session_dep,
) -> ExperienceResetResponse:
    """Clear learned online routing experience for one model or all models."""
    services = runtime_services(request)
    store = services.experience_store()
    if store is None:
        return ExperienceResetResponse(cleared=0, model=payload.model)
    cleared = await store.reset(payload.model, session=session)
    await session.commit()
    return ExperienceResetResponse(cleared=cleared, model=payload.model)
