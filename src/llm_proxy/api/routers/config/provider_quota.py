"""Admin API for provider subscription quota, balance and Codex companion login."""

import time
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, Path, Query, Request
from sqlalchemy.ext.asyncio import AsyncSession

from llm_proxy.api.dependencies import (
    get_async_session_dep,
    get_http_client,
    require_admin_role,
)
from llm_proxy.api.routers.config.helpers import build_provider_key_config, get_config_repository
from llm_proxy.api.schemas.providers import (
    ProviderQuotaCompanionCompleteRequest,
    ProviderQuotaCompanionStartRequest,
    ProviderQuotaCompanionStartResponse,
    ProviderQuotaCompanionStatusRead,
    ProviderQuotaRead,
)
from llm_proxy.core.exceptions import NotFoundError, ValidationError
from llm_proxy.core.provider_keys import key_slots_from_provider
from llm_proxy.observability.logger import get_logger
from llm_proxy.providers.openai_chatgpt.oauth import (
    PENDING_OAUTH_TTL_SECONDS,
    get_pending_oauth_store,
    parse_callback_url,
)
from llm_proxy.providers.quota import QuotaSubject, get_provider_quota
from llm_proxy.providers.quota.codex_companion import (
    CODEX_CLIENT_ID,
    CompanionCredentials,
    companion_status,
    delete_companion_credentials,
    exchange_codex_authorization_code,
    extract_account_email,
    extract_account_id,
    save_companion_credentials,
    start_codex_companion_flow,
    validate_codex_redirect_uri,
)
from llm_proxy.providers.quota.estimates import estimate_provider_quota
from llm_proxy.services import runtime_services

logger = get_logger(__name__)

router = APIRouter(
    prefix="/providers/{name}/quota",
    tags=["configuration"],
    dependencies=[Depends(require_admin_role)],
)

_CODEX_PROVIDER_TYPE = "openai-chatgpt"


def _invalidate_cache(request: Request, provider_name: str) -> None:
    cache = runtime_services(request).provider_quota_cache()
    if cache is not None:
        cache.invalidate(provider_name)


async def _load_provider(session: AsyncSession, name: str, *, decrypt: bool = False) -> Any:
    provider = await get_config_repository(session).get_provider(name, decrypt=decrypt)
    if not provider:
        raise NotFoundError(message=f"Provider '{name}' not found")
    return provider


async def _require_codex_provider(session: AsyncSession, name: str) -> Any:
    provider = await _load_provider(session, name)
    provider_type = (getattr(provider, "type", "") or "").strip().lower()
    if provider_type != _CODEX_PROVIDER_TYPE:
        raise ValidationError(
            message=(
                f"Provider '{name}' has type '{provider.type}'; the Codex companion login "
                f"is only supported for '{_CODEX_PROVIDER_TYPE}'."
            ),
            code="quota_unsupported_provider_type",
        )
    return provider


def _ordered_api_keys(provider: Any, request: Request, provider_type: str) -> tuple[str, ...]:
    """Enabled keys in the key ring's preferred order, without advancing rotation."""
    key_config = build_provider_key_config(provider, provider_type)
    slots = key_slots_from_provider(key_config)
    if not slots:
        return ()
    runtime = runtime_services(request).provider_keys_or_none()
    if runtime is not None:
        ordered = runtime.order_keys(provider.name, slots, None, advance=False)
        if ordered:
            slots = tuple(ordered)
    return tuple(slot.api_key for slot in slots if slot.api_key)


def _subject(provider: Any, request: Request) -> QuotaSubject:
    provider_type = (getattr(provider, "type", "") or "").strip().lower()
    return QuotaSubject(
        name=provider.name,
        provider_type=provider_type,
        base_url=getattr(provider, "base_url", None),
        provider_id=int(getattr(provider, "id", 0) or 0),
        api_keys=_ordered_api_keys(provider, request, provider_type),
    )


async def _with_estimate(
    result: ProviderQuotaRead,
    *,
    provider_name: str,
    request: Request,
    session: AsyncSession,
) -> ProviderQuotaRead:
    """Attach a fresh usage-derived estimate; the upstream cache never stores it."""
    try:
        estimate = await estimate_provider_quota(
            provider_name,
            result,
            session=session,
            config_manager=runtime_services(request).config_manager_or_none(),
        )
    except Exception as exc:
        logger.warning(
            f"Provider quota estimate failed for '{provider_name}': {exc}",
            exc_info=True,
        )
        return result
    return result.model_copy(update={"estimate": estimate})


@router.get("", response_model=ProviderQuotaRead)
async def read_provider_quota(
    request: Request,
    name: str = Path(...),
    force: bool = Query(False),
    session: AsyncSession = get_async_session_dep,
) -> ProviderQuotaRead:
    """Read a provider's subscription quota windows and/or account balances."""
    provider = await _load_provider(session, name, decrypt=True)
    http_client = await get_http_client(request)
    result = await get_provider_quota(
        _subject(provider, request),
        session=session,
        http_client=http_client,
        cache=runtime_services(request).provider_quota_cache(),
        force=force,
    )
    return await _with_estimate(
        result, provider_name=provider.name, request=request, session=session
    )


@router.post("/refresh", response_model=ProviderQuotaRead)
async def refresh_provider_quota(
    request: Request,
    name: str = Path(...),
    session: AsyncSession = get_async_session_dep,
) -> ProviderQuotaRead:
    """Force a fresh upstream quota fetch, bypassing the TTL cache."""
    provider = await _load_provider(session, name, decrypt=True)
    http_client = await get_http_client(request)
    result = await get_provider_quota(
        _subject(provider, request),
        session=session,
        http_client=http_client,
        cache=runtime_services(request).provider_quota_cache(),
        force=True,
    )
    return await _with_estimate(
        result, provider_name=provider.name, request=request, session=session
    )


@router.get("/companion/status", response_model=ProviderQuotaCompanionStatusRead)
async def get_codex_companion_status(
    name: str = Path(...),
    session: AsyncSession = get_async_session_dep,
) -> ProviderQuotaCompanionStatusRead:
    """Non-secret status of the provider's stored Codex companion login."""
    provider = await _require_codex_provider(session, name)
    return await companion_status(session, provider.id)


@router.post("/companion/start", response_model=ProviderQuotaCompanionStartResponse)
async def start_codex_companion(
    request: Request,
    body: ProviderQuotaCompanionStartRequest | None = None,
    name: str = Path(...),
    session: AsyncSession = get_async_session_dep,
) -> ProviderQuotaCompanionStartResponse:
    """Start the Codex companion OAuth flow (PKCE S256, no ``resource`` parameter)."""
    await _require_codex_provider(session, name)
    payload = body or ProviderQuotaCompanionStartRequest()
    redirect_uri = validate_codex_redirect_uri(payload.redirect_uri)
    tx, authorization_url = await start_codex_companion_flow(
        provider_name=name,
        redirect_uri=redirect_uri,
        redis_client=runtime_services(request).redis_client(),
    )
    return ProviderQuotaCompanionStartResponse(
        authorization_url=authorization_url,
        state=tx.state,
        redirect_uri=redirect_uri,
        expires_in=PENDING_OAUTH_TTL_SECONDS,
    )


@router.post("/companion/complete", response_model=ProviderQuotaCompanionStatusRead)
async def complete_codex_companion(
    body: ProviderQuotaCompanionCompleteRequest,
    request: Request,
    name: str = Path(...),
    session: AsyncSession = get_async_session_dep,
) -> ProviderQuotaCompanionStatusRead:
    """Complete the Codex companion login from a pasted callback URL or query string."""
    provider = await _require_codex_provider(session, name)
    parsed = parse_callback_url(body.callback_url)
    if parsed["error"]:
        raise ValidationError(
            message=parsed["error_description"] or parsed["error"] or "OAuth error",
            code="oauth_authorization_denied",
        )
    code = parsed["code"]
    state = parsed["state"]
    if not code or not state:
        raise ValidationError(
            message="The callback URL must contain both 'code' and 'state'.",
            code="oauth_missing_parameters",
        )
    tx = await get_pending_oauth_store().pop(
        state, redis_client=runtime_services(request).redis_client()
    )
    if tx is None or tx.provider_name != name or tx.client_id != CODEX_CLIENT_ID:
        raise ValidationError(
            message="Invalid or expired Codex companion sign-in state. Start the sign-in again.",
            code="oauth_invalid_state",
        )

    http_client = await get_http_client(request)
    payload = await exchange_codex_authorization_code(
        code=code,
        code_verifier=tx.code_verifier,
        redirect_uri=tx.redirect_uri,
        http_client=http_client,
    )
    expires_at = datetime.fromtimestamp(time.time() + payload.expires_in, tz=UTC)
    await save_companion_credentials(
        session,
        provider.id,
        CompanionCredentials(
            access_token=payload.access_token,
            refresh_token=payload.refresh_token,
            expires_at=expires_at,
            account_id=extract_account_id(payload.access_token, payload.id_token),
            account_email=extract_account_email(payload.id_token),
        ),
    )
    await session.commit()
    _invalidate_cache(request, provider.name)
    return await companion_status(session, provider.id)


@router.delete("/companion")
async def delete_codex_companion(
    request: Request,
    name: str = Path(...),
    session: AsyncSession = get_async_session_dep,
) -> dict[str, str]:
    """Delete the provider's stored Codex companion login."""
    provider = await _require_codex_provider(session, name)
    existed = await delete_companion_credentials(session, provider.id)
    await session.commit()
    _invalidate_cache(request, provider.name)
    if existed:
        return {"message": f"Removed the Codex companion login for provider '{name}'."}
    return {"message": f"No Codex companion login was stored for provider '{name}'."}
