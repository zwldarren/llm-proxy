import asyncio
from typing import Any

from fastapi import APIRouter, Depends, Path, Request
from sqlalchemy import inspect as sa_inspect
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from llm_proxy.api.dependencies import get_async_session_dep, require_admin_role
from llm_proxy.api.routers.config.helpers import (
    _extract_metadata_fields,
    commit_and_reload,
    get_config_repository,
)
from llm_proxy.api.routers.config.models import model_record_to_read
from llm_proxy.api.schemas.providers import (
    ProviderApiKeyRead,
    ProviderCreate,
    ProviderDetails,
    ProviderKeyCooldownRead,
    ProviderKeyResetResponse,
    ProviderKeyReveal,
    ProviderOAuthStatusRead,
    ProviderRead,
    ProviderTypeRead,
    ProviderUpdate,
    mask_api_key,
)
from llm_proxy.core.adapter import list_provider_types
from llm_proxy.core.exceptions import (
    ConflictError,
    EncryptionError,
    NotFoundError,
    ValidationError,
)
from llm_proxy.core.provider_keys import KeyCooldownSnapshot
from llm_proxy.core.request_facts import get_request_identity
from llm_proxy.http.client import validate_admin_url, validate_server_url
from llm_proxy.observability.log_intake import record_key_reveal
from llm_proxy.observability.logger import get_logger
from llm_proxy.providers.openai_chatgpt.token_manager import get_oauth_token_manager
from llm_proxy.services import runtime_services

logger = get_logger(__name__)

router = APIRouter(
    prefix="/providers", tags=["configuration"], dependencies=[Depends(require_admin_role)]
)


def _extract_oauth_status(provider: Any) -> ProviderOAuthStatusRead | None:
    """Build non-secret OAuth status without triggering lazy loads on ORM rows."""
    provider_type = (getattr(provider, "type", "") or "").strip().lower()
    if provider_type != "openai-chatgpt":
        return None
    if hasattr(provider, "_sa_instance_state"):
        state = sa_inspect(provider)
        if "oauth_credential" in state.unloaded:
            return ProviderOAuthStatusRead(connected=False)
    return ProviderOAuthStatusRead.from_credential(getattr(provider, "oauth_credential", None))


def _provider_key_reads(
    provider: Any, key_states: dict[int | str, KeyCooldownSnapshot] | None = None
) -> list[ProviderApiKeyRead]:
    """Build the sanitized key list with current process-local cooldowns."""
    states = key_states or {}
    rows = list(getattr(provider, "api_keys", None) or [])
    reads: list[ProviderApiKeyRead] = []
    if rows:
        ordered = sorted(rows, key=lambda row: (row.id is None, row.id or 0))
        for row in ordered:
            identity: int | str = row.id if row.id is not None else "legacy"
            state = states.get(identity)
            cooldown = ProviderKeyCooldownRead.model_validate(state) if state else None
            reads.append(
                ProviderApiKeyRead(
                    id=row.id,
                    label=row.label,
                    masked_api_key=mask_api_key(row.api_key),
                    weight=row.weight,
                    enabled=row.enabled,
                    cooldown=cooldown,
                )
            )
        return reads
    # Test doubles / pre-migration in-memory rows may carry only the singular key.
    legacy_key = getattr(provider, "api_key", "") or ""
    if legacy_key:
        state = states.get("legacy")
        cooldown = ProviderKeyCooldownRead.model_validate(state) if state else None
        reads.append(
            ProviderApiKeyRead(
                id=None,
                label=None,
                masked_api_key=mask_api_key(legacy_key),
                weight=1.0,
                enabled=True,
                cooldown=cooldown,
            )
        )
    return reads


def provider_record_to_read(
    provider, key_states: dict[int | str, KeyCooldownSnapshot] | None = None
) -> ProviderRead:
    remaining, extracted = _extract_metadata_fields(
        provider.provider_metadata,
        ["parameter_overrides", "endpoint_base_urls", "native_web_search", "app_attribution"],
    )

    endpoint_base_urls = extracted.get("endpoint_base_urls")
    endpoint_base_urls_typed = {}
    if isinstance(endpoint_base_urls, dict):
        endpoint_base_urls_typed = {
            k: str(v) for k, v in endpoint_base_urls.items() if isinstance(v, str)
        }

    return ProviderRead(
        id=provider.id,
        name=provider.name,
        type=provider.type,
        base_url=provider.base_url,
        api_key=provider.api_key or "",
        api_keys=_provider_key_reads(provider, key_states),
        api_version=provider.api_version,
        timeout=provider.timeout,
        rate_limit=provider.rate_limit,
        custom_headers=provider.custom_headers or {},
        provider_models=provider.provider_models or [],
        enabled=provider.enabled,
        priority=provider.priority,
        provider_metadata=remaining or {},
        parameter_overrides=extracted.get("parameter_overrides", {}),
        endpoint_base_urls=endpoint_base_urls_typed,
        native_web_search=extracted.get("native_web_search", False),
        app_attribution=extracted.get("app_attribution") or {},
        icon_url=provider.icon_url,
        oauth_status=_extract_oauth_status(provider),
    )


def _key_states_for(request: Request, provider_name: str) -> dict[int | str, KeyCooldownSnapshot]:
    runtime = runtime_services(request).provider_keys_or_none()
    return runtime.states_for_provider(provider_name) if runtime is not None else {}


def _validate_provider_urls(data: dict[str, Any]) -> None:
    """Validate provider URLs: admin endpoints allow self-hosted hosts; icon_url stays strict."""
    base_url = data.get("base_url")
    if base_url:
        validate_admin_url(base_url, label="provider base_url")

    endpoint_base_urls = data.get("endpoint_base_urls")
    if isinstance(endpoint_base_urls, dict):
        for endpoint, url in endpoint_base_urls.items():
            if url:
                validate_admin_url(
                    str(url),
                    label=f"endpoint base_url '{endpoint}'",
                )

    icon_url = data.get("icon_url")
    if icon_url:
        validate_server_url(icon_url, label="provider icon_url")


async def _validate_provider_urls_async(data: dict[str, Any]) -> None:
    """Run the SSRF checks in a thread; DNS resolution blocks."""
    await asyncio.to_thread(_validate_provider_urls, data)


@router.get("", response_model=list[ProviderRead])
async def list_providers(
    request: Request,
    session: AsyncSession = get_async_session_dep,
) -> list[ProviderRead]:
    repo = get_config_repository(session)
    providers = await repo.get_all_providers()
    runtime = runtime_services(request).provider_keys_or_none()
    return [
        provider_record_to_read(
            p, runtime.states_for_provider(p.name) if runtime is not None else None
        )
        for p in providers
    ]


@router.get("/provider-types", response_model=list[ProviderTypeRead])
async def list_provider_types_endpoint(
    request: Request,
) -> list[ProviderTypeRead]:
    """List provider types from the adapter registry, with branding metadata.

    Registered before the ``/{name:path}`` catch-all so the literal
    ``provider-types`` path is not read as a provider name.
    """
    return [ProviderTypeRead.model_validate(info) for info in list_provider_types()]


@router.get("/{name:path}", response_model=ProviderDetails)
async def get_provider(
    request: Request,
    session: AsyncSession = get_async_session_dep,
    name: str = Path(...),
) -> ProviderDetails:
    repo = get_config_repository(session)
    provider = await repo.get_provider_with_models(name)
    if not provider:
        raise NotFoundError(message=f"Provider '{name}' not found")

    models_data = [model_record_to_read(m.model) for m in provider.model_provider_mappings]

    read = provider_record_to_read(provider, _key_states_for(request, name))
    return ProviderDetails(
        **read.model_dump(),
        # model_dump() drops the excluded api_key; pass it so masked_api_key
        # stays populated (it is never serialized).
        api_key=read.api_key,
        models=models_data,
    )


@router.post("", response_model=ProviderRead)
async def create_provider(
    provider_data: ProviderCreate,
    request: Request,
    session: AsyncSession = get_async_session_dep,
) -> ProviderRead:
    data = provider_data.model_dump()
    await _validate_provider_urls_async(data)

    repo = get_config_repository(session)
    try:
        provider = await repo.create_provider(**data)

        await commit_and_reload(session, request)
        refreshed = await repo.get_provider(provider_data.name)
        if refreshed is not None:
            provider = refreshed

        return provider_record_to_read(provider, _key_states_for(request, provider.name))
    except EncryptionError:
        # Fail closed: encryption failures must surface as a sanitized 5xx,
        # not be masked as a 400 validation error.
        raise
    except IntegrityError:
        raise ConflictError(
            message=(
                f"Provider '{data.get('name')}' already exists. "
                "Please use a unique name or update the existing provider."
            ),
        ) from None
    except Exception as e:
        logger.error(f"Failed to create provider '{data.get('name')}': {e}", exc_info=e)
        raise ValidationError(
            message=f"Failed to create provider: {e}",
        ) from e


def _reveal_key(request: Request, provider: Any, row: Any | None) -> ProviderKeyReveal:
    """Audit one key reveal and build the response from *row* (or the legacy key)."""
    identity = get_request_identity(request)
    record_key_reveal(
        request,
        actor=identity.display_name or "unknown",
        provider_name=provider.name,
    )
    if row is not None:
        return ProviderKeyReveal(
            name=provider.name,
            api_key=row.api_key or "",
            key_id=row.id,
            label=row.label,
        )
    return ProviderKeyReveal(name=provider.name, api_key=provider.api_key or "")


@router.post(
    "/{name:path}/api-key/reveal",
    response_model=ProviderKeyReveal,
    response_model_exclude_none=True,
)
async def reveal_provider_api_key(
    request: Request,
    session: AsyncSession = get_async_session_dep,
    name: str = Path(...),
) -> ProviderKeyReveal:
    """Reveal a provider's first plaintext API key.

    The only endpoint returning plaintext for the singular key; list/detail/update
    responses carry ``masked_api_key``. Every reveal is audited
    (``event_type=DATA_ACCESS``).
    """
    repo = get_config_repository(session)
    provider = await repo.get_provider(name)
    if not provider:
        raise NotFoundError(message=f"Provider '{name}' not found")

    rows = sorted(
        getattr(provider, "api_keys", None) or [],
        key=lambda row: (row.id is None, row.id or 0),
    )
    return _reveal_key(request, provider, rows[0] if rows else None)


@router.post("/{name:path}/keys/{key_id}/reveal", response_model=ProviderKeyReveal)
async def reveal_provider_key(
    request: Request,
    session: AsyncSession = get_async_session_dep,
    name: str = Path(...),
    key_id: int = Path(...),
) -> ProviderKeyReveal:
    """Reveal one key of a provider's ring; audited like the legacy endpoint."""
    repo = get_config_repository(session)
    provider = await repo.get_provider(name)
    if not provider:
        raise NotFoundError(message=f"Provider '{name}' not found")
    rows = getattr(provider, "api_keys", None) or []
    row = next((item for item in rows if item.id == key_id), None)
    if row is None:
        raise NotFoundError(message=f"Provider key {key_id} not found for '{name}'")

    return _reveal_key(request, provider, row)


@router.post("/{name:path}/keys/{key_id}/reset", response_model=ProviderKeyResetResponse)
async def reset_provider_key_cooldown(
    request: Request,
    name: str = Path(...),
    key_id: int = Path(...),
) -> ProviderKeyResetResponse:
    """Clear the process-local cooldown of one provider key."""
    runtime = runtime_services(request).provider_keys_or_none()
    reset = runtime.reset_key(name, key_id) if runtime is not None else False
    return ProviderKeyResetResponse(
        name=name,
        key_id=key_id,
        reset=reset,
        message="Key cooldown cleared" if reset else "Key was not cooling",
    )


@router.put("/{name:path}", response_model=ProviderRead)
async def update_provider(
    provider_data: ProviderUpdate,
    request: Request,
    session: AsyncSession = get_async_session_dep,
    name: str = Path(...),
) -> ProviderRead:
    data = provider_data.model_dump(exclude_unset=True)
    await _validate_provider_urls_async(data)

    rotated_key_ids = [
        entry.get("id")
        for entry in (data.get("api_keys") or [])
        if entry.get("id") is not None and (entry.get("api_key") or "").strip()
    ]
    legacy_rotated = bool((data.get("api_key") or "").strip())

    repo = get_config_repository(session)
    provider = await repo.update_provider(name, **data)
    if not provider:
        raise NotFoundError(message=f"Provider '{name}' not found")

    await commit_and_reload(session, request)
    get_oauth_token_manager().invalidate(name)
    quota_cache = runtime_services(request).provider_quota_cache()
    if quota_cache is not None:
        quota_cache.invalidate(name)

    # The update path leaves the key encrypted; re-read so the response
    # carries a meaningful masked key (plaintext never leaves the server).
    provider = await repo.get_provider(name)
    runtime = runtime_services(request).provider_keys_or_none()
    if runtime is not None:
        for key_id in rotated_key_ids:
            runtime.reset_key(name, int(key_id))
        if legacy_rotated:
            rows = sorted(
                getattr(provider, "api_keys", None) or [],
                key=lambda row: (row.id is None, row.id or 0),
            )
            runtime.reset_key(name, rows[0].id if rows else None)
    return provider_record_to_read(provider, _key_states_for(request, name))


@router.delete("/{name:path}")
async def delete_provider(
    request: Request,
    session: AsyncSession = get_async_session_dep,
    name: str = Path(...),
) -> dict[str, str]:
    repo = get_config_repository(session)
    success = await repo.delete_provider(name)
    if not success:
        raise NotFoundError(message=f"Provider '{name}' not found")

    await commit_and_reload(session, request)
    get_oauth_token_manager().invalidate(name)
    quota_cache = runtime_services(request).provider_quota_cache()
    if quota_cache is not None:
        quota_cache.invalidate(name)

    return {"message": f"Provider '{name}' deleted successfully"}
