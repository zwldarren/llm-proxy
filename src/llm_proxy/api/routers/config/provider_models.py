import httpx2
from fastapi import APIRouter, Depends, Request
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import AsyncSession

from llm_proxy.api.dependencies import get_async_session_dep, get_http_client, require_admin_role
from llm_proxy.api.routers.config.helpers import get_config_repository
from llm_proxy.api.schemas.providers import ProviderModelsResponse
from llm_proxy.config.types.provider import ProviderApiKeyConfig, ProviderConfig
from llm_proxy.core.adapter import get_adapter
from llm_proxy.core.errors.classification import is_key_level_status
from llm_proxy.core.exceptions import (
    AdapterNotFoundError,
    NotFoundError,
    ProviderError,
    ValidationError,
)
from llm_proxy.core.provider_keys import key_slots_from_provider, provider_requires_key
from llm_proxy.providers.base import BaseHttpProvider
from llm_proxy.services import runtime_services

router = APIRouter(
    prefix="/providers/{name}/models",
    tags=["configuration"],
    dependencies=[Depends(require_admin_role)],
)

# Providers that list models without an API key: vLLM and SGLang serve
# /v1/models unauthenticated unless started with --api-key, and openai-chatgpt
# uses stored OAuth credentials instead of ``api_key``.
_NO_AUTH_PROVIDERS: frozenset[str] = frozenset({"ollama", "vllm", "sglang", "openai-chatgpt"})


@router.get("", response_model=ProviderModelsResponse)
async def list_provider_models(
    name: str,
    request: Request,
    session: AsyncSession = get_async_session_dep,
) -> ProviderModelsResponse:
    """Fetch the provider's available model IDs from its upstream models API."""
    repo = get_config_repository(session)
    provider = await repo.get_provider(name, decrypt=True)
    if not provider:
        raise NotFoundError(message=f"Provider '{name}' not found")

    provider_type = provider.type.strip().lower()
    base_url = provider.base_url
    runtime = runtime_services(request).provider_keys()

    key_config = ProviderConfig(
        type=provider_type,
        api_key=SecretStr(getattr(provider, "api_key", "") or ""),
        api_keys=[
            ProviderApiKeyConfig(
                id=row.id,
                label=row.label,
                api_key=SecretStr(row.api_key or ""),
                weight=row.weight,
                enabled=row.enabled,
            )
            for row in (getattr(provider, "api_keys", None) or [])
        ],
    )
    slots = key_slots_from_provider(key_config)
    requires_key = provider_requires_key(key_config)
    if provider_type not in _NO_AUTH_PROVIDERS and not slots:
        if requires_key:
            raise ProviderError(
                message=f"Provider '{name}' has no available API key to fetch models.",
                error_type="api_error",
                status_code=503,
                provider_name=name,
            )
        raise ValidationError(message=f"Provider '{name}' requires an API key to fetch models.")

    if slots:
        order = runtime.order_keys(name, slots, None, advance=False)
        if not order:
            raise ProviderError(
                message=f"Provider '{name}' has no available API key to fetch models.",
                error_type="api_error",
                status_code=503,
                provider_name=name,
            )
    else:
        order = [None]

    try:
        http_client = await get_http_client(request)
        models = None
        for index, slot in enumerate(order):
            try:
                adapter = get_adapter(
                    provider_type,
                    provider_name=name,
                    api_key=slot.api_key if slot is not None else "",
                    base_url=base_url,
                    http_client=http_client,
                )
            except AdapterNotFoundError as e:
                raise ValidationError(message=f"Unsupported provider type: {provider_type}") from e

            if not isinstance(adapter, BaseHttpProvider):
                raise ValidationError(
                    message=f"Provider type '{provider_type}' does not support model listing."
                )
            try:
                models = await adapter.list_models(client=http_client)
                break
            except httpx2.HTTPStatusError as exc:
                status = exc.response.status_code if exc.response is not None else None
                if slot is not None and is_key_level_status(status):
                    runtime.record_failure(name, slot, status)
                    if index + 1 < len(order):
                        continue
                raise ProviderError(
                    message=(
                        "Failed to fetch models from provider API. Check provider configuration."
                    ),
                    error_type="api_error",
                    status_code=502,
                ) from None

        if models is None:
            raise ProviderError(
                message="Failed to fetch models from provider API. Check provider configuration.",
                error_type="api_error",
                status_code=502,
            )
        return ProviderModelsResponse(
            provider_name=name,
            provider_type=provider_type,
            models=models,
        )
    except httpx2.RequestError:
        raise ProviderError(
            message="Network error when connecting to provider API.",
            error_type="network_error",
            status_code=502,
        ) from None
    except ValueError:
        raise ValidationError(message="Invalid provider response format.") from None
