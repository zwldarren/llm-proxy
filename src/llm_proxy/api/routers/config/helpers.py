from typing import Any

from fastapi import Request
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import AsyncSession

from llm_proxy.api.dependencies import get_config_manager
from llm_proxy.config.types.provider import ProviderApiKeyConfig, ProviderConfig
from llm_proxy.database import ConfigRepository


def get_config_repository(session: AsyncSession) -> ConfigRepository:
    return ConfigRepository(session)


def build_provider_key_config(provider: Any, provider_type: str) -> ProviderConfig:
    """Project a decrypted provider ORM row onto the key-ring ``ProviderConfig`` view."""
    return ProviderConfig(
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


async def commit_and_reload(session: AsyncSession, request: Request) -> None:
    """Commit before reloading the in-memory config cache."""
    await session.commit()
    await get_config_manager(request).reload()


def _extract_metadata_fields(
    metadata: dict | None,
    fields_to_extract: list[str],
) -> tuple[dict, dict]:
    """Split named fields out of a copy of ``metadata``."""
    metadata = metadata.copy() if metadata else {}

    extracted = {}
    for field in fields_to_extract:
        if field in metadata:
            extracted[field] = metadata.pop(field)
    return metadata, extracted
