"""Public model catalog for the model plaza.

Display-only fields for any authenticated user (viewers included); pricing and
admin configuration are not exposed.
"""

from fastapi import APIRouter, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from llm_proxy.api.dependencies import get_async_session_dep, require_authenticated
from llm_proxy.api.routers.config.helpers import get_config_repository
from llm_proxy.api.schemas.models import (
    ModelCatalogEntry,
    derive_model_capabilities,
    read_model_status,
)
from llm_proxy.core.request_facts import get_request_identity
from llm_proxy.database import UserRepository
from llm_proxy.observability.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(
    prefix="/api/catalog", tags=["catalog"], dependencies=[Depends(require_authenticated)]
)


@router.get("/models", response_model=list[ModelCatalogEntry])
async def list_model_catalog(
    request: Request,
    session: AsyncSession = get_async_session_dep,
) -> list[ModelCatalogEntry]:
    """List models with display-oriented metadata for the model plaza.

    Any authenticated user sees the catalog. A non-admin with a per-user model
    allowlist sees only those models, mirroring request-time enforcement.
    """
    repo = get_config_repository(session)
    models = await repo.get_all_models()

    # ``None`` means unrestricted; only non-admins carry an allowlist.
    allowed_names: set[str] | None = None
    identity = get_request_identity(request)
    if identity.user:
        user = await UserRepository(session).get_by_username(identity.user)
        if user and user.role != "admin" and user.allowed_models is not None:
            allowed_names = set(user.allowed_models)

    entries: list[ModelCatalogEntry] = []
    for model in models:
        if allowed_names is not None and model.name not in allowed_names:
            continue
        provider_names = [
            mapping.provider.name
            for mapping in model.provider_mappings
            if mapping.provider is not None
        ]
        entries.append(
            ModelCatalogEntry(
                name=model.name,
                icon_url=model.icon_url,
                description=model.description,
                homepage_url=model.homepage_url,
                context_length=model.context_length,
                max_output_tokens=model.max_output_tokens,
                capabilities=derive_model_capabilities(model),
                status=read_model_status(model.name, model.status),
                family=model.family,
                knowledge=model.knowledge,
                release_date=model.release_date,
                quality_tier=model.quality_tier,
                provider_names=provider_names,
            )
        )
    return entries
