"""Model configuration API endpoints."""

from typing import Any

from fastapi import APIRouter, Depends, Path, Request
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from llm_proxy.api.dependencies import (
    get_async_session_dep,
    require_admin_role,
    require_authenticated,
)
from llm_proxy.api.routers.config.helpers import (
    _extract_metadata_fields,
    commit_and_reload,
    get_config_repository,
)
from llm_proxy.api.schemas.models import (
    ModelBatchDeleteRequest,
    ModelBatchDeleteResponse,
    ModelBatchFailure,
    ModelBatchImportRequest,
    ModelBatchImportResponse,
    ModelBatchUpdateRequest,
    ModelBatchUpdateResponse,
    ModelCreate,
    ModelProviderMapping,
    ModelRead,
    ModelUpdate,
    read_model_status,
)
from llm_proxy.core.exceptions import ConflictError, NotFoundError, ValidationError
from llm_proxy.core.request_facts import get_request_identity
from llm_proxy.database import UserRepository
from llm_proxy.database.tables import ModelProviderRecord
from llm_proxy.observability.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(
    prefix="/models", tags=["configuration"], dependencies=[Depends(require_admin_role)]
)


# Public, read-only endpoint accessible to any authenticated user (admin or
# viewer). It exposes only model names so non-admin users can populate the
# API-key model allowlist dropdown without seeing full config (pricing,
# provider mappings, etc.). A non-admin with a per-user model allowlist sees
# only the names within that allowlist (filtered to configured models).
public_router = APIRouter(
    prefix="/model-names", tags=["configuration"], dependencies=[Depends(require_authenticated)]
)


@public_router.get("", response_model=list[str])
async def list_model_names(
    request: Request,
    session: AsyncSession = get_async_session_dep,
) -> list[str]:
    """List model names available to the current user for API-key configuration.

    Accessible to any authenticated user. Admins and unrestricted users see
    every configured model name; a non-admin with a per-user model allowlist
    sees only the names within that allowlist (filtered to models that still
    exist, preserving the admin-defined order).
    """
    repo = get_config_repository(session)
    models = await repo.get_all_models()
    all_names = [m.name for m in models]
    existing = set(all_names)

    identity = get_request_identity(request)
    if identity.user:
        user = await UserRepository(session).get_by_username(identity.user)
        if user and user.role != "admin" and user.allowed_models is not None:
            return [name for name in user.allowed_models if name in existing]
    return all_names


def model_record_to_read(model) -> ModelRead:
    """Convert a ModelRecord to ModelRead schema with provider mappings."""
    providers_list = [
        ModelProviderMapping(
            provider_name=mapping.provider.name,
            priority=mapping.priority,
            weight=mapping.weight,
            provider_model_name=mapping.provider_model_name or model.name,
            input_cost_per_1m=mapping.input_cost_per_1m,
            output_cost_per_1m=mapping.output_cost_per_1m,
            cached_read_cost_per_1m=mapping.cached_read_cost_per_1m,
            cached_write_cost_per_1m=mapping.cached_write_cost_per_1m,
            cached_write_long_cost_per_1m=mapping.cached_write_long_cost_per_1m,
            audio_input_cost_per_1m=mapping.audio_input_cost_per_1m,
            audio_output_cost_per_1m=mapping.audio_output_cost_per_1m,
            image_input_cost_per_1m=mapping.image_input_cost_per_1m,
            reasoning_cost_per_1m=mapping.reasoning_cost_per_1m,
            cost_per_image=mapping.cost_per_image,
            audio_cost_per_minute=mapping.audio_cost_per_minute,
            tts_cost_per_1m_chars=mapping.tts_cost_per_1m_chars,
            web_search_cost_per_1k=mapping.web_search_cost_per_1k,
            pricing_tiers=mapping.pricing_tiers,
            pricing_time_windows=mapping.pricing_time_windows,
            service_tier_pricing=mapping.service_tier_pricing,
            parameter_overrides=mapping.parameter_overrides or {},
        )
        for mapping in model.provider_mappings
    ]
    providers_list.sort(key=lambda p: p.priority, reverse=True)

    remaining, extracted = _extract_metadata_fields(model.model_metadata, ["parameter_overrides"])

    return ModelRead(
        id=model.id,
        name=model.name,
        providers=providers_list,
        timeout=model.timeout,
        max_retries=model.max_retries,
        model_metadata=remaining,
        parameter_overrides=extracted.get("parameter_overrides", {}),
        input_cost_per_1m=model.input_cost_per_1m,
        output_cost_per_1m=model.output_cost_per_1m,
        cached_read_cost_per_1m=model.cached_read_cost_per_1m,
        cached_write_cost_per_1m=model.cached_write_cost_per_1m,
        cached_write_long_cost_per_1m=model.cached_write_long_cost_per_1m,
        audio_input_cost_per_1m=model.audio_input_cost_per_1m,
        audio_output_cost_per_1m=model.audio_output_cost_per_1m,
        image_input_cost_per_1m=model.image_input_cost_per_1m,
        reasoning_cost_per_1m=model.reasoning_cost_per_1m,
        cost_per_image=model.cost_per_image,
        audio_cost_per_minute=model.audio_cost_per_minute,
        tts_cost_per_1m_chars=model.tts_cost_per_1m_chars,
        web_search_cost_per_1k=model.web_search_cost_per_1k,
        pricing_tiers=model.pricing_tiers,
        pricing_time_windows=model.pricing_time_windows,
        service_tier_pricing=model.service_tier_pricing,
        icon_url=model.icon_url,
        auto_eligible=model.auto_eligible,
        quality_tier=model.quality_tier,
        routing_assignments=model.routing_assignments,
        supports_images=model.supports_images,
        supports_image_generation=model.supports_image_generation,
        supports_tts=model.supports_tts,
        supports_stt=model.supports_stt,
        supports_embedding=model.supports_embedding,
        supports_rerank=model.supports_rerank,
        supports_realtime=model.supports_realtime,
        supports_systemone=model.supports_systemone,
        attachment=model.attachment,
        reasoning=model.reasoning,
        tool_call=model.tool_call,
        structured_output=model.structured_output,
        temperature=model.temperature,
        experimental=model.experimental,
        open_weights=model.open_weights,
        status=read_model_status(model.name, model.status),
        family=model.family,
        knowledge=model.knowledge,
        release_date=model.release_date,
        max_output_tokens=model.max_output_tokens,
        description=model.description,
        homepage_url=model.homepage_url,
        context_length=model.context_length,
    )


def _build_providers_list(
    providers_data: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert provider data from API schema to repository format."""
    return [
        {
            "provider_name": p["provider_name"],
            "priority": p.get("priority", 0),
            "weight": p.get("weight", 1.0),
            "provider_model_name": p.get("provider_model_name"),
            "input_cost_per_1m": p.get("input_cost_per_1m"),
            "output_cost_per_1m": p.get("output_cost_per_1m"),
            "cached_read_cost_per_1m": p.get("cached_read_cost_per_1m"),
            "cached_write_cost_per_1m": p.get("cached_write_cost_per_1m"),
            "cached_write_long_cost_per_1m": p.get("cached_write_long_cost_per_1m"),
            "audio_input_cost_per_1m": p.get("audio_input_cost_per_1m"),
            "audio_output_cost_per_1m": p.get("audio_output_cost_per_1m"),
            "image_input_cost_per_1m": p.get("image_input_cost_per_1m"),
            "reasoning_cost_per_1m": p.get("reasoning_cost_per_1m"),
            "cost_per_image": p.get("cost_per_image"),
            "audio_cost_per_minute": p.get("audio_cost_per_minute"),
            "tts_cost_per_1m_chars": p.get("tts_cost_per_1m_chars"),
            "web_search_cost_per_1k": p.get("web_search_cost_per_1k"),
            "pricing_tiers": p.get("pricing_tiers"),
            "pricing_time_windows": p.get("pricing_time_windows"),
            "service_tier_pricing": p.get("service_tier_pricing"),
            "parameter_overrides": p.get("parameter_overrides"),
        }
        for p in providers_data
    ]


_BATCH_NON_NULLABLE_BOOL_FIELDS: frozenset[str] = frozenset(
    {
        "auto_eligible",
        "supports_images",
        "supports_image_generation",
        "supports_tts",
        "supports_stt",
        "supports_embedding",
        "supports_rerank",
        "supports_realtime",
        "supports_systemone",
        "attachment",
        "reasoning",
        "tool_call",
        "structured_output",
        "temperature",
        "experimental",
        "open_weights",
    }
)

_BATCH_NULLABLE_SCALAR_FIELDS: frozenset[str] = frozenset(
    {
        "timeout",
        "max_retries",
        "quality_tier",
        "routing_assignments",
        "status",
        "family",
    }
)


@router.get("", response_model=list[ModelRead])
async def list_models(
    request: Request,
    session: AsyncSession = get_async_session_dep,
) -> list[ModelRead]:
    """List all models with their provider mappings."""
    repo = get_config_repository(session)
    models = await repo.get_all_models()
    return [model_record_to_read(m) for m in models]


@router.post("/batch-import", response_model=ModelBatchImportResponse)
async def batch_import_models(
    body: ModelBatchImportRequest,
    request: Request,
    session: AsyncSession = get_async_session_dep,
) -> ModelBatchImportResponse:
    """Import multiple models from a single upstream provider in one transaction."""
    repo = get_config_repository(session)
    provider = await repo.get_provider(body.provider_name, decrypt=False)
    if not provider:
        raise NotFoundError(message=f"Provider '{body.provider_name}' not found")

    existing_models = {m.name: m for m in await repo.get_all_models()}

    created: list[str] = []
    attached: list[str] = []
    skipped: list[str] = []
    failed: list[ModelBatchFailure] = []
    seen_names: set[str] = set()

    for item in body.models:
        if item.name in seen_names:
            skipped.append(item.name)
            continue
        seen_names.add(item.name)

        priority = item.priority if item.priority is not None else body.default_priority
        weight = item.weight if item.weight is not None else body.default_weight

        existing = existing_models.get(item.name)
        if existing is not None:
            if body.conflict_strategy == "skip":
                skipped.append(item.name)
                continue

            already_mapped = any(
                m.provider_id == provider.id for m in (existing.provider_mappings or [])
            )
            if already_mapped:
                skipped.append(item.name)
                continue

            mapping = ModelProviderRecord(
                model_id=existing.id,
                provider_id=provider.id,
                priority=priority,
                weight=weight,
                provider_model_name=item.provider_model_name,
                input_cost_per_1m=item.input_cost_per_1m,
                output_cost_per_1m=item.output_cost_per_1m,
                cached_read_cost_per_1m=item.cached_read_cost_per_1m,
            )
            session.add(mapping)
            attached.append(item.name)
            continue

        provider_mapping: dict[str, Any] = {
            "provider_name": body.provider_name,
            "provider_model_name": item.provider_model_name,
            "priority": priority,
            "weight": weight,
            "input_cost_per_1m": item.input_cost_per_1m,
            "output_cost_per_1m": item.output_cost_per_1m,
            "cached_read_cost_per_1m": item.cached_read_cost_per_1m,
        }
        model_kwargs: dict[str, Any] = {}
        if item.description is not None:
            model_kwargs["description"] = item.description
        if item.context_length is not None:
            model_kwargs["context_length"] = item.context_length
        for bool_field in (
            "supports_images",
            "supports_image_generation",
            "supports_embedding",
            "supports_tts",
            "supports_stt",
            "reasoning",
            "tool_call",
            "structured_output",
        ):
            val = getattr(item, bool_field)
            if val is not None:
                model_kwargs[bool_field] = val

        try:
            created_model = await repo.create_model(
                name=item.name,
                providers=[provider_mapping],
                **model_kwargs,
            )
            if not created_model:
                failed.append(
                    ModelBatchFailure(name=item.name, reason="Failed to create model mapping")
                )
                continue
            existing_models[item.name] = created_model
            created.append(item.name)
        except Exception as exc:
            logger.warning(f"Batch import failed for model '{item.name}': {exc}")
            failed.append(ModelBatchFailure(name=item.name, reason=str(exc)))

    if created or attached:
        await session.flush()
        await commit_and_reload(session, request)

    return ModelBatchImportResponse(
        created_count=len(created),
        attached_count=len(attached),
        skipped_count=len(skipped),
        failed_count=len(failed),
        created=created,
        attached=attached,
        skipped=skipped,
        failed=failed,
    )


@router.post("/batch-update", response_model=ModelBatchUpdateResponse)
async def batch_update_models(
    body: ModelBatchUpdateRequest,
    request: Request,
    session: AsyncSession = get_async_session_dep,
) -> ModelBatchUpdateResponse:
    """Apply partial field updates and/or a provider mapping mutation to multiple models."""
    repo = get_config_repository(session)

    raw_updates = body.model_dump(exclude_unset=True)
    raw_updates.pop("names", None)
    raw_updates.pop("provider_operation", None)

    scalar_updates: dict[str, Any] = {}
    for field, value in raw_updates.items():
        if field in _BATCH_NON_NULLABLE_BOOL_FIELDS:
            if value is not None:
                scalar_updates[field] = value
        elif field in _BATCH_NULLABLE_SCALAR_FIELDS:
            if field == "family" and isinstance(value, str):
                scalar_updates[field] = value.strip() or None
            else:
                scalar_updates[field] = value

    provider_op = body.provider_operation
    if not scalar_updates and provider_op is None:
        raise ValidationError(
            message="At least one update field or provider operation must be specified"
        )

    target_provider = None
    if provider_op is not None:
        if provider_op.action == "update_priority" and (
            provider_op.priority is None and provider_op.weight is None
        ):
            raise ValidationError(
                message="priority or weight is required for update_priority action"
            )
        if provider_op.action == "add":
            target_provider = await repo.get_provider(provider_op.provider_name, decrypt=False)
            if not target_provider:
                raise NotFoundError(message=f"Provider '{provider_op.provider_name}' not found")

    updated: list[str] = []
    skipped: list[str] = []
    failed: list[ModelBatchFailure] = []
    seen_names: set[str] = set()

    for name in body.names:
        if name in seen_names:
            continue
        seen_names.add(name)

        model = await repo.get_model_with_provider(name)
        if not model:
            failed.append(ModelBatchFailure(name=name, reason="Model not found"))
            continue

        mutated = False
        if provider_op is not None:
            mappings = list(model.provider_mappings or [])
            matching = [
                m for m in mappings if m.provider and m.provider.name == provider_op.provider_name
            ]
            if provider_op.action == "add":
                assert target_provider is not None
                if not matching:
                    template = (provider_op.provider_model_name_template or "{name}").strip()
                    upstream_name = (
                        template.replace("{name}", model.name) if template else model.name
                    )
                    new_mapping = ModelProviderRecord(
                        model_id=model.id,
                        provider_id=target_provider.id,
                        priority=provider_op.priority if provider_op.priority is not None else 0,
                        weight=provider_op.weight if provider_op.weight is not None else 1.0,
                        provider_model_name=upstream_name,
                    )
                    session.add(new_mapping)
                    mutated = True
            elif provider_op.action == "remove":
                if matching:
                    if len(matching) >= len(mappings):
                        failed.append(
                            ModelBatchFailure(
                                name=name,
                                reason="Cannot remove the only remaining provider mapping",
                            )
                        )
                        continue
                    for mapping in matching:
                        model.provider_mappings.remove(mapping)
                        await session.delete(mapping)
                    mutated = True
            elif provider_op.action == "update_priority":
                if matching:
                    for mapping in matching:
                        if provider_op.priority is not None:
                            mapping.priority = provider_op.priority
                        if provider_op.weight is not None:
                            mapping.weight = provider_op.weight
                    mutated = True

        for field, value in scalar_updates.items():
            setattr(model, field, value)
            mutated = True

        if mutated:
            updated.append(name)
        else:
            skipped.append(name)

    if updated:
        await session.flush()
        await commit_and_reload(session, request)

    return ModelBatchUpdateResponse(
        updated_count=len(updated),
        skipped_count=len(skipped),
        failed_count=len(failed),
        updated=updated,
        skipped=skipped,
        failed=failed,
    )


@router.post("/batch-delete", response_model=ModelBatchDeleteResponse)
async def batch_delete_models(
    body: ModelBatchDeleteRequest,
    request: Request,
    session: AsyncSession = get_async_session_dep,
) -> ModelBatchDeleteResponse:
    """Delete multiple models in one transaction."""
    repo = get_config_repository(session)

    deleted: list[str] = []
    not_found: list[str] = []
    seen_names: set[str] = set()

    for name in body.names:
        if name in seen_names:
            continue
        seen_names.add(name)

        if await repo.delete_model(name):
            deleted.append(name)
        else:
            not_found.append(name)

    if deleted:
        await session.flush()
        await commit_and_reload(session, request)

    return ModelBatchDeleteResponse(
        deleted_count=len(deleted),
        not_found_count=len(not_found),
        deleted=deleted,
        not_found=not_found,
    )


@router.get("/{name:path}", response_model=ModelRead)
async def get_model(
    request: Request,
    session: AsyncSession = get_async_session_dep,
    name: str = Path(...),
) -> ModelRead:
    """Get a specific model with its provider mappings."""
    repo = get_config_repository(session)
    model = await repo.get_model_with_provider(name)
    if not model:
        raise NotFoundError(message=f"Model '{name}' not found")
    return model_record_to_read(model)


@router.post("", response_model=ModelRead)
async def create_model(
    model_data: ModelCreate,
    request: Request,
    session: AsyncSession = get_async_session_dep,
) -> ModelRead:
    """Create a new model with multi-provider support."""
    repo = get_config_repository(session)
    try:
        data = model_data.model_dump()

        name = data.pop("name", None)
        if not name:
            raise ValidationError(message="name is required")

        providers_data = data.pop("providers", None)
        if not providers_data:
            raise ValidationError(message="At least one provider is required")

        providers_list = _build_providers_list(providers_data)

        model = await repo.create_model(
            name=name,
            providers=providers_list,
            **data,
        )
        if not model:
            raise ValidationError(message="No valid providers found")

        loaded_model = await repo.get_model_with_provider(model.name)
        if not loaded_model:
            raise NotFoundError(message="Failed to load created model")

        await commit_and_reload(session, request)

        return model_record_to_read(loaded_model)
    except IntegrityError:
        raise ConflictError(
            message=(
                f"Model '{model_data.name}' already exists. "
                "Please use a unique name or update the existing model."
            ),
        ) from None
    except Exception as e:
        logger.error(f"Failed to create model '{model_data.name}': {e}", exc_info=e)
        raise ValidationError(
            message=f"Failed to create model: {e}",
        ) from None


@router.put("/{name:path}", response_model=ModelRead)
async def update_model(
    model_data: ModelUpdate,
    request: Request,
    session: AsyncSession = get_async_session_dep,
    name: str = Path(...),
) -> ModelRead:
    """Update a model configuration.

    Can update providers list to add/remove/reorder providers.
    """
    repo = get_config_repository(session)
    data = model_data.model_dump(exclude_unset=True)

    new_name = data.pop("name", None)
    providers_data = data.pop("providers", None)
    providers_list = _build_providers_list(providers_data) if providers_data is not None else None

    model = await repo.update_model(name, providers=providers_list, new_name=new_name, **data)
    if not model:
        raise NotFoundError(message=f"Model '{name}' not found")

    loaded_model = await repo.get_model_with_provider(model.name)

    await commit_and_reload(session, request)

    return model_record_to_read(loaded_model) if loaded_model else model_record_to_read(model)


@router.delete("/{name:path}")
async def delete_model(
    request: Request,
    session: AsyncSession = get_async_session_dep,
    name: str = Path(...),
) -> dict[str, str]:
    """Delete a model."""
    repo = get_config_repository(session)
    success = await repo.delete_model(name)
    if not success:
        raise NotFoundError(message=f"Model '{name}' not found")

    await commit_and_reload(session, request)

    return {"message": f"Model '{name}' deleted successfully"}
