from typing import Any

from sqlalchemy import delete
from sqlalchemy.orm import selectinload
from sqlalchemy.sql import select

from llm_proxy.config.types.model import MODEL_METADATA_FIELDS
from llm_proxy.database.repositories.base import BaseRepository
from llm_proxy.database.repositories.config_providers import ProviderRepository
from llm_proxy.database.tables import ModelProviderRecord, ModelRecord

# "Leave this field alone" marker for the pricing update path. The models.dev
# sync writes the rates the catalog publishes but must never touch the
# hand-authored time windows (the catalog cannot express them), while the
# pricing-apply path does need to clear them. A plain ``None`` default cannot
# tell those two apart. The name matches the module attribute so pickle/copy
# identity holds.
_UNSET = sentinel("_UNSET")


def _mapping_weight(prov_config: dict[str, Any]) -> float:
    """Weight of a submitted provider mapping; absent/None means neutral ``1.0``.

    An explicit ``0`` is meaningful (last-resort only) and must survive, so this
    cannot be an ``or`` fallback.
    """
    weight = prov_config.get("weight")
    return 1.0 if weight is None else float(weight)


class ModelRepository(BaseRepository):
    def __init__(self, session) -> None:
        super().__init__(session)
        self._provider_repo = ProviderRepository(session)

    def _prepare_model_data(self, **kwargs: Any) -> dict[str, Any]:
        """Moves metadata-backed routing/override fields into model_metadata."""
        metadata_fields = {
            field: kwargs.pop(field, None)
            for field in MODEL_METADATA_FIELDS
            if field != "parameter_overrides"
        }
        prepared = self._prepare_metadata_data(
            kwargs,
            parameter_overrides_key="parameter_overrides",
            metadata_key="model_metadata",
            keys_to_remove=["input_cost_per_1m", "output_cost_per_1m"],
        )
        for field, value in metadata_fields.items():
            if value is not None:
                prepared["model_metadata"][field] = value
        return prepared

    async def _create_provider_mappings(
        self,
        model_id: int,
        providers: list[dict[str, Any]],
    ) -> int:
        """Create ``ModelProviderRecord`` entries; returns the count of valid mappings."""
        provider_names: list[str] = [
            name
            for prov_config in providers
            if (name := prov_config.get("provider_name")) is not None
        ]
        provider_map = await self._provider_repo.get_providers_by_names(provider_names)

        valid_mappings = 0
        for prov_config in providers:
            prov_name = prov_config.get("provider_name")
            if not prov_name:
                continue
            prov = provider_map.get(prov_name)
            if prov:
                mapping = ModelProviderRecord(
                    model_id=model_id,
                    provider_id=prov.id,
                    priority=prov_config.get("priority", 0),
                    weight=_mapping_weight(prov_config),
                    provider_model_name=prov_config.get("provider_model_name"),
                    input_cost_per_1m=prov_config.get("input_cost_per_1m"),
                    output_cost_per_1m=prov_config.get("output_cost_per_1m"),
                    cached_read_cost_per_1m=prov_config.get("cached_read_cost_per_1m"),
                    cached_write_cost_per_1m=prov_config.get("cached_write_cost_per_1m"),
                    cached_write_long_cost_per_1m=prov_config.get("cached_write_long_cost_per_1m"),
                    audio_input_cost_per_1m=prov_config.get("audio_input_cost_per_1m"),
                    audio_output_cost_per_1m=prov_config.get("audio_output_cost_per_1m"),
                    image_input_cost_per_1m=prov_config.get("image_input_cost_per_1m"),
                    reasoning_cost_per_1m=prov_config.get("reasoning_cost_per_1m"),
                    cost_per_image=prov_config.get("cost_per_image"),
                    audio_cost_per_minute=prov_config.get("audio_cost_per_minute"),
                    tts_cost_per_1m_chars=prov_config.get("tts_cost_per_1m_chars"),
                    web_search_cost_per_1k=prov_config.get("web_search_cost_per_1k"),
                    pricing_tiers=prov_config.get("pricing_tiers"),
                    pricing_time_windows=prov_config.get("pricing_time_windows"),
                    service_tier_pricing=prov_config.get("service_tier_pricing"),
                    parameter_overrides=prov_config.get("parameter_overrides"),
                )
                self.session.add(mapping)
                valid_mappings += 1

        return valid_mappings

    async def create_model(
        self,
        name: str,
        providers: list[dict[str, Any]],
        **kwargs: Any,
    ) -> ModelRecord | None:
        """``providers`` dicts carry: provider_name, priority (default 0), weight
        (default 1.0), provider_model_name, per-1M costs, pricing_tiers,
        pricing_time_windows, service_tier_pricing, parameter_overrides.
        Returns None (and deletes the row) when no valid provider is found.
        """
        if not providers:
            return None

        data = self._prepare_model_data(**kwargs)
        data.pop("model_name", None)

        model = ModelRecord(
            name=name,
            **data,
        )
        self.session.add(model)
        await self.session.flush()
        await self.session.refresh(model)

        valid_mappings = await self._create_provider_mappings(model.id, providers)

        if valid_mappings == 0:
            await self.session.delete(model)
            return None

        await self.session.flush()
        await self.session.refresh(model)
        return model

    async def get_model(self, name: str) -> ModelRecord | None:
        stmt = select(ModelRecord).where(ModelRecord.name == name)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_model_with_provider(self, name: str) -> ModelRecord | None:
        stmt = (
            select(ModelRecord)
            .options(
                selectinload(ModelRecord.provider_mappings).selectinload(
                    ModelProviderRecord.provider
                ),
            )
            .where(ModelRecord.name == name)
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_all_models(self) -> list[ModelRecord]:
        stmt = (
            select(ModelRecord)
            .options(
                selectinload(ModelRecord.provider_mappings).joinedload(
                    ModelProviderRecord.provider
                ),
            )
            .order_by(ModelRecord.name)
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def update_model(
        self,
        name: str,
        providers: list[dict[str, Any]] | None = None,
        new_name: str | None = None,
        **kwargs: Any,
    ) -> ModelRecord | None:
        """``providers`` (when given) replaces the existing mappings, same dict
        shape as :meth:`create_model`. ``kwargs`` accept any ModelRecord column,
        including the unit-based pricing fields (cost_per_image,
        audio_cost_per_minute, tts_cost_per_1m_chars, web_search_cost_per_1k,
        image_input_cost_per_1m).
        """
        model = await self.get_model_with_provider(name)
        if not model:
            return None

        if new_name is not None and new_name != name:
            model.name = new_name

        metadata_updates = {
            meta_key: kwargs.pop(meta_key)
            for meta_key in MODEL_METADATA_FIELDS
            if meta_key in kwargs
        }

        if metadata_updates:
            metadata = model.model_metadata.copy() if model.model_metadata else {}
            for key, value in metadata_updates.items():
                if value is not None:
                    metadata[key] = value
                else:
                    metadata.pop(key, None)
            model.model_metadata = metadata
        kwargs.pop("model_name", None)

        for key, value in kwargs.items():
            if hasattr(model, key):
                setattr(model, key, value)

        if providers is not None:
            await self._delete_model_provider_mappings(model.id)
            await self._create_provider_mappings(model.id, providers)

        await self.session.flush()
        await self.session.refresh(model)
        return model

    async def _delete_model_provider_mappings(self, model_id: int) -> None:
        stmt = delete(ModelProviderRecord).where(ModelProviderRecord.model_id == model_id)
        await self.session.execute(stmt)

    async def update_model_provider_pricing(
        self,
        mapping_id: int,
        input_cost_per_1m: float | None = None,
        output_cost_per_1m: float | None = None,
        cached_read_cost_per_1m: float | None = None,
        cached_write_cost_per_1m: float | None = None,
        cached_write_long_cost_per_1m: float | None = None,
        audio_input_cost_per_1m: float | None = None,
        audio_output_cost_per_1m: float | None = None,
        reasoning_cost_per_1m: float | None = None,
        pricing_tiers: list[dict[str, Any]] | None = None,
        pricing_time_windows: list[dict[str, Any]] | None | sentinel = _UNSET,
        service_tier_pricing: dict[str, Any] | None = None,
    ) -> ModelProviderRecord | None:
        """Update a mapping's pricing.

        Cached/audio/reasoning costs are updated only when not None. ``pricing_tiers``
        and ``service_tier_pricing`` replace the stored value (empty/None clears
        it). ``pricing_time_windows`` is sentinel-guarded: omitting it leaves the
        stored list untouched (the models.dev sync must keep hand-authored
        windows the catalog cannot express); explicit ``None`` inherits the
        model-level list and explicit ``[]`` means "no windows", which are not
        collapsed. Returns None when the mapping does not exist.
        """
        stmt = select(ModelProviderRecord).where(ModelProviderRecord.id == mapping_id)
        result = await self.session.execute(stmt)
        mapping = result.scalar_one_or_none()

        if not mapping:
            return None

        mapping.input_cost_per_1m = input_cost_per_1m
        mapping.output_cost_per_1m = output_cost_per_1m
        if cached_read_cost_per_1m is not None:
            mapping.cached_read_cost_per_1m = cached_read_cost_per_1m
        if cached_write_cost_per_1m is not None:
            mapping.cached_write_cost_per_1m = cached_write_cost_per_1m
        if cached_write_long_cost_per_1m is not None:
            mapping.cached_write_long_cost_per_1m = cached_write_long_cost_per_1m
        if audio_input_cost_per_1m is not None:
            mapping.audio_input_cost_per_1m = audio_input_cost_per_1m
        if audio_output_cost_per_1m is not None:
            mapping.audio_output_cost_per_1m = audio_output_cost_per_1m
        if reasoning_cost_per_1m is not None:
            mapping.reasoning_cost_per_1m = reasoning_cost_per_1m
        mapping.pricing_tiers = pricing_tiers or None
        if not isinstance(pricing_time_windows, sentinel):
            mapping.pricing_time_windows = pricing_time_windows
        mapping.service_tier_pricing = service_tier_pricing or None

        await self.session.flush()
        await self.session.refresh(mapping)
        return mapping

    _APPLY_PRICING_FIELDS = frozenset(
        {
            "input_cost_per_1m",
            "output_cost_per_1m",
            "cached_read_cost_per_1m",
            "cached_write_cost_per_1m",
            "cached_write_long_cost_per_1m",
            "audio_input_cost_per_1m",
            "audio_output_cost_per_1m",
            "image_input_cost_per_1m",
            "reasoning_cost_per_1m",
            "cost_per_image",
            "audio_cost_per_minute",
            "tts_cost_per_1m_chars",
            "web_search_cost_per_1k",
            "pricing_tiers",
            "pricing_time_windows",
            "service_tier_pricing",
        }
    )

    async def apply_mapping_pricing(
        self,
        mapping_id: int,
        updates: dict[str, Any],
    ) -> ModelProviderRecord | None:
        """Apply explicit pricing updates: keys present in ``updates`` are written
        (a present ``None`` clears the field); absent and unknown keys are
        ignored. Returns None when the mapping does not exist.
        """
        stmt = select(ModelProviderRecord).where(ModelProviderRecord.id == mapping_id)
        result = await self.session.execute(stmt)
        mapping = result.scalar_one_or_none()

        if not mapping:
            return None

        for field, value in updates.items():
            if field in self._APPLY_PRICING_FIELDS:
                setattr(mapping, field, value)

        await self.session.flush()
        await self.session.refresh(mapping)
        return mapping

    _APPLY_METADATA_FIELDS = frozenset(
        {
            "supports_images",
            "supports_audio_input",
            "supports_video_input",
            "attachment",
            "reasoning",
            "tool_call",
            "structured_output",
            "temperature",
            "open_weights",
            "status",
            "family",
            "knowledge",
            "release_date",
            "context_length",
            "max_output_tokens",
        }
    )

    async def apply_model_metadata(
        self,
        name: str,
        updates: dict[str, Any],
    ) -> ModelRecord | None:
        """Apply explicit metadata updates: keys present in ``updates`` are written
        (a present ``None`` clears the field); absent and unknown keys are
        ignored. Returns None when the model does not exist.
        """
        stmt = select(ModelRecord).where(ModelRecord.name == name)
        result = await self.session.execute(stmt)
        model = result.scalar_one_or_none()

        if not model:
            return None

        for field, value in updates.items():
            if field in self._APPLY_METADATA_FIELDS:
                setattr(model, field, value)

        await self.session.flush()
        await self.session.refresh(model)
        return model

    async def delete_model(self, name: str) -> bool:
        model = await self.get_model(name)
        if not model:
            return False

        await self.session.delete(model)
        return True
