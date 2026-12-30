"""ORM record to Pydantic config mappers, extracted from
:meth:`llm_proxy.config.manager.DatabaseConfigManager.load` so the
record-to-config mapping is unit-testable in isolation.

The ORM record types are imported only under ``TYPE_CHECKING``: the mappers
read attributes off the passed-in records (duck-typed) and never instantiate
ORM objects, so there is no runtime dependency on ``llm_proxy.database``."""

from typing import TYPE_CHECKING

from pydantic import SecretStr

from llm_proxy.config.types import (
    ModelConfig,
    ModelProviderConfig,
    ProviderApiKeyConfig,
    ProviderConfig,
)
from llm_proxy.config.types.model import MODEL_METADATA_FIELDS
from llm_proxy.core.exceptions import ConfigurationError

if TYPE_CHECKING:
    from llm_proxy.database.tables import ModelProviderRecord, ModelRecord, ProviderRecord


def map_provider_record(record: ProviderRecord) -> ProviderConfig:
    """Map a :class:`ProviderRecord` to a :class:`ProviderConfig`.

    Splits ``provider_metadata`` into the typed ``parameter_overrides``,
    ``endpoint_base_urls``, ``native_web_search`` and ``app_attribution``
    fields, leaving the remainder as ``metadata``.
    """
    metadata = record.provider_metadata.copy() if record.provider_metadata else {}
    parameter_overrides = metadata.pop("parameter_overrides", {})
    endpoint_base_urls = metadata.pop("endpoint_base_urls", {})
    native_web_search = metadata.pop("native_web_search", False)
    app_attribution = metadata.pop("app_attribution", {})

    api_keys = [
        ProviderApiKeyConfig(
            id=key.id,
            label=key.label,
            api_key=SecretStr(key.api_key or ""),
            weight=key.weight,
            enabled=key.enabled,
        )
        for key in (getattr(record, "api_keys", None) or [])
    ]

    return ProviderConfig(
        type=record.type,
        api_key=SecretStr(record.api_key or ""),
        api_keys=api_keys,
        base_url=record.base_url,
        api_version=record.api_version,
        timeout=record.timeout,
        rate_limit=record.rate_limit,
        custom_headers=record.custom_headers or {},
        provider_models=record.provider_models or [],
        enabled=record.enabled,
        priority=record.priority,
        parameter_overrides=parameter_overrides,
        endpoint_base_urls=endpoint_base_urls,
        native_web_search=native_web_search,
        app_attribution=app_attribution if isinstance(app_attribution, dict) else {},
        metadata=metadata,
        definition_path=record.definition_path,
    )


def map_model_provider_record(mapping: ModelProviderRecord) -> ModelProviderConfig:
    provider = mapping.provider
    if provider is None:
        # A detached/unjoined mapping row means broken data or a missed eager
        # load; fail loudly instead of an opaque AttributeError downstream.
        raise ConfigurationError(
            f"Model provider mapping {getattr(mapping, 'id', '?')} has no joined "
            "provider record; cannot load configuration. Ensure the provider "
            "exists and the mapping is eagerly loaded."
        )
    return ModelProviderConfig(
        provider=provider.name,
        priority=mapping.priority,
        weight=mapping.weight,
        provider_model_name=mapping.provider_model_name,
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
        # Overlays have three states, not two: null inherits the model-level
        # list; an empty list means this provider has none, which must survive
        # the mapper so billing can tell the two apart.
        pricing_tiers=mapping.pricing_tiers,
        pricing_time_windows=mapping.pricing_time_windows,
        service_tier_pricing=mapping.service_tier_pricing,
        parameter_overrides=mapping.parameter_overrides or {},
    )


def map_model_record(record: ModelRecord) -> ModelConfig | None:
    """Map a :class:`ModelRecord` to a :class:`ModelConfig`; returns ``None``
    when the model has no provider mappings."""
    metadata = record.model_metadata.copy() if record.model_metadata else {}
    extracted = {field: metadata.pop(field, None) for field in MODEL_METADATA_FIELDS}
    parameter_overrides = extracted["parameter_overrides"] or {}
    supports_tools = extracted["supports_tools"]
    routing_effort_by_tier = extracted["routing_effort_by_tier"]
    routing_capabilities = extracted["routing_capabilities"]
    routing_benchmark_slug = extracted["routing_benchmark_slug"]

    providers_list: list[ModelProviderConfig] = []
    for mapping in record.provider_mappings:
        providers_list.append(map_model_provider_record(mapping))

    if not providers_list:
        return None

    return ModelConfig(
        providers=providers_list,
        model_name=record.model_name or record.name,
        timeout=record.timeout,
        max_retries=record.max_retries,
        parameter_overrides=parameter_overrides,
        input_cost_per_1m=record.input_cost_per_1m,
        output_cost_per_1m=record.output_cost_per_1m,
        cached_read_cost_per_1m=record.cached_read_cost_per_1m,
        cached_write_cost_per_1m=record.cached_write_cost_per_1m,
        cached_write_long_cost_per_1m=record.cached_write_long_cost_per_1m,
        audio_input_cost_per_1m=record.audio_input_cost_per_1m,
        audio_output_cost_per_1m=record.audio_output_cost_per_1m,
        image_input_cost_per_1m=record.image_input_cost_per_1m,
        reasoning_cost_per_1m=record.reasoning_cost_per_1m,
        cost_per_image=record.cost_per_image,
        audio_cost_per_minute=record.audio_cost_per_minute,
        tts_cost_per_1m_chars=record.tts_cost_per_1m_chars,
        web_search_cost_per_1k=record.web_search_cost_per_1k,
        pricing_tiers=record.pricing_tiers or [],
        pricing_time_windows=record.pricing_time_windows or [],
        service_tier_pricing=record.service_tier_pricing or {},
        auto_eligible=record.auto_eligible,
        quality_tier=record.quality_tier,
        routing_assignments=record.routing_assignments,
        routing_effort_by_tier=routing_effort_by_tier,
        routing_capabilities=routing_capabilities,
        routing_benchmark_slug=routing_benchmark_slug,
        supports_images=record.supports_images,
        supports_audio_input=record.supports_audio_input,
        supports_video_input=record.supports_video_input,
        supports_tools=supports_tools,
        supports_image_generation=record.supports_image_generation,
        supports_tts=record.supports_tts,
        supports_stt=record.supports_stt,
        supports_embedding=record.supports_embedding,
        supports_rerank=record.supports_rerank,
        supports_realtime=record.supports_realtime,
        supports_systemone=record.supports_systemone,
        context_length=record.context_length,
        metadata=metadata,
    )
