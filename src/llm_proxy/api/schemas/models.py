"""Schemas for the models resource.

Three surfaces serve the same resource and share these shapes: the admin model
config (``api/routers/config/models.py``), the read-only model catalog
(``api/routers/catalog.py``) and the OpenAI-compatible model list
(``api/routers/models.py``, ``GET /v1/models``).
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator

from llm_proxy.config.types.model import (
    SUPPORTS_SYSTEMONE_DESCRIPTION,
    PricingTimeWindowConfig,
    TokenRateOverrides,
    normalize_pricing_tiers,
    normalize_pricing_time_windows,
    normalize_service_tier_pricing,
)
from llm_proxy.observability.logger import get_logger

from .common import ValidatorMixin

logger = get_logger(__name__)


class PricingTier(BaseModel):
    """Context-based pricing tier.

    Applies when a request's input token count reaches ``threshold``. Unset
    rates inherit the model/provider base rate for the same dimension.
    """

    threshold: int = Field(
        ..., ge=0, description="Input token count at which this tier starts applying"
    )
    input_cost_per_1m: float | None = Field(
        None, ge=0, description="Cost per 1M input tokens in USD"
    )
    output_cost_per_1m: float | None = Field(
        None, ge=0, description="Cost per 1M output tokens in USD"
    )
    cached_read_cost_per_1m: float | None = Field(
        None, ge=0, description="Cost per 1M cached read tokens in USD"
    )
    cached_write_cost_per_1m: float | None = Field(
        None, ge=0, description="Cost per 1M cached write tokens in USD"
    )
    cached_write_long_cost_per_1m: float | None = Field(
        None,
        ge=0,
        description=(
            "Cost per 1M cached write tokens in USD when the write asks for a long "
            "minimum cache lifetime (OpenAI 12-hour writes)"
        ),
    )
    reasoning_cost_per_1m: float | None = Field(
        None, ge=0, description="Cost per 1M reasoning (thinking) tokens in USD"
    )
    audio_input_cost_per_1m: float | None = Field(
        None, ge=0, description="Cost per 1M audio input tokens in USD"
    )
    audio_output_cost_per_1m: float | None = Field(
        None, ge=0, description="Cost per 1M audio output tokens in USD"
    )
    image_input_cost_per_1m: float | None = Field(
        None, ge=0, description="Cost per 1M image input tokens in USD"
    )


class PricingTimeWindow(PricingTimeWindowConfig):
    """A time-of-day price window (peak/off-peak pricing).

    Applies to a request that **started** inside the window, read on the
    window's own ``timezone`` clock; the whole request is repriced at its rates.
    A request outside every window bills at the base rates.
    """


class ServiceTierRates(TokenRateOverrides):
    """Rate overrides for one service tier (``flex``, ``priority``, ...).

    The request's ``service_tier`` selects the entry; a turn served at a tier
    with no entry keeps the rates the earlier overlays resolved (the standard
    rates when no time window applies). A provider's ``null`` map inherits the
    model-level one; an empty map disables it.
    """


class ModelProviderMapping(BaseModel, ValidatorMixin):
    """Schema for a provider mapping within a model configuration."""

    provider_name: str = Field(..., description="Name of the provider")
    priority: int = Field(
        default=0,
        ge=0,
        description="Priority for provider selection (higher = preferred)",
    )
    weight: float = Field(
        default=1.0,
        ge=0,
        description=(
            "Relative share of traffic this mapping receives inside its priority group "
            "(1 = normal, 2 = twice as likely as a 1, 0 = last-resort only)"
        ),
    )
    provider_model_name: str = Field(
        ...,
        description="The model name to use with this provider (e.g., 'gpt-4o', 'claude-3-opus')",
    )
    input_cost_per_1m: float | None = Field(
        None,
        ge=0,
        description=(
            "Cost per 1M input tokens in USD for this specific provider "
            "(overrides model-level pricing)"
        ),
    )
    output_cost_per_1m: float | None = Field(
        None,
        ge=0,
        description=(
            "Cost per 1M output tokens in USD for this specific provider "
            "(overrides model-level pricing)"
        ),
    )
    cached_read_cost_per_1m: float | None = Field(
        None,
        ge=0,
        description="Cost per 1M cached read tokens in USD (overrides model pricing)",
    )
    cached_write_cost_per_1m: float | None = Field(
        None,
        ge=0,
        description="Cost per 1M cached write tokens in USD (overrides model pricing)",
    )
    cached_write_long_cost_per_1m: float | None = Field(
        None,
        ge=0,
        description=(
            "Cost per 1M cached write tokens in USD for long-lifetime writes "
            "(overrides model pricing)"
        ),
    )
    audio_input_cost_per_1m: float | None = Field(
        None,
        ge=0,
        description="Cost per 1M audio input tokens in USD (overrides model pricing)",
    )
    audio_output_cost_per_1m: float | None = Field(
        None,
        ge=0,
        description="Cost per 1M audio output tokens in USD (overrides model pricing)",
    )
    image_input_cost_per_1m: float | None = Field(
        None,
        ge=0,
        description="Cost per 1M image input tokens in USD (overrides model pricing)",
    )
    reasoning_cost_per_1m: float | None = Field(
        None,
        ge=0,
        description="Cost per 1M reasoning (thinking) tokens in USD (overrides model pricing)",
    )
    cost_per_image: float | None = Field(
        None,
        ge=0,
        description="Cost per generated image in USD (overrides model pricing)",
    )
    audio_cost_per_minute: float | None = Field(
        None,
        ge=0,
        description="Cost per minute of audio (STT) in USD (overrides model pricing)",
    )
    tts_cost_per_1m_chars: float | None = Field(
        None,
        ge=0,
        description="Cost per 1M characters (TTS) in USD (overrides model pricing)",
    )
    web_search_cost_per_1k: float | None = Field(
        None,
        ge=0,
        description="Cost per 1k web search requests in USD (overrides model pricing)",
    )
    pricing_tiers: list[PricingTier] | None = Field(
        None,
        description=(
            "Context-based pricing tiers (overrides model-level tiers): each entry "
            "applies from its input-token threshold up, with unset rates inherited"
        ),
    )
    pricing_time_windows: list[PricingTimeWindow] | None = Field(
        None,
        description=(
            "Time-of-day price windows (overrides model-level windows): a request "
            "that started inside one bills at that window's rates"
        ),
    )
    service_tier_pricing: dict[str, ServiceTierRates] | None = Field(
        None,
        description=(
            "Per-service-tier rate overrides (overrides model-level ones), keyed by "
            "mode name such as flex or priority"
        ),
    )
    parameter_overrides: dict[str, Any] = Field(
        default_factory=dict,
        description="Parameter overrides to enforce for requests via this provider",
    )

    @field_validator("pricing_tiers", mode="before")
    @classmethod
    def validate_pricing_tiers(cls, v):
        return normalize_pricing_tiers(v)

    @field_validator("pricing_time_windows", mode="before")
    @classmethod
    def validate_pricing_time_windows(cls, v):
        return normalize_pricing_time_windows(v)

    @field_validator("service_tier_pricing", mode="before")
    @classmethod
    def validate_service_tier_pricing(cls, v):
        return normalize_service_tier_pricing(v)


ModelStatus = Literal["beta", "deprecated"]


def normalize_model_status(v: object) -> ModelStatus | None:
    """Normalize model status to the models.dev vocabulary: 'beta' or 'deprecated'.

    Empty strings collapse to ``None``; anything outside the vocabulary raises.
    Also narrows stored ``str`` values (validated at write time) to the
    ``ModelStatus`` alias for typed read paths.
    """
    if v is None:
        return None
    value = str(v).strip().lower()
    if value == "":
        return None
    if value not in ("beta", "deprecated"):
        raise ValueError("status must be 'beta' or 'deprecated'")
    return value


def read_model_status(model_name: str, v: object) -> ModelStatus | None:
    """Read a stored model status without letting one bad row break a listing.

    Every write path validates the value, but rows written before that
    validation existed — or by an out-of-band client — can still carry a
    vocabulary word models.dev has since dropped, such as ``'active'`` or
    ``'alpha'``. A read path must serve whatever a row holds, so an unknown
    value degrades to ``None`` and names the model it came from instead of
    turning the whole listing into a 400.
    """
    try:
        return normalize_model_status(v)
    except ValueError:
        logger.warning(
            "Unknown model status; treating it as unset (expected 'beta' or 'deprecated')",
            model_name=model_name,
            status=str(v),
        )
        return None


def derive_model_capabilities(model: Any) -> list[str]:
    """Collect the display capabilities configured for a model.

    Proxy-bound flags (vision/realtime/...) come first, then informational
    models.dev attributes. Order here defines plaza badge order; the admin
    ``ModelRead`` computed field and the catalog endpoint both derive from
    this single home.
    """
    capabilities: list[str] = []
    if model.supports_images:
        capabilities.append("vision")
    if model.supports_image_generation:
        capabilities.append("image_generation")
    if model.supports_tts:
        capabilities.append("tts")
    if model.supports_stt:
        capabilities.append("stt")
    if model.supports_embedding:
        capabilities.append("embedding")
    if model.supports_rerank:
        capabilities.append("rerank")
    if model.supports_realtime:
        capabilities.append("realtime")
    if model.supports_systemone:
        capabilities.append("systemone")
    # Informational models.dev attributes (display-only).
    if model.reasoning:
        capabilities.append("reasoning")
    if model.tool_call:
        capabilities.append("tool_call")
    if model.structured_output:
        capabilities.append("structured_output")
    if model.attachment:
        capabilities.append("attachment")
    if model.temperature:
        capabilities.append("temperature")
    if model.open_weights:
        capabilities.append("open_weights")
    if model.experimental:
        capabilities.append("experimental")
    return capabilities


class ModelBase(BaseModel, ValidatorMixin):
    """Base schema for Model configuration."""

    name: str = Field(
        ...,
        description="Model name used by clients to request this model (e.g., 'gpt-4', 'my-claude')",
    )
    providers: list[ModelProviderMapping] = Field(
        ...,
        description="List of providers with priorities",
        min_length=1,
    )
    timeout: float | None = Field(None, description="Request timeout override")
    max_retries: int | None = Field(None, description="Max retries override")
    model_metadata: dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    parameter_overrides: dict[str, Any] = Field(
        default_factory=dict,
        description="Parameter overrides to enforce for all requests to this model",
    )
    input_cost_per_1m: float | None = Field(
        None,
        ge=0,
        description=(
            "Default cost per 1M input tokens in USD (used when provider-level pricing not set)"
        ),
    )
    output_cost_per_1m: float | None = Field(
        None,
        ge=0,
        description=(
            "Default cost per 1M output tokens in USD (used when provider-level pricing not set)"
        ),
    )
    cached_read_cost_per_1m: float | None = Field(
        None,
        ge=0,
        description="Default cost per 1M cached read tokens in USD",
    )
    cached_write_cost_per_1m: float | None = Field(
        None,
        ge=0,
        description="Default cost per 1M cached write tokens in USD",
    )
    cached_write_long_cost_per_1m: float | None = Field(
        None,
        ge=0,
        description="Default cost per 1M cached write tokens for long-lifetime writes in USD",
    )
    audio_input_cost_per_1m: float | None = Field(
        None,
        ge=0,
        description="Default cost per 1M audio input tokens in USD",
    )
    audio_output_cost_per_1m: float | None = Field(
        None,
        ge=0,
        description="Default cost per 1M audio output tokens in USD",
    )
    image_input_cost_per_1m: float | None = Field(
        None,
        ge=0,
        description="Default cost per 1M image input tokens in USD",
    )
    reasoning_cost_per_1m: float | None = Field(
        None,
        ge=0,
        description="Default cost per 1M reasoning (thinking) tokens in USD",
    )
    cost_per_image: float | None = Field(
        None,
        ge=0,
        description="Default cost per generated image in USD",
    )
    audio_cost_per_minute: float | None = Field(
        None,
        ge=0,
        description="Default cost per minute of audio (STT) in USD",
    )
    tts_cost_per_1m_chars: float | None = Field(
        None,
        ge=0,
        description="Default cost per 1M characters (TTS) in USD",
    )
    web_search_cost_per_1k: float | None = Field(
        None,
        ge=0,
        description="Default cost per 1k web search requests in USD",
    )
    pricing_tiers: list[PricingTier] | None = Field(
        None,
        description=(
            "Context-based pricing tiers: each entry applies from its input-token "
            "threshold up, with unset rates inherited from the base pricing above"
        ),
    )
    pricing_time_windows: list[PricingTimeWindow] | None = Field(
        None,
        description=(
            "Time-of-day price windows (peak/off-peak): a request that started "
            "inside one bills at that window's rates, otherwise at the base rates"
        ),
    )
    service_tier_pricing: dict[str, ServiceTierRates] | None = Field(
        None,
        description=(
            "Per-service-tier rate overrides keyed by mode name (flex, priority, ...): "
            "the request's service_tier selects one; unset dimensions inherit"
        ),
    )
    auto_eligible: bool = Field(default=False)
    quality_tier: str | None = Field(default=None)
    icon_url: str | None = Field(
        None,
        description="Optional URL to an icon image for this model",
    )
    supports_images: bool = Field(
        default=False,
        description="Whether this model supports image input",
    )
    supports_image_generation: bool = Field(
        default=False,
        description="Whether this is an image generation model",
    )
    supports_tts: bool = Field(
        default=False,
        description="Whether this is a text-to-speech model",
    )
    supports_stt: bool = Field(
        default=False,
        description="Whether this is a speech-to-text (transcription) model",
    )
    supports_embedding: bool = Field(
        default=False,
        description="Whether this is an embedding model (e.g. /v1/embeddings)",
    )
    supports_rerank: bool = Field(
        default=False,
        description="Whether this is a reranker model (e.g. /v1/rerank)",
    )
    supports_realtime: bool = Field(
        default=False,
        description="Whether this model is served through the Realtime WebSocket relay",
    )
    supports_systemone: bool = Field(
        default=False,
        description=SUPPORTS_SYSTEMONE_DESCRIPTION,
    )
    # Display-only attributes, named after their models.dev counterparts so
    # operators familiar with models.dev can map entries 1:1. These do not
    # gate proxy behavior.
    attachment: bool = Field(
        default=False,
        description="models.dev: attachment — whether this model supports file attachments",
    )
    reasoning: bool = Field(
        default=False,
        description="models.dev: reasoning — whether this model produces reasoning/thinking output",
    )
    tool_call: bool = Field(
        default=False,
        description="models.dev: tool_call — whether this model supports tool/function calling",
    )
    structured_output: bool = Field(
        default=False,
        description="models.dev: structured_output — supports JSON-schema output",
    )
    temperature: bool = Field(
        default=False,
        description="models.dev: temperature — whether this model supports temperature sampling",
    )
    experimental: bool = Field(
        default=False,
        description="models.dev: experimental — whether this model is experimental",
    )
    open_weights: bool = Field(
        default=False,
        description="models.dev: open_weights — whether this model has openly available weights",
    )
    status: ModelStatus | None = Field(
        None,
        description="models.dev: status — lifecycle status, 'beta' or 'deprecated'",
    )
    family: str | None = Field(
        None,
        description="models.dev: family — model family identifier (e.g. 'claude-sonnet')",
    )
    knowledge: str | None = Field(
        None,
        description="models.dev: knowledge — knowledge cutoff date (YYYY-MM-DD)",
    )
    release_date: str | None = Field(
        None,
        description="models.dev: release_date — release date (YYYY-MM-DD)",
    )
    max_output_tokens: int | None = Field(
        None,
        ge=0,
        description="models.dev: limit.output — maximum output tokens in a single response",
    )
    description: str | None = Field(
        None,
        description="Human-readable description shown in the model catalog",
    )
    homepage_url: str | None = Field(
        None,
        description="URL to the model's homepage or Hugging Face page",
    )
    context_length: int | None = Field(
        None,
        ge=0,
        description="Maximum context length in tokens",
    )
    routing_assignments: list[str] | None = Field(
        None,
        description="Smart routing assignments (virtual model names like 'auto', 'fast', 'best')",
    )

    @field_validator("pricing_tiers", mode="before")
    @classmethod
    def validate_pricing_tiers(cls, v):
        return normalize_pricing_tiers(v)

    @field_validator("pricing_time_windows", mode="before")
    @classmethod
    def validate_pricing_time_windows(cls, v):
        return normalize_pricing_time_windows(v)

    @field_validator("service_tier_pricing", mode="before")
    @classmethod
    def validate_service_tier_pricing(cls, v):
        return normalize_service_tier_pricing(v)

    @field_validator("status", mode="before")
    @classmethod
    def normalize_status(cls, v: object) -> str | None:
        """Constrain status to the models.dev vocabulary: 'beta' or 'deprecated'."""
        return normalize_model_status(v)

    @field_validator("homepage_url", mode="before")
    @classmethod
    def normalize_homepage_url(cls, v: str | None) -> str | None:
        """Reject non-http(s) URLs to prevent stored XSS via ``javascript:``/``data:``.

        Empty strings collapse to ``None``. Only ``http``/``https`` schemes are
        accepted; anything else raises a validation error.
        """
        if v is None:
            return None
        v = v.strip()
        if v == "":
            return None
        lowered = v.lower()
        if not (lowered.startswith("http://") or lowered.startswith("https://")):
            raise ValueError("homepage_url must be an http:// or https:// URL")
        return v


class ModelCreate(ModelBase):
    """Schema for creating a new model."""


class ModelUpdate(BaseModel):
    """Schema for updating a model."""

    name: str | None = None
    # An update replaces the whole provider list, so an empty one would strip
    # every provider from the model; the create schema forbids that state.
    providers: list[ModelProviderMapping] | None = Field(None, min_length=1)
    timeout: float | None = None
    max_retries: int | None = None
    model_metadata: dict[str, Any] | None = None
    parameter_overrides: dict[str, Any] | None = None
    input_cost_per_1m: float | None = Field(None, ge=0)
    output_cost_per_1m: float | None = Field(None, ge=0)
    cached_read_cost_per_1m: float | None = Field(None, ge=0)
    cached_write_cost_per_1m: float | None = Field(None, ge=0)
    cached_write_long_cost_per_1m: float | None = Field(None, ge=0)
    audio_input_cost_per_1m: float | None = Field(None, ge=0)
    audio_output_cost_per_1m: float | None = Field(None, ge=0)
    image_input_cost_per_1m: float | None = Field(None, ge=0)
    reasoning_cost_per_1m: float | None = Field(None, ge=0)
    cost_per_image: float | None = Field(None, ge=0)
    audio_cost_per_minute: float | None = Field(None, ge=0)
    tts_cost_per_1m_chars: float | None = Field(None, ge=0)
    web_search_cost_per_1k: float | None = Field(None, ge=0)
    pricing_tiers: list[PricingTier] | None = Field(
        None,
        description="Context-based pricing tiers for this model",
    )
    pricing_time_windows: list[PricingTimeWindow] | None = Field(
        None,
        description="Time-of-day price windows (peak/off-peak) for this model",
    )
    service_tier_pricing: dict[str, ServiceTierRates] | None = Field(
        None,
        description="Per-service-tier rate overrides for this model",
    )
    supports_images: bool | None = None
    supports_image_generation: bool | None = None
    supports_tts: bool | None = None
    supports_stt: bool | None = None
    supports_embedding: bool | None = None
    supports_rerank: bool | None = None
    supports_realtime: bool | None = None
    supports_systemone: bool | None = None
    attachment: bool | None = None
    reasoning: bool | None = None
    tool_call: bool | None = None
    structured_output: bool | None = None
    temperature: bool | None = None
    experimental: bool | None = None
    open_weights: bool | None = None
    status: ModelStatus | None = None
    family: str | None = None
    knowledge: str | None = None
    release_date: str | None = None
    max_output_tokens: int | None = Field(None, ge=0)
    auto_eligible: bool | None = None
    quality_tier: str | None = None
    routing_assignments: list[str] | None = None
    icon_url: str | None = None
    description: str | None = None
    homepage_url: str | None = None
    context_length: int | None = Field(None, ge=0)

    @field_validator("pricing_tiers", mode="before")
    @classmethod
    def validate_pricing_tiers(cls, v):
        return normalize_pricing_tiers(v)

    @field_validator("pricing_time_windows", mode="before")
    @classmethod
    def validate_pricing_time_windows(cls, v):
        return normalize_pricing_time_windows(v)

    @field_validator("service_tier_pricing", mode="before")
    @classmethod
    def validate_service_tier_pricing(cls, v):
        return normalize_service_tier_pricing(v)

    @field_validator("homepage_url", mode="before")
    @classmethod
    def normalize_homepage_url(cls, v: str | None) -> str | None:
        """Reject non-http(s) URLs to prevent stored XSS via ``javascript:``/``data:``."""
        if v is None:
            return None
        v = v.strip()
        if v == "":
            return None
        lowered = v.lower()
        if not (lowered.startswith("http://") or lowered.startswith("https://")):
            raise ValueError("homepage_url must be an http:// or https:// URL")
        return v

    @field_validator("status", mode="before")
    @classmethod
    def normalize_status(cls, v: object) -> str | None:
        """Constrain status to the models.dev vocabulary: 'beta' or 'deprecated'."""
        return normalize_model_status(v)


class ModelRead(BaseModel):
    """Schema for reading model configuration."""

    id: int
    name: str = Field(
        ...,
        description="Model name used by clients",
    )
    providers: list[ModelProviderMapping] = Field(
        ...,
        description="List of providers with priorities",
    )
    timeout: float | None = Field(None, description="Request timeout override")
    max_retries: int | None = Field(None, description="Max retries override")
    model_metadata: dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    parameter_overrides: dict[str, Any] = Field(
        default_factory=dict,
        description="Parameter overrides to enforce for all requests to this model",
    )
    input_cost_per_1m: float | None = Field(
        None,
        ge=0,
        description="Default cost per 1M input tokens in USD",
    )
    output_cost_per_1m: float | None = Field(
        None,
        ge=0,
        description="Default cost per 1M output tokens in USD",
    )
    cached_read_cost_per_1m: float | None = Field(
        None,
        ge=0,
        description="Default cost per 1M cached read tokens in USD",
    )
    cached_write_cost_per_1m: float | None = Field(
        None,
        ge=0,
        description="Default cost per 1M cached write tokens in USD",
    )
    cached_write_long_cost_per_1m: float | None = Field(
        None,
        ge=0,
        description="Default cost per 1M cached write tokens for long-lifetime writes in USD",
    )
    audio_input_cost_per_1m: float | None = Field(
        None,
        ge=0,
        description="Default cost per 1M audio input tokens in USD",
    )
    audio_output_cost_per_1m: float | None = Field(
        None,
        ge=0,
        description="Default cost per 1M audio output tokens in USD",
    )
    image_input_cost_per_1m: float | None = Field(
        None,
        ge=0,
        description="Default cost per 1M image input tokens in USD",
    )
    reasoning_cost_per_1m: float | None = Field(
        None,
        ge=0,
        description="Default cost per 1M reasoning (thinking) tokens in USD",
    )
    cost_per_image: float | None = Field(
        None,
        ge=0,
        description="Default cost per generated image in USD",
    )
    audio_cost_per_minute: float | None = Field(
        None,
        ge=0,
        description="Default cost per minute of audio (STT) in USD",
    )
    tts_cost_per_1m_chars: float | None = Field(
        None,
        ge=0,
        description="Default cost per 1M characters (TTS) in USD",
    )
    web_search_cost_per_1k: float | None = Field(
        None,
        ge=0,
        description="Default cost per 1k web search requests in USD",
    )
    pricing_tiers: list[PricingTier] | None = Field(
        None,
        description="Context-based pricing tiers for this model",
    )
    pricing_time_windows: list[PricingTimeWindow] | None = Field(
        None,
        description="Time-of-day price windows (peak/off-peak) for this model",
    )
    service_tier_pricing: dict[str, ServiceTierRates] | None = Field(
        None,
        description="Per-service-tier rate overrides for this model",
    )
    auto_eligible: bool = Field(default=False)
    quality_tier: str | None = Field(default=None)
    routing_assignments: list[str] | None = Field(
        default=None,
        description=(
            "Virtual model modes this model participates in: auto, fast, best. "
            "Null means all modes."
        ),
    )
    icon_url: str | None = Field(
        None,
        description="Optional URL to an icon image for this model",
    )
    supports_images: bool = Field(
        default=False,
        description="Whether this model supports image input",
    )
    supports_image_generation: bool = Field(
        default=False,
        description="Whether this is an image generation model",
    )
    supports_tts: bool = Field(
        default=False,
        description="Whether this is a text-to-speech model",
    )
    supports_stt: bool = Field(
        default=False,
        description="Whether this is a speech-to-text (transcription) model",
    )
    supports_embedding: bool = Field(
        default=False,
        description="Whether this is an embedding model (e.g. /v1/embeddings)",
    )
    supports_rerank: bool = Field(
        default=False,
        description="Whether this is a reranker model (e.g. /v1/rerank)",
    )
    supports_realtime: bool = Field(
        default=False,
        description="Whether this model is served through the Realtime WebSocket relay",
    )
    supports_systemone: bool = Field(
        default=False,
        description=SUPPORTS_SYSTEMONE_DESCRIPTION,
    )
    attachment: bool = Field(
        default=False,
        description="models.dev: attachment — whether this model supports file attachments",
    )
    reasoning: bool = Field(
        default=False,
        description="models.dev: reasoning — whether this model produces reasoning/thinking output",
    )
    tool_call: bool = Field(
        default=False,
        description="models.dev: tool_call — whether this model supports tool/function calling",
    )
    structured_output: bool = Field(
        default=False,
        description="models.dev: structured_output — supports JSON-schema output",
    )
    temperature: bool = Field(
        default=False,
        description="models.dev: temperature — whether this model supports temperature sampling",
    )
    experimental: bool = Field(
        default=False,
        description="models.dev: experimental — whether this model is experimental",
    )
    open_weights: bool = Field(
        default=False,
        description="models.dev: open_weights — whether this model has openly available weights",
    )
    status: ModelStatus | None = Field(
        None,
        description="models.dev: status — lifecycle status, 'beta' or 'deprecated'",
    )
    family: str | None = Field(
        None,
        description="models.dev: family — model family identifier (e.g. 'claude-sonnet')",
    )
    knowledge: str | None = Field(
        None,
        description="models.dev: knowledge — knowledge cutoff date (YYYY-MM-DD)",
    )
    release_date: str | None = Field(
        None,
        description="models.dev: release_date — release date (YYYY-MM-DD)",
    )
    max_output_tokens: int | None = Field(
        None,
        ge=0,
        description="models.dev: limit.output — maximum output tokens in a single response",
    )
    description: str | None = Field(
        None,
        description="Human-readable description shown in the model catalog",
    )
    homepage_url: str | None = Field(
        None,
        description="URL to the model's homepage or Hugging Face page",
    )
    context_length: int | None = Field(
        None,
        ge=0,
        description="Maximum context length in tokens",
    )

    @computed_field
    @property
    def capabilities(self) -> list[str]:
        """Display capabilities derived from the flags above (single derivation home)."""
        return derive_model_capabilities(self)

    model_config = ConfigDict(from_attributes=True)


class ModelCatalogEntry(BaseModel):
    """Display-oriented model entry for the public model catalog.

    Exposes only the fields needed to present a model in the model plaza to
    any authenticated user (including viewers). Sensitive pricing and admin
    configuration are intentionally excluded.
    """

    name: str = Field(..., description="Model name used by clients to request this model")
    icon_url: str | None = Field(None, description="Optional icon image URL")
    description: str | None = Field(None, description="Human-readable description")
    homepage_url: str | None = Field(
        None, description="URL to the model's homepage or Hugging Face page"
    )
    context_length: int | None = Field(None, ge=0, description="Maximum context length in tokens")
    max_output_tokens: int | None = Field(
        None,
        ge=0,
        description="models.dev: limit.output — maximum output tokens in a single response",
    )
    capabilities: list[str] = Field(
        default_factory=list,
        description=(
            "Model capabilities configured by an admin: 'vision' (image input), "
            "'image_generation', 'tts', 'stt', 'embedding', 'rerank', 'realtime', plus "
            "informational models.dev attributes ('attachment', 'reasoning', 'tool_call', "
            "'structured_output', 'temperature', 'open_weights', 'experimental')."
        ),
    )
    # Informational models.dev attributes (display-only; not proxy behavior).
    status: ModelStatus | None = Field(
        None, description="models.dev: status — 'beta' or 'deprecated'"
    )
    family: str | None = Field(None, description="models.dev: family — model family identifier")
    knowledge: str | None = Field(
        None, description="models.dev: knowledge — knowledge cutoff date (YYYY-MM-DD)"
    )
    release_date: str | None = Field(None, description="models.dev: release_date")
    quality_tier: str | None = Field(
        None, description="Smart routing quality tier (ECONOMY | BALANCED | PREMIUM)"
    )
    provider_names: list[str] = Field(
        default_factory=list,
        description="Names of providers serving this model, ordered by priority",
    )

    model_config = ConfigDict(from_attributes=True)


class OpenAIModel(BaseModel):
    """Schema for OpenAI-compatible model info."""

    id: str
    provider: str | None = None
    object: str = "model"


class OpenAIModelList(BaseModel):
    """Schema for OpenAI-compatible model list."""

    object: str = "list"

    data: list[OpenAIModel]


class ModelBatchFailure(BaseModel):
    """Per-model error reported by a batch model operation."""

    name: str
    reason: str


class ModelBatchImportItem(BaseModel):
    """One model entry to import from an upstream provider."""

    name: str = Field(..., min_length=1, max_length=100, description="Proxy-facing model name")
    provider_model_name: str = Field(
        ..., min_length=1, description="Upstream model identifier sent to the provider"
    )
    priority: int | None = Field(
        None, ge=0, description="Priority override for this imported provider mapping"
    )
    weight: float | None = Field(
        None, ge=0, description="Weight override for this imported provider mapping"
    )
    description: str | None = None
    context_length: int | None = Field(None, ge=0)
    input_cost_per_1m: float | None = Field(None, ge=0)
    output_cost_per_1m: float | None = Field(None, ge=0)
    cached_read_cost_per_1m: float | None = Field(None, ge=0)
    supports_images: bool | None = None
    supports_image_generation: bool | None = None
    supports_embedding: bool | None = None
    supports_tts: bool | None = None
    supports_stt: bool | None = None
    reasoning: bool | None = None
    tool_call: bool | None = None
    structured_output: bool | None = None

    @field_validator("name", "provider_model_name", mode="before")
    @classmethod
    def strip_names(cls, v: object) -> object:
        return v.strip() if isinstance(v, str) else v


class ModelBatchImportRequest(BaseModel):
    """Bulk import request for adding multiple models from one upstream provider."""

    provider_name: str = Field(..., min_length=1, description="Configured provider name")
    conflict_strategy: Literal["skip", "attach_provider"] = Field(
        default="skip",
        description=(
            "Behavior when a model with the same name already exists: "
            "'skip' leaves it unchanged; 'attach_provider' adds this provider "
            "mapping if the model does not already route to this provider."
        ),
    )
    default_priority: int = Field(default=0, ge=0)
    default_weight: float = Field(default=1.0, ge=0)
    models: list[ModelBatchImportItem] = Field(..., min_length=1, max_length=1000)


class ModelBatchImportResponse(BaseModel):
    """Summary returned after a bulk model import."""

    created_count: int = 0
    attached_count: int = 0
    skipped_count: int = 0
    failed_count: int = 0
    created: list[str] = Field(default_factory=list)
    attached: list[str] = Field(default_factory=list)
    skipped: list[str] = Field(default_factory=list)
    failed: list[ModelBatchFailure] = Field(default_factory=list)


class ModelBatchProviderOperation(BaseModel):
    """Provider mapping mutation applied across a batch of models."""

    action: Literal["add", "remove", "update_priority"]
    provider_name: str = Field(..., min_length=1)
    provider_model_name_template: str | None = Field(
        None,
        description=(
            "Template for provider_model_name when action='add'; '{name}' expands "
            "to the proxy model name (defaults to '{name}')."
        ),
    )
    priority: int | None = Field(None, ge=0)
    weight: float | None = Field(None, ge=0)


class ModelBatchUpdateRequest(BaseModel):
    """Partial update applied to multiple models in one transaction.

    Only fields explicitly passed in the JSON payload (``model_fields_set``)
    are modified; omitted fields stay untouched.
    """

    names: list[str] = Field(..., min_length=1, max_length=1000)
    provider_operation: ModelBatchProviderOperation | None = None
    # Policy & routing
    timeout: float | None = Field(None, ge=0)
    max_retries: int | None = Field(None, ge=0)
    auto_eligible: bool | None = None
    quality_tier: str | None = None
    routing_assignments: list[str] | None = None
    # Metadata
    status: ModelStatus | None = None
    family: str | None = None
    # Proxy-bound capabilities
    supports_images: bool | None = None
    supports_image_generation: bool | None = None
    supports_tts: bool | None = None
    supports_stt: bool | None = None
    supports_embedding: bool | None = None
    supports_rerank: bool | None = None
    supports_realtime: bool | None = None
    supports_systemone: bool | None = None
    # Informational capabilities
    attachment: bool | None = None
    reasoning: bool | None = None
    tool_call: bool | None = None
    structured_output: bool | None = None
    temperature: bool | None = None
    experimental: bool | None = None
    open_weights: bool | None = None

    @field_validator("status", mode="before")
    @classmethod
    def normalize_status(cls, v: object) -> str | None:
        return normalize_model_status(v)


class ModelBatchUpdateResponse(BaseModel):
    """Summary returned after a bulk model update."""

    updated_count: int = 0
    skipped_count: int = 0
    failed_count: int = 0
    updated: list[str] = Field(default_factory=list)
    skipped: list[str] = Field(default_factory=list)
    failed: list[ModelBatchFailure] = Field(default_factory=list)


class ModelBatchDeleteRequest(BaseModel):
    """Request body for deleting multiple models in one transaction."""

    names: list[str] = Field(..., min_length=1, max_length=1000)


class ModelBatchDeleteResponse(BaseModel):
    """Summary returned after a bulk model delete."""

    deleted_count: int = 0
    not_found_count: int = 0
    deleted: list[str] = Field(default_factory=list)
    not_found: list[str] = Field(default_factory=list)
