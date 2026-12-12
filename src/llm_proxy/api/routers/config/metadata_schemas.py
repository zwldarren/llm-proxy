from pydantic import BaseModel, Field, field_validator

from llm_proxy.api.schemas.models import ModelStatus, normalize_model_status


class ModelMetadataOption(BaseModel):
    """models.dev metadata snapshot for one catalog (provider, model) entry.

    ``None`` means the catalog carries no value for the field, so diffs never
    clear a stored value from missing data. The stored-side snapshot uses
    ``source=""``.
    """

    source: str = Field(..., description="models.dev provider key ('' for stored values)")
    attachment: bool | None = Field(None, description="Supports file/image attachments")
    reasoning: bool | None = Field(None, description="Supports extended reasoning")
    tool_call: bool | None = Field(None, description="Supports tool/function calling")
    structured_output: bool | None = Field(None, description="Supports structured output")
    temperature: bool | None = Field(None, description="Supports temperature control")
    open_weights: bool | None = Field(None, description="Open weights model")
    status: ModelStatus | None = Field(None, description="models.dev status: 'beta' | 'deprecated'")
    family: str | None = Field(None, description="Model family (e.g. 'claude-sonnet')")
    knowledge: str | None = Field(None, description="Knowledge cutoff date")
    release_date: str | None = Field(None, description="Release date")
    context_length: int | None = Field(None, description="Context window in tokens")
    max_output_tokens: int | None = Field(
        None, description="Maximum output tokens in a single response"
    )
    # Derived from ``modalities.input``; ``None`` when the entry publishes none.
    supports_images: bool | None = Field(None, description="Accepts image input (vision)")
    supports_audio_input: bool | None = Field(None, description="Accepts audio input")
    supports_video_input: bool | None = Field(None, description="Accepts video input")


class SyncMetadataResult(BaseModel):
    model_name: str = Field(..., description="Model name in proxy")
    old: ModelMetadataOption = Field(..., description="Currently stored metadata values")
    available_sources: list[ModelMetadataOption] = Field(
        default_factory=list, description="All matching models.dev entries, one per provider key"
    )
    selected_source: str | None = Field(
        None, description="models.dev provider key selected by default for the preview"
    )
    message: str = Field(..., description="Status message")


class SyncMetadataResponse(BaseModel):
    success: bool = Field(..., description="Whether the preview was built successfully")
    total_models: int = Field(..., description="Total number of models checked")
    changed_count: int = Field(..., description="Models with metadata changes")
    unchanged_count: int = Field(..., description="Models whose metadata matches models.dev")
    nodata_count: int = Field(..., description="Models with no matching models.dev entry")
    results: list[SyncMetadataResult] = Field(
        default_factory=list, description="Details for each model"
    )
    error: str | None = Field(default=None, description="Error message if the preview failed")


class MetadataUpdateItem(BaseModel):
    """Explicit metadata update for a single model.

    Only fields explicitly provided are written; a provided ``null`` clears the
    field. The consumer must read with ``model_dump(exclude_unset=True)``.
    """

    model_name: str = Field(..., description="Model name in proxy to update")
    supports_images: bool | None = Field(None, description="Accepts image input (vision)")
    supports_audio_input: bool | None = Field(None, description="Accepts audio input")
    supports_video_input: bool | None = Field(None, description="Accepts video input")
    attachment: bool | None = Field(None, description="Supports file/image attachments")
    reasoning: bool | None = Field(None, description="Supports extended reasoning")
    tool_call: bool | None = Field(None, description="Supports tool/function calling")
    structured_output: bool | None = Field(None, description="Supports structured output")
    temperature: bool | None = Field(None, description="Supports temperature control")
    open_weights: bool | None = Field(None, description="Open weights model")
    status: ModelStatus | None = Field(None, description="models.dev status: 'beta' | 'deprecated'")
    family: str | None = Field(None, description="Model family")
    knowledge: str | None = Field(None, description="Knowledge cutoff date")
    release_date: str | None = Field(None, description="Release date")
    context_length: int | None = Field(None, ge=0, description="Context window in tokens")
    max_output_tokens: int | None = Field(
        None, ge=0, description="Maximum output tokens in a single response"
    )

    @field_validator("status", mode="before")
    @classmethod
    def normalize_status(cls, v: object) -> str | None:
        """Reject a status outside the vocabulary rather than store it."""
        return normalize_model_status(v)


class ApplyMetadataRequest(BaseModel):
    updates: list[MetadataUpdateItem] = Field(
        ..., description="Explicit per-model metadata updates to apply"
    )


class ApplyMetadataResult(BaseModel):
    model_name: str = Field(..., description="Model name in proxy")
    applied: bool = Field(..., description="Whether the update was applied")
    message: str = Field(..., description="Status message")


class ApplyMetadataResponse(BaseModel):
    success: bool = Field(..., description="Whether all updates were applied")
    applied_count: int = Field(..., description="Number of models updated")
    failed_count: int = Field(..., description="Number of models that failed")
    results: list[ApplyMetadataResult] = Field(
        default_factory=list, description="Per-model results"
    )
