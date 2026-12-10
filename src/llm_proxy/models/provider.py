"""Provider model information types.

Shared by the providers and API layers so providers never import from api.
"""

from pydantic import BaseModel, Field


class ProviderModelArchitecture(BaseModel):
    """Modalities a model accepts and produces."""

    input_modalities: list[str] = Field(
        default_factory=list, description="Modalities the model accepts (text, image, audio, ...)"
    )
    output_modalities: list[str] = Field(
        default_factory=list, description="Modalities the model produces (text, image, audio, ...)"
    )


class ProviderModelPricing(BaseModel):
    """Upstream-reported price per unit, verbatim.

    Values stay in the unit the upstream declares (per token for text, per
    image/audio unit otherwise); no conversion happens here.
    """

    prompt: float | None = Field(None, description="Price per input token (USD)")
    completion: float | None = Field(None, description="Price per output token (USD)")
    request: float | None = Field(None, description="Price per request (USD)")


class ProviderModelInfo(BaseModel):
    id: str = Field(..., description="Model ID to use in API requests")
    name: str = Field(..., description="Human-readable model name")
    description: str | None = Field(None, description="Model description")
    owned_by: str | None = Field(None, description="Organization that owns the model")
    context_length: int | None = Field(None, description="Maximum context window in tokens")
    architecture: ProviderModelArchitecture | None = Field(
        None, description="Accepted and produced modalities"
    )
    supported_parameters: list[str] = Field(
        default_factory=list, description="Request parameters the model accepts"
    )
    pricing: ProviderModelPricing | None = Field(None, description="Upstream-reported pricing")
