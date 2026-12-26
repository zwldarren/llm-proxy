"""Pydantic schemas for the OpenAI protocol."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ChatCompletionRequest(BaseModel):
    """OpenAI Chat Completion request."""

    model_config = ConfigDict(extra="allow")

    model: str
    messages: list[dict[str, Any]]
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    n: int | None = None
    stream: bool | None = None
    stream_options: dict[str, Any] | None = None
    stop: list[str] | str | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    logit_bias: dict[int | str, float] | None = None
    logprobs: bool | None = None
    top_logprobs: int | None = None
    user: str | None = None
    response_format: dict[str, Any] | None = None
    seed: int | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    parallel_tool_calls: bool | None = None
    thinking: dict[str, Any] | bool | None = None
    audio: dict[str, Any] | None = None
    modalities: list[str] | None = None
    reasoning_effort: str | None = None
    prediction: dict[str, Any] | None = None
    web_search_options: dict[str, Any] | bool | None = None
    service_tier: str | None = None
    verbosity: str | None = None
    store: bool | None = None
    metadata: dict[str, Any] | None = None
    prompt_cache_key: str | None = None
    prompt_cache_retention: str | None = None
    safety_identifier: str | None = None


class EmbeddingRequestSchema(BaseModel):
    """Request model for OpenAI-compatible embeddings."""

    model_config = ConfigDict(extra="allow")

    model: str = Field(..., description="Model to use for embeddings")
    input: str | list[str] | list[int] | list[list[int]] = Field(
        ..., description="Text to embed or token ids (single array or array of arrays)"
    )
    encoding_format: Literal["float", "base64"] | None = Field(
        "float", description="Output format: float or base64"
    )
    dimensions: int | None = Field(None, ge=1, description="Output dimensions (for shortening)")
    user: str | None = Field(None, description="User identifier")

    @field_validator("input")
    @classmethod
    def _validate_input(cls, value):
        if isinstance(value, str):
            if not value:
                raise ValueError("input must not be empty")
            return value
        if not value:
            raise ValueError("input must not be empty")
        if all(isinstance(item, int) and not isinstance(item, bool) for item in value):
            # One token-ID sequence is a single input; the 2048 limit is the
            # batch count, not the tokenizer context length.
            return value
        if len(value) > 2048:
            raise ValueError("input must contain at most 2048 items")
        if all(isinstance(item, list) for item in value):
            for item in value:
                if not item:
                    raise ValueError("token-id inputs must not be empty")
                if not all(
                    isinstance(token, int) and not isinstance(token, bool) for token in item
                ):
                    raise ValueError("token-id batches must contain integer arrays")
            return value
        if any(isinstance(item, bool) for item in value):
            raise ValueError("token ids must be integers, not booleans")
        return value


class ImageGenerationRequestSchema(BaseModel):
    """Unknown keys forward to the provider as ``InternalImageRequest.extra``.

    Image upstreams document vendor extensions (DashScope's ``image``,
    ``prompt_extend``, ``seed``, ...) at the body top level, and the OpenAI SDK
    has no ``extra_body`` for images.
    """

    model_config = ConfigDict(extra="allow")

    prompt: str = Field(..., description="Text description of the desired image(s)")
    model: str | None = Field(
        None,
        description="Model to use for image generation (defaults to dall-e-2)",
    )
    n: int | None = Field(None, ge=1, le=12, description="Number of images to generate (1-12)")
    quality: Literal["standard", "hd", "low", "medium", "high", "xhigh", "max", "auto"] | None = (
        Field(
            None,
            description=(
                "Quality of the generated image (standard/hd for dall-e-3, "
                "low/medium/high/xhigh/max/auto for GPT image models)"
            ),
        )
    )
    response_format: Literal["url", "b64_json"] | None = Field(
        None, description="Format for returned images (url or b64_json)"
    )
    # Custom WIDTHxHEIGHT is accepted here; deeper constraints (both edges
    # divisible by 16) live in the serializer.
    size: str | None = Field(
        None,
        description=(
            "Size of the generated images: 'auto', a standard size "
            "(1024x1024, 1536x1024, 1024x1536, 1792x1024, 1024x1792, 256x256, 512x512), "
            "or a custom WIDTHxHEIGHT resolution"
        ),
        pattern=r"^(auto|\d{1,4}x\d{1,4})$",
    )
    style: Literal["vivid", "natural"] | None = Field(
        None, description="Style of the generated images (e.g., vivid, natural)"
    )
    user: str | None = Field(None, description="User identifier for abuse monitoring")
    background: Literal["transparent", "opaque", "auto"] | None = Field(
        None, description="Background transparency (e.g., transparent, opaque, auto)"
    )
    moderation: Literal["low", "auto"] | None = Field(
        None, description="Content moderation level (e.g., low, auto)"
    )
    # Cross-field rules (SVG needs n == 1; GIF/SVG reject streaming, partial
    # images and compression) live in the serializer.
    output_format: Literal["png", "jpeg", "webp", "gif", "svg"] | None = Field(
        None, description="Output format (png, jpeg, webp, gif, or svg)"
    )
    output_compression: int | None = Field(
        None, ge=0, le=100, description="Compression level 0-100%"
    )
    #: GIF-only animation controls.
    frame_count: int | None = Field(
        None, ge=2, le=16, description="Animated GIF frame count (2-16, default 9)"
    )
    frame_duration_ms: int | None = Field(
        None,
        ge=20,
        description="Animated GIF per-frame duration in milliseconds (minimum 20, default 200)",
    )
    #: GPT Image 2.6 only.
    complexity: Literal["low", "medium", "high"] | None = Field(
        None, description="How much planning the model does before rendering"
    )
    safety_identifier: str | None = Field(
        None, max_length=128, description="Stable end-user identifier for safety monitoring"
    )
    svg: dict[str, Any] | None = Field(
        None, description="SVG author model and reasoning settings (output_format=svg)"
    )
    partial_images: int | None = Field(
        None, ge=0, le=3, description="Number of partial images for streaming"
    )
    stream: bool | None = Field(None, description="Enable streaming mode")


class ImageEditRequestSchema(BaseModel):
    """Unknown keys forward to the provider as ``InternalImageEditRequest.extra``."""

    model_config = ConfigDict(extra="allow")

    prompt: str = Field(..., description="Text description of the edit to apply")
    model: str | None = Field(None, description="Model to use for image editing")
    images: list[dict[str, Any]] | None = Field(
        None, max_length=16, description="Images to edit (up to 16)"
    )
    mask: dict[str, Any] | None = Field(None, description="Optional mask image defining edit areas")
    markup: dict[str, Any] | None = Field(
        None, description="Transparent overlay image referenced by file_id or image_url"
    )
    background: Literal["transparent", "opaque", "auto"] | None = Field(
        None, description="Background type (e.g., transparent, opaque, auto)"
    )
    input_fidelity: Literal["low", "high"] | None = Field(None, description="Input fidelity level")
    moderation: Literal["low", "auto"] | None = Field(
        None, description="Content moderation level (e.g., low, auto)"
    )
    complexity: Literal["low", "medium", "high"] | None = Field(
        None, description="How much planning the model does before rendering"
    )
    encrypted_edit_state: str | None = Field(
        None, description="Opaque edit state from a previous generation or edit"
    )
    frame_count: int | None = Field(
        None, ge=2, le=16, description="Animated GIF frame count (2-16, default 9)"
    )
    frame_duration_ms: int | None = Field(
        None, ge=20, description="Animated GIF per-frame duration in milliseconds (minimum 20)"
    )
    n: int | None = Field(None, ge=1, le=12, description="Number of images to generate (1-12)")
    output_compression: int | None = Field(
        None, ge=0, le=100, description="Compression level 0-100%"
    )
    output_format: Literal["png", "jpeg", "webp", "gif", "svg"] | None = Field(
        None, description="Output format (png, jpeg, webp, gif, or svg)"
    )
    partial_images: int | None = Field(
        None, ge=0, le=3, description="Number of partial images for streaming"
    )
    previous_request_id: str | None = Field(
        None,
        min_length=1,
        max_length=128,
        description="x-request-id of a stored edit to continue",
    )
    quality: Literal["standard", "low", "medium", "high", "xhigh", "max", "auto"] | None = Field(
        None,
        description=(
            "Image quality (low/medium/high/xhigh/max/auto for GPT image models, "
            "standard for dall-e-2)"
        ),
    )
    safety_identifier: str | None = Field(
        None, max_length=128, description="Stable end-user identifier for safety monitoring"
    )
    size: str | None = Field(
        None,
        description=(
            "Image size: 'auto', a standard size (1024x1024, 1536x1024, 1024x1536, "
            "256x256, 512x512), or a custom WIDTHxHEIGHT resolution"
        ),
        pattern=r"^(auto|\d{1,4}x\d{1,4})$",
    )
    response_format: Literal["url", "b64_json"] | None = Field(
        None, description="Format for returned images (url or b64_json)"
    )
    store: bool | None = Field(
        None, description="Save this edit for use with previous_request_id (false opts out)"
    )
    stream: bool | None = Field(None, description="Enable streaming mode")
    svg: dict[str, Any] | None = Field(
        None, description="SVG author model and reasoning settings (output_format=svg)"
    )
    user: str | None = Field(None, description="User identifier for abuse monitoring")

    @model_validator(mode="after")
    def _validate_images_or_continuation(self) -> ImageEditRequestSchema:
        if not self.images and not self.previous_request_id:
            raise ValueError("images is required unless previous_request_id is provided")
        return self


class SpeechRequestSchema(BaseModel):
    """Request model for OpenAI-compatible audio speech generation."""

    model_config = ConfigDict(extra="allow")

    model: str = Field(..., description="TTS model to use (e.g., tts-1, gpt-4o-mini-tts)")
    input: str = Field(..., description="Text to generate audio for (max 4096 chars)")
    voice: str = Field(..., description="Voice to use when generating audio")
    instructions: str | None = Field(None, description="Additional voice instructions")
    response_format: str | None = Field(
        "mp3", description="Audio format (mp3, opus, aac, flac, wav, pcm)"
    )
    speed: float | None = Field(1.0, description="Audio speed (0.25 to 4.0)")
    stream_format: str | None = Field(None, description="Stream format (sse or audio)")
    stream: bool = False
