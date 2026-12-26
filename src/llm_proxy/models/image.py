"""Unified image generation request and response models."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from llm_proxy.models.conversation import ConversationContext
from llm_proxy.models.internal import RequestMetadata
from llm_proxy.models.params import GenerationParams
from llm_proxy.models.tools import ToolDefinition
from llm_proxy.models.types import Usage

if TYPE_CHECKING:
    pass


@dataclass
class ImageSize:
    width: int
    height: int

    @classmethod
    def parse(cls, size_str: str) -> ImageSize:
        """Parse a ``WIDTHxHEIGHT`` size string; ``ValueError`` when malformed."""
        parts = size_str.split("x")
        if len(parts) != 2:
            msg = f"Invalid size format: {size_str}. Expected 'WIDTHxHEIGHT'"
            raise ValueError(msg)
        try:
            return cls(width=int(parts[0]), height=int(parts[1]))
        except ValueError as err:
            msg = f"Invalid size dimensions: {size_str}. Width and height must be integers"
            raise ValueError(msg) from err


@dataclass
class ImageData:
    url: str | None = None
    b64_json: str | None = None
    revised_prompt: str | None = None
    encrypted_edit_state: str | None = None


@dataclass
class InternalImageRequest:
    request_type: str = field(default="image_generation", init=False)
    model: str
    prompt: str
    stream: bool = False
    tools: list[ToolDefinition] | None = None
    conversation: ConversationContext | None = None
    params: GenerationParams = field(default_factory=GenerationParams)
    metadata: RequestMetadata = field(default_factory=RequestMetadata)
    n: int = 1
    size: ImageSize | None = None
    size_auto: bool = False
    quality: str | None = None
    style: str | None = None
    response_format: str = "url"
    user: str | None = None
    background: str | None = None
    moderation: str | None = None
    output_compression: int | None = None
    output_format: str | None = None
    complexity: str | None = None
    frame_count: int | None = None
    frame_duration_ms: int | None = None
    partial_images: int | None = None
    safety_identifier: str | None = None
    svg: dict[str, Any] | None = None
    request_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class InternalImageResponse:
    created: int
    data: list[ImageData]
    model: str = ""
    background: str | None = None
    output_format: str | None = None
    quality: str | None = None
    size: str | None = None
    safety_identifier: str | None = None
    svg_usage: dict[str, Any] | None = None
    usage: Usage | None = None
    request_id: str | None = None
    provider_info: dict[str, Any] = field(default_factory=dict)


@dataclass
class ImageEditSource:
    file_id: str | None = None
    image_url: str | None = None
    file: bytes | bytearray | None = None
    filename: str | None = None
    content_type: str | None = None


@dataclass
class InternalImageEditRequest:
    request_type: str = field(default="image_edit", init=False)
    model: str
    prompt: str
    images: list[ImageEditSource] = field(default_factory=list)
    mask: ImageEditSource | None = None
    stream: bool = False
    tools: list[ToolDefinition] | None = None
    conversation: ConversationContext | None = None
    params: GenerationParams = field(default_factory=GenerationParams)
    metadata: RequestMetadata = field(default_factory=RequestMetadata)
    background: str | None = None
    input_fidelity: str | None = None
    moderation: str | None = None
    n: int = 1
    response_format: str | None = None
    output_compression: int | None = None
    output_format: str | None = None
    partial_images: int | None = None
    quality: str | None = None
    size: ImageSize | None = None
    size_auto: bool = False
    user: str | None = None
    complexity: str | None = None
    encrypted_edit_state: str | None = None
    frame_count: int | None = None
    frame_duration_ms: int | None = None
    markup: ImageEditSource | None = None
    previous_request_id: str | None = None
    safety_identifier: str | None = None
    store: bool | None = None
    svg: dict[str, Any] | None = None
    request_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
