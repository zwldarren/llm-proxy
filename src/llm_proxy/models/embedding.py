"""Unified embedding request and response models."""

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
class EmbeddingData:
    embedding: list[float] | str
    index: int
    object: str = "embedding"


@dataclass
class InternalEmbeddingRequest:
    request_type: str = field(default="embedding", init=False)
    model: str
    input: str | list[str]
    stream: bool = False
    tools: list[ToolDefinition] | None = None
    conversation: ConversationContext | None = None
    params: GenerationParams = field(default_factory=GenerationParams)
    metadata: RequestMetadata = field(default_factory=RequestMetadata)
    encoding_format: str | None = None
    dimensions: int | None = None
    user: str | None = None
    request_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class InternalEmbeddingResponse:
    model: str
    data: list[EmbeddingData]
    object: str = "list"
    usage: Usage | None = None
    request_id: str | None = None
    provider_info: dict[str, Any] = field(default_factory=dict)
