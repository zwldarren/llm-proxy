"""Unified rerank request and response models."""

from dataclasses import dataclass, field
from typing import Any

from llm_proxy.models.conversation import ConversationContext
from llm_proxy.models.internal import RequestMetadata
from llm_proxy.models.params import GenerationParams
from llm_proxy.models.tools import ToolDefinition
from llm_proxy.models.types import Usage

#: The document keys this proxy models. Everything else a document object
#: carries rides ``RerankDocument.extra`` and reaches the upstream intact.
_DOCUMENT_FIELDS: frozenset[str] = frozenset({"text", "image"})


@dataclass
class RerankDocument:
    """A structured rerank document (text, image, or both).

    ``extra`` carries keys this proxy does not model, so the upstream that
    documents them still receives them.
    """

    text: str | None = None
    image: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_wire(cls, value: object) -> RerankDocument | None:
        """Parse a wire document: a plain string, or a ``{text, image}`` object."""
        if isinstance(value, str):
            return cls(text=value)
        if not isinstance(value, dict):
            return None
        text = value.get("text")
        image = value.get("image")
        if text is None and image is None:
            return None
        return cls(
            text=text if isinstance(text, str) else None,
            image=image if isinstance(image, str) else None,
            extra={k: v for k, v in value.items() if k not in _DOCUMENT_FIELDS},
        )

    def to_wire(self) -> dict[str, Any]:
        """Render the document as the shared wire object, dropping unset keys."""
        body: dict[str, Any] = dict(self.extra)
        if self.text is not None:
            body["text"] = self.text
        if self.image is not None:
            body["image"] = self.image
        return body


@dataclass
class RerankResult:
    """A single ranked document.

    ``relevant_spans`` is passed through verbatim (Cohere Rerank 5+): they are
    the upstream's own ``{start, end, score}`` objects and the client asked for
    them.
    """

    index: int
    relevance_score: float
    document: RerankDocument | None = None
    relevant_spans: list[dict[str, Any]] | None = None
    embedding: list[float] | str | None = None


@dataclass
class InternalRerankRequest:
    """Protocol-agnostic rerank request; the wire shape is Cohere's ``/v1/rerank``
    (also served by OpenRouter, Jina and vLLM/SGLang)."""

    request_type: str = field(default="rerank", init=False)
    model: str
    query: str | RerankDocument
    documents: list[str | RerankDocument]
    stream: bool = False
    tools: list[ToolDefinition] | None = None
    conversation: ConversationContext | None = None
    params: GenerationParams = field(default_factory=GenerationParams)
    metadata: RequestMetadata = field(default_factory=RequestMetadata)
    top_n: int | None = None
    return_documents: bool | None = None
    user: str | None = None
    request_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class InternalRerankResponse:
    model: str
    results: list[RerankResult]
    id: str | None = None
    provider: str | None = None
    usage: Usage | None = None
    request_id: str | None = None
    provider_info: dict[str, Any] = field(default_factory=dict)


__all__ = [
    "InternalRerankRequest",
    "InternalRerankResponse",
    "RerankDocument",
    "RerankResult",
]
