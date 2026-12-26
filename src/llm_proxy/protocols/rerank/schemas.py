"""Pydantic request schemas for Cohere's ``POST /v1/rerank``.

Declares the union of what upstreams accept: Cohere's v2-only knobs and OpenRouter's
``provider``/``session_id``/``trace``, so the endpoint validates and documents them
while they still ride ``InternalRerankRequest.extra`` to providers that document them.

The body and documents stay open (``extra="allow"``): an unmodelled field is not a
client error, and the provider's ``unknown_fields_policy`` decides its fate."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class RerankRelevantSpansSchema(BaseModel):
    """Cohere's ``relevant_spans`` request block (Rerank 5 and newer).

    Turned on, the upstream also reports which document spans drove each score;
    the formatter passes them through on ``results[].relevant_spans``.
    """

    model_config = ConfigDict(extra="allow")

    mode: str = Field(
        "enabled",
        pattern=r"^(enabled|disabled)$",
        description="Whether spans are returned for each ranked document.",
    )
    threshold: float | None = Field(
        None, description="Only spans scoring above this threshold are returned (default 0.1)."
    )
    max_spans: int | None = Field(
        None, ge=1, description="Maximum spans per document; all when omitted."
    )


class RerankDocumentSchema(BaseModel):
    """A structured rerank document (multimodal models only).

    At least one of ``text`` or ``image`` must be present; any other key is
    carried through unchanged (see the module docstring).
    """

    model_config = ConfigDict(extra="allow")

    text: str | None = Field(None, description="The document text.")
    image: str | None = Field(
        None,
        description="A remote URL (http/https) or base64 data URI for the document image.",
    )

    @model_validator(mode="after")
    def _require_content(self) -> RerankDocumentSchema:
        if self.text is None and self.image is None:
            raise ValueError("a document object must carry 'text', 'image', or both")
        return self


class RerankRequestSchema(BaseModel):
    """Top-level rerank request body."""

    model_config = ConfigDict(extra="allow")

    model: str = Field(..., description="The rerank model, e.g. 'cohere/rerank-v3.5'.")
    query: str | RerankDocumentSchema = Field(
        ...,
        description=(
            "The search query to rank the documents against (m0 also accepts an image/text object)."
        ),
    )
    documents: list[str | RerankDocumentSchema] = Field(
        ...,
        min_length=1,
        description=(
            "The candidate documents: plain strings, or structured objects with "
            "'text' and/or 'image' for multimodal rerankers."
        ),
    )
    top_n: int | None = Field(
        None,
        ge=1,
        description="Number of most relevant documents to return (default: all).",
    )
    return_documents: bool | None = Field(
        None,
        description=(
            "Whether the response echoes each document. False drops echoed documents; "
            "true guarantees each result's document (from the upstream echo or the "
            "request); omitted follows the upstream default."
        ),
    )
    user: str | None = Field(
        None, max_length=256, description="End-user identifier (OpenRouter only)."
    )

    # OpenRouter-only fields, forwarded only where documented (see
    # EXEMPT_EXTRA_KEYS on the OpenRouter adapter).
    provider: dict[str, Any] | None = Field(
        None, description="Provider routing preferences (OpenRouter only)."
    )
    session_id: str | None = Field(
        None,
        max_length=256,
        description=(
            "Observability grouping id, forwarded only to upstreams that document "
            "it (OpenRouter only)."
        ),
    )
    trace: dict[str, Any] | None = Field(
        None, description="Observability/tracing metadata (OpenRouter only)."
    )

    # Cohere v2 fields, forwarded through ``extra`` to providers that document
    # them (Cohere's ``EXEMPT_EXTRA_KEYS`` whitelist).
    max_tokens_per_doc: int | None = Field(
        None,
        ge=1,
        description="Long documents are truncated to this many tokens (Cohere only, default 4096).",
    )
    relevant_spans: RerankRelevantSpansSchema | None = Field(
        None,
        description=(
            "Ask the upstream for the document spans that drove each score "
            "(Cohere Rerank 5+ only). Returned on `results[].relevant_spans`."
        ),
    )
    priority: int | None = Field(
        None, description="Admission priority; lower is handled sooner (Cohere only)."
    )
    rank_fields: list[str] | None = Field(
        None, description="Document fields to rank on (Cohere v1 only)."
    )
    max_chunks_per_doc: int | None = Field(
        None, ge=1, description="Maximum chunks per document (Cohere v1 only)."
    )
    max_doc_length: int | None = Field(
        None, ge=1, le=8192, description="Maximum tokens per document (Jina only)."
    )
    return_embeddings: bool | None = Field(
        None, description="Also return each document's embedding (Jina only)."
    )

    @model_validator(mode="after")
    def _clamp_top_n(self) -> RerankRequestSchema:
        # Cohere and the vLLM/SGLang ``/rerank`` route clamp an oversized ``top_n``
        # instead of rejecting it, so drop-in clients keep working here.
        if self.top_n is not None and self.top_n > len(self.documents):
            self.top_n = len(self.documents)
        return self


__all__ = ["RerankDocumentSchema", "RerankRelevantSpansSchema", "RerankRequestSchema"]
