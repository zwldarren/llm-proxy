"""Rerank protocol endpoint configuration."""

from llm_proxy.protocols.base import ProtocolEndpoint
from llm_proxy.protocols.rerank.schemas import RerankRequestSchema
from llm_proxy.protocols.rerank.serializer import RerankProtocolSerializer  # noqa: F401

rerank_protocol = ProtocolEndpoint(
    name="rerank",
    # Cohere's v2 wire differs from this shared v1 shape (documents are strings
    # only, usage lives in ``meta``, no ``return_documents``), so ``/v2/rerank``
    # is not an alias.
    paths=["/v1/rerank"],
    request_model=RerankRequestSchema,
    tags=["rerank"],
    description=(
        "Rerank endpoint: score a document list against a query and return the "
        "most relevant documents, highest score first. Cohere v1-compatible; served "
        "by OpenRouter, Jina and the openai-compatible family."
    ),
)


__all__ = ["rerank_protocol"]
