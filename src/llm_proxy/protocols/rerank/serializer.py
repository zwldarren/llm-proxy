"""Cohere-compatible ``/v1/rerank`` wire format ↔ InternalRerank models."""

from typing import Any

from llm_proxy.core.exceptions import ValidationError
from llm_proxy.models.rerank import (
    InternalRerankRequest,
    InternalRerankResponse,
    RerankDocument,
)
from llm_proxy.models.types import Usage
from llm_proxy.protocols.registry import register_protocol_serializer
from llm_proxy.protocols.serializer_base import ProtocolSerializer


@register_protocol_serializer("rerank")
class RerankProtocolSerializer(ProtocolSerializer):
    @property
    def protocol_name(self) -> str:
        return "rerank"

    def parse_request(self, data: dict[str, Any]) -> InternalRerankRequest:
        model = data.get("model")
        if not model:
            raise ValidationError(
                message="Rerank request is missing required field 'model'.",
                code="invalid_request_error",
                status_code=422,
            )
        if "query" not in data:
            raise ValidationError(
                message="Rerank request is missing required field 'query'.",
                code="invalid_request_error",
                status_code=422,
            )

        raw_documents = data.get("documents")
        if not isinstance(raw_documents, list) or not raw_documents:
            raise ValidationError(
                message="Rerank request requires a non-empty 'documents' list.",
                code="invalid_request_error",
                status_code=422,
            )

        documents: list[str | RerankDocument] = []
        for index, raw in enumerate(raw_documents):
            if isinstance(raw, str):
                documents.append(raw)
                continue
            document = RerankDocument.from_wire(raw)
            if document is None:
                raise ValidationError(
                    message=(
                        f"documents[{index}] must be a string or an object with "
                        "'text' and/or 'image'."
                    ),
                    code="invalid_request_error",
                    status_code=422,
                )
            documents.append(document)

        raw_query = data["query"]
        query: str | RerankDocument
        if isinstance(raw_query, str):
            query = raw_query
        else:
            parsed_query = RerankDocument.from_wire(raw_query)
            if parsed_query is None:
                raise ValidationError(
                    message="query must be a string or an object with 'text' and/or 'image'.",
                    code="invalid_request_error",
                    status_code=422,
                )
            query = parsed_query

        extra = {
            k: v for k, v in data.items() if k not in self._known_request_fields() and v is not None
        }
        return InternalRerankRequest(
            model=model,
            query=query,
            documents=documents,
            top_n=data.get("top_n"),
            return_documents=data.get("return_documents"),
            # ``user`` is mapped here *and* left in ``extra``: the internal field is
            # the attribution slot, the extra ride is what reaches OpenRouter.
            user=data.get("user"),
            extra=extra,
        )

    def format_response(self, response: object, context: object | None = None) -> dict[str, Any]:
        """Format a rerank response for the client wire.

        ``document`` is the upstream's echo (the adapter already dropped it for
        ``return_documents: false``); ``relevant_spans`` rides the result when the
        upstream reports them; ``usage`` is echoed in the normalized vocabulary
        every rerank provider is projected onto.
        """
        if isinstance(response, InternalRerankResponse):
            results: list[dict[str, Any]] = []
            for item in response.results:
                result: dict[str, Any] = {
                    "index": item.index,
                    "relevance_score": item.relevance_score,
                }
                if item.document is not None:
                    result["document"] = item.document.to_wire()
                if item.relevant_spans is not None:
                    result["relevant_spans"] = item.relevant_spans
                if item.embedding is not None:
                    result["embedding"] = item.embedding
                results.append(result)

            body: dict[str, Any] = {"model": response.model, "results": results}
            if response.id is not None:
                body["id"] = response.id
            if response.provider is not None:
                body["provider"] = response.provider
            meta = response.provider_info.get("cohere_meta")
            if meta is not None:
                body["meta"] = meta
            usage = response.provider_info.get("rerank_usage")
            if usage is not None:
                body["usage"] = usage
            elif response.usage is not None:
                body["usage"] = {"total_tokens": _total_tokens(response.usage)}
            return body
        if isinstance(response, dict):
            return response
        return {"error": "Invalid response type"}

    @staticmethod
    def _known_request_fields() -> set[str]:
        """Fields handled explicitly; every other key rides ``extra``.

        ``user`` is deliberately absent: it is mapped onto the internal field and
        also rides ``extra`` so forwarding keeps working.
        """
        return {"model", "query", "documents", "top_n", "return_documents"}


def _total_tokens(usage: Usage) -> int:
    """The turn's token count.

    The rerank dialect states it directly; the fallback covers a provider whose
    record only carries the input/output split.
    """
    if usage.total_tokens is not None:
        return usage.total_tokens
    return (usage.input_tokens or 0) + (usage.output_tokens or 0)


__all__ = ["RerankProtocolSerializer"]
