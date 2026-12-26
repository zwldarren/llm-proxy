"""Embedding capability mixin."""

import base64
import struct
from typing import Any

from llm_proxy.core.exceptions import ProviderError
from llm_proxy.models import InternalEmbeddingRequest, InternalEmbeddingResponse
from llm_proxy.providers.base import extract_rate_limit_headers
from llm_proxy.providers.capabilities.host import EmbeddingSelf


def encode_embedding_base64(values: list[float]) -> str:
    """Encode a vector as little-endian float32 base64 (OpenAI base64 format)."""
    return base64.b64encode(struct.pack(f"<{len(values)}f", *values)).decode("ascii")


def decode_embedding_base64(value: str) -> list[float]:
    """Decode little-endian float32 base64; reject non-4-byte-aligned payloads."""
    decoded = base64.b64decode(value)
    if len(decoded) % 4:
        raise ValueError(
            f"base64 embedding payload length {len(decoded)} is not a multiple of 4 bytes"
        )
    return list(struct.unpack(f"<{len(decoded) // 4}f", decoded))


class EmbeddingCapabilityMixin:
    """Mixin for provider adapters that support embeddings."""

    EMBEDDINGS_ENDPOINT: str = ""

    def _build_embedding_raw(self: EmbeddingSelf, request: Any) -> dict[str, Any]:
        return self._get_serializer().build_provider_embedding_request(request)

    def _embeddings_url(self: EmbeddingSelf, request: InternalEmbeddingRequest) -> str:
        if self.EMBEDDINGS_ENDPOINT:
            return self._resolve_endpoint_url(
                "embeddings", self.EMBEDDINGS_ENDPOINT, model=request.model
            )
        raise NotImplementedError(
            "Subclasses must define EMBEDDINGS_ENDPOINT or override _embeddings_url"
        )

    def _embeddings_headers(self: EmbeddingSelf) -> dict[str, str]:
        return self._build_headers()

    async def embeddings(
        self: EmbeddingSelf,
        request: InternalEmbeddingRequest,
        **kwargs: Any,
    ) -> InternalEmbeddingResponse:
        url = self._embeddings_url(request)
        headers = self._embeddings_headers()
        outbound = self._build_outbound_body(request, request_type="embedding")
        if outbound.json_body is None:
            raise ValueError("Expected json_body for embedding request, got None")
        response = await self._post_json_response_with_retry(url, headers, outbound.json_body)
        response_data = response.json()
        result = self._get_serializer().parse_provider_embedding_response(
            response_data, model=request.model
        )
        result = self._post_process_embedding_response(response_data, result)
        result = self._normalize_embedding_encoding(result, request.encoding_format)
        result.provider_info["_rate_limit_headers"] = extract_rate_limit_headers(
            getattr(response, "headers", None)
        )
        return result

    def _post_process_embedding_response(
        self: EmbeddingSelf, response: dict[str, Any], result: InternalEmbeddingResponse
    ) -> InternalEmbeddingResponse:
        """Provider hook for endpoint-specific response metadata (e.g. cost)."""
        return result

    def _normalize_embedding_encoding(
        self: EmbeddingSelf,
        response: InternalEmbeddingResponse,
        encoding_format: str | None,
    ) -> InternalEmbeddingResponse:
        """Match the client's requested embedding representation (float or base64)."""
        wants_base64 = encoding_format == "base64"
        for item in response.data:
            embedding = item.embedding
            if wants_base64 and isinstance(embedding, list):
                item.embedding = encode_embedding_base64(embedding)
            elif not wants_base64 and isinstance(embedding, str):
                try:
                    item.embedding = decode_embedding_base64(embedding)
                except ValueError as exc:
                    raise ProviderError(
                        message=str(exc),
                        error_type="api_error",
                        status_code=502,
                        provider_name=self.provider_name,
                    ) from exc
        return response


__all__ = ["EmbeddingCapabilityMixin"]
