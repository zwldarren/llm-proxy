"""Chutes provider serializer: also decodes Chutes' base64/binary embeddings."""

import base64
import struct
from typing import Any

from llm_proxy.core.exceptions import ProviderError
from llm_proxy.models import InternalResponse
from llm_proxy.models.embedding import (
    EmbeddingData,
    InternalEmbeddingResponse,
)
from llm_proxy.models.types import Usage
from llm_proxy.serialization.openai.components.response_parser import (
    OpenAIResponseParser,
)
from llm_proxy.serialization.providers.base import IdentityChunkConverter, ProviderSerializer
from llm_proxy.serialization.providers.chat_completions import OPENAI_CHAT_SUPPORTED_BLOCKS
from llm_proxy.serialization.providers.registry import register_provider_serializer


def _decode_base64_embedding(b64_string: str) -> list[float]:
    if not b64_string:
        return []
    try:
        decoded_bytes = base64.b64decode(b64_string)
    except Exception:
        return []
    if len(decoded_bytes) % 4:
        raise ProviderError(
            message=(
                "Chutes base64 embedding payload length "
                f"{len(decoded_bytes)} is not a multiple of 4 bytes"
            ),
            error_type="api_error",
            status_code=502,
            provider_name="chutes",
        )
    num_floats = len(decoded_bytes) // 4
    return list(struct.unpack(f"<{num_floats}f", decoded_bytes))


def _parse_embedding_item(item: dict[str, Any]) -> tuple[list[float], int]:
    """Handles both base64-encoded and plain float-list embeddings."""
    embedding_data = item.get("embedding", [])
    index = item.get("index", 0)

    if isinstance(embedding_data, str):
        return _decode_base64_embedding(embedding_data), index
    if isinstance(embedding_data, list):
        return embedding_data, index
    return [], index


@register_provider_serializer("chutes")
class ChutesProviderSerializer(ProviderSerializer):
    """Chat shares the OpenAI Chat serializer; embeddings decode Chutes'
    base64/binary payloads.
    """

    _DEFAULT_PROVIDER_NAME = "chutes"
    supported_content_blocks = OPENAI_CHAT_SUPPORTED_BLOCKS

    def __init__(self) -> None:
        super().__init__()
        self._response_parser = OpenAIResponseParser(self.request_builder)

    @property
    def compatible_protocols(self) -> frozenset[str]:
        return frozenset({"openai"})

    def _build_provider_request(self, request: Any, context: Any) -> dict[str, Any]:
        return self.request_builder.build(request, context)

    def parse_provider_response(
        self, response: dict[str, Any], model: str | None = None, **kwargs: Any
    ) -> InternalResponse:
        return self._response_parser.parse(response, model=model, **kwargs)

    def get_chunk_converter(
        self, model: str = "", request_id: str = "", issuer: str = ""
    ) -> IdentityChunkConverter:
        """Chutes chunks are already canonical."""
        return IdentityChunkConverter()

    def parse_provider_embedding_response(
        self, response: dict[str, Any], model: str = ""
    ) -> InternalEmbeddingResponse:
        """Handles both the OpenAI-compatible shape and Chutes' binary
        ``embedding``/``shape``/``batch_size`` shape.
        """
        data_list: list[EmbeddingData] = []

        raw_data = response.get("data", [])
        if raw_data and isinstance(raw_data, list):
            for item in raw_data:
                if isinstance(item, dict):
                    embedding, index = _parse_embedding_item(item)
                    if embedding:
                        data_list.append(EmbeddingData(embedding=embedding, index=index))
            if data_list:
                usage = None
                raw_usage = response.get("usage")
                if isinstance(raw_usage, dict):
                    usage = Usage(
                        input_tokens=raw_usage.get("prompt_tokens", 0),
                        total_tokens=raw_usage.get("total_tokens", 0),
                    )
                return InternalEmbeddingResponse(
                    model=response.get("model") or model,
                    data=data_list,
                    usage=usage,
                )

        embedding_b64 = response.get("embedding")
        shape = response.get("shape", [])
        batch_size = response.get("batch_size", 0)

        if not isinstance(embedding_b64, list):
            return InternalEmbeddingResponse(model=model, data=[])

        try:
            vector_bytes = bytes(embedding_b64)
        except ValueError, TypeError:
            return InternalEmbeddingResponse(model=model, data=[])

        if len(vector_bytes) % 4:
            raise ProviderError(
                message=(
                    "Chutes binary embedding payload length "
                    f"{len(vector_bytes)} is not a multiple of 4 bytes"
                ),
                error_type="api_error",
                status_code=502,
                provider_name="chutes",
            )
        try:
            num_floats = len(vector_bytes) // 4
            embedding = list(struct.unpack(f"<{num_floats}f", vector_bytes))
        except Exception:
            return InternalEmbeddingResponse(model=model, data=[])

        if batch_size and len(shape) >= 2:
            per_embedding_size = shape[-1]
            for i in range(batch_size):
                start = i * per_embedding_size
                end = start + per_embedding_size
                data_list.append(EmbeddingData(embedding=embedding[start:end], index=i))
        else:
            data_list = [EmbeddingData(embedding=embedding, index=0)]

        usage = None
        raw_usage = response.get("usage")
        if isinstance(raw_usage, dict):
            usage = Usage(
                input_tokens=raw_usage.get("prompt_tokens", 0),
                total_tokens=raw_usage.get("total_tokens", 0),
            )

        return InternalEmbeddingResponse(
            model=model,
            data=data_list,
            usage=usage,
        )
