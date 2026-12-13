"""Gemini provider serializer, registered here (ADR-0003). Mixin modules live
alongside in this package; the streaming transformer is in ``.streaming_converter``.
"""

from typing import Any

from llm_proxy.serialization.gemini import (
    GeminiConversationMixin,
    GeminiEmbeddingsMixin,
    GeminiEvaluationMixin,
    GeminiRequestBuilderMixin,
    GeminiResponseParserMixin,
    sanitize_gemini_schema,
)
from llm_proxy.serialization.providers.base import ProviderSerializer
from llm_proxy.serialization.providers.registry import register_provider_serializer


@register_provider_serializer("gemini")
class GeminiProviderSerializer(
    GeminiConversationMixin,
    GeminiEmbeddingsMixin,
    GeminiEvaluationMixin,
    GeminiResponseParserMixin,
    GeminiRequestBuilderMixin,
    ProviderSerializer,
):
    _DEFAULT_PROVIDER_NAME = "gemini"

    @classmethod
    def _sanitize_gemini_schema(cls, schema: dict[str, Any] | None) -> dict[str, Any]:
        return sanitize_gemini_schema(schema)

    def get_chunk_converter(self, model: str = "", request_id: str = "", issuer: str = ""):
        """Return a converter from Gemini native chunks to OpenAI ``chat.completion.chunk``."""
        from llm_proxy.serialization.gemini.streaming_converter import GeminiStreamingTransformer

        return GeminiStreamingTransformer(model=model, request_id=request_id, issuer=issuer)
