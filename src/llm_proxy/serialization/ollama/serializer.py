"""Ollama provider serializer, registered here (ADR-0003). Mixin modules live alongside."""

from llm_proxy.serialization.ollama import (
    OllamaConversationMixin,
    OllamaRequestBuilderMixin,
    OllamaResponseParserMixin,
    OllamaStreamingMixin,
)
from llm_proxy.serialization.providers.base import ProviderSerializer
from llm_proxy.serialization.providers.registry import register_provider_serializer


@register_provider_serializer("ollama")
class OllamaProviderSerializer(
    OllamaConversationMixin,
    OllamaStreamingMixin,
    OllamaResponseParserMixin,
    OllamaRequestBuilderMixin,
    ProviderSerializer,
):
    _DEFAULT_PROVIDER_NAME = "ollama"

    def get_chunk_converter(self, model: str = "", request_id: str = "", issuer: str = ""):
        """Return a converter from Ollama JSON-line chunks to OpenAI ``chat.completion.chunk``."""
        from llm_proxy.serialization.ollama import OllamaChunkConverter

        return OllamaChunkConverter(model=model, request_id=request_id)
