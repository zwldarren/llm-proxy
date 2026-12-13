"""Gemini Interactions provider serializer, registered as ``"gemini-interactions"``.

Implements the same ``ProviderSerializer`` interface as the legacy
``GeminiProviderSerializer``, so the Gemini adapter switches dialects through
``api_variant`` without touching client protocols or internal models. Audio
helpers are shared with the legacy serializer via ``gemini/speech.py``.
"""

from llm_proxy.serialization.gemini_interactions import (
    GeminiInteractionsConversationMixin,
    GeminiInteractionsRequestBuilderMixin,
    GeminiInteractionsResponseParserMixin,
)
from llm_proxy.serialization.providers.base import ProviderSerializer
from llm_proxy.serialization.providers.registry import register_provider_serializer


@register_provider_serializer("gemini-interactions")
class GeminiInteractionsProviderSerializer(
    GeminiInteractionsConversationMixin,
    GeminiInteractionsResponseParserMixin,
    GeminiInteractionsRequestBuilderMixin,
    ProviderSerializer,
):
    _DEFAULT_PROVIDER_NAME = "gemini-interactions"

    def get_chunk_converter(self, model: str = "", request_id: str = "", issuer: str = ""):
        """Return a converter from Interactions SSE events to OpenAI ``chat.completion.chunk``."""
        from llm_proxy.serialization.gemini_interactions.streaming_converter import (
            InteractionsStreamingTransformer,
        )

        return InteractionsStreamingTransformer(model=model, request_id=request_id, issuer=issuer)
