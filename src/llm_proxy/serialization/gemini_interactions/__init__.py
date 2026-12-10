"""Gemini Interactions provider serializer package.

The Interactions API is Google's GA successor to ``generateContent``: stateless
Step-array ``input`` and ``store=false`` by default. The package implements the
same provider-serializer interface as ``serialization/gemini`` (ADR-0003); the
adapter picks a dialect via the ``metadata.api_variant`` provider setting.
"""

from llm_proxy.serialization.gemini_interactions.conversation import (
    GeminiInteractionsConversationMixin,
)
from llm_proxy.serialization.gemini_interactions.request_builder import (
    GeminiInteractionsRequestBuilderMixin,
)
from llm_proxy.serialization.gemini_interactions.response_parser import (
    GeminiInteractionsResponseParserMixin,
)

__all__ = [
    "GeminiInteractionsConversationMixin",
    "GeminiInteractionsRequestBuilderMixin",
    "GeminiInteractionsResponseParserMixin",
]
