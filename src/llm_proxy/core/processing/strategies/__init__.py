"""Request processing strategies.

One submodule per strategy family; this package init only re-exports the public
surface. The request-type → strategy registry lives in ``registry``.
"""

from llm_proxy.core.processing.strategies.audio import (
    SpeechStrategy,
    TranscriptionStrategy,
    TranslationStrategy,
)
from llm_proxy.core.processing.strategies.base import (
    ProcessingStrategy,
    StreamingResponseMarker,
)
from llm_proxy.core.processing.strategies.chat import ChatStrategy
from llm_proxy.core.processing.strategies.decisions import DecisionsStrategy
from llm_proxy.core.processing.strategies.embedding import EmbeddingStrategy
from llm_proxy.core.processing.strategies.image import ImageEditStrategy, ImageStrategy
from llm_proxy.core.processing.strategies.registry import get_strategy
from llm_proxy.core.processing.strategies.systemone import SystemOneStrategy

__all__ = [
    "ChatStrategy",
    "DecisionsStrategy",
    "EmbeddingStrategy",
    "ImageEditStrategy",
    "ImageStrategy",
    "ProcessingStrategy",
    "SpeechStrategy",
    "StreamingResponseMarker",
    "SystemOneStrategy",
    "TranscriptionStrategy",
    "TranslationStrategy",
    "get_strategy",
]
