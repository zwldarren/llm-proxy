"""Request-type → strategy registry and lookup helper."""

from llm_proxy.core.processing.strategies.audio import (
    SpeechStrategy,
    TranscriptionStrategy,
    TranslationStrategy,
)
from llm_proxy.core.processing.strategies.base import ProcessingStrategy
from llm_proxy.core.processing.strategies.chat import ChatStrategy
from llm_proxy.core.processing.strategies.decisions import DecisionsStrategy
from llm_proxy.core.processing.strategies.embedding import EmbeddingStrategy
from llm_proxy.core.processing.strategies.image import ImageEditStrategy, ImageStrategy
from llm_proxy.core.processing.strategies.rerank import RerankStrategy
from llm_proxy.core.processing.strategies.systemone import SystemOneStrategy
from llm_proxy.core.request_type import RequestType

_STRATEGIES: frozendict[RequestType, type[ProcessingStrategy]] = frozendict(
    {
        RequestType.EMBEDDING: EmbeddingStrategy,
        RequestType.RERANK: RerankStrategy,
        RequestType.IMAGE_GENERATION: ImageStrategy,
        RequestType.IMAGE_EDIT: ImageEditStrategy,
        RequestType.CHAT: ChatStrategy,
        RequestType.SPEECH: SpeechStrategy,
        RequestType.TRANSCRIPTION: TranscriptionStrategy,
        RequestType.TRANSLATION: TranslationStrategy,
        RequestType.SYSTEMONE: SystemOneStrategy,
        RequestType.DECISIONS: DecisionsStrategy,
    }
)


def get_strategy(request_type: RequestType | str) -> ProcessingStrategy | None:
    """Return a fresh strategy instance, or ``None`` for an unknown request type."""
    try:
        key = RequestType(request_type) if isinstance(request_type, str) else request_type
    except ValueError:
        return None
    strategy_cls = _STRATEGIES.get(key)
    return strategy_cls() if strategy_cls else None
