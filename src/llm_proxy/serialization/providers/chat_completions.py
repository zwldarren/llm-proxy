"""Chat Completions provider serializer — shared by openrouter and deepseek."""

from typing import Any

from llm_proxy.models import (
    AudioBlock,
    DocumentBlock,
    FileBlock,
    ImageBlock,
    InternalResponse,
    RedactedThinkingBlock,
    RefusalBlock,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    VideoBlock,
)
from llm_proxy.serialization.openai.components.response_parser import (
    OpenAIResponseParser,
)
from llm_proxy.serialization.providers.base import (
    IdentityChunkConverter,
    ProviderSerializer,
)
from llm_proxy.serialization.providers.registry import register_provider_serializer

OPENAI_CHAT_SUPPORTED_BLOCKS = frozenset(
    {
        TextBlock,
        ImageBlock,
        AudioBlock,
        FileBlock,
        DocumentBlock,
        VideoBlock,
        ToolUseBlock,
        ToolResultBlock,
        ThinkingBlock,
        RedactedThinkingBlock,
        RefusalBlock,
    }
)


class ChatCompletionsProviderSerializer(ProviderSerializer):
    """Shared OpenAI Chat Completions serializer body."""

    _DEFAULT_PROVIDER_NAME = "openai"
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
        """Identity converter: OpenAI-compatible providers already emit canonical
        ``chat.completion.chunk`` dicts."""
        return IdentityChunkConverter()

    @staticmethod
    def _known_response_fields() -> set[str]:
        return OpenAIResponseParser.known_response_fields()

    def extract_unknown_response_fields(self, response: dict[str, Any]) -> dict[str, Any]:
        from llm_proxy.serialization.providers.field_utils import (
            extract_unknown_response_fields,
        )

        return extract_unknown_response_fields(response, self._known_response_fields())


@register_provider_serializer("openrouter")
@register_provider_serializer("deepseek")
class OpenAIProviderSerializer(ChatCompletionsProviderSerializer):
    """OpenAI Chat Completions provider serializer for OpenRouter and DeepSeek."""


__all__ = [
    "ChatCompletionsProviderSerializer",
    "OpenAIProviderSerializer",
]
