"""OpenAI Chat Completions protocol serializer."""

from llm_proxy.protocols.openai.formatting import OpenAIFormattingMixin
from llm_proxy.protocols.openai.parsing import OpenAIParsingMixin
from llm_proxy.protocols.registry import register_protocol_serializer
from llm_proxy.protocols.serializer_base import ProtocolSerializer


@register_protocol_serializer("openai")
class OpenAIProtocolSerializer(OpenAIParsingMixin, OpenAIFormattingMixin, ProtocolSerializer):
    """Chat Completions wire format ↔ Internal* models, including tool calls and thinking."""

    @property
    def protocol_name(self) -> str:
        return "openai"
