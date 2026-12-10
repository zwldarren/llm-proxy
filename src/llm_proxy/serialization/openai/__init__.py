"""OpenAI provider-dialect serializer package.

Responses-API provider serializer (``.serializer``), shared chat-completions
request builder / response parser (``.converter``, ``.components``), streaming
chunk converter (``.streaming_converter``). Client-facing chat-completions
mixins live with the protocol module (``llm_proxy.protocols.openai``).
"""

from llm_proxy.serialization.openai.converter import format_conversation

__all__ = [
    "format_conversation",
]
