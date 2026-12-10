"""OpenAI Decisions protocol package: the ``/v1/decisions`` endpoint and serializer.

Native upstream support lives in the ``openai`` adapter; the System One bridge
covers ``typesafe``, ``openrouter`` and ``ollama``.
"""

from llm_proxy.protocols.openai_decisions.handler import openai_decisions_protocol
from llm_proxy.protocols.registry import register_protocol

__all__ = ["openai_decisions_protocol"]

register_protocol(openai_decisions_protocol)
