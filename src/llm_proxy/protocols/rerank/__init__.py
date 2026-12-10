"""Rerank protocol package: the ``/v1/rerank`` endpoint and its serializer.

The wire format is Cohere's, which OpenRouter and the ``openai-compatible``
family also speak.
"""

from llm_proxy.protocols.registry import register_protocol
from llm_proxy.protocols.rerank.handler import rerank_protocol

__all__ = ["rerank_protocol"]

register_protocol(rerank_protocol)
