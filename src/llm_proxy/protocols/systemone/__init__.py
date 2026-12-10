"""System One protocol package: the ``/v1/systemone`` endpoint and its serializer.

Upstream support lives in the ``typesafe`` provider and the ``openrouter`` and
``ollama`` adapters.
"""

from llm_proxy.protocols.registry import register_protocol
from llm_proxy.protocols.systemone.handler import systemone_protocol

__all__ = ["systemone_protocol"]

register_protocol(systemone_protocol)
