"""Capability mixins for provider adapters.

Each mixin provides one capability (chat, embeddings, images, audio,
evaluation, batch); adapters inherit only what they support instead of a
monolithic base class. Evaluation has two envelopes over the same primitives,
Decisions and System One: ``DecisionsOverSystemOneMixin`` and
``SystemOneOverDecisionsMixin`` let an adapter speaking one serve the other
endpoint (see ``llm_proxy.models.decisions_bridge``).
"""

from llm_proxy.providers.capabilities.audio import AudioCapabilityMixin
from llm_proxy.providers.capabilities.batch import BatchCapabilityMixin
from llm_proxy.providers.capabilities.chat import ChatCapabilityMixin
from llm_proxy.providers.capabilities.decisions import (
    DecisionsCapabilityMixin,
    DecisionsOverSystemOneMixin,
    SystemOneOverDecisionsMixin,
)
from llm_proxy.providers.capabilities.embedding import EmbeddingCapabilityMixin
from llm_proxy.providers.capabilities.image import ImageCapabilityMixin
from llm_proxy.providers.capabilities.rerank import RerankCapabilityMixin
from llm_proxy.providers.capabilities.systemone import SystemOneCapabilityMixin

__all__ = [
    "AudioCapabilityMixin",
    "BatchCapabilityMixin",
    "ChatCapabilityMixin",
    "DecisionsCapabilityMixin",
    "DecisionsOverSystemOneMixin",
    "EmbeddingCapabilityMixin",
    "ImageCapabilityMixin",
    "RerankCapabilityMixin",
    "SystemOneCapabilityMixin",
    "SystemOneOverDecisionsMixin",
]
