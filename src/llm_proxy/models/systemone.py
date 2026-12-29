"""Unified System One request and response models.

System One (TypeSafe's Jev, also served by OpenRouter and Ollama) is an
evaluation endpoint: a ``state`` plus typed ``questions``, one typed ``answer``
per question, no conversation, tools or streaming. All upstreams share the wire
format; optional per-upstream fields ride ``extra``/``provider_info`` so the
request and response stay lossless for either provider.
"""

from dataclasses import dataclass, field
from typing import Any, Literal

from llm_proxy.models.conversation import ConversationContext
from llm_proxy.models.internal import RequestMetadata
from llm_proxy.models.params import GenerationParams
from llm_proxy.models.tools import ToolDefinition
from llm_proxy.models.types import Usage

#: How a System One upstream carries images. The wire format has no image field,
#: so each upstream names its own channel: ``images`` (Ollama's shared base64
#: array), ``state_parts`` (OpenRouter's and OpenCode's ``image_url`` parts in
#: ``state``), ``assets`` (TypeSafe's and OpenRouter's placeholder-to-image map),
#: ``content_parts`` (Gemini's typed content blocks in ``input``, text-only
#: question instructions). An adapter that documents none leaves the channel
#: unset; a bridged Decisions request then reaches it as text alone.
SystemOneImageChannel = Literal["images", "state_parts", "assets", "content_parts"]


@dataclass
class InternalSystemOneRequest:
    """Protocol-agnostic System One request; ``questions`` stays raw JSON so every
    question shape the upstreams accept round-trips."""

    request_type: str = field(default="systemone", init=False)
    model: str
    state: Any
    questions: dict[str, Any]
    # Shared-pipeline fields kept for parity with the other non-chat internal
    # requests: stages such as WebSearchStage read them unconditionally. They
    # carry no System One meaning.
    stream: bool = False
    tools: list[ToolDefinition] | None = None
    conversation: ConversationContext | None = None
    params: GenerationParams = field(default_factory=GenerationParams)
    metadata: RequestMetadata = field(default_factory=RequestMetadata)
    extra: dict[str, Any] = field(default_factory=dict)
    _override_injected_keys: set[str] = field(default_factory=set, repr=False)
    _raw_protocol_data: dict[str, Any] | None = field(default=None, repr=False)
    user_facing_model: str | None = field(default=None, repr=False)

    def raw_protocol_data(self) -> dict[str, Any] | None:
        return self._raw_protocol_data


@dataclass
class InternalSystemOneResponse:
    model: str
    answers: dict[str, Any]
    usage: Usage | None = None
    id: str | None = None
    provider: str | None = None
    request_id: str | None = None
    provider_info: dict[str, Any] = field(default_factory=dict)


__all__ = ["InternalSystemOneRequest", "InternalSystemOneResponse", "SystemOneImageChannel"]
