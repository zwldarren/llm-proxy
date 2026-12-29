"""Unified Decisions request and response models.

Decisions is OpenAI's evaluation endpoint (``POST /v1/decisions``): shared
evidence plus typed questions, one typed answer per question, with no
conversation, tools or streaming. It answers the same primitives as System One
under different names; :mod:`llm_proxy.models.decisions_bridge` bridges the two
wire formats. Raw upstream usage is preserved verbatim for a lossless echo.
"""

from dataclasses import dataclass, field
from typing import Any

from llm_proxy.models.conversation import ConversationContext
from llm_proxy.models.internal import RequestMetadata
from llm_proxy.models.params import GenerationParams
from llm_proxy.models.tools import ToolDefinition
from llm_proxy.models.types import Usage


@dataclass
class InternalDecisionRequest:
    """Protocol-agnostic Decisions request; raw JSON shapes round-trip without loss."""

    request_type: str = field(default="decisions", init=False)
    model: str
    input: Any
    questions: list[dict[str, Any]]
    # Shared-pipeline fields kept for parity with the other non-chat internal
    # requests: WebSearchStage reads ``params``/``tools`` unconditionally. They
    # carry no Decisions meaning.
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
class InternalDecisionResponse:
    model: str
    answers: list[dict[str, Any]]
    usage: Usage | None = None
    id: str | None = None
    provider: str | None = None
    request_id: str | None = None
    provider_info: dict[str, Any] = field(default_factory=dict)


__all__ = ["InternalDecisionRequest", "InternalDecisionResponse"]
