"""Internal request/response models for LLM Proxy."""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from llm_proxy.models.content_blocks import AudioBlock, ContentBlock
from llm_proxy.models.content_blocks.extended import RefusalBlock, ThinkingBlock
from llm_proxy.models.conversation import ConversationContext, RoleName
from llm_proxy.models.params import GenerationParams
from llm_proxy.models.tools import ToolChoiceSpec, ToolDefinition
from llm_proxy.models.types import (
    ChoiceLogprobs,
    ChoiceMetadata,
    ResponseStatus,
    StreamOptions,
    Usage,
)

if TYPE_CHECKING:
    pass


@dataclass
class RequestMetadata:
    request_id: str | None = None
    user: str | None = None
    protocol_version: str | None = None
    protocol_name: str | None = None


class ConversionTier(StrEnum):
    """How a chat request's wire body was produced for the upstream.

    Stamped per attempt; observational only. The verdict comes from
    ``llm_proxy.core.conversion.plan_conversion``.
    """

    #: Verbatim forwarding of the stashed raw protocol body and native SSE stream.
    NATIVE_PASSTHROUGH = "native_passthrough"
    #: Stashed raw body reused with model/stream rewritten; top-level None stripped.
    WIRE_REUSE = "wire_reuse"
    #: Full parse to ``InternalRequest``, then provider body rebuild.
    FULL_CONVERSION = "full_conversion"


@dataclass
class InternalRequest:
    """Protocol-agnostic request: protocol serializers parse into it, provider
    adapters execute from it."""

    request_type: str = field(default="chat", init=False)
    model: str
    conversation: ConversationContext
    tools: list[ToolDefinition] | None = None
    tool_choice: ToolChoiceSpec | None = None
    params: GenerationParams = field(default_factory=GenerationParams)

    stream: bool = False
    stream_options: StreamOptions | None = None

    n: int | None = None

    metadata: RequestMetadata = field(default_factory=RequestMetadata)

    extra: dict[str, Any] = field(default_factory=dict)

    # Keys injected by parameter overrides; exempt from unknown-fields stripping.
    _override_injected_keys: set[str] = field(default_factory=set, repr=False)
    _raw_protocol_data: dict[str, Any] | None = field(default=None, repr=False)
    # Unresolvable ``item_reference`` items, recorded as (message_index, ref_id)
    # and consumed by PreviousResponseResolutionStage.
    _unresolved_item_references: list[tuple[int, str]] | None = field(default=None, repr=False)
    # OpenResponses namespace map (flat name -> [namespace, original_name]).
    # Provider serializers flatten history tool-call names to match the
    # flattened tool definitions sent upstream.
    _namespace_map: dict[str, list[str]] | None = field(default=None, repr=False)
    # Tools discovered by an OpenResponses ``tool_search_output`` item. Kept out
    # of ``tools`` because a native Responses provider handles ``tool_search``
    # server-side; ToolSearchStage appends them for every other provider.
    _discovered_tools: list[ToolDefinition] | None = field(default=None, repr=False)
    # Set once ``_discovered_tools`` has been appended or deliberately skipped.
    _discovered_tools_materialized: bool = field(default=False, repr=False)

    # The model name the client requested (pre-override, e.g. "fast"). Written
    # by ProviderSelectionStage; read via the ``echo_model`` property.
    user_facing_model: str | None = field(default=None, repr=False)

    # Raw-reuse lifecycle flags (see llm_proxy.core.conversion); written by
    # pipeline stages and read by plan_conversion's verdicts.
    # A stage mutated the parsed request post-parse (web-search interception,
    # developer->system normalization), so every raw-reuse tier must rebuild.
    native_request_disabled: bool = field(default=False, repr=False)
    # The upstream's learned role choice for system-level messages (set by a
    # role-rejection retry): ``system`` or ``developer``.
    role_override: RoleName | None = field(default=None, repr=False)
    # The conversation was materialized from the proxy's response store, so the
    # body must be rebuilt (the upstream cannot resolve proxy-local ids).
    previous_response_materialized: bool = field(default=False, repr=False)

    # Stable tenant identifier (the API key name) used to partition shared
    # in-memory caches such as reasoning restoration.
    tenant_id: str | None = field(default=None, repr=False)

    # The wire dialect the selected upstream serves this model on (e.g.
    # "chat", "responses"), resolved per attempt by
    # ``adapter.resolve_provider_wire``. ``None`` means unresolved, not "chat".
    provider_dialect: str | None = field(default=None, repr=False)

    # Conversion tier that produced the outbound body (observability only).
    conversion_tier: ConversionTier | None = field(default=None, repr=False)

    # Conversion tier that produced the upstream response (observability only);
    # stamped by the two response chokepoints.
    response_tier: ConversionTier | None = field(default=None, repr=False)

    @property
    def request_id(self) -> str | None:
        return self.metadata.request_id

    @request_id.setter
    def request_id(self, value: str | None) -> None:
        self.metadata.request_id = value

    @property
    def protocol_name(self) -> str | None:
        return self.metadata.protocol_name

    @property
    def user(self) -> str | None:
        return self.metadata.user

    @user.setter
    def user(self, value: str | None) -> None:
        self.metadata.user = value

    @property
    def echo_model(self) -> str:
        """The model name echoed to the client: the requested alias when one was
        recorded, otherwise the resolved provider model."""
        return self.user_facing_model or self.model

    @property
    def chat_web_search_options(self) -> dict[str, Any] | bool | None:
        """``params.openai.web_search_options``, the Chat Completions search signal.

        ``None`` unless the client (or an override) set it.
        """
        openai_params = self.params.openai
        return openai_params.web_search_options if openai_params is not None else None


@dataclass
class ChoiceData:
    """One complete choice of a response, keeping its upstream index."""

    index: int
    output: list[ContentBlock]
    finish_reason: str | None = None
    logprobs: ChoiceLogprobs | None = None
    annotations: list[dict[str, Any]] | None = None


@dataclass
class InternalResponse:
    """Protocol-agnostic response: adapters build it, protocol formatters render it."""

    id: str
    model: str
    output: list[ContentBlock]

    usage: Usage | None = None

    status: ResponseStatus = "completed"
    finish_reason: str | None = None

    response_time_ms: float | None = None
    request_id: str | None = None
    provider_info: dict[str, Any] = field(default_factory=dict)

    logprobs: ChoiceLogprobs | None = None

    # Provider output items with no ContentBlock equivalent (e.g. Responses
    # local_shell_call / compaction). Each entry is ``(position, item)``, where
    # position counts the converted blocks that precede it, so a formatter can
    # re-insert it where it belongs.
    raw_output: list[tuple[int, dict[str, Any]]] | None = None

    # Complete per-choice records when a response can carry several choices.
    choices: list[ChoiceData] = field(default_factory=list)

    # Legacy multi-choice carriers kept for callers that only use the first
    # two arrays; new code should prefer ``choices``.
    choices_outputs: list[list[ContentBlock]] = field(default_factory=list)
    choices_metadata: list[ChoiceMetadata] = field(default_factory=list)

    created_at: int | None = None  # Unix timestamp of response creation

    def get_thinking_content(self) -> str | None:
        for block in self.output:
            if isinstance(block, ThinkingBlock):
                return block.thinking
        return None

    def get_refusal(self) -> str | None:
        for block in self.output:
            if isinstance(block, RefusalBlock):
                return block.refusal
        return None

    def get_audio(self) -> dict[str, Any] | None:
        from dataclasses import asdict

        for block in self.output:
            if isinstance(block, AudioBlock):
                return asdict(block.source) if block.source else None
        return None
