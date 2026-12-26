"""Pydantic models for OpenResponses API request and response schemas."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

#: Spec ServiceTier values (shared by request params, response echo and the
#: compact endpoint so all three accept the same tier set).
type ServiceTier = Literal["auto", "default", "flex", "scale", "priority", "fast", "ultrafast"]


class InputTextContent(BaseModel):
    """Text input content."""

    type: Literal["input_text"] = "input_text"
    text: str = Field(..., description="The text input")
    # OpenAI explicit prompt-cache boundary (``{"mode": "explicit"}``).
    prompt_cache_breakpoint: dict[str, Any] | None = Field(
        None, description="Explicit prompt-cache breakpoint for this content part"
    )


class InputImageContent(BaseModel):
    """Image input content.

    Per the Responses spec one of ``image_url`` or ``file_id`` is required.
    """

    type: Literal["input_image"] = "input_image"
    image_url: str | dict[str, Any] | None = Field(
        None, description="URL or base64 data URL of the image"
    )
    file_id: str | None = Field(None, description="ID of an uploaded file containing the image")
    detail: Literal["low", "high", "auto", "original"] | None = Field(
        "auto", description="Image detail level"
    )
    prompt_cache_breakpoint: dict[str, Any] | None = Field(
        None, description="Explicit prompt-cache breakpoint for this content part"
    )


class _TypedItemGuard(BaseModel):
    """Reject a bare role-bearing message dict that would otherwise match a typed item."""

    @model_validator(mode="before")
    @classmethod
    def _reject_untyped_message_dict(cls, data: Any) -> Any:
        if isinstance(data, dict) and "role" in data and "type" not in data:
            raise ValueError("Untyped message items do not match typed non-message items")
        return data


class InputFileContent(BaseModel):
    """File input content."""

    type: Literal["input_file"] = "input_file"
    file_url: str | None = Field(None, description="URL of the file")
    file_data: str | None = Field(None, description="Base64 encoded file data")
    file_id: str | None = Field(None, description="File ID from Files API")
    filename: str | None = Field(None, description="Name of the file")
    detail: Literal["auto", "low", "high"] | None = Field(
        None, description="Rendering detail level for the file"
    )
    prompt_cache_breakpoint: dict[str, Any] | None = Field(
        None, description="Explicit prompt-cache breakpoint for this content part"
    )


class InputVideoContent(BaseModel):
    """Video input content addressed by URL."""

    type: Literal["input_video"] = "input_video"
    video_url: str = Field(..., description="URL of the video")


class InputVideoReference(BaseModel):
    """A video reference that ``video_read`` resolves, by ``file_id`` or ``video_id``."""

    type: Literal["input_video_reference"] = "input_video_reference"
    execution: Literal["server", "client"] | None = Field(
        None, description="Who inspects the video: the upstream or the caller"
    )
    file_id: str | None = Field(None, description="ID of an uploaded video file (server execution)")
    video_id: str | None = Field(None, description="Caller-owned video handle (client execution)")
    prompt_cache_breakpoint: dict[str, Any] | None = Field(
        None, description="Explicit prompt-cache breakpoint for this content part"
    )


class AudioFormatParam(BaseModel):
    """Audio ``format`` descriptor; only raw PCM needs the object form (``sample_rate``)."""

    model_config = ConfigDict(extra="allow")

    type: str | None = Field(None, description="Media type, e.g. audio/pcm")
    sample_rate: int | None = Field(None, description="Sample rate in Hz (raw PCM only)")


class InputAudioContent(BaseModel):
    """Audio input: an uploaded ``file_id`` or an inline ``audio_url`` data URL.

    ``format`` still accepts the container-name string older clients send.
    """

    type: Literal["input_audio"] = "input_audio"
    file_id: str | None = Field(None, description="ID of an uploaded audio file")
    audio_data: str | None = Field(None, description="Base64 encoded audio data")
    audio_url: str | None = Field(None, description="URL or base64 data URL of the audio")
    format: str | AudioFormatParam | None = Field(None, description="Audio format descriptor")
    prompt_cache_breakpoint: dict[str, Any] | None = Field(
        None, description="Explicit prompt-cache breakpoint for this content part"
    )


class EncryptedContentItem(BaseModel):
    """Opaque encrypted blob inside ``function_call_output.output`` (e.g. Codex reasoning)."""

    model_config = ConfigDict(extra="allow")
    type: Literal["encrypted_content"] = "encrypted_content"
    encrypted_content: str = Field(..., description="Opaque encrypted content blob")


InputContent = (
    InputTextContent
    | InputImageContent
    | InputFileContent
    | InputVideoContent
    | InputVideoReference
    | InputAudioContent
)


class UrlCitation(BaseModel):
    """URL citation annotation."""

    type: Literal["url_citation"] = "url_citation"
    url: str = Field(..., description="URL of the cited resource")
    start_index: int = Field(..., description="Start index in the text")
    end_index: int = Field(..., description="End index in the text")
    title: str = Field(..., description="Title of the cited resource")


class OutputTextContent(BaseModel):
    """Text output content."""

    type: Literal["output_text"] = "output_text"
    text: str = Field(..., description="The text content")
    annotations: list[UrlCitation] = Field(default_factory=list, description="URL citations")
    logprobs: list[LogprobsContent] | None = Field(None, description="Log probabilities")


class LogprobsToken(BaseModel):
    """Log probability for a token."""

    token: str = Field(..., description="The token")
    logprob: float = Field(..., description="Log probability")
    bytes: list[int] | None = Field(None, description="Token bytes as integer array")


class LogprobsContent(LogprobsToken):
    """Log probability content for a token position."""

    top_logprobs: list[LogprobsToken] = Field(
        default_factory=list, description="Most likely tokens and their log probabilities"
    )


class Logprobs(BaseModel):
    """Log probability information."""

    content: list[LogprobsContent] | None = Field(
        None, description="Log probability content for each token"
    )


class RefusalContent(BaseModel):
    """Refusal content from the model."""

    type: Literal["refusal"] = "refusal"
    refusal: str = Field(..., description="The refusal message")


class SummaryTextContent(BaseModel):
    """Summary text content."""

    type: Literal["summary_text"] = "summary_text"
    text: str = Field(..., description="The summary text")


class ReasoningTextContent(BaseModel):
    """Reasoning text content. Per OpenResponses spec, uses output_text type."""

    type: Literal["output_text"] = "output_text"
    text: str = Field(..., description="The reasoning text")


OutputContent = OutputTextContent | RefusalContent


class UserMessageItemParam(BaseModel):
    """User message item for request."""

    type: Literal["message"] = "message"
    role: Literal["user"] = "user"
    content: str | list[InputContent] = Field(..., description="Message content")
    id: str | None = Field(None, description="Unique item ID")


class SystemMessageItemParam(BaseModel):
    """System message item for request."""

    type: Literal["message"] = "message"
    role: Literal["system"] = "system"
    content: str | list[InputTextContent] = Field(..., description="Message content")
    id: str | None = Field(None, description="Unique item ID")


class DeveloperMessageItemParam(BaseModel):
    """Developer message item for request."""

    type: Literal["message"] = "message"
    role: Literal["developer"] = "developer"
    content: str | list[InputTextContent] = Field(..., description="Message content")
    id: str | None = Field(None, description="Unique item ID")


class AssistantMessageItemParam(BaseModel):
    """Assistant message item for request."""

    type: Literal["message"] = "message"
    role: Literal["assistant"] = "assistant"
    content: str | list[OutputTextContent | RefusalContent] = Field(
        ..., description="Message content"
    )
    id: str | None = Field(None, description="Unique item ID")
    status: str | None = Field(None, description="Item status")
    phase: str | None = Field(
        None, description="Assistant message phase (commentary or final_answer)"
    )


class FunctionCallItemParam(BaseModel):
    """Function call item for request."""

    type: Literal["function_call"] = "function_call"
    call_id: str = Field(..., description="Unique call ID")
    name: str = Field(..., description="Function name")
    arguments: str = Field(..., description="JSON-encoded arguments")
    id: str | None = Field(None, description="Unique item ID")
    namespace: str | None = Field(None, description="Tool namespace")
    status: Literal["in_progress", "completed", "incomplete"] | None = Field(
        None, description="Item status"
    )
    thought_signature: str | None = Field(
        None,
        description="Gemini thought signature for multi-turn reasoning/tool-call context",
    )


FunctionCallOutputContent = (
    InputTextContent | InputImageContent | EncryptedContentItem | dict[str, Any]
)
"""Content item within a ``function_call_output.output`` array.

A plain ``str`` output is handled separately; this alias covers the array form
where each element is a typed content item or (permissively) an arbitrary dict.
"""


class FunctionCallOutputItemParam(BaseModel):
    """Function call output item for request.

    ``output`` may be a plain string or an array of content items
    (``input_text`` / ``input_image`` / ``encrypted_content``); Codex sends the
    array form for tool results packaged as content items.
    """

    type: Literal["function_call_output"] = "function_call_output"
    call_id: str = Field(..., description="ID of the function call being responded to")
    output: str | list[FunctionCallOutputContent] = Field(
        ..., description="Function output as a plain string or an array of content items"
    )
    id: str | None = Field(None, description="Unique item ID")
    name: str | None = Field(None, description="Function name")
    namespace: str | None = Field(None, description="Tool namespace")
    status: Literal["in_progress", "completed", "incomplete"] | None = Field(
        None, description="Item status"
    )


class ReasoningItemParam(_TypedItemGuard):
    """Reasoning item for request."""

    type: Literal["reasoning"] = "reasoning"
    summary: list[SummaryTextContent] = Field(
        default_factory=list, description="Reasoning summaries"
    )
    content: Any | None = Field(None, description="Reasoning content")
    encrypted_content: str | None = Field(None, description="Encrypted reasoning content")
    id: str | None = Field(None, description="Unique item ID")


class ItemReferenceParam(BaseModel):
    """Reference to a previous item in the conversation."""

    type: Literal["item_reference"] = "item_reference"
    id: str = Field(..., description="ID of the referenced item")


class LocalShellCallItemParam(BaseModel):
    """Hosted Responses API local-shell tool call item (Codex native shell tool)."""

    type: Literal["local_shell_call"] = "local_shell_call"
    id: str | None = Field(None, description="Unique item ID")
    call_id: str | None = Field(None, description="Unique call ID")
    status: Literal["in_progress", "completed", "incomplete"] | None = Field(
        None, description="Item status"
    )
    action: dict[str, Any] = Field(
        ...,
        description="Shell action, e.g. {type: exec, command: [...], working_directory, env}",
    )


class CustomToolCallItemParam(BaseModel):
    """Custom (freeform) tool call item.

    Like ``function_call`` but carries ``input`` (a JSON string) instead of
    ``arguments``; Codex uses it for custom tools such as apply_patch.
    """

    type: Literal["custom_tool_call"] = "custom_tool_call"
    id: str | None = Field(None, description="Unique item ID")
    status: str | None = Field(None, description="Item status")
    call_id: str = Field(..., description="Unique call ID")
    name: str = Field(..., description="Tool name")
    namespace: str | None = Field(None, description="Tool namespace")
    input: str = Field(..., description="JSON-encoded tool input")


class CustomToolCallOutputItemParam(BaseModel):
    """Custom tool call output; ``output`` uses the ``function_call_output`` encoding."""

    type: Literal["custom_tool_call_output"] = "custom_tool_call_output"
    id: str | None = Field(None, description="Unique item ID")
    call_id: str = Field(..., description="ID of the tool call being responded to")
    name: str | None = Field(None, description="Tool name")
    namespace: str | None = Field(None, description="Tool namespace")
    output: str | list[FunctionCallOutputContent] = Field(
        ..., description="Tool output as a plain string or an array of content items"
    )


class LocalShellCallOutputItemParam(BaseModel):
    """Local-shell tool output item, companion to :class:`LocalShellCallItemParam`.

    Codex sends ``output`` as a JSON string carrying stdout/stderr/exit_code, or as
    an array of content items.
    """

    type: Literal["local_shell_call_output"] = "local_shell_call_output"
    id: str | None = Field(None, description="Unique item ID")
    call_id: str = Field(..., description="ID of the local_shell_call being responded to")
    output: str | list[FunctionCallOutputContent] = Field(
        ..., description="Shell output as a plain string or an array of content items"
    )


class ToolSearchCallItemParam(BaseModel):
    """Hosted tool-search call item."""

    type: Literal["tool_search_call"] = "tool_search_call"
    id: str | None = Field(None, description="Unique item ID")
    call_id: str | None = Field(None, description="Unique call ID")
    status: str | None = Field(None, description="Item status")
    execution: str = Field(..., description="Execution strategy")
    arguments: Any | None = Field(None, description="Tool search arguments")


class ToolSearchOutputItemParam(BaseModel):
    """Hosted tool-search output item (result of a tool_search_call)."""

    type: Literal["tool_search_output"] = "tool_search_output"
    id: str | None = Field(None, description="Unique item ID")
    call_id: str | None = Field(None, description="Unique call ID")
    status: str = Field(..., description="Item status")
    execution: str = Field(..., description="Execution strategy")
    tools: list[dict[str, Any]] = Field(default_factory=list, description="Discovered tools")


class WebSearchCallItemParam(BaseModel):
    """Hosted web-search call item (Codex Responses API web_search)."""

    type: Literal["web_search_call"] = "web_search_call"
    id: str | None = Field(None, description="Unique item ID")
    status: str | None = Field(None, description="Item status")
    action: dict[str, Any] | None = Field(None, description="Web search action")


class ImageGenerationCallItemParam(BaseModel):
    """Hosted image-generation call item."""

    type: Literal["image_generation_call"] = "image_generation_call"
    id: str | None = Field(None, description="Unique item ID")
    status: str = Field(..., description="Item status")
    revised_prompt: str | None = Field(None, description="Revised prompt")
    result: str = Field(..., description="Generated image result")


class AgentMessageItemParam(BaseModel):
    """Agent-to-agent message item (Codex multi-agent flows)."""

    type: Literal["agent_message"] = "agent_message"
    id: str | None = Field(None, description="Unique item ID")
    author: str = Field(..., description="Authoring agent name")
    recipient: str = Field(..., description="Recipient agent name")
    content: list[dict[str, Any]] = Field(..., description="Message content items")


class AdditionalToolsItemParam(BaseModel):
    """Additional tools item (Codex dynamic tool injection)."""

    type: Literal["additional_tools"] = "additional_tools"
    id: str | None = Field(None, description="Unique item ID")
    role: str = Field(..., description="Role")
    tools: list[dict[str, Any]] = Field(default_factory=list, description="Tool definitions")


class CompactionItemParam(BaseModel):
    """Context compaction summary item carrying encrypted reasoning content.

    Codex serializes ``type: "compaction"`` and accepts ``"compaction_summary"`` as
    a deserialization alias.
    """

    type: Literal["compaction", "compaction_summary"] = "compaction"
    id: str | None = Field(None, description="Unique item ID")
    encrypted_content: str = Field(..., description="Opaque encrypted compaction content")
    created_by: str | None = Field(
        None, description="Identifier of the actor that created the item"
    )


class CompactionTriggerItemParam(_TypedItemGuard):
    """Compaction trigger control item (not a durable response item)."""

    type: Literal["compaction_trigger"] = "compaction_trigger"


class ContextCompactionItemParam(_TypedItemGuard):
    """Context compaction item with optional encrypted content."""

    type: Literal["context_compaction"] = "context_compaction"
    id: str | None = Field(None, description="Unique item ID")
    encrypted_content: str | None = Field(None, description="Opaque encrypted content")


ItemParam = (
    UserMessageItemParam
    | SystemMessageItemParam
    | DeveloperMessageItemParam
    | AssistantMessageItemParam
    | FunctionCallItemParam
    | FunctionCallOutputItemParam
    | ReasoningItemParam
    | ItemReferenceParam
    | LocalShellCallItemParam
    | LocalShellCallOutputItemParam
    | CustomToolCallItemParam
    | CustomToolCallOutputItemParam
    | ToolSearchCallItemParam
    | ToolSearchOutputItemParam
    | WebSearchCallItemParam
    | ImageGenerationCallItemParam
    | AgentMessageItemParam
    | AdditionalToolsItemParam
    | CompactionItemParam
    | CompactionTriggerItemParam
    | ContextCompactionItemParam
    # Forward-compatible catch-all: accept unknown or future item types as raw
    # dicts so the proxy never 422s on a valid Codex item it does not model yet
    # (Codex's own ``#[serde(other)]`` variant). The parser skips them.
    | dict[str, Any]
)


class Message(BaseModel):
    """Message item in response."""

    type: Literal["message"] = "message"
    id: str = Field(..., description="Unique item ID")
    status: Literal["in_progress", "completed", "incomplete"] = Field(
        ..., description="Item status"
    )
    role: Literal["user", "assistant", "system", "developer"] = Field(
        ..., description="Message role"
    )
    content: list[OutputContent] = Field(..., description="Message content parts")
    phase: Literal["commentary", "final_answer"] | None = Field(
        None, description="Assistant message phase (commentary or final_answer)"
    )


class FunctionCall(BaseModel):
    """Function call item in response."""

    type: Literal["function_call"] = "function_call"
    id: str = Field(..., description="Unique item ID")
    call_id: str = Field(..., description="Unique call ID")
    name: str = Field(..., description="Function name")
    arguments: str = Field(..., description="JSON-encoded arguments")
    namespace: str | None = Field(None, description="Tool namespace")
    status: Literal["in_progress", "completed", "incomplete"] = Field(
        ..., description="Item status"
    )
    thought_signature: str | None = Field(
        None,
        description="Gemini thought signature for multi-turn reasoning/tool-call context",
    )


class FunctionCallOutput(BaseModel):
    """Function call output item in response."""

    type: Literal["function_call_output"] = "function_call_output"
    id: str = Field(..., description="Unique item ID")
    call_id: str = Field(..., description="ID of the function call")
    output: str | list[FunctionCallOutputContent] = Field(
        ..., description="Function output as a plain string or an array of content items"
    )
    status: Literal["in_progress", "completed", "incomplete"] = Field(
        ..., description="Item status"
    )


class ReasoningBody(BaseModel):
    """Reasoning item in response."""

    type: Literal["reasoning"] = "reasoning"
    id: str = Field(..., description="Unique item ID")
    # Per OpenResponses spec, reasoning content uses output_text type
    content: list[InputTextContent | OutputTextContent] = Field(
        default_factory=list, description="Reasoning content"
    )
    summary: list[SummaryTextContent] = Field(
        default_factory=list, description="Reasoning summaries"
    )
    encrypted_content: str | None = Field(None, description="Encrypted reasoning content")


class CompactionBody(BaseModel):
    """Compaction item in response (produced by /v1/responses/compact)."""

    type: Literal["compaction"] = "compaction"
    id: str = Field(..., description="Unique item ID")
    encrypted_content: str = Field(..., description="Encrypted content produced by compaction")
    created_by: str | None = Field(
        None, description="Identifier of the actor that created the item"
    )


ItemField = (
    Message
    | FunctionCall
    | FunctionCallOutput
    | ReasoningBody
    | CompactionBody
    # Catch-all for output items the proxy emits but does not model here
    # (custom_tool_call, web_search_call, local_shell_call, ...): without it,
    # GET /v1/responses/{id} 500s on ResponsesResponse(**stored).
    | dict[str, Any]
)


class FunctionToolParam(BaseModel):
    """Function tool definition, including Responses-only calling controls."""

    model_config = ConfigDict(extra="allow", serialize_by_alias=True)

    type: Literal["function"] = "function"
    name: str = Field(..., description="Function name")
    description: str | None = Field(None, description="Function description")
    parameters: dict[str, Any] | None = Field(None, description="JSON Schema for parameters")
    strict: bool | None = Field(None, description="Enable strict parameter validation")
    allowed_callers: list[str] | None = Field(None, description="Allowed caller scopes")
    defer_loading: bool | None = Field(None, description="Defer loading until discovered")
    async_: bool | None = Field(None, alias="async", description="Allow async results")
    output_schema: dict[str, Any] | None = Field(
        None, description="JSON Schema describing the function output"
    )


class WebSearchToolParam(BaseModel):
    """Built-in web search tool with all OpenAI Responses API parameters."""

    model_config = ConfigDict(extra="allow")

    #: ``web_search``/``web_search_preview`` are OpenAI's spellings;
    #: ``web_search_2025_08_26`` is DeepSeek's dated variant. Other dated spellings
    #: validate through ``ToolParam``'s raw-dict fallback.
    type: Literal["web_search", "web_search_preview", "web_search_2025_08_26"] = "web_search"
    search_context_size: Literal["low", "medium", "high"] | None = Field(
        None, description="Controls how much context from web search results is made available"
    )
    filters: dict[str, Any] | None = Field(
        None,
        description=(
            "Domain filtering configuration with allowed_domains and blocked_domains. "
            "Example: {'allowed_domains': ['example.com'], 'blocked_domains': ['bad.com']}"
        ),
    )
    external_web_access: bool | None = Field(
        None,
        description=(
            "Whether to fetch live content (true) or use only cached/indexed results (false)"
        ),
    )
    return_token_budget: Literal["default", "unlimited"] | None = Field(
        None,
        description=(
            "Controls how much web search result content the tool can return. "
            "'default' uses standard budget, 'unlimited' removes the cap"
        ),
    )
    search_content_types: list[Literal["text", "image"]] | None = Field(
        None,
        description=("Types of content to include in search results. Example: ['text', 'image']"),
    )
    image_settings: dict[str, Any] | None = Field(
        None,
        description=(
            "Settings for image search results. Example: {'max_results': 3, 'caption': True}"
        ),
    )
    user_location: dict[str, Any] | None = Field(
        None,
        description=(
            "Approximate user location for localized results. "
            "Example: {'type': 'approximate', 'country': 'US', 'city': 'New York'}"
        ),
    )


class CodeInterpreterToolParam(BaseModel):
    """Built-in code interpreter tool."""

    model_config = ConfigDict(extra="allow")

    type: Literal["code_interpreter"] = "code_interpreter"


class FileSearchToolParam(BaseModel):
    """Built-in file search tool."""

    model_config = ConfigDict(extra="allow")

    type: Literal["file_search"] = "file_search"


ToolParam = (
    FunctionToolParam
    | WebSearchToolParam
    | CodeInterpreterToolParam
    | FileSearchToolParam
    | dict[str, Any]
)


_MODELLED_TOOL_CHOICE_TYPES: frozenset[str] = frozenset({"function", "allowed_tools"})


class FunctionToolChoice(BaseModel):
    """Specific function tool choice."""

    type: Literal["function"] = "function"
    name: str = Field(..., min_length=1, description="Function name to call")
    namespace: str | None = Field(None, description="Tool namespace")


class TypedToolChoice(BaseModel):
    """Object-form tool choice keyed by a ``type`` discriminator.

    Covers hosted-tool choices and the remaining shapes (``mcp``, ``custom``,
    ``shell``, ``apply_patch``). One open object rather than a closed union: the
    variants differ only by discriminator and fields the proxy never reads, so a
    type the API adds later needs no proxy change (ADR-0067).
    """

    model_config = ConfigDict(extra="allow")

    type: str = Field(
        ..., min_length=1, description="Hosted-tool or typed tool-choice discriminator"
    )
    name: str | None = Field(None, description="Tool name, when the variant carries one")

    @field_validator("type")
    @classmethod
    def _reject_modelled_types(cls, v: str) -> str:
        if v in _MODELLED_TOOL_CHOICE_TYPES:
            raise ValueError(
                f"tool_choice type {v!r} must satisfy its dedicated schema "
                "(missing or invalid fields)"
            )
        return v

    @model_validator(mode="after")
    def _validate_custom_requires_name(self) -> TypedToolChoice:
        if self.type == "custom" and (not isinstance(self.name, str) or not self.name):
            raise ValueError("tool_choice type 'custom' requires a non-empty 'name'")
        return self


class AllowedToolChoice(BaseModel):
    """Allowed tools configuration."""

    type: Literal["allowed_tools"] = "allowed_tools"
    tools: list[FunctionToolChoice | TypedToolChoice] = Field(..., description="Allowed tools")
    # Optional per the request-side spec (AllowedToolsParam requires only
    # type + tools; mode defaults to "auto" server-side).
    mode: Literal["auto", "required", "none"] | None = Field(
        None, description="Tool selection mode"
    )


ToolChoiceParam = (
    Literal["auto", "required", "none"] | AllowedToolChoice | FunctionToolChoice | TypedToolChoice
)


class ReasoningParam(BaseModel):
    """Reasoning configuration. Effort is model-dependent (none … xhigh, max)."""

    model_config = ConfigDict(extra="allow")

    effort: str | None = Field(None, description="Reasoning effort level")
    mode: str | None = Field(
        None, description="Reasoning mode: standard (default) or pro (GPT-5.6)"
    )
    context: str | None = Field(None, description="Reasoning context persistence across turns")
    summary: str | None = Field(None, description="Reasoning summary style")
    generate_summary: str | None = Field(
        None,
        description=(
            "Deprecated: use `summary` instead. Legacy reasoning summary generation control"
        ),
    )


class TextResponseFormat(BaseModel):
    """Text response format."""

    type: Literal["text"] = "text"


class JsonObjectResponseFormat(BaseModel):
    """JSON object response format."""

    type: Literal["json_object"] = "json_object"


class JsonSchemaResponseFormat(BaseModel):
    """JSON schema response format; preserves the ``schema`` wire alias."""

    model_config = ConfigDict(serialize_by_alias=True)

    type: Literal["json_schema"] = "json_schema"
    name: str = Field(..., description="Schema name")
    description: str | None = Field(None, description="Schema description")
    schema_: dict[str, Any] = Field(..., alias="schema", description="JSON Schema")
    strict: bool | None = Field(None, description="Enable strict schema validation")


TextFormatParam = TextResponseFormat | JsonObjectResponseFormat | JsonSchemaResponseFormat


class StreamOptionsParam(BaseModel):
    """Stream options."""

    include_obfuscation: bool = Field(True, description="Obfuscate sensitive data in stream")


class TextParam(BaseModel):
    """Text output configuration (format + verbosity)."""

    format: TextFormatParam | None = Field(None, description="Text format configuration")
    verbosity: Literal["low", "medium", "high"] | None = Field(
        None, description="Text verbosity level"
    )


class IncompleteDetails(BaseModel):
    """Details about incomplete response."""

    reason: str = Field(..., description="Reason for incomplete response")


class InputTokensDetails(BaseModel):
    """Input token usage details."""

    cached_tokens: int = Field(..., description="Number of cached tokens")
    cache_write_tokens: int | None = Field(
        None, description="Number of tokens written to the prompt cache"
    )
    cache_write_tokens_details: dict[str, int] | None = Field(
        None,
        description=(
            "Split of the cache writes by cache lifetime; ``ttl_12h_tokens`` is the "
            "long-lifetime part, which upstreams price above a default write"
        ),
    )


class OutputTokensDetails(BaseModel):
    """Output token usage details."""

    reasoning_tokens: int = Field(..., description="Number of reasoning tokens")


class Usage(BaseModel):
    """Token usage statistics."""

    input_tokens: int = Field(..., description="Number of input tokens")
    output_tokens: int = Field(..., description="Number of output tokens")
    total_tokens: int = Field(..., description="Total tokens used")
    input_tokens_details: InputTokensDetails | None = Field(None, description="Input details")
    output_tokens_details: OutputTokensDetails | None = Field(None, description="Output details")


class Error(BaseModel):
    """Error response."""

    code: str = Field(..., description="Error code")
    message: str = Field(..., description="Error message")
    type: str | None = Field(None, description="Error type")
    param: str | None = Field(None, description="Parameter that caused error")


class BackgroundOptionsParam(BaseModel):
    """Options for background execution, mirroring OpenAI's ``background_options``.

    The ``2h``/``8h`` windows select discounted background execution upstream and
    require ``background: true`` with a non-streaming request.
    """

    model_config = ConfigDict(extra="allow")

    completion_window: Literal["soonest", "2h", "8h"] | None = Field(
        None, description="Completion window for background execution"
    )
    continuation_id: str | None = Field(
        None, description="Opaque client identifier used to prioritize related background requests"
    )


class ResponsesRequest(BaseModel):
    """Request model for OpenResponses API (/v1/responses)."""

    model_config = ConfigDict(extra="allow")

    model: str = Field(..., description="Model to use")
    input: str | list[ItemParam] = Field(..., description="Input text or array of items")

    previous_response_id: str | None = Field(
        None, description="ID of previous response to continue"
    )
    conversation: str | dict[str, Any] | None = Field(
        None,
        description=(
            "Conversation to continue (ID string or object). Server-side state the "
            "proxy cannot resolve locally; forwarded verbatim to native Responses "
            "providers and dropped when translating to Chat Completions."
        ),
    )
    prompt: dict[str, Any] | None = Field(
        None,
        description=(
            "Prompt template reference (id, version, variables). Forwarded verbatim "
            "to native Responses providers; dropped for Chat Completions providers."
        ),
    )
    background_options: BackgroundOptionsParam | None = Field(
        None,
        description=(
            "Options for background execution (completion_window, continuation_id). "
            "The proxy runs background requests itself, so completion_window is "
            "accepted and not honored: OpenAI's 2h/8h discounted windows require the "
            "upstream to hold the job, and the proxy's own background mode returns as "
            "soon as the model answers."
        ),
    )
    include: list[str] | None = Field(
        None,
        description=(
            "Additional fields to include. Kept as plain strings (not a Literal "
            "enum) so future include values added by OpenAI/Codex pass through "
            "instead of being rejected with 422 — unknown values are forwarded "
            "verbatim to native Responses providers and ignored elsewhere."
        ),
    )
    tools: list[ToolParam] | None = Field(None, description="Tools available to the model")
    tool_choice: ToolChoiceParam | None = Field(None, description="Tool choice configuration")
    metadata: dict[str, str] | None = Field(None, description="Metadata key-value pairs (max 16)")
    text: TextFormatParam | TextParam | None = Field(None, description="Text output configuration")

    @field_validator("metadata")
    @classmethod
    def _validate_metadata(cls, v: dict[str, str] | None) -> dict[str, str] | None:
        """Enforce the spec's metadata limits: 16 pairs, keys <= 64, values <= 512."""
        if v is None:
            return v
        if len(v) > 16:
            raise ValueError("metadata must contain at most 16 key-value pairs")
        for key, value in v.items():
            if len(key) > 64:
                raise ValueError("metadata keys must be at most 64 characters")
            if len(value) > 512:
                raise ValueError("metadata values must be at most 512 characters")
        return v

    temperature: float | None = Field(None, ge=0, le=2, description="Sampling temperature")
    top_p: float | None = Field(None, ge=0, le=1, description="Nucleus sampling")
    presence_penalty: float | None = Field(None, ge=-2, le=2, description="Presence penalty")
    frequency_penalty: float | None = Field(None, ge=-2, le=2, description="Frequency penalty")
    parallel_tool_calls: bool | None = Field(None, description="Allow parallel tool calls")
    stream: bool = Field(False, description="Enable streaming")
    stream_options: StreamOptionsParam | None = Field(None, description="Stream options")
    background: bool | None = Field(None, description="Run in background")
    max_output_tokens: int | None = Field(None, ge=1, description="Maximum output tokens")
    max_tool_calls: int | None = Field(None, ge=1, description="Maximum tool calls")
    reasoning: ReasoningParam | None = Field(None, description="Reasoning configuration")
    safety_identifier: str | None = Field(None, description="Safety monitoring identifier")
    prompt_cache_key: str | None = Field(None, description="Prompt cache key")
    truncation: Literal["auto", "disabled"] | None = Field(None, description="Truncation mode")
    instructions: str | None = Field(None, description="Additional instructions")
    store: bool | None = Field(None, description="Store response")
    service_tier: ServiceTier | None = Field(None, description="Service tier")
    top_logprobs: int | None = Field(None, ge=0, le=20, description="Number of top logprobs")


class ResponsesResponse(BaseModel):
    """Response model for OpenResponses API."""

    model_config = ConfigDict(extra="allow")

    id: str = Field(..., description="Unique response ID")
    object: Literal["response"] = "response"
    created_at: int = Field(..., description="Unix timestamp of creation")
    status: Literal["queued", "in_progress", "completed", "failed", "incomplete", "cancelled"] = (
        Field(..., description="Response status")
    )
    model: str = Field(..., description="Model used")

    completed_at: int | None = Field(None, description="Unix timestamp of completion")
    incomplete_details: IncompleteDetails | None = Field(None, description="Incomplete details")
    output: list[ItemField] = Field(default_factory=list, description="Output items")
    error: Error | None = Field(None, description="Error if failed")
    tools: list[ToolParam] | None = Field(None, description="Tools used")
    tool_choice: ToolChoiceParam | None = Field(None, description="Tool choice used")
    truncation: Literal["auto", "disabled"] | None = Field(None, description="Truncation mode")
    parallel_tool_calls: bool | None = Field(None, description="Parallel tool calls allowed")
    text: TextFormatParam | TextParam | None = Field(None, description="Text format used")
    top_p: float | None = Field(None, description="Top-p used")
    presence_penalty: float | None = Field(None, description="Presence penalty used")
    frequency_penalty: float | None = Field(None, description="Frequency penalty used")
    top_logprobs: int | None = Field(None, description="Top logprobs used")
    temperature: float | None = Field(None, description="Temperature used")
    reasoning: ReasoningParam | None = Field(None, description="Reasoning config used")
    usage: Usage | None = Field(None, description="Token usage")
    logprobs: Logprobs | None = Field(None, description="Log probabilities")
    max_output_tokens: int | None = Field(None, description="Max output tokens")
    max_tool_calls: int | None = Field(None, description="Max tool calls")
    store: bool | None = Field(None, description="Store response")
    background: bool | None = Field(None, description="Background mode")
    service_tier: ServiceTier | None = Field(None, description="Service tier used")
    metadata: dict[str, str] | None = Field(None, description="Metadata")
    safety_identifier: str | None = Field(None, description="Safety identifier")
    prompt_cache_key: str | None = Field(None, description="Cache key")
    previous_response_id: str | None = Field(None, description="Previous response ID")
    instructions: str | None = Field(None, description="Instructions used")


class InputTokensRequest(BaseModel):
    """Request model for ``/v1/responses/input_tokens``: the fields that change the prompt size.

    Sampling, streaming and storage settings do not affect the count.
    """

    model_config = ConfigDict(extra="allow")

    model: str = Field(..., description="Model the estimate is for")
    input: str | list[Any] = Field(..., description="Input text or array of items")
    instructions: str | None = Field(None, description="System instructions")
    tools: list[dict[str, Any]] | None = Field(None, description="Tool list")
    tool_choice: ToolChoiceParam | None = Field(None, description="Tool selection strategy")
    text: dict[str, Any] | None = Field(None, description="Output format control")
    reasoning: dict[str, Any] | None = Field(None, description="Reasoning control")


class InputTokensResponse(BaseModel):
    """Response model for the input-token estimate (/v1/responses/input_tokens)."""

    object: Literal["response.input_tokens"] = Field(
        default="response.input_tokens", description="Object type"
    )
    input_tokens: int = Field(..., description="Estimated input token count")


__all__ = [
    "ServiceTier",
    "InputTextContent",
    "InputImageContent",
    "InputFileContent",
    "InputVideoContent",
    "InputVideoReference",
    "AudioFormatParam",
    "InputAudioContent",
    "EncryptedContentItem",
    "InputContent",
    "UrlCitation",
    "OutputTextContent",
    "RefusalContent",
    "SummaryTextContent",
    "ReasoningTextContent",
    "OutputContent",
    "UserMessageItemParam",
    "SystemMessageItemParam",
    "DeveloperMessageItemParam",
    "AssistantMessageItemParam",
    "FunctionCallItemParam",
    "FunctionCallOutputItemParam",
    "ReasoningItemParam",
    "ItemReferenceParam",
    "LocalShellCallItemParam",
    "LocalShellCallOutputItemParam",
    "CustomToolCallItemParam",
    "CustomToolCallOutputItemParam",
    "ToolSearchCallItemParam",
    "ToolSearchOutputItemParam",
    "WebSearchCallItemParam",
    "ImageGenerationCallItemParam",
    "AgentMessageItemParam",
    "AdditionalToolsItemParam",
    "CompactionItemParam",
    "CompactionTriggerItemParam",
    "ContextCompactionItemParam",
    "ItemParam",
    "Message",
    "FunctionCall",
    "FunctionCallOutput",
    "ReasoningBody",
    "ItemField",
    "FunctionToolParam",
    "FunctionToolChoice",
    "AllowedToolChoice",
    "TypedToolChoice",
    "ToolChoiceParam",
    "ReasoningParam",
    "TextResponseFormat",
    "JsonObjectResponseFormat",
    "JsonSchemaResponseFormat",
    "TextFormatParam",
    "TextParam",
    "CompactionBody",
    "StreamOptionsParam",
    "IncompleteDetails",
    "InputTokensDetails",
    "OutputTokensDetails",
    "Usage",
    "LogprobsToken",
    "LogprobsContent",
    "Logprobs",
    "Error",
    "BackgroundOptionsParam",
    "ResponsesRequest",
    "ResponsesResponse",
    "InputTokensRequest",
    "InputTokensResponse",
]
