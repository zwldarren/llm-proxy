"""Universal tool definition types for unified protocol format."""

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class ToolDefinition:
    """Base class for all tool definitions.

    Frozen because a definition is parsed once and only read afterwards; the
    frozen value is also what lets a built-in subclass narrow ``name`` to the
    exact wire spellings the upstream accepts.
    """

    name: str


@dataclass(frozen=True)
class FunctionTool(ToolDefinition):
    parameters: dict[str, Any] = field(default_factory=dict)
    description: str | None = None
    strict: bool = False
    allowed_callers: list[str] | None = None
    defer_loading: bool | None = None
    eager_input_streaming: bool | None = None
    input_examples: list[dict[str, Any]] | None = None
    # Responses API ``async`` field (bare name reserved in Python): the output may
    # be returned later, out of band, instead of on the next turn.
    async_: bool | None = None
    # JSON schema describing the JSON value encoded in this function's string
    # output (Responses API only).
    output_schema: dict[str, Any] | None = None
    # Anthropic prompt-cache breakpoint on the tool definition; dict passthrough.
    cache_control: dict[str, Any] | None = None


@dataclass(frozen=True)
class CustomTool(ToolDefinition):
    description: str | None = None
    format_type: str | None = None
    grammar_definition: str | None = None
    grammar_syntax: str | None = None
    allowed_callers: list[str] | None = None
    defer_loading: bool | None = None
    async_: bool | None = None


def custom_tool_bridge_description(tool: CustomTool) -> str:
    """Description to use when bridging a ``CustomTool`` to a function tool.

    The grammar must travel in the description, or models that cannot enforce
    grammars lose the expected output format (Codex's ``apply_patch``/``exec``
    rely on it). Single owner of that encoding for every bridge.
    """
    description = tool.description or ""
    if tool.format_type == "grammar" and tool.grammar_definition:
        syntax = tool.grammar_syntax or ""
        description += f"\n\nFormat:\n```{syntax}\n{tool.grammar_definition}\n```"
    return description


@dataclass
class ToolChoice:
    mode: Literal["auto", "none", "required", "any"]
    name: str | None = None
    disable_parallel_tool_use: bool | None = None


@dataclass
class ToolChoiceNamed:
    """Anthropic ``type: "tool"`` choice, naming a specific tool."""

    type: Literal["tool"] = "tool"
    name: str | None = None
    disable_parallel_tool_use: bool | None = None


@dataclass
class ToolChoiceFunction:
    name: str
    type: Literal["function"] = "function"


@dataclass
class ToolChoiceCustom:
    name: str
    type: Literal["custom"] = "custom"


@dataclass
class ToolChoiceHosted:
    """A provider-hosted tool (``web_search_preview``, ``mcp``, ...) by its wire type.

    Covers any typed object form, including types the API adds later. Variant
    keys stay in ``params`` so a native Responses upstream receives the client's
    object unchanged; other providers degrade the choice to ``auto``.
    """

    type: str
    name: str | None = None
    params: dict[str, Any] = field(default_factory=dict)

    def to_wire_dict(self) -> dict[str, Any]:
        """Reconstruct the client's Responses-wire tool_choice dict."""
        result: dict[str, Any] = {"type": self.type, **self.params}
        if self.name is not None:
            result["name"] = self.name
        return result


@dataclass
class AllowedToolsConfig:
    mode: Literal["auto", "required"]
    tools: list[dict[str, Any]]


@dataclass
class ToolChoiceAllowedTools:
    allowed_tools: AllowedToolsConfig
    type: Literal["allowed_tools"] = "allowed_tools"


ToolChoiceSpec = (
    ToolChoice
    | ToolChoiceFunction
    | ToolChoiceCustom
    | ToolChoiceHosted
    | ToolChoiceAllowedTools
    | ToolChoiceNamed
    | str
)


def is_web_search_tool_name(name: str | None) -> bool:
    """Check if a name refers to web search, ignoring case and separators."""
    return isinstance(name, str) and name.lower().replace("_", "").replace("-", "") == "websearch"


def is_web_search_tool_type(tool_type: Any) -> bool:
    """Check if a wire ``tools[].type`` names the hosted web-search tool.

    Matches on the ``web_search`` prefix, covering Anthropic's dated family,
    OpenAI's ``web_search_preview`` and provider variants (DeepSeek).
    """
    return isinstance(tool_type, str) and tool_type.startswith("web_search")


def declares_web_search_tool(tools: Any) -> bool:
    """Whether ``tools`` already declares a web-search tool.

    Covers hosted families and a plain function tool named ``web_search``; a
    serializer must not add a second search tool.
    """
    for tool in tools or ():
        if isinstance(tool, dict):
            if is_web_search_tool_type(tool.get("type")):
                return True
            function = tool.get("function")
            name = (
                tool.get("name")
                if tool.get("name")
                else function.get("name")
                if isinstance(function, dict)
                else None
            )
        else:
            name = getattr(tool, "name", None)
        if is_web_search_tool_name(str(name or "")):
            return True
    return False
