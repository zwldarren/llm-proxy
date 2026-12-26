"""OpenAI built-in tool definitions."""

from dataclasses import dataclass, field
from typing import Any, Literal

from llm_proxy.models.tools.core import (
    ToolDefinition,
    declares_web_search_tool,
)


@dataclass(frozen=True)
class WebSearchTool(ToolDefinition):
    """Web search tool (OpenAI built-in).

    ``type`` is forwarded verbatim for dated variants (DeepSeek's
    ``web_search_2025_08_26``). ``max_uses`` is read by the Anthropic builtin and
    the OpenRouter dialect, never emitted by the Responses serializer.
    """

    name: Literal["web_search"] = "web_search"
    type: str = "web_search"
    search_context_size: Literal["low", "medium", "high"] | None = None
    allowed_domains: list[str] | None = None
    blocked_domains: list[str] | None = None
    user_location: dict[str, Any] | None = None
    external_web_access: bool | None = None
    return_token_budget: Literal["default", "unlimited"] | None = None
    search_content_types: list[str] | None = None
    image_settings: dict[str, Any] | None = None
    max_uses: int | None = None
    provider_options: dict[str, Any] | None = None


@dataclass(frozen=True)
class CodeInterpreterTool(ToolDefinition):
    name: Literal["code_interpreter"] = "code_interpreter"
    type: Literal["code_interpreter"] = "code_interpreter"


@dataclass(frozen=True)
class FileSearchTool(ToolDefinition):
    name: Literal["file_search"] = "file_search"
    type: Literal["file_search"] = "file_search"
    vector_store_ids: list[str] | None = None
    max_num_results: int | None = None
    ranking_options: dict[str, Any] | None = None


@dataclass(frozen=True)
class OpenAIToolSearchTool(ToolDefinition):
    """OpenAI Responses hosted tool-search; bridged to a function tool for Chat providers."""

    name: str = "tool_search"
    type: str = "tool_search"
    #: Extra Responses tool-search controls (``execution`` and future fields).
    params: dict[str, Any] = field(default_factory=dict)


def normalized_user_location(tool: Any) -> dict[str, Any] | None:
    """The tool's ``user_location`` in the flat object shape OpenAI, Anthropic and
    OpenRouter all document, with unset keys dropped.

    Accepts both OpenAI ``dict`` (including Chat Completions' nested
    ``{"type": "approximate", "approximate": {...}}``) and Anthropic
    ``UserLocation`` dataclasses.
    """
    raw = (
        tool.get("user_location")
        if isinstance(tool, dict)
        else getattr(tool, "user_location", None)
    )
    if raw is None:
        return None
    if isinstance(raw, dict):
        approx = raw.get("approximate") if isinstance(raw.get("approximate"), dict) else {}
        location: dict[str, Any] = {"type": raw.get("type") or "approximate"}
        for key in ("city", "country", "region", "timezone"):
            value = raw.get(key) if raw.get(key) is not None else approx.get(key)
            if value is not None:
                location[key] = value
        return location
    location = {"type": getattr(raw, "type", None) or "approximate"}
    for key in ("city", "country", "region", "timezone"):
        value = getattr(raw, key, None)
        if value is not None:
            location[key] = value
    return location


def web_search_options_requested(options: Any) -> bool:
    """Whether ``web_search_options`` asks for web search.

    The field is an object, so ``{}`` means "enable with defaults" and presence
    is the signal; ``None`` and ``False`` mean no search.
    """
    if isinstance(options, bool):
        return options
    return options is not None


def with_web_search_options(tools: list[Any] | None, options: Any) -> list[Any]:
    """Tools list carrying the hosted ``web_search`` tool that ``options`` implies.

    Wires without a ``web_search_options`` field need the hosted tool it stands
    for. A declared web-search tool wins, because a hosted declaration is explicit
    and a function tool named ``web_search`` already searches. Returns a new list.
    """
    resolved = list(tools or [])
    if not web_search_options_requested(options):
        return resolved
    if declares_web_search_tool(resolved):
        return resolved
    if isinstance(options, bool):
        return [*resolved, WebSearchTool()]
    if not isinstance(options, dict):
        return resolved
    user_location = options.get("user_location")
    return [
        *resolved,
        WebSearchTool(
            search_context_size=options.get("search_context_size"),
            user_location=user_location if isinstance(user_location, dict) else None,
        ),
    ]


__all__ = [
    "CodeInterpreterTool",
    "FileSearchTool",
    "OpenAIToolSearchTool",
    "WebSearchTool",
    "normalized_user_location",
    "web_search_options_requested",
    "with_web_search_options",
]
