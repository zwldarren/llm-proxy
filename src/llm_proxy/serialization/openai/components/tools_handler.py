import logging
from typing import Any

from llm_proxy.models.tools import (
    AnthropicWebSearchTool,
    CustomTool,
    FunctionTool,
    OpenAIToolSearchTool,
    OpenAIWebSearchTool,
    ToolChoice,
    ToolChoiceAllowedTools,
    ToolChoiceCustom,
    ToolChoiceFunction,
    ToolChoiceHosted,
    ToolChoiceNamed,
    ToolDefinition,
    custom_tool_bridge_description,
)

logger = logging.getLogger(__name__)


def _build_function_tool(
    name: str,
    description: str,
    properties: dict[str, Any],
    required: list[str],
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


class OpenAIToolsHandler:
    def build_tools(
        self,
        tools: list[ToolDefinition],
        target_endpoint: str = "chat_completions",
        *,
        native_custom: bool = False,
    ) -> list[dict[str, Any]]:
        """Convert the internal tool list to OpenAI tools format.

        ``target_endpoint`` selects the shape: Responses targets forward
        ``custom`` tools natively; chat targets only accept ``type: "function"``
        and drop ``custom`` tools with a warning (the same treatment
        ``tool_search`` receives in the protocol converter).
        """
        result: list[dict[str, Any]] = []
        for tool in tools:
            if isinstance(tool, FunctionTool):
                func_def: dict[str, Any] = {
                    "name": tool.name,
                    "parameters": tool.parameters,
                }
                if tool.description:
                    func_def["description"] = tool.description
                if tool.strict:
                    func_def["strict"] = tool.strict
                result.append({"type": "function", "function": func_def})
            elif isinstance(tool, OpenAIToolSearchTool):
                # Convert Responses tool_search to a standard function tool for
                # chat-only providers (same pattern as web_search below).
                result.append(
                    _build_function_tool(
                        name="tool_search",
                        description=(
                            "Search for tools available to the assistant. "
                            "Use this when the user asks for a specific tool "
                            "or capability that you don't currently have."
                        ),
                        properties={
                            "query": {
                                "type": "string",
                                "description": "The search query to find relevant tools",
                            },
                            "limit": {
                                "type": "integer",
                                "description": "Maximum number of tools to return (default: 10)",
                                "default": 10,
                            },
                        },
                        required=["query"],
                    )
                )
            elif isinstance(tool, (OpenAIWebSearchTool, AnthropicWebSearchTool)):
                # Convert hosted web_search to a standard function tool for
                # chat-only providers without a native dialect (e.g. generic
                # openai-compatible). When a web search interceptor is
                # configured, WebSearchStage replaces this tool first.
                result.append(
                    _build_function_tool(
                        name="web_search",
                        description=(
                            "Search the web for current information. "
                            "Use this tool when you need up-to-date "
                            "information beyond your knowledge cutoff."
                        ),
                        properties={
                            "query": {
                                "type": "string",
                                "description": "The search query string",
                            },
                        },
                        required=["query"],
                    )
                )
            elif isinstance(tool, CustomTool):
                if target_endpoint == "responses":
                    # Responses targets carry custom tools natively (flat format).
                    tool_def: dict[str, Any] = {"type": "custom", "name": tool.name}
                    if tool.description:
                        tool_def["description"] = tool.description
                    if tool.format_type:
                        # Responses API custom tools use the flat grammar shape
                        # ({"type": "grammar", "definition": ..., "syntax": ...});
                        # the wrapped {"grammar": {...}} shape is rejected.
                        format_dict: dict[str, Any] = {"type": tool.format_type}
                        if tool.format_type == "grammar" and tool.grammar_definition:
                            format_dict["definition"] = tool.grammar_definition
                            if tool.grammar_syntax:
                                format_dict["syntax"] = tool.grammar_syntax
                        tool_def["format"] = format_dict
                    result.append(tool_def)
                elif native_custom:
                    custom_def: dict[str, Any] = {"name": tool.name}
                    if tool.description:
                        custom_def["description"] = tool.description
                    if tool.format_type:
                        if tool.format_type == "grammar":
                            custom_def["format"] = {
                                "type": "grammar",
                                "grammar": {
                                    "definition": tool.grammar_definition or "",
                                    "syntax": tool.grammar_syntax or "",
                                },
                            }
                        else:
                            custom_def["format"] = {"type": tool.format_type}
                    result.append({"type": "custom", "custom": custom_def})
                else:
                    # Chat Completions without native custom support: bridge to a
                    # function tool with a single ``content`` string parameter.
                    result.append(
                        {
                            "type": "function",
                            "function": self._custom_tool_to_function(tool),
                        }
                    )
            else:
                logger.warning(
                    "Skipping unsupported tool type for OpenAI provider: %s (%s)",
                    type(tool).__name__,
                    getattr(tool, "type", "unknown"),
                )
        return result

    def build_tool_choice(
        self,
        tool_choice: Any,
        target_endpoint: str = "chat_completions",
        *,
        native_custom: bool = False,
    ) -> Any:
        match tool_choice:
            case ToolChoice():
                # Anthropic uses "any" where OpenAI uses "required".
                return "required" if tool_choice.mode == "any" else tool_choice.mode
            case ToolChoiceFunction() | ToolChoiceNamed():
                if target_endpoint == "responses":
                    return {"type": "function", "name": tool_choice.name}
                return {"type": "function", "function": {"name": tool_choice.name}}
            case ToolChoiceCustom():
                if target_endpoint == "responses":
                    return {"type": "custom", "name": tool_choice.name}
                if native_custom:
                    return {"type": "custom", "custom": {"name": tool_choice.name}}
                # Bridged custom tools are function tools on chat; force by name.
                return {"type": "function", "function": {"name": tool_choice.name}}
            case ToolChoiceHosted():
                # Chat Completions has no hosted-tool choice, so it degrades to
                # "auto"; the Responses wire gets the client's object back.
                if target_endpoint == "responses":
                    return tool_choice.to_wire_dict()
                return "auto"
            case ToolChoiceAllowedTools():
                if target_endpoint == "responses":
                    return {
                        "type": "allowed_tools",
                        "tools": tool_choice.allowed_tools.tools,
                        "mode": tool_choice.allowed_tools.mode,
                    }
                # Chat Completions has no allowed_tools concept; the request
                # builder filters the set to the allowed subset, so the mode
                # alone is the correct tool_choice here.
                mode = tool_choice.allowed_tools.mode
                return "required" if mode == "any" else mode
            case str():
                return "required" if tool_choice == "any" else tool_choice
            case dict():
                return self._build_tool_choice_from_dict(tool_choice)
            case _:
                return tool_choice

    @staticmethod
    def _custom_tool_to_function(tool: Any) -> dict[str, Any]:
        """Convert a CustomTool (freeform/grammar) into a function-tool definition.

        Custom tools have no JSON-schema parameters, so the freeform input wraps
        as a single ``content`` string param with the grammar embedded in the
        description. Mirrors LiteLLM's ``convert_custom_tool_to_function_tool``.
        """
        description = custom_tool_bridge_description(tool)
        return {
            "name": tool.name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": (f"The {tool.name} content following the specified format"),
                    }
                },
                "required": ["content"],
            },
        }

    @staticmethod
    def _build_tool_choice_from_dict(tc: dict[str, Any]) -> Any:
        match tc.get("type"):
            case "auto" | "none" | "required":
                return tc["type"]
            case "any":
                return "required"
            case "tool":
                name = tc.get("name")
                if name:
                    return {"type": "function", "function": {"name": name}}
            case "function":
                func = tc.get("function")
                if func and isinstance(func, dict) and func.get("name"):
                    return {"type": "function", "function": {"name": func["name"]}}
                if isinstance(tc.get("name"), str) and tc["name"]:
                    return {"type": "function", "function": {"name": tc["name"]}}
            case "allowed_tools":
                return {
                    "type": "allowed_tools",
                    "allowed_tools": {
                        "mode": tc.get("mode", "auto"),
                        "tools": tc.get("tools", []),
                    },
                }
            case "custom":
                custom = tc.get("custom")
                if custom and isinstance(custom, dict) and custom.get("name"):
                    return {"type": "custom", "custom": {"name": custom["name"]}}
        return tc


__all__ = ["OpenAIToolsHandler"]
