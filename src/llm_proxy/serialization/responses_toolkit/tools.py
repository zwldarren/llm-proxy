"""Wire-shape-agnostic reading/writing of OpenAI tool definitions.

Definitions arrive in a Responses flat shape (controls at top level) and a Chat
Completions nested shape (definition under ``function``/``custom``); both are
read so the programmatic / async / tool-search controls survive the hop to a
native OpenAI upstream instead of being silently dropped. The controls exist on
both official ``FunctionTool`` and ``CustomToolParam`` schemas; ``output_schema``
only on ``FunctionTool``.
"""

from typing import Any

from llm_proxy.models.tools.core import CustomTool, FunctionTool


def read_tool_controls(tool: dict[str, Any]) -> dict[str, Any]:
    """Shared function/custom tool controls, as kwargs for a ``FunctionTool`` /
    ``CustomTool`` constructor."""
    return {
        "allowed_callers": tool.get("allowed_callers"),
        "defer_loading": tool.get("defer_loading"),
        "async_": tool.get("async"),
    }


def write_tool_controls(tool_def: dict[str, Any], tool: FunctionTool | CustomTool) -> None:
    """Emit the shared tool controls onto a provider tool dict.

    Inverse of ``read_tool_controls``: only controls the client set are written,
    so an absent ``async`` never reaches the upstream as a null field. Only the
    native Responses API understands these; emitting them is what keeps
    programmatic/async/tool-search calling working through the proxy.
    """
    if tool.allowed_callers:
        tool_def["allowed_callers"] = tool.allowed_callers
    if tool.defer_loading is not None:
        tool_def["defer_loading"] = tool.defer_loading
    if tool.async_ is not None:
        tool_def["async"] = tool.async_


def parse_function_tool(tool: dict[str, Any]) -> FunctionTool:
    """Parse a function tool dict from the Responses or Chat Completions shape.

    ``strict`` preserves an explicit ``null`` on the Responses shape, falls back
    to the nested chat value, and defaults to ``False``; ``output_schema`` is
    Responses-only, so only the top level is read.
    """
    src = tool.get("function", tool)
    # Responses puts ``strict`` top-level; Chat nests it under ``function``;
    # an explicit ``strict: null`` is preserved rather than defaulted away.
    strict_key_present = "strict" in tool or (isinstance(src, dict) and "strict" in src)
    strict = tool["strict"] if "strict" in tool else src.get("strict", False)
    return FunctionTool(
        name=src.get("name", ""),
        description=src.get("description"),
        parameters=src.get("parameters", {"type": "object"}),
        strict=strict,
        strict_provided=strict_key_present,
        output_schema=tool.get("output_schema"),
        **read_tool_controls(tool),
    )
