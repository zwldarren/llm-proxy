"""Convert raw Responses API tool dicts into protocol-neutral ``ToolDefinition`` objects."""

import logging
from dataclasses import replace
from typing import Any

from llm_proxy.models.tools.core import CustomTool, ToolDefinition, is_web_search_tool_type
from llm_proxy.models.tools.hosted import (
    DEPRECATED_HOSTED_TOOL_TYPES,
    HostedTool,
    is_provider_hosted_tool_type,
)
from llm_proxy.models.tools.openai_builtin import OpenAIToolSearchTool, WebSearchTool
from llm_proxy.serialization.responses_toolkit.namespace import NamespaceMapping
from llm_proxy.serialization.responses_toolkit.tools import (
    parse_function_tool as _parse_tool,
)
from llm_proxy.serialization.responses_toolkit.tools import read_tool_controls

logger = logging.getLogger(__name__)


def _build_web_search_tool(tool_dict: dict[str, Any]) -> WebSearchTool:
    """Build a WebSearchTool from a web_search or web_search_preview tool dict."""
    tool_type = tool_dict.get("type", "web_search")
    loc = tool_dict.get("user_location")
    approx = (
        loc.get("approximate")
        if isinstance(loc, dict) and isinstance(loc.get("approximate"), dict)
        else {}
    )
    user_loc = (
        {
            "type": loc.get("type", "approximate"),
            **{
                k: loc.get(k) if loc.get(k) is not None else approx.get(k)
                for k in ("city", "country", "region", "timezone")
            },
        }
        if isinstance(loc, dict)
        else None
    )
    allowed_domains = tool_dict.get("allowed_domains")
    blocked_domains = tool_dict.get("blocked_domains")
    filters = tool_dict.get("filters")
    if isinstance(filters, dict):
        if allowed_domains is None:
            allowed_domains = filters.get("allowed_domains")
        if blocked_domains is None:
            blocked_domains = filters.get("blocked_domains")
        if blocked_domains is None:
            blocked_domains = filters.get("excluded_domains")
    raw_ws = tool_dict.get("web_search")

    return WebSearchTool(
        name="web_search",
        type=tool_type,
        user_location=user_loc,
        allowed_domains=allowed_domains,
        blocked_domains=blocked_domains,
        search_context_size=tool_dict.get("search_context_size"),
        external_web_access=tool_dict.get("external_web_access"),
        return_token_budget=tool_dict.get("return_token_budget"),
        search_content_types=tool_dict.get("search_content_types"),
        image_settings=tool_dict.get("image_settings"),
        max_uses=tool_dict.get("max_uses"),
        provider_options=dict(raw_ws) if isinstance(raw_ws, dict) else None,
    )


def _build_custom_tool(tool_dict: dict[str, Any]) -> CustomTool:
    name = tool_dict.get("name", "")
    description = tool_dict.get("description")
    format_info = tool_dict.get("format", {}) or {}
    is_grammar = format_info.get("type") == "grammar"
    # Accept both the flat shape ({"type": "grammar", "definition": ...}) and the
    # legacy wrapped one ({"type": "grammar", "grammar": {...}}).
    grammar_info = format_info.get("grammar") or format_info if is_grammar else {}
    return CustomTool(
        name=name,
        description=description,
        format_type=format_info.get("type"),
        grammar_definition=grammar_info.get("definition") if is_grammar else None,
        grammar_syntax=grammar_info.get("syntax") if is_grammar else None,
        **read_tool_controls(tool_dict),
    )


# Built-in Responses tool types with no protocol-neutral ToolDefinition. They are
# preserved verbatim in ``InternalRequest.extra`` so a native Responses provider can
# forward them; other providers drop them with an explicit warning.
_RESPONSES_BUILTIN_PASSTHROUGH_TYPES: frozenset[str] = frozenset(
    {"file_search", "code_interpreter"}
)


def convert_responses_tools(
    raw_tools: list[dict[str, Any]],
) -> tuple[list[ToolDefinition], NamespaceMapping | None, list[dict[str, Any]]]:
    """Convert raw Responses tool dicts into definitions, a namespace map and leftovers.

    ``namespace`` children are flattened into the ``NamespaceMapping``. Types with no
    protocol-neutral equivalent (``file_search``, ``code_interpreter``, ``computer_use``,
    ``mcp``, future built-ins) stay verbatim in the preserved list so a native Responses
    provider can forward them."""
    tools: list[ToolDefinition] = []
    namespace_mapping: NamespaceMapping | None = None
    preserved_tools: list[dict[str, Any]] = []

    for tool in raw_tools:
        tool_dict = tool if isinstance(tool, dict) else {}
        tool_type = tool_dict.get("type")

        if tool_type in _RESPONSES_BUILTIN_PASSTHROUGH_TYPES:
            # Valid Responses built-ins without a protocol-neutral definition:
            # preserve the raw dict for a native provider, which non-native ones
            # drop with their own warning.
            logger.debug(
                "Preserving Responses built-in tool %r in extra for native "
                "provider forwarding; non-Responses providers will drop it.",
                tool_type,
            )
            preserved_tools.append(tool_dict)
            continue
        elif is_web_search_tool_type(tool_type):
            tools.append(_build_web_search_tool(tool_dict))
        elif tool_type == "function":
            tools.append(_parse_tool(tool_dict))
        elif tool_type == "custom":
            tools.append(_build_custom_tool(tool_dict))
        elif tool_type == "tool_search":
            params = {
                key: value
                for key, value in tool_dict.items()
                if key not in ("type", "name") and value is not None
            }
            tools.append(
                OpenAIToolSearchTool(name="tool_search", type="tool_search", params=params)
            )
        elif tool_type == "namespace":
            ns_name = tool_dict.get("name", "")
            child_tools = tool_dict.get("tools") or []
            if not ns_name:
                logger.warning("Skipping namespace tool with missing or empty 'name'")
                continue
            if not child_tools:
                logger.warning("Skipping namespace %r with empty 'tools' list", ns_name)
                continue
            if namespace_mapping is None:
                namespace_mapping = NamespaceMapping()
            for child in child_tools:
                child_dict = child if isinstance(child, dict) else {}
                child_type = child_dict.get("type")
                if child_type == "function":
                    fn = _parse_tool(child_dict)
                    if not fn.name:
                        logger.warning(
                            "Skipping unnamed function tool inside namespace %r",
                            ns_name,
                        )
                        continue
                    flat_name = namespace_mapping.flatten(ns_name, fn.name)
                    tools.append(replace(fn, name=flat_name))
                elif child_type == "custom":
                    custom_tool = _build_custom_tool(child_dict)
                    if not custom_tool.name:
                        logger.warning(
                            "Skipping unnamed custom tool inside namespace %r",
                            ns_name,
                        )
                        continue
                    flat_name = namespace_mapping.flatten(ns_name, custom_tool.name)
                    tools.append(replace(custom_tool, name=flat_name))
                elif child_type in ("tool_search",) or is_web_search_tool_type(child_type):
                    logger.warning(
                        "Skipping namespace %r child tool of built-in type %r: "
                        "built-in tools cannot be namespaced.",
                        ns_name,
                        child_type,
                    )
                else:
                    logger.warning(
                        "Skipping namespace %r child tool of unsupported type %r",
                        ns_name,
                        child_type,
                    )
        else:
            # Provider-hosted tools (google_search, x_search, web_extractor, ...)
            # run upstream, so ``HostedTool`` lets the provider dialect decide
            # (``serialization.hosted_tools``) instead of the raw-dict carrier.
            if is_provider_hosted_tool_type(tool_type):
                if (reason := DEPRECATED_HOSTED_TOOL_TYPES.get(str(tool_type))) is not None:
                    logger.warning("Tool type %r is deprecated upstream: %s", tool_type, reason)
                tools.append(HostedTool.from_wire(tool_dict))
                continue
            # Unknown or Responses-only type (computer_use, mcp, future built-ins):
            # keep the raw definition for a native provider, warn that others drop it.
            logger.warning(
                "Preserving Responses API tool of type %r in extra; it has no "
                "Chat Completions equivalent and non-OpenAI providers will drop it.",
                tool_type,
            )
            preserved_tools.append(tool_dict)

    return tools, namespace_mapping, preserved_tools
