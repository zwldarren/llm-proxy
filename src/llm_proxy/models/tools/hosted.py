"""Provider-hosted tools that have no protocol-agnostic equivalent.

OpenAI's ``web_search``/``file_search`` and Anthropic's ``web_search_20250305``
family have typed models; the rest (``google_search``, ``x_search``,
``web_extractor``, ...) are carried by ``HostedTool`` with their wire fields
verbatim. Per-``type`` emit-or-drop tables live in
``llm_proxy.serialization.hosted_tools``.
"""

from dataclasses import dataclass, field
from typing import Any

from llm_proxy.models.tools.core import ToolDefinition

#: Hosted-tool types a client may declare that an upstream executes, excluding
#: the typed ``web_search`` family, ``file_search`` and ``code_interpreter``.
#: ``builtin_function`` is Kimi's wrapper for ``$web_search``.
PROVIDER_HOSTED_TOOL_TYPES: frozenset[str] = frozenset(
    {
        "google_search",
        "google_search_retrieval",
        "url_context",
        "google_maps",
        "mcp_server",
        "x_search",
        "web_extractor",
        "retrieval",
        "builtin_function",
        "deepseek_web_search",
        "deepseek_read_url",
        "openrouter:web_search",
    }
)

#: Hosted types the upstream has deprecated or never executes on a chat wire.
#: Forwarding still happens; the log records why the proxy does not generate them.
DEPRECATED_HOSTED_TOOL_TYPES: frozendict[str, str] = frozendict(
    {
        "builtin_function": (
            "Kimi's $web_search built-in function is deprecated upstream "
            "(retires 2026-10-20); prefer the Responses web_search tool"
        ),
    }
)


@dataclass(frozen=True)
class HostedTool(ToolDefinition):
    """A provider-hosted tool carried verbatim.

    ``name`` mirrors ``type`` because the response side needs a name even for
    types that have none on the wire (``x_search``); ``params`` holds the rest.
    """

    name: str = ""
    type: str = ""
    params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_wire(cls, wire: dict[str, Any]) -> HostedTool:
        """Carry a raw ``tools[]`` entry verbatim: ``type`` lifted, the rest kept.

        The one home of that rule, so intakes never drift on coercing a
        non-string ``type``.
        """
        tool_type = wire.get("type")
        tool_type = tool_type if isinstance(tool_type, str) else str(tool_type)
        return cls(
            name=tool_type,
            type=tool_type,
            params={k: v for k, v in wire.items() if k != "type"},
        )


def is_provider_hosted_tool_type(tool_type: Any) -> bool:
    """Whether ``tool_type`` names a provider-hosted tool ``HostedTool`` carries."""
    return isinstance(tool_type, str) and tool_type in PROVIDER_HOSTED_TOOL_TYPES


__all__ = [
    "DEPRECATED_HOSTED_TOOL_TYPES",
    "PROVIDER_HOSTED_TOOL_TYPES",
    "HostedTool",
    "is_provider_hosted_tool_type",
]
