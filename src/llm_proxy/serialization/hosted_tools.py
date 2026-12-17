"""Per-provider hosted-tool dialects.

A hosted tool runs on the upstream, so the proxy only decides which wire field
 carries it and whether the upstream understands it; both are provider facts
 transcribed from their own documentation, keyed by adapter type
 (``BuildContext.provider_type``): ``CHAT_SEARCH_DIALECTS`` /
 ``CHAT_SEARCH_UNSUPPORTED`` for Chat Completions search, and the
 ``*_HOSTED_TYPES`` unions of hosted ``tools[].type`` values each family accepts
 verbatim. An upstream with no entry is an aggregator of unknown dialect and
 gets the client's declaration verbatim. Nothing here synthesizes deprecated
 upstream shapes (Kimi's ``$web_search``, OpenRouter's ``plugins``/``:online``,
 Mistral's ``web_search``).
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from llm_proxy.models.tools.anthropic_builtin import WebSearchTool as AnthropicWebSearchTool
from llm_proxy.models.tools.hosted import HostedTool
from llm_proxy.models.tools.openai_builtin import WebSearchTool, normalized_user_location
from llm_proxy.observability.logger import get_logger

logger = get_logger(__name__)

#: The hosted tool a Chat Completions dialect renders.
HostedSearch = WebSearchTool | AnthropicWebSearchTool


@dataclass(frozen=True)
class ChatSearchDialect:
    """How one Chat Completions upstream asks for server-side web search.

    Exactly one of render_tool/render_body is set (invariant checked at
    construction, so the render path never sees a half-built dialect).
    """

    render_tool: Callable[[HostedSearch], dict[str, Any]] | None = None
    render_body: Callable[[HostedSearch], dict[str, Any]] | None = None

    def __post_init__(self) -> None:
        if (self.render_tool is None) == (self.render_body is None):
            raise ValueError("ChatSearchDialect needs exactly one of render_tool / render_body")

    @property
    def is_body_level(self) -> bool:
        return self.render_body is not None


def _zai_search(engine: str) -> Callable[[HostedSearch], dict[str, Any]]:
    """Z.ai / Zhipu chat tool: ``{"type": "web_search", "web_search": {...}}``.

    ``web_search.search_engine`` is required and ``enable`` defaults to false on
    both platforms, so the proxy always emits both; the platforms disagree on
    allowed engines (z.ai: ``search_pro_jina``, BigModel: ``search_std``), hence
    the parameter. OpenAI-shaped search controls have no documented counterpart
    and are not forwarded.
    """

    def render(tool: HostedSearch) -> dict[str, Any]:
        raw = getattr(tool, "provider_options", None)
        ws: dict[str, Any] = dict(raw) if isinstance(raw, dict) else {}
        ws.setdefault("enable", True)
        ws.setdefault("search_engine", engine)
        ws.setdefault("search_result", True)
        return {
            "type": "web_search",
            "web_search": ws,
        }

    return render


def _qwen_search_body(tool: HostedSearch) -> dict[str, Any]:
    """Qwen / DashScope chat: the top-level ``enable_search`` flag.

    ``search_options`` is model-family dependent (``search_strategy: agent`` is
    rejected by the models this proxy serves; ``freshness`` and
    ``assigned_site_list`` apply only to qwen-plus/qwen-flash), so the proxy sets
    the flag and leaves strategy to the upstream default.
    """
    return {"enable_search": True}


def _openrouter_search_tool(tool: HostedSearch) -> dict[str, Any]:
    """OpenRouter server tool: ``{"type": "openrouter:web_search", "parameters": ...}``.

    The classic ``plugins: [{"id": "web"}]`` / ``:online`` pair is deprecated
    upstream in favour of this (beta) server tool, so the proxy never generates
    the plugin form. Only documented parameters are forwarded.
    """
    parameters: dict[str, Any] = {}
    search_context_size = getattr(tool, "search_context_size", None)
    if search_context_size is not None:
        parameters["search_context_size"] = search_context_size
    if tool.allowed_domains:
        parameters["allowed_domains"] = tool.allowed_domains
    if tool.blocked_domains:
        # OpenRouter spells the exclusion list ``excluded_domains``.
        parameters["excluded_domains"] = tool.blocked_domains
    user_location = normalized_user_location(tool)
    if user_location is not None:
        parameters["user_location"] = user_location
    if tool.max_uses is not None:
        parameters["max_uses"] = tool.max_uses
    entry: dict[str, Any] = {"type": "openrouter:web_search"}
    if parameters:
        entry["parameters"] = parameters
    return entry


def _nanogpt_search_body(tool: HostedSearch) -> dict[str, Any]:
    """NanoGPT chat: the body-level ``web_search`` object.

    NanoGPT runs the search itself and documents ``web_search`` as winning over
    ``web_search_options``; rendering this object therefore also removes the chat
    field (``_build_openai_params`` never emits both).
    """
    body: dict[str, Any] = {"enabled": True}
    search_context_size = getattr(tool, "search_context_size", None)
    if search_context_size is not None:
        body["search_context_size"] = search_context_size
    user_location = normalized_user_location(tool)
    if user_location is not None:
        body["user_location"] = user_location
    return {"web_search": body}


def openai_web_search_to_anthropic(tool: WebSearchTool) -> dict[str, Any]:
    """Project an OpenAI-shaped hosted ``web_search`` onto Anthropic's builtin.

    One hosted tool, two wire spellings: Responses-protocol clients declare
    ``{"type": "web_search"}``; the Anthropic Messages API spells it
    ``web_search_20250305``. OpenAI-only controls (``search_context_size``,
    ``external_web_access``, ``return_token_budget``, ``search_content_types``,
    ``image_settings``) have no Anthropic equivalent and are dropped rather than
    sent as unknown fields. The Messages-client mirror is
    :func:`anthropic_web_search_to_openai`.
    """
    tool_def: dict[str, Any] = {
        "type": "web_search_20250305",
        "name": "web_search",
    }
    if tool.max_uses is not None:
        tool_def["max_uses"] = tool.max_uses
    if tool.allowed_domains:
        tool_def["allowed_domains"] = tool.allowed_domains
    if tool.blocked_domains:
        tool_def["blocked_domains"] = tool.blocked_domains
    location = normalized_user_location(tool)
    if location is not None:
        tool_def["user_location"] = location

    dropped = [
        key
        for key in (
            "search_context_size",
            "external_web_access",
            "return_token_budget",
            "search_content_types",
            "image_settings",
        )
        if getattr(tool, key, None) is not None
    ]
    if dropped:
        logger.debug(
            f"Dropping web_search controls with no Anthropic equivalent: {', '.join(dropped)}"
        )
    return tool_def


def anthropic_web_search_to_openai(tool: AnthropicWebSearchTool) -> dict[str, Any]:
    """Project Anthropic's ``web_search_20250305`` onto OpenAI's spelling.

    Mirror of :func:`openai_web_search_to_anthropic`: a Messages-protocol client
    (Claude Code) declares ``web_search_20250305`` and the Responses wire spells
    the hosted tool ``web_search``. Domain filters move under the ``filters``
    wrapper; ``max_uses`` and ``response_inclusion`` are dropped.
    """
    ws_def: dict[str, Any] = {"type": "web_search"}
    filters: dict[str, Any] = {}
    if tool.allowed_domains:
        filters["allowed_domains"] = tool.allowed_domains
    if tool.blocked_domains:
        filters["blocked_domains"] = tool.blocked_domains
    if filters:
        ws_def["filters"] = filters
    if tool.user_location is not None:
        location = {
            key: getattr(tool.user_location, key, None)
            for key in ("city", "country", "region", "timezone")
        }
        ws_def["user_location"] = {
            "type": "approximate",
            **{key: value for key, value in location.items() if value is not None},
        }
    if tool.max_uses is not None or tool.response_inclusion is not None:
        logger.debug(
            "Dropping web_search controls with no Responses equivalent: "
            f"max_uses={tool.max_uses!r}, response_inclusion={tool.response_inclusion!r}"
        )
    return ws_def


CHAT_SEARCH_DIALECTS: frozendict[str, ChatSearchDialect] = frozendict(
    {
        # Z.ai international, including the coding-plan lane on the same host.
        "zai": ChatSearchDialect(render_tool=_zai_search("search_pro_jina")),
        "zai-coding": ChatSearchDialect(render_tool=_zai_search("search_pro_jina")),
        # BigModel / Zhipu mainland, including its coding-plan lane.
        "zhipu": ChatSearchDialect(render_tool=_zai_search("search_std")),
        "zhipu-coding": ChatSearchDialect(render_tool=_zai_search("search_std")),
        # Alibaba Cloud Model Studio; both regions share the DashScope body.
        "qwen": ChatSearchDialect(render_body=_qwen_search_body),
        "qwen-intl": ChatSearchDialect(render_body=_qwen_search_body),
        "openrouter": ChatSearchDialect(render_tool=_openrouter_search_tool),
        "nanogpt": ChatSearchDialect(render_body=_nanogpt_search_body),
    }
)

#: Chat Completions upstreams with no server-side search on that wire, and why.
#: A hosted ``web_search`` reaching one is dropped with a warning that names the
#: reason instead of being downgraded to a function tool the caller cannot run.
CHAT_SEARCH_UNSUPPORTED: frozendict[str, str] = frozendict(
    {
        "deepseek": "DeepSeek's chat wire has no web_search type, only deepseek_web_search",
        "minimax": "MiniMax exposes server tools on its Responses / Messages wires only",
        "mistral": (
            "Mistral documents web_search for the Agents / Conversations APIs only and "
            "states Chat Completions is unsupported"
        ),
        "moonshot": (
            "Kimi's chat wire only has the deprecated builtin_function $web_search — "
            "use /responses or a proxy-side search provider"
        ),
        "kimi-code": "Kimi Code has no chat-side server tool",
        "xai": "xAI serves web_search on the Responses wire; chat completions is legacy",
        "ollama": "Ollama's web search is a standalone REST API, not a chat feature",
        "chutes": "Chutes documents client-side tools only",
        "vllm": "vLLM has no server-side search",
        "sglang": "SGLang has no server-side search",
        "typesafe": "TypeSafe has no chat API",
        "opencode-zen": "OpenCode Zen proxies client-side tools only",
        "opencode-go": "OpenCode Go proxies client-side tools only",
    }
)

#: Hosted ``tools[].type`` values a Chat Completions wire accepts verbatim.
#: ``retrieval`` is Z.ai/BigModel's knowledge-base tool; ``builtin_function`` is
#: Kimi's deprecated ``$web_search`` wrapper, forwarded only when explicitly asked.
CHAT_HOSTED_TYPES: frozendict[str, frozenset[str]] = frozendict(
    {
        "zai": frozenset({"retrieval"}),
        "zai-coding": frozenset({"retrieval"}),
        "zhipu": frozenset({"retrieval"}),
        "zhipu-coding": frozenset({"retrieval"}),
        "moonshot": frozenset({"builtin_function"}),
        "kimi-code": frozenset({"builtin_function"}),
        "openrouter": frozenset({"openrouter:web_search"}),
        "deepseek": frozenset({"deepseek_web_search", "deepseek_read_url"}),
    }
)

#: Hosted ``tools[].type`` values an OpenAI Responses wire accepts verbatim.
#: ``web_extractor`` is Qwen's page extractor (requires ``web_search`` too);
#: ``x_search`` is xAI's X/Twitter corpus. xAI's Responses endpoint speaks the
#: OpenAI spellings (``file_search`` for collection search, ``code_interpreter``
#: for code execution), so those are the forwardable hosted types there. ``openai``
#: is listed with an empty set on purpose: its Responses union is closed, so an
#: unmodelled hosted type is dropped with a warning instead of being sent to an
#: API that would reject it. (OpenAI's own Responses-only tools — mcp, computer
#: use, image generation — reach the native wire through the preserved raw-tools
#: carrier, not ``HostedTool``.)
RESPONSES_HOSTED_TYPES: frozendict[str, frozenset[str]] = frozendict(
    {
        "openai": frozenset(),
        "xai": frozenset({"x_search", "image_generation", "file_search", "code_interpreter"}),
        "deepseek": frozenset({"deepseek_web_search", "deepseek_read_url"}),
        "minimax": frozenset(),
        "nanogpt": frozenset(),
        "openrouter": frozenset({"openrouter:web_search"}),
        "qwen": frozenset({"web_extractor"}),
        "qwen-intl": frozenset({"web_extractor"}),
        "zai": frozenset(),
        "zai-coding": frozenset(),
        "zhipu": frozenset(),
        "zhipu-coding": frozenset(),
    }
)

#: Gemini ``generateContent`` tool keys: bare objects mirroring the ``Tool``
#: message's own fields, not a ``type`` field; ``google_search_retrieval`` is the
#: legacy spelling of the same grounding tool. ``file_search`` cannot have an
#: empty object (it needs ``fileSearchStoreNames``) and ``mcp_server`` renders as
#: the ``mcpServers`` array with a streamable HTTP transport, not a bare object.
GEMINI_HOSTED_TYPES: frozendict[str, str] = frozendict(
    {
        "google_search": "google_search",
        "google_search_retrieval": "google_search",
        "url_context": "url_context",
        "google_maps": "google_maps",
        "code_execution": "code_execution",
        "computer_use": "computer_use",
        "file_search": "file_search",
        "mcp_server": "mcp_server",
    }
)

#: Interactions API tool ``type`` values (already a ``type`` field there).
INTERACTIONS_HOSTED_TYPES: frozendict[str, str] = frozendict(
    {
        "google_search": "google_search",
        "google_search_retrieval": "google_search",
        "url_context": "url_context",
        "google_maps": "google_maps",
        "code_execution": "code_execution",
        "computer_use": "computer_use",
        "file_search": "file_search",
        "mcp_server": "mcp_server",
    }
)


def chat_search_dialect(provider_type: str) -> ChatSearchDialect | None:
    return CHAT_SEARCH_DIALECTS.get(provider_type)


def chat_search_unsupported_reason(provider_type: str) -> str | None:
    return CHAT_SEARCH_UNSUPPORTED.get(provider_type)


def chat_hosted_type_supported(provider_type: str, tool_type: str) -> bool:
    """Whether a Chat Completions wire for ``provider_type`` accepts ``tool_type``.

    Defaults to *no*: the chat ``tools[]`` union is small and provider-specific,
    so an unknown upstream gets nothing. The Responses union is open-ended and
    defaults the other way (:func:`responses_hosted_type_supported`).
    """
    supported = CHAT_HOSTED_TYPES.get(provider_type)
    return False if supported is None else tool_type in supported


def responses_hosted_type_supported(provider_type: str, tool_type: str) -> bool:
    """Whether a Responses wire for ``provider_type`` accepts ``tool_type`` (default
    yes: the union is open-ended, unlike :func:`chat_hosted_type_supported`)."""
    supported = RESPONSES_HOSTED_TYPES.get(provider_type)
    return True if supported is None else tool_type in supported


def is_hosted_search(tool: Any) -> bool:
    """Whether ``tool`` is a typed hosted web-search declaration.

    Matches the two typed search models (OpenAI's ``WebSearchTool``, of which
    ``OpenAIWebSearchTool`` is an export alias, and Anthropic's), not the
    verbatim ``HostedTool`` carrier.
    """
    return isinstance(tool, (WebSearchTool, AnthropicWebSearchTool))


def normalize_responses_web_search_tool(tool: dict[str, Any], provider_type: str) -> dict[str, Any]:
    """Normalize a Responses ``web_search`` tool dict for provider-specific rules."""
    if tool.get("type") not in ("web_search", "web_search_preview"):
        return tool
    if provider_type not in ("xai", "moonshot"):
        return tool

    normalized = dict(tool)
    if provider_type == "xai":
        for unsupported in ("search_context_size", "external_web_access"):
            normalized.pop(unsupported, None)
        filters = normalized.get("filters")
        if isinstance(filters, dict):
            filters = dict(filters)
            if "blocked_domains" in filters:
                blocked = filters.pop("blocked_domains")
                if blocked is not None and "excluded_domains" not in filters:
                    filters["excluded_domains"] = blocked
            if filters.get("allowed_domains") and filters.get("excluded_domains"):
                logger.warning(
                    "xAI web_search rejects both allowed_domains and excluded_domains; "
                    "dropping excluded_domains"
                )
                filters.pop("excluded_domains", None)
            if filters:
                normalized["filters"] = filters
            else:
                normalized.pop("filters", None)
        return normalized

    # moonshot
    for unsupported in (
        "search_context_size",
        "external_web_access",
        "user_location",
        "return_token_budget",
        "search_content_types",
        "image_settings",
    ):
        normalized.pop(unsupported, None)
    filters = normalized.get("filters")
    if isinstance(filters, dict):
        filters = dict(filters)
        filters.pop("blocked_domains", None)
        filters.pop("excluded_domains", None)
        if filters:
            normalized["filters"] = filters
        else:
            normalized.pop("filters", None)
    return normalized


def normalize_responses_web_search_tools_in_body(
    body: dict[str, Any], provider_type: str
) -> dict[str, Any]:
    """Apply :func:`normalize_responses_web_search_tool` to ``body['tools']``."""
    tools = body.get("tools")
    if not isinstance(tools, list):
        return body
    body["tools"] = [
        normalize_responses_web_search_tool(t, provider_type) if isinstance(t, dict) else t
        for t in tools
    ]
    return body


def render_chat_native_tools(
    tools: list[Any], provider_type: str
) -> tuple[list[Any], list[dict[str, Any]], dict[str, Any]]:
    """Split a tool list into what the Chat Completions handler still converts.

    Hosted tools run upstream, so each becomes that provider's ``tools[]`` entry
    or a top-level body field; only the leftovers (functions, custom tools,
    tool_search) reach the handler. A hosted search the provider cannot run is
    dropped with a warning naming the reason: downgrading it to a ``function``
    tool hands the caller a call it cannot execute. Returns
    ``(remaining_tools, wire_entries, body_fields)``.
    """
    remaining: list[Any] = []
    entries: list[dict[str, Any]] = []
    body: dict[str, Any] = {}
    dialect = CHAT_SEARCH_DIALECTS.get(provider_type)

    for tool in tools:
        if is_hosted_search(tool):
            if dialect is None:
                reason = CHAT_SEARCH_UNSUPPORTED.get(provider_type)
                if reason is None:
                    # No dialect for this upstream (a custom ``openai-compatible``
                    # endpoint, or an empty context). Bridging to a ``web_search``
                    # function tool is the fallback, since every Chat Completions
                    # wire accepts function tools.
                    logger.debug(
                        "No native web-search dialect for provider "
                        f"{provider_type or 'unknown'!r}; bridging web_search to a "
                        "function tool"
                    )
                    remaining.append(tool)
                    continue
                logger.warning(
                    "Dropping hosted web_search for provider "
                    f"{provider_type or 'unknown'!r}: {reason}"
                )
                continue
            if dialect.render_body is not None:
                body.update(dialect.render_body(tool))
            elif dialect.render_tool is not None:
                entries.append(dialect.render_tool(tool))
            continue
        if isinstance(tool, HostedTool):
            if chat_hosted_type_supported(provider_type, tool.type):
                entries.append({"type": tool.type, **tool.params})
            else:
                logger.warning(
                    "Dropping hosted tool "
                    f"{tool.type!r} for provider {provider_type or 'unknown'!r}: not accepted "
                    "on the Chat Completions wire"
                )
            continue
        remaining.append(tool)

    return remaining, entries, body


__all__ = [
    "CHAT_HOSTED_TYPES",
    "CHAT_SEARCH_DIALECTS",
    "CHAT_SEARCH_UNSUPPORTED",
    "GEMINI_HOSTED_TYPES",
    "INTERACTIONS_HOSTED_TYPES",
    "RESPONSES_HOSTED_TYPES",
    "ChatSearchDialect",
    "HostedSearch",
    "anthropic_web_search_to_openai",
    "chat_hosted_type_supported",
    "chat_search_dialect",
    "chat_search_unsupported_reason",
    "is_hosted_search",
    "normalize_responses_web_search_tool",
    "normalize_responses_web_search_tools_in_body",
    "openai_web_search_to_anthropic",
    "render_chat_native_tools",
    "responses_hosted_type_supported",
]
