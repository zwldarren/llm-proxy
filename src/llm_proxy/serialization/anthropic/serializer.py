"""Anthropic provider serializer, registered as ``"anthropic"``.

Content-block conversion is shared with the protocol side through
``AnthropicContentMixin``.
"""

import copy
import logging
import re
from typing import Any

import orjson

from llm_proxy.core.exceptions import ValidationError
from llm_proxy.core.thinking import convert_to_anthropic, resolve_thinking
from llm_proxy.core.utils import generate_response_id, server_tool_id
from llm_proxy.models import (
    AudioBlock,
    CustomToolUseBlock,
    DocumentBlock,
    ImageBlock,
    InternalRequest,
    InternalResponse,
    RedactedThinkingBlock,
    RefusalBlock,
    ServerToolUseBlock,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from llm_proxy.models.content_blocks.anthropic_builtin import (
    BashCodeExecutionToolResultBlock,
    CodeExecutionToolResultBlock,
    ContainerUploadBlock,
    MidConversationSystemBlock,
    SearchResultBlock,
    TextEditorCodeExecutionToolResultBlock,
    ToolReferenceBlock,
    ToolSearchToolResultBlock,
    WebFetchToolResultBlock,
    WebSearchResultContentBlock,
    WebSearchToolResultBlock,
)
from llm_proxy.models.finish_reasons import map_finish_reason
from llm_proxy.models.tools import (
    BashTool,
    CodeExecutionTool,
    CustomTool,
    FunctionTool,
    HostedTool,
    MemoryTool,
    OpenAIToolSearchTool,
    OpenAIWebSearchTool,
    TextEditorTool,
    ToolChoice,
    ToolChoiceAllowedTools,
    ToolChoiceCustom,
    ToolChoiceFunction,
    ToolChoiceHosted,
    ToolChoiceNamed,
    ToolSearchTool,
    UserLocation,
    WebFetchTool,
    WebSearchTool,
    declares_web_search_tool,
    filter_tools_for_allowed_choice,
)
from llm_proxy.models.tools.openai_builtin import web_search_options_requested
from llm_proxy.models.types import Usage
from llm_proxy.serialization.anthropic import (
    ANTHROPIC_USAGE_EXTENSION_KEYS,
    AnthropicContentMixin,
)
from llm_proxy.serialization.anthropic.streaming_converter import AnthropicChunkConverter
from llm_proxy.serialization.context import BuildContext
from llm_proxy.serialization.hosted_tools import openai_web_search_to_anthropic
from llm_proxy.serialization.providers.base import ProviderSerializer
from llm_proxy.serialization.providers.registry import register_provider_serializer
from llm_proxy.serialization.usage import parse_usage as parse_wire_usage

_TOOL_CHOICE_MODE_TO_ANTHROPIC: frozendict[str, str] = frozendict(
    {
        "auto": "auto",
        "none": "none",
        "required": "any",
        "any": "any",
    }
)

logger = logging.getLogger(__name__)

# OpenAI ``service_tier`` values mapped to Anthropic ``service_tier``.
# Anthropic Messages API only accepts ``"auto"`` or ``"standard_only"``.
_OPENAI_SERVICE_TIER_TO_ANTHROPIC: frozendict[str, str] = frozendict(
    {
        "auto": "auto",
        "scale": "auto",
        "default": "standard_only",
        "flex": "standard_only",
        "priority": "auto",
    }
)

#: The Anthropic protocol also accepts the tier names an Anthropic-compatible
#: upstream (MiniMax) documents. ``standard`` means "no priority tier" and
#: ``priority`` means "priority allowed", i.e. ``standard_only`` and ``auto``.
_ANTHROPIC_REQUEST_SERVICE_TIER: frozendict[str, str] = frozendict(
    {
        "auto": "auto",
        "standard_only": "standard_only",
        "standard": "standard_only",
        "priority": "auto",
    }
)

# Extra keys that must not leak into the request body: internal bookkeeping
# (``_system_blocks``) consumed elsewhere, and cross-protocol OpenAI/Responses
# fields that are handled explicitly or deliberately dropped.
_NON_ANTHROPIC_EXTRA_KEYS: frozenset[str] = frozenset(
    {
        "_system_blocks",
        "reasoning",
        "previous_response_id",
        "truncation",
        "include",
        "background",
        "background_options",
        "max_tool_calls",
        "disable_parallel_tool_use",
        "parallel_tool_calls",
        "thought_signature",
        "metadata",
        "service_tier",
        "user",
        "responses_tools",
        "text",
        "responses_raw_fields",
    }
)


def _map_openai_service_tier(value: str) -> str | None:
    """Map an OpenAI ``service_tier`` onto the Anthropic vocabulary, or ``None``
    with a warning when the value has no equivalent.
    """
    mapped = _OPENAI_SERVICE_TIER_TO_ANTHROPIC.get(value)
    if mapped is None:
        logger.warning(
            "Dropping unsupported OpenAI service_tier value %r for Anthropic provider",
            value,
        )
    return mapped


def _normalize_input_schema(parameters: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize a function tool's parameters schema for Anthropic.

    ``input_schema.type`` must be ``"object"``; Responses tools may carry
    ``parameters: null`` or ``{"type": null}``, which endpoints reject with a 400.
    """
    schema = (
        dict(parameters) if isinstance(parameters, dict) else {"type": "object", "properties": {}}
    )
    if schema.get("type") != "object":
        schema["type"] = "object"
    return schema


def _set_temperature_and_top_p(body: dict[str, Any], params: Any) -> None:
    if params.temperature is not None:
        body["temperature"] = params.temperature
    if params.top_p is not None:
        body["top_p"] = params.top_p


def _custom_tool_definition_json(tool: CustomTool) -> str:
    """Serialize a CustomTool back to its Responses-style definition dict.

    Embedded in the bridged function-tool description, with sorted keys for
    stable output across requests.
    """
    definition: dict[str, Any] = {"type": "custom", "name": tool.name}
    if tool.description:
        definition["description"] = tool.description
    if tool.format_type:
        definition["format"] = {"type": tool.format_type}
        if tool.grammar_definition:
            definition["format"]["definition"] = tool.grammar_definition
        if tool.grammar_syntax:
            definition["format"]["syntax"] = tool.grammar_syntax
    return orjson.dumps(definition, option=orjson.OPT_SORT_KEYS).decode()


def _custom_tool_description(tool: CustomTool) -> str:
    """Build the bridged function-tool description for a custom tool.

    Embeds the original definition so the model knows the tool is freeform and
    how its input must be formatted, as cc-switch does.
    """
    parts = [tool.description] if tool.description else []
    parts.append(
        "Original tool definition:\n```json\n" + _custom_tool_definition_json(tool) + "\n```"
    )
    return "\n\n".join(parts)


def _block_ids(message: dict[str, Any], block_type: str, id_field: str) -> list[str]:
    content = message.get("content")
    if not isinstance(content, list):
        return []
    return [
        str(block.get(id_field, ""))
        for block in content
        if isinstance(block, dict) and block.get("type") == block_type
    ]


def _drop_tool_result_blocks(message: dict[str, Any]) -> None:
    content = message.get("content")
    if isinstance(content, list):
        message["content"] = [
            block
            for block in content
            if not (isinstance(block, dict) and block.get("type") == "tool_result")
        ]


def _message_has_content(message: dict[str, Any]) -> bool:
    content = message.get("content")
    return bool(content) if isinstance(content, list) else True


def _merge_consecutive_user_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge adjacent ``user`` turns into one content list.

    A parallel tool call split across several OpenAI ``role: "tool"`` messages
    becomes several consecutive user turns; Anthropic requires one user turn
    answering every ``tool_use`` of the assistant turn, and the pairing check in
    ``_drop_incomplete_tool_turns`` looks only one message ahead.
    """
    merged: list[dict[str, Any]] = []
    for message in messages:
        if merged and merged[-1].get("role") == "user" and message.get("role") == "user":
            previous = merged[-1]
            previous_content = previous.get("content")
            if not isinstance(previous_content, list):
                previous_content = (
                    [{"type": "text", "text": previous_content}] if previous_content else []
                )
                previous["content"] = previous_content
            current_content = message.get("content")
            if isinstance(current_content, list):
                previous_content.extend(current_content)
            elif current_content:
                previous_content.append({"type": "text", "text": current_content})
            for key, value in message.items():
                if key not in ("role", "content") and key not in previous:
                    previous[key] = value
            continue
        merged.append(message)
    return merged


def _block_list(message: dict[str, Any]) -> list[dict[str, Any]]:
    content = message.get("content")
    if not isinstance(content, list):
        return []
    return [block for block in content if isinstance(block, dict)]


def _has_visible_content(message: dict[str, Any]) -> bool:
    content = message.get("content")
    if isinstance(content, list):
        return bool(content)
    return content not in (None, "")


def _strip_block_type(message: dict[str, Any], block_type: str) -> None:
    content = message.get("content")
    if isinstance(content, list):
        message["content"] = [
            block
            for block in content
            if not (isinstance(block, dict) and block.get("type") == block_type)
        ]


def _drop_tool_result_blocks(message: dict[str, Any]) -> None:
    _strip_block_type(message, "tool_result")


def _update_async_pending(pending: set[str], blocks: list[dict[str, Any]]) -> None:
    for block in blocks:
        tool_use_id = block.get("tool_use_id")
        if not isinstance(tool_use_id, str) or not tool_use_id:
            continue
        status = block.get("status")
        if status == "running":
            pending.add(tool_use_id)
        else:
            pending.discard(tool_use_id)


def _drop_incomplete_tool_turns(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop tool-use blocks whose result is missing, preserving assistant prose.

    Every ``tool_use`` must be answered by a ``tool_result`` in the immediately
    following user turn. Async tool calls may stay ``status: "running"`` and be
    completed by a later user turn, so their ids stay pending and may legitimately
    ride along in a subsequent result message.
    """
    sanitized: list[dict[str, Any]] = []
    pending: set[str] = set()
    index = 0
    while index < len(messages):
        message = messages[index]
        is_assistant = message.get("role") == "assistant"
        tool_use_ids = (
            [
                str(block.get("id", ""))
                for block in _block_list(message)
                if block.get("type") == "tool_use"
            ]
            if is_assistant
            else []
        )
        if tool_use_ids:
            paired_user = (
                messages[index + 1]
                if index + 1 < len(messages) and messages[index + 1].get("role") == "user"
                else None
            )
            result_blocks = (
                [block for block in _block_list(paired_user) if block.get("type") == "tool_result"]
                if paired_user
                else []
            )
            tool_result_ids = [str(block.get("tool_use_id", "")) for block in result_blocks]
            required = set(tool_use_ids)
            provided = set(tool_result_ids)
            complete = (
                all(tool_use_ids)
                and all(tool_result_ids)
                and len(required) == len(tool_use_ids)
                and len(provided) == len(tool_result_ids)
                and required <= provided
                and (provided - required) <= pending
            )
            if complete and paired_user is not None:
                sanitized.append(message)
                sanitized.append(paired_user)
                _update_async_pending(pending, result_blocks)
            elif paired_user is not None:
                # Broken pair: preserve the assistant's ordinary text/thinking/
                # signatures, stripping only the unanswerable tool_use blocks.
                stripped_assistant = (
                    {
                        **message,
                        "content": [
                            block
                            for block in _block_list(message)
                            if block.get("type") != "tool_use"
                        ],
                    }
                    if isinstance(message.get("content"), list)
                    else dict(message)
                )
                if _has_visible_content(stripped_assistant):
                    sanitized.append(stripped_assistant)
                kept_results: list[dict[str, Any]] = []
                user = dict(paired_user)
                if isinstance(user.get("content"), list):
                    new_content = []
                    for block in user["content"]:
                        if not (isinstance(block, dict) and block.get("type") == "tool_result"):
                            new_content.append(block)
                            continue
                        result_id = str(block.get("tool_use_id", ""))
                        if result_id in pending:
                            new_content.append(block)
                            kept_results.append(block)
                    user["content"] = new_content
                if _has_visible_content(user):
                    sanitized.append(user)
                _update_async_pending(pending, kept_results)
            else:
                stripped_assistant = (
                    {
                        **message,
                        "content": [
                            block
                            for block in _block_list(message)
                            if block.get("type") != "tool_use"
                        ],
                    }
                    if isinstance(message.get("content"), list)
                    else dict(message)
                )
                if _has_visible_content(stripped_assistant):
                    sanitized.append(stripped_assistant)
                index += 1
                continue
            index += 2 if paired_user is not None else 1
            continue
        if message.get("role") == "user":
            # Not consumed as half of a complete tool pair; keep async results
            # still owed by a previously running call and drop true orphans.
            user = dict(message)
            kept_results: list[dict[str, Any]] = []
            if isinstance(user.get("content"), list):
                new_content = []
                for block in user["content"]:
                    if not (isinstance(block, dict) and block.get("type") == "tool_result"):
                        new_content.append(block)
                        continue
                    result_id = str(block.get("tool_use_id", ""))
                    if result_id in pending:
                        new_content.append(block)
                        kept_results.append(block)
                user["content"] = new_content
            if _has_visible_content(user):
                sanitized.append(user)
            _update_async_pending(pending, kept_results)
        elif _has_visible_content(message):
            sanitized.append(message)
        index += 1
    return sanitized


_TOOL_ID_RE = re.compile(r"[a-zA-Z0-9_-]+$")
_TOOL_ID_SANITIZE_RE = re.compile(r"[^a-zA-Z0-9_-]")
_TOOL_NAME_RE = re.compile(r"[a-zA-Z0-9_-]{1,128}$")
_TOOL_ID_BLOCK_TYPES: frozenset[str] = frozenset(
    {
        "tool_use",
        "server_tool_use",
        "tool_result",
        "web_search_tool_result",
        "web_fetch_tool_result",
        "code_execution_tool_result",
        "bash_code_execution_tool_result",
        "text_editor_code_execution_tool_result",
        "tool_search_tool_result",
    }
)
_SERVER_TOOL_RESULT_TYPES: frozenset[str] = frozenset(
    {
        "web_search_tool_result",
        "web_fetch_tool_result",
        "code_execution_tool_result",
        "bash_code_execution_tool_result",
        "text_editor_code_execution_tool_result",
        "tool_search_tool_result",
    }
)


def _sanitize_tool_ids(messages: list[dict[str, Any]]) -> None:
    """Rewrite non-conforming tool ids consistently across calls and results."""
    server_ids: set[str] = set()
    order: list[str] = []
    seen: set[str] = set()
    for message in messages:
        for block in _block_list(message):
            block_type = block.get("type")
            if block_type not in _TOOL_ID_BLOCK_TYPES:
                continue
            key = (
                "tool_use_id"
                if block_type == "tool_result" or block_type in _SERVER_TOOL_RESULT_TYPES
                else "id"
            )
            value = block.get(key)
            if not isinstance(value, str) or not value:
                continue
            if block_type == "server_tool_use" or block_type in _SERVER_TOOL_RESULT_TYPES:
                server_ids.add(value)
            if value not in seen:
                seen.add(value)
                order.append(value)
    mapping: dict[str, str] = {}
    used: set[str] = set()
    for original in order:
        if original in mapping:
            continue
        valid_server = (
            original.startswith("srvtoolu_") and _TOOL_ID_RE.prefixmatch(original) is not None
        )
        if original in server_ids:
            candidate = original if valid_server else server_tool_id(original)
        elif _TOOL_ID_RE.prefixmatch(original):
            candidate = original
        else:
            candidate = _TOOL_ID_SANITIZE_RE.sub("_", original).strip("_") or "tool"
        base = candidate
        counter = 2
        while candidate in used:
            candidate = f"{base}_{counter}"
            counter += 1
        used.add(candidate)
        mapping[original] = candidate
    if not mapping:
        return
    for message in messages:
        for block in _block_list(message):
            block_type = block.get("type")
            if block_type not in _TOOL_ID_BLOCK_TYPES:
                continue
            key = (
                "tool_use_id"
                if block_type == "tool_result" or block_type in _SERVER_TOOL_RESULT_TYPES
                else "id"
            )
            value = block.get(key)
            if isinstance(value, str) and value in mapping:
                block[key] = mapping[value]


def _trim_trailing_assistant_text(messages: list[dict[str, Any]]) -> None:
    """Trim the last assistant text block in place, dropping it when blank.

    Anthropic 400s on empty or whitespace-only text, which a prior Responses turn
    can leave behind next to a ``tool_use``.
    """
    if not messages or messages[-1].get("role") != "assistant":
        return
    content = messages[-1].get("content")
    if not isinstance(content, list) or not content:
        return
    last_block = content[-1]
    if not isinstance(last_block, dict) or last_block.get("type") != "text":
        return
    text = last_block.get("text")
    if not isinstance(text, str):
        return
    trimmed = text.rstrip()
    if not trimmed:
        content.pop()
        return
    last_block["text"] = trimmed


def _drop_empty_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [m for m in messages if _has_visible_content(m)]


def _ensure_leading_user_message(messages: list[dict[str, Any]]) -> None:
    """Guarantee the first message has role ``user``."""
    if not messages or messages[0].get("role") != "user":
        messages.insert(
            0,
            {
                "role": "user",
                "content": [{"type": "text", "text": "(continuing the conversation)"}],
            },
        )


def normalize_anthropic_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize the outbound message list for Anthropic's constraints."""
    messages = _merge_consecutive_user_messages(messages)
    messages = _drop_incomplete_tool_turns(messages)
    _trim_trailing_assistant_text(messages)
    messages = _drop_empty_messages(messages)
    _ensure_leading_user_message(messages)
    _sanitize_tool_ids(messages)
    return messages


def normalize_native_anthropic_body(body: dict[str, Any]) -> dict[str, Any]:
    """Run Anthropic structural message repairs on a native passthrough body."""
    messages = body.get("messages")
    if isinstance(messages, list):
        body["messages"] = normalize_anthropic_messages(copy.deepcopy(messages))
    return body


def parse_usage_and_provider_extras(
    response: dict[str, Any],
) -> tuple[Usage | None, dict[str, Any]]:
    """Parse usage and billing extras from a raw Anthropic response.

    ``input_tokens`` counts only tokens after the last cache breakpoint, so the
    counts come from the anthropic dialect adapter, which folds in the cache
    read/creation totals (ADR-0025). The extras dict is not usage: it carries
    usage-level keys (``cache_creation``, ``inference_geo``, ``server_tool_use``)
    that billing reads from ``provider_info``.
    """
    usage = parse_wire_usage("anthropic", response)
    extras: dict[str, Any] = {}
    usage_data = response.get("usage")
    if isinstance(usage_data, dict):
        # Beta extensions (fast-mode "speed", compaction "iterations") ride
        # extras verbatim so clients keep the full Usage shape.
        for key in (
            *ANTHROPIC_USAGE_EXTENSION_KEYS,
            "cache_creation",
            "inference_geo",
            "server_tool_use",
        ):
            if key in usage_data and usage_data[key] is not None:
                extras[key] = usage_data[key]
    return usage, extras


@register_provider_serializer("anthropic")
class AnthropicProviderSerializer(AnthropicContentMixin, ProviderSerializer):
    _DEFAULT_PROVIDER_NAME = "anthropic"

    # Outbound bodies go straight to the vendor: a tagged signature is a
    # modified signature, and the admission seam already gated what may ride.
    tag_credentials_on_format = False

    supported_content_blocks = frozenset(
        {
            TextBlock,
            ImageBlock,
            ToolUseBlock,
            ServerToolUseBlock,
            CustomToolUseBlock,
            ThinkingBlock,
            RedactedThinkingBlock,
            RefusalBlock,
            DocumentBlock,
            AudioBlock,
            SearchResultBlock,
            ContainerUploadBlock,
            ToolReferenceBlock,
            MidConversationSystemBlock,
            WebSearchToolResultBlock,
            WebFetchToolResultBlock,
            WebSearchResultContentBlock,
            CodeExecutionToolResultBlock,
            BashCodeExecutionToolResultBlock,
            TextEditorCodeExecutionToolResultBlock,
            ToolSearchToolResultBlock,
            ToolResultBlock,
        }
    )

    def _build_provider_request(
        self, request: InternalRequest, context: BuildContext
    ) -> dict[str, Any]:
        system = None
        messages: list[dict[str, Any]] = []

        if request.conversation.system_messages:
            if request.extra and "_system_blocks" in request.extra:
                system = copy.deepcopy(request.extra["_system_blocks"])
            else:
                system_texts = []
                for sm in request.conversation.system_messages:
                    if sm.text_content:
                        system_texts.append(sm.text_content)
                if system_texts:
                    system = [{"type": "text", "text": "\n\n".join(system_texts)}]

        # Anthropic has no ``developer`` role: those system-level instructions are
        # merged into the top-level ``system`` parameter. Collected here and
        # appended after the loop, which stays a single pass.
        developer_texts: list[str] = []

        for msg in request.conversation.messages:
            # The deprecated OpenAI ``function`` role is not valid here; degrade it
            # like ``role: tool``, as a user message with a ``tool_result``.
            if msg.role == "function":
                result_text = " ".join(
                    block.text for block in msg.content if isinstance(block, TextBlock)
                )
                tool_use_id = msg.name or "function_call"
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": tool_use_id,
                                "content": result_text,
                            }
                        ],
                    }
                )
                continue

            if msg.role == "developer":
                if msg.text_content:
                    developer_texts.append(msg.text_content)
                continue

            content = self.format_content_blocks(msg.content, context=context)
            role = "user" if msg.role == "tool" else msg.role
            message: dict[str, Any] = {
                "role": role,
                "content": content if isinstance(content, list) else [content],
            }
            # Re-emit message-level fields (mid-conversation system ``clear_at``,
            # ``output_config``) captured at parse time.
            if msg.anthropic_extra:
                message.update(msg.anthropic_extra)
            messages.append(message)

        if developer_texts:
            developer_block = {"type": "text", "text": "\n\n".join(developer_texts)}
            if system is None:
                system = [developer_block]
            elif isinstance(system, list):
                system.append(developer_block)
            else:
                system = [{"type": "text", "text": system}, developer_block]

        messages = normalize_anthropic_messages(messages)

        body: dict[str, Any] = {
            "model": context.model or request.model,
            # ``max_tokens: 0`` is a valid Anthropic value (cache pre-warm without
            # generation) — only an absent value defaults to 16384.
            "max_tokens": (
                16384 if request.params.max_tokens is None else request.params.max_tokens
            ),
            "messages": messages,
        }

        if system:
            body["system"] = system
        if context.stream:
            body["stream"] = True

        thinking_result = convert_to_anthropic(resolve_thinking(request))

        _set_temperature_and_top_p(body, request.params)
        if request.params.stop is not None:
            stop = request.params.stop
            body["stop_sequences"] = [stop] if isinstance(stop, str) else stop

        tools = list(request.tools) if request.tools else []
        wso = request.chat_web_search_options
        if web_search_options_requested(wso) and not declares_web_search_tool(tools):
            # Map OpenAI web_search_options onto WebSearchTool fields;
            # ``search_context_size`` has no equivalent. ``declares_web_search_tool``
            # also covers the proxy's interception bridge, where adding the hosted
            # tool back would make the upstream search as well.
            user_location = self._extract_user_location(wso)
            tools.append(
                WebSearchTool(
                    name="web_search",
                    type="web_search_20250305",
                    user_location=user_location,
                )
            )

        # Anthropic has no allowed_tools concept: filter the tool set to the
        # allowed subset and map the mode onto tool_choice.
        if isinstance(request.tool_choice, ToolChoiceAllowedTools):
            tools = filter_tools_for_allowed_choice(tools, request.tool_choice)

        if tools:
            built_tools = self._build_tools(tools)
            if built_tools:
                body["tools"] = built_tools
        # Anthropic rejects ``tool_choice`` when ``tools`` is absent (or when
        # ``tool_choice`` is null).
        if request.tool_choice and body.get("tools"):
            built_tool_choice = self._build_tool_choice(request.tool_choice)
            if built_tool_choice is not None:
                body["tool_choice"] = built_tool_choice

        # Both flags must land inside ``tool_choice.disable_parallel_tool_use``:
        # that is the only place the Messages API defines it, and unknown top-level
        # fields are rejected. Without tools the flag has no meaning and is dropped.
        disable_parallel = (
            request.extra.get("disable_parallel_tool_use") is True
            or request.extra.get("parallel_tool_calls") is False
            or (
                request.params.anthropic is not None
                and request.params.anthropic.disable_parallel_tool_use is True
            )
            or (
                request.params.openai is not None
                and request.params.openai.parallel_tool_calls is False
            )
        )
        if disable_parallel and body.get("tools"):
            tool_choice = body.get("tool_choice")
            if isinstance(tool_choice, dict):
                if tool_choice.get("type") in ("auto", "any", "tool"):
                    tool_choice["disable_parallel_tool_use"] = True
            else:
                body["tool_choice"] = {"type": "auto", "disable_parallel_tool_use": True}

        if thinking_result:
            body.update(thinking_result)
        self._apply_response_format(body, request)

        self._validate_generated_constraints(request, body)

        if request.params.anthropic:
            anthropic_params = request.params.anthropic

            if anthropic_params.top_k is not None:
                body["top_k"] = anthropic_params.top_k

            if anthropic_params.cache_control is not None:
                body["cache_control"] = anthropic_params.cache_control

            if anthropic_params.container is not None:
                body["container"] = anthropic_params.container

            if anthropic_params.inference_geo is not None:
                body["inference_geo"] = anthropic_params.inference_geo

            if anthropic_params.output_config is not None:
                existing_oc = body.get("output_config")
                if isinstance(existing_oc, dict):
                    body["output_config"] = {**existing_oc, **anthropic_params.output_config}
                else:
                    body["output_config"] = dict(anthropic_params.output_config)

            if anthropic_params.service_tier is not None:
                body["service_tier"] = _ANTHROPIC_REQUEST_SERVICE_TIER.get(
                    anthropic_params.service_tier, anthropic_params.service_tier
                )

            if anthropic_params.context_management is not None:
                body["context_management"] = anthropic_params.context_management

        # Merge metadata into Anthropic ``metadata``.
        metadata: dict[str, Any] = {}
        if request.params.anthropic and request.params.anthropic.metadata:
            metadata.update(request.params.anthropic.metadata)
        if request.params.openai and request.params.openai.metadata:
            openai_user_id = request.params.openai.metadata.get("user_id")
            if openai_user_id is not None and "user_id" not in metadata:
                metadata["user_id"] = openai_user_id
        if request.user and not metadata.get("user_id"):
            metadata["user_id"] = request.user
        if metadata:
            body["metadata"] = metadata

        # Map OpenAI ``service_tier`` to Anthropic values when no Anthropic-native
        # value was already provided.
        if (
            "service_tier" not in body
            and request.params.openai
            and request.params.openai.service_tier
        ):
            mapped_tier = _map_openai_service_tier(request.params.openai.service_tier)
            if mapped_tier is not None:
                body["service_tier"] = mapped_tier

        if request.extra:
            if request.extra.get("responses_tools") is not None:
                logger.warning(
                    "responses_tools is not supported by Anthropic provider and will be ignored."
                )
            for key, value in request.extra.items():
                if value is None or key in _NON_ANTHROPIC_EXTRA_KEYS:
                    continue
                body[key] = value

        return body

    @staticmethod
    def _apply_response_format(body: dict[str, Any], request: InternalRequest) -> None:
        """Project a unified ``response_format`` onto ``output_config.format``."""
        response_format = request.params.response_format
        if response_format is None:
            return
        if response_format.type == "json_schema":
            schema = response_format.json_schema
            if isinstance(schema, dict) and isinstance(schema.get("schema"), dict):
                schema = schema["schema"]
            if not isinstance(schema, dict):
                return
            fmt: dict[str, Any] = {"type": "json_schema", "schema": schema}
        elif response_format.type == "json_object":
            raise ValidationError(
                "Anthropic Messages does not support response_format 'json_object'; "
                "supply a json_schema response_format instead."
            )
        else:
            return
        existing = body.get("output_config")
        if isinstance(existing, dict):
            body["output_config"] = {**existing, "format": fmt}
        else:
            body["output_config"] = {"format": fmt}

    @staticmethod
    def _is_cross_protocol(request: InternalRequest) -> bool:
        source = request.metadata.protocol_name
        if source is not None:
            return source != "anthropic"
        params = request.params
        return params.openai is not None or params.gemini is not None

    def _validate_generated_constraints(
        self, request: InternalRequest, body: dict[str, Any]
    ) -> None:
        """Reject sampling/thinking combinations a conversion newly introduced.

        Native Anthropic bodies keep their existing pass-through (the vendor is
        the final validator); cross-protocol conversion must not synthesize
        parameters the target rejects.
        """
        if not self._is_cross_protocol(request):
            return
        if "claude" not in (request.model or "").lower():
            return
        if body.get("temperature") is not None and body.get("top_p") is not None:
            raise ValidationError("temperature and top_p cannot both be sent on Anthropic.")
        thinking = body.get("thinking")
        thinking_enabled = isinstance(thinking, dict) and thinking.get("type") not in (
            None,
            "disabled",
        )
        if thinking_enabled:
            if body.get("top_k") is not None:
                raise ValidationError(
                    "top_k is not supported together with extended thinking on Anthropic."
                )
            if body.get("temperature") is not None:
                lowered_model = (request.model or "").lower()
                expected = 0.99 if ("4-7" in lowered_model or "4.7" in lowered_model) else 1
                if float(body["temperature"]) != float(expected):
                    raise ValidationError(
                        "temperature must be "
                        f"{expected} when extended thinking is enabled on Anthropic."
                    )
            if body.get("top_p") is not None:
                top_p = float(body["top_p"])
                if top_p < 0.95 or top_p > 1:
                    raise ValidationError(
                        "top_p must be between 0.95 and 1 when extended thinking is enabled "
                        "on Anthropic."
                    )
            manual = thinking.get("type") == "enabled"
            if manual:
                lowered_model = (request.model or "").lower()
                if "4-7" in lowered_model or "4.7" in lowered_model:
                    raise ValidationError(
                        "Claude Opus 4.7 does not support manual thinking; "
                        "use adaptive thinking instead."
                    )
                max_tokens = body.get("max_tokens")
                budget = thinking.get("budget_tokens")
                if isinstance(budget, int) and budget < 1024:
                    raise ValidationError(
                        "thinking.budget_tokens must be at least 1024 for manual thinking."
                    )
                if isinstance(budget, int) and isinstance(max_tokens, int) and budget >= max_tokens:
                    raise ValidationError(
                        "thinking.budget_tokens must be less than max_tokens for manual thinking."
                    )
                tool_choice = body.get("tool_choice")
                if isinstance(tool_choice, dict) and tool_choice.get("type") in ("any", "tool"):
                    raise ValidationError(
                        "Forced tool use is not supported with manual extended thinking."
                    )

    def parse_provider_response(
        self, response: dict[str, Any], model: str | None = None, **kwargs: Any
    ) -> InternalResponse:
        request_id: str | None = kwargs.get("request_id")
        content_blocks = response.get("content", [])
        output = self.parse_content_blocks(content_blocks)

        usage, usage_extras = parse_usage_and_provider_extras(response)
        provider_info: dict[str, Any] = {"provider": "anthropic", **usage_extras}

        stop_reason = response.get("stop_reason")
        finish_reason = map_finish_reason(stop_reason, "anthropic", "openai")
        if stop_reason == "schema_enforcement_failed":
            # A schema-enforcement failure invalidates the output; never hand
            # tool calls from a rejected completion to the client.
            output = []

        stop_sequence = response.get("stop_sequence")
        container = response.get("container")
        service_tier = response.get("service_tier")
        stop_details = response.get("stop_details")
        if stop_sequence:
            provider_info["stop_sequence"] = stop_sequence
        if container:
            provider_info["container"] = container
        if service_tier:
            provider_info.setdefault("service_tier", service_tier)
        if stop_details:
            provider_info["stop_details"] = stop_details
        # Cache-diagnostics beta (cache-diagnosis-2026-04-07): an explicit ``null``
        # is meaningful (no divergence), so presence is keyed on the raw field.
        if "diagnostics" in response:
            provider_info["diagnostics"] = response["diagnostics"]

        # Server-side auto mode: ``safeguard_results`` closes the loop on the
        # request's ``safeguards`` field. Claude Code reads it (keyed by tool-use
        # id) to skip its own billed classifier call, so it must survive.
        if "safeguard_results" in response:
            provider_info["safeguard_results"] = response["safeguard_results"]

        return InternalResponse(
            id=response.get("id") or generate_response_id(),
            model=model or "unknown",
            output=output,
            usage=usage,
            finish_reason=finish_reason,
            request_id=request_id,
            provider_info=provider_info,
        )

    def get_chunk_converter(self, model: str = "", request_id: str = "", issuer: str = ""):
        """Return a converter from Anthropic SSE events to OpenAI ``chat.completion.chunk``."""
        return AnthropicChunkConverter(model=model, request_id=request_id, issuer=issuer)

    @staticmethod
    def _validate_tool_name(name: Any, tool: Any) -> str:
        if not isinstance(name, str) or not _TOOL_NAME_RE.prefixmatch(name):
            raise ValidationError(
                f"Tool name {name!r} is not valid on the Anthropic wire; "
                "names must match ^[a-zA-Z0-9_-]{1,128}$."
            )
        return name

    def _build_tools(self, tools: list) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for tool in tools:
            if not isinstance(tool, dict):
                self._validate_tool_name(getattr(tool, "name", None), tool)
            if isinstance(tool, FunctionTool):
                tool_def = {
                    "name": tool.name,
                    "input_schema": _normalize_input_schema(tool.parameters),
                }
                if tool.description:
                    tool_def["description"] = tool.description
                if tool.strict:
                    tool_def["strict"] = True
                if tool.eager_input_streaming is not None:
                    tool_def["eager_input_streaming"] = tool.eager_input_streaming
                if tool.input_examples:
                    tool_def["input_examples"] = tool.input_examples
                self._add_common_tool_fields(tool_def, tool)
                result.append(tool_def)
            elif isinstance(tool, CustomTool):
                # Responses custom tools (e.g. the Codex ``exec`` tool) have no
                # native equivalent. They become function tools with one ``input``
                # property holding the raw text, since endpoints demand an object
                # schema; the response side unwraps it back to a plain string.
                tool_def: dict[str, Any] = {
                    "name": tool.name,
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "input": {
                                "type": "string",
                                "description": (
                                    "Raw string input for the original custom tool. "
                                    "Preserve formatting exactly and follow the "
                                    "original tool definition embedded in the "
                                    "description."
                                ),
                            }
                        },
                        "required": ["input"],
                    },
                }
                tool_def["description"] = _custom_tool_description(tool)
                result.append(tool_def)
            elif isinstance(tool, WebSearchTool):
                tool_def = {
                    "type": tool.type,
                    "name": tool.name,
                }
                if tool.allowed_domains:
                    tool_def["allowed_domains"] = tool.allowed_domains
                if tool.blocked_domains:
                    tool_def["blocked_domains"] = tool.blocked_domains
                if tool.max_uses is not None:
                    tool_def["max_uses"] = tool.max_uses
                if tool.response_inclusion is not None:
                    # web_search_20260318+: "full" | "excluded".
                    tool_def["response_inclusion"] = tool.response_inclusion
                if tool.user_location:
                    tool_def["user_location"] = {
                        "type": tool.user_location.type,
                    }
                    if tool.user_location.city:
                        tool_def["user_location"]["city"] = tool.user_location.city
                    if tool.user_location.country:
                        tool_def["user_location"]["country"] = tool.user_location.country
                    if tool.user_location.region:
                        tool_def["user_location"]["region"] = tool.user_location.region
                    if tool.user_location.timezone:
                        tool_def["user_location"]["timezone"] = tool.user_location.timezone
                self._add_common_tool_fields(tool_def, tool)
                result.append(tool_def)
            elif isinstance(tool, OpenAIWebSearchTool):
                tool_def = openai_web_search_to_anthropic(tool)
                self._add_common_tool_fields(tool_def, tool)
                result.append(tool_def)
            elif isinstance(tool, WebFetchTool):
                tool_def = {
                    "type": tool.type,
                    "name": tool.name,
                }
                if tool.allowed_domains:
                    tool_def["allowed_domains"] = tool.allowed_domains
                if tool.blocked_domains:
                    tool_def["blocked_domains"] = tool.blocked_domains
                if tool.citations:
                    tool_def["citations"] = tool.citations
                if tool.max_content_tokens is not None:
                    tool_def["max_content_tokens"] = tool.max_content_tokens
                if tool.max_uses is not None:
                    tool_def["max_uses"] = tool.max_uses
                if tool.use_cache is not None:
                    # web_fetch_20260309+: bypass the fetch cache when false.
                    tool_def["use_cache"] = tool.use_cache
                if tool.url_sources is not None:
                    # Limit fetchable URLs by source; forwarded verbatim.
                    tool_def["url_sources"] = tool.url_sources
                if tool.response_inclusion is not None:
                    # web_fetch_20260318+: "full" | "excluded"; mirrors web_search.
                    tool_def["response_inclusion"] = tool.response_inclusion
                self._add_common_tool_fields(tool_def, tool)
                result.append(tool_def)
            elif isinstance(tool, OpenAIToolSearchTool):
                # Responses tool_search as a plain function tool Anthropic can invoke.
                tool_def = {
                    "name": "tool_search",
                    "description": (
                        "Search for tools available to the assistant. "
                        "Use this when the user asks for a specific tool "
                        "or capability that you don't currently have."
                    ),
                    "input_schema": {
                        "type": "object",
                        "properties": {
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
                        "required": ["query"],
                    },
                }
                result.append(tool_def)
            elif isinstance(
                tool,
                (BashTool, CodeExecutionTool, MemoryTool, TextEditorTool, ToolSearchTool),
            ):
                tool_def = {
                    "type": tool.type,
                    "name": tool.name,
                }
                if isinstance(tool, (BashTool, MemoryTool, TextEditorTool)) and tool.input_examples:
                    tool_def["input_examples"] = tool.input_examples
                if isinstance(tool, TextEditorTool) and tool.max_characters is not None:
                    tool_def["max_characters"] = tool.max_characters
                self._add_common_tool_fields(tool_def, tool)
                result.append(tool_def)
            elif isinstance(tool, dict):
                result.append(tool)
            elif isinstance(tool, HostedTool):
                # A hosted tool the Messages wire has no server-tool model for
                # (google_search, x_search ...) would arrive as an unknown type.
                logger.warning(
                    "Dropping hosted tool %r for Anthropic provider: no Messages "
                    "server-tool equivalent",
                    tool.type,
                )
        return result

    def _add_common_tool_fields(self, tool_def: dict[str, Any], tool: Any) -> None:
        """Copy the fields several tool types share: ``allowed_callers``,
        ``defer_loading``, ``strict`` and ``cache_control``.

        Read through ``getattr``: the OpenAI built-in classes carry none of them
        (``ToolDefinition`` declares only ``name``), and a bridged hosted
        ``web_search`` must not crash here.
        """
        allowed_callers = getattr(tool, "allowed_callers", None)
        if allowed_callers:
            tool_def["allowed_callers"] = allowed_callers
        defer_loading = getattr(tool, "defer_loading", None)
        if defer_loading is not None:
            tool_def["defer_loading"] = defer_loading
        if getattr(tool, "strict", None):
            tool_def["strict"] = True
        cache_control = getattr(tool, "cache_control", None)
        if cache_control:
            tool_def["cache_control"] = cache_control

    @staticmethod
    def _extract_user_location(options: Any) -> UserLocation | None:
        """Extract a UserLocation from OpenAI ``web_search_options``.

        OpenAI nests the fields under ``user_location.approximate``, while some
        clients send them flat on ``user_location``; Anthropic wants them flat.
        """
        if not isinstance(options, dict):
            return None
        ul = options.get("user_location")
        if not isinstance(ul, dict):
            return None
        loc_type = ul.get("type") or "approximate"
        if loc_type != "approximate":
            return None
        raw_approx = ul.get("approximate")
        approx = raw_approx if isinstance(raw_approx, dict) else {}
        return UserLocation(
            type="approximate",
            city=ul.get("city") if ul.get("city") is not None else approx.get("city"),
            region=ul.get("region") if ul.get("region") is not None else approx.get("region"),
            country=ul.get("country") if ul.get("country") is not None else approx.get("country"),
            timezone=ul.get("timezone")
            if ul.get("timezone") is not None
            else approx.get("timezone"),
        )

    def _build_tool_choice(self, tool_choice: Any) -> Any:
        if tool_choice is None:
            return None

        if isinstance(tool_choice, ToolChoice):
            choice_type = _TOOL_CHOICE_MODE_TO_ANTHROPIC.get(tool_choice.mode, "auto")
            result = {"type": choice_type}
            if tool_choice.disable_parallel_tool_use is not None and choice_type in (
                "auto",
                "any",
                "tool",
            ):
                result["disable_parallel_tool_use"] = tool_choice.disable_parallel_tool_use
            return result

        if isinstance(tool_choice, ToolChoiceNamed):
            result = {"type": "tool"}
            if tool_choice.name:
                result["name"] = tool_choice.name
            if tool_choice.disable_parallel_tool_use is not None:
                result["disable_parallel_tool_use"] = tool_choice.disable_parallel_tool_use
            return result

        if isinstance(tool_choice, ToolChoiceFunction):
            return {"type": "tool", "name": tool_choice.name}

        if isinstance(tool_choice, ToolChoiceCustom):
            # Custom tools are bridged to plain function tools for Anthropic
            # (see _build_tools), so forcing one maps to a named tool choice.
            return {"type": "tool", "name": tool_choice.name}

        if isinstance(tool_choice, ToolChoiceHosted):
            # Anthropic has no equivalent of forcing an OpenAI hosted tool by
            # type; degrade to auto and let the (filtered) tool list decide.
            return {"type": "auto"}

        if isinstance(tool_choice, ToolChoiceAllowedTools):
            # The tool set was already filtered to the allowed subset, so only the
            # selection mode maps onto Anthropic's tool_choice ("any" = required).
            return {
                "type": _TOOL_CHOICE_MODE_TO_ANTHROPIC.get(tool_choice.allowed_tools.mode, "auto")
            }

        if isinstance(tool_choice, str):
            return {"type": _TOOL_CHOICE_MODE_TO_ANTHROPIC.get(tool_choice, "auto")}

        if isinstance(tool_choice, dict):
            if tool_choice.get("type") == "function" and "function" in tool_choice:
                return {
                    "type": "tool",
                    "name": tool_choice["function"].get("name"),
                }
            if tool_choice.get("type") in ("tool", "any", "auto", "none"):
                return tool_choice

        return None
