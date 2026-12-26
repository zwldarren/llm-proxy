"""Responses wire repair for the ChatGPT subscription-sharing route.

Codex sends Responses items and tool definitions that the ChatGPT-plan route
rejects (``agent_message`` with ``encrypted_content``, tool-search items,
hosted tools, ``configuration_update``, ...). This module downgrades those
items to accepted shapes without mutating the caller's body and removes the
``encrypted`` marker from collaboration message tools so the model emits
readable task text instead of ciphertext.
"""

from typing import Any

import orjson

_UNSUPPORTED_BODY_FIELDS: frozenset[str] = frozenset(
    {
        "background",
        "background_options",
        "conversation",
        "max_output_tokens",
        "max_tool_calls",
        "metadata",
        "moderation",
        "multi_agent",
        "previous_response_id",
        "prompt",
        "prompt_cache_retention",
        "safety_identifier",
        "temperature",
        "top_logprobs",
        "top_p",
        "truncation",
        "user",
    }
)
_SUPPORTED_TOOL_TYPES: frozenset[str] = frozenset({"function", "custom", "namespace"})
_WEB_SEARCH_TOOL_TYPES: frozenset[str] = frozenset(
    {
        "web_search",
        "web_search_preview",
        "web_search_preview_2025_03_11",
        "web_search_2025_08_26",
    }
)
_COLLABORATION_MESSAGE_TOOLS: frozenset[str] = frozenset(
    {"spawn_agent", "send_message", "followup_task"}
)
_FERNET_PREFIX = "gAAAAA"
_CIPHERTEXT_PLACEHOLDER = (
    "[encrypted inter-agent message omitted: not supported on the ChatGPT plan route]"
)
_EMPTY_TOOL_OUTPUT_PLACEHOLDER = (
    "[unsupported tool output omitted: not supported on the ChatGPT plan route]"
)
_EMPTY_MESSAGE_PLACEHOLDER = (
    "[unsupported message content omitted: not supported on the ChatGPT plan route]"
)


def _omitted_input_text(part_type: str) -> str:
    return f"[{part_type} omitted: not supported on the ChatGPT plan route]"


def _strip_internal_fields(item: dict[str, Any], *, keep_encrypted: bool = False) -> dict[str, Any]:
    copied = dict(item)
    copied.pop("internal_chat_message_metadata_passthrough", None)
    copied.pop("agent", None)
    if not keep_encrypted:
        copied.pop("encrypted_content", None)
    return copied


def _strip_collaboration_encryption(tool: dict[str, Any]) -> dict[str, Any]:
    """Remove the ``encrypted`` marker from collaboration message parameters."""
    if tool.get("name") not in _COLLABORATION_MESSAGE_TOOLS:
        return tool
    parameters = tool.get("parameters")
    if not isinstance(parameters, dict):
        return tool
    properties = parameters.get("properties")
    if not isinstance(properties, dict):
        return tool
    message = properties.get("message")
    if not isinstance(message, dict) or "encrypted" not in message:
        return tool
    tool["parameters"] = {
        **parameters,
        "properties": {
            **properties,
            "message": {key: value for key, value in message.items() if key != "encrypted"},
        },
    }
    return tool


def _sanitize_tool_list(tools: Any) -> list[dict[str, Any]]:
    if not isinstance(tools, list):
        return []
    sanitized: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        tool_type = tool.get("type")
        if tool_type == "namespace":
            inner = _sanitize_tool_list(tool.get("tools"))
            if not inner:
                continue
            copied = dict(tool)
            copied["tools"] = inner
            sanitized.append(copied)
        elif tool_type in _SUPPORTED_TOOL_TYPES:
            sanitized.append(_strip_collaboration_encryption(dict(tool)))
        elif tool_type in _WEB_SEARCH_TOOL_TYPES:
            sanitized.append(dict(tool))
    return sanitized


def _collect_tool_facts(tools: Any) -> tuple[set[str], set[str]]:
    names: set[str] = set()
    types: set[str] = set()
    if not isinstance(tools, list):
        return names, types
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        tool_type = tool.get("type")
        if isinstance(tool_type, str) and tool_type:
            types.add(tool_type)
        name = tool.get("name")
        if isinstance(name, str) and name:
            names.add(name)
        if tool_type == "namespace":
            inner_names, inner_types = _collect_tool_facts(tool.get("tools"))
            names.update(inner_names)
            types.update(inner_types)
    return names, types


def _collect_tool_names(tools: Any) -> set[str]:
    return _collect_tool_facts(tools)[0]


def _repair_encrypted_part(part: dict[str, Any]) -> dict[str, Any] | None:
    value = part.get("encrypted_content")
    if not isinstance(value, str) or not value:
        return None
    if value.startswith(_FERNET_PREFIX):
        return {"type": "input_text", "text": _CIPHERTEXT_PLACEHOLDER}
    return {"type": "input_text", "text": value}


def _repair_message_parts(parts: list[Any]) -> list[dict[str, Any]]:
    repaired: list[dict[str, Any]] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        part_type = part.get("type")
        if part_type in ("input_text", "output_text", "input_image", "input_file"):
            repaired.append(dict(part))
        elif part_type == "encrypted_content":
            converted = _repair_encrypted_part(part)
            if converted is not None:
                repaired.append(converted)
        elif isinstance(part_type, str):
            repaired.append({"type": "input_text", "text": _omitted_input_text(part_type)})
    return repaired


def _repair_message_item(item: dict[str, Any]) -> dict[str, Any]:
    role = item.get("role")
    if role == "system":
        role = "developer"
    content = item.get("content")
    if isinstance(content, list):
        repaired_content: Any = _repair_message_parts(content)
        if not repaired_content and content:
            repaired_content = [{"type": "input_text", "text": _EMPTY_MESSAGE_PLACEHOLDER}]
    else:
        repaired_content = content
    repaired: dict[str, Any] = {
        "type": "message",
        "role": role,
        "content": repaired_content,
    }
    phase = item.get("phase")
    if phase is not None:
        repaired["phase"] = phase
    return repaired


def _agent_message_to_message(item: dict[str, Any]) -> dict[str, Any] | None:
    content = item.get("content")
    if isinstance(content, str):
        if not content:
            return None
        return {"type": "message", "role": "user", "content": content}
    pieces: list[str] = []
    if isinstance(content, list):
        for part in content:
            if not isinstance(part, dict):
                continue
            part_type = part.get("type")
            if part_type in ("input_text", "output_text"):
                text = part.get("text")
                if isinstance(text, str) and text:
                    pieces.append(text)
            elif part_type == "encrypted_content":
                value = part.get("encrypted_content")
                if not isinstance(value, str) or not value:
                    continue
                if value.startswith(_FERNET_PREFIX):
                    pieces.append(_CIPHERTEXT_PLACEHOLDER)
                else:
                    pieces.append(value)
    parts = [{"type": "input_text", "text": piece} for piece in pieces]
    if not parts:
        return None
    return {"type": "message", "role": "user", "content": parts}


def _repair_reasoning_item(item: dict[str, Any]) -> dict[str, Any]:
    """Drop output-only ``content``; OpenAI Responses requires it to be empty."""
    repaired = _strip_internal_fields(item, keep_encrypted=True)
    content = item.get("content")
    content_text = ""
    if isinstance(content, list):
        texts = [
            part.get("text")
            for part in content
            if isinstance(part, dict)
            and part.get("type") == "reasoning_text"
            and isinstance(part.get("text"), str)
        ]
        content_text = "\n".join(texts)
    summary = repaired.get("summary")
    if (not isinstance(summary, list) or not summary) and content_text:
        repaired["summary"] = [{"type": "summary_text", "text": content_text}]
    elif not isinstance(summary, list):
        repaired["summary"] = []
    repaired.pop("content", None)
    return repaired


def _repair_tool_output(item: dict[str, Any]) -> dict[str, Any]:
    repaired = _strip_internal_fields(item)
    output = repaired.get("output")
    if not isinstance(output, list):
        return repaired
    parts: list[dict[str, Any]] = []
    for part in output:
        if not isinstance(part, dict):
            continue
        part_type = part.get("type")
        if part_type == "input_text":
            parts.append(dict(part))
        elif part_type == "output_text":
            text = part.get("text")
            if isinstance(text, str):
                parts.append({"type": "input_text", "text": text})
        elif part_type in ("input_image", "input_file"):
            parts.append(dict(part))
        elif part_type == "encrypted_content":
            converted = _repair_encrypted_part(part)
            if converted is not None:
                parts.append(converted)
        elif isinstance(part_type, str):
            parts.append({"type": "input_text", "text": _omitted_input_text(part_type)})
    if not parts and output:
        parts.append({"type": "input_text", "text": _EMPTY_TOOL_OUTPUT_PLACEHOLDER})
    repaired["output"] = parts
    return repaired


def _local_shell_call_to_function_call(item: dict[str, Any]) -> dict[str, Any] | None:
    call_id = item.get("call_id")
    if not isinstance(call_id, str) or not call_id:
        return None
    action = item.get("action")
    arguments = orjson.dumps(action if isinstance(action, dict) else {}).decode("utf-8")
    return {
        "type": "function_call",
        "call_id": call_id,
        "name": "local_shell",
        "arguments": arguments,
    }


def _local_shell_output_to_function_output(item: dict[str, Any]) -> dict[str, Any] | None:
    call_id = item.get("call_id")
    if not isinstance(call_id, str) or not call_id:
        return None
    repaired = _strip_internal_fields(item)
    repaired["type"] = "function_call_output"
    return _repair_tool_output(repaired)


def _repair_additional_tools(item: dict[str, Any]) -> dict[str, Any] | None:
    tools = _sanitize_tool_list(item.get("tools"))
    if not tools:
        return None
    repaired = _strip_internal_fields(item)
    repaired["type"] = "additional_tools"
    repaired["tools"] = tools
    return repaired


def _repair_input_items(
    items: list[Any], declared_tool_names: set[str]
) -> tuple[list[Any], str | None]:
    repaired: list[Any] = []
    last_effort: str | None = None
    for item in items:
        if not isinstance(item, dict):
            repaired.append(item)
            continue
        item_type = item.get("type")
        if item_type is None and "role" in item or item_type == "message":
            repaired.append(_repair_message_item(item))
        elif item_type == "agent_message":
            converted = _agent_message_to_message(item)
            if converted is not None:
                repaired.append(converted)
        elif item_type == "additional_tools":
            converted = _repair_additional_tools(item)
            if converted is not None:
                repaired.append(converted)
                declared_tool_names.update(_collect_tool_names(converted.get("tools")))
        elif item_type == "configuration_update":
            reasoning = item.get("reasoning")
            if isinstance(reasoning, dict):
                effort = reasoning.get("effort")
                if isinstance(effort, str) and effort:
                    last_effort = effort
        elif item_type in ("compaction", "compaction_summary"):
            repaired_item = _strip_internal_fields(item, keep_encrypted=True)
            repaired_item["type"] = "compaction"
            repaired.append(repaired_item)
        elif item_type == "context_compaction":
            encrypted = item.get("encrypted_content")
            if isinstance(encrypted, str) and encrypted:
                repaired.append({"type": "compaction", "encrypted_content": encrypted})
        elif item_type == "local_shell_call":
            converted = _local_shell_call_to_function_call(item)
            if converted is not None:
                repaired.append(converted)
        elif item_type == "local_shell_call_output":
            converted = _local_shell_output_to_function_output(item)
            if converted is not None:
                repaired.append(converted)
        elif item_type == "tool_search_output":
            discovered = _sanitize_tool_list(item.get("tools"))
            novel = [
                tool
                for tool in discovered
                if not isinstance(tool.get("name"), str) or tool["name"] not in declared_tool_names
            ]
            if novel:
                repaired.append({"type": "additional_tools", "role": "developer", "tools": novel})
                declared_tool_names.update(_collect_tool_names(novel))
        elif item_type in (
            "function_call",
            "custom_tool_call",
            "web_search_call",
            "program",
            "item_reference",
        ):
            repaired.append(_strip_internal_fields(item))
        elif item_type in ("function_call_output", "custom_tool_call_output"):
            repaired.append(_repair_tool_output(item))
        elif item_type == "reasoning":
            repaired.append(_repair_reasoning_item(item))
        elif item_type in (
            "tool_search_call",
            "compaction_trigger",
            "image_generation_call",
        ):
            continue
        elif item_type in ("program_output",):
            repaired.append(_strip_internal_fields(item))
    return repaired, last_effort


def _available_tool_facts(body: dict[str, Any]) -> tuple[set[str], set[str]]:
    names, types = _collect_tool_facts(body.get("tools"))
    input_items = body.get("input")
    if isinstance(input_items, list):
        for item in input_items:
            if isinstance(item, dict) and item.get("type") == "additional_tools":
                inner_names, inner_types = _collect_tool_facts(item.get("tools"))
                names.update(inner_names)
                types.update(inner_types)
    return names, types


def _sanitize_allowed_tools(
    tools: Any, available_names: set[str], available_types: set[str]
) -> list[dict[str, Any]]:
    allowed: list[dict[str, Any]] = []
    for tool in _sanitize_tool_list(tools):
        tool_type = tool.get("type")
        if tool_type == "namespace":
            inner = _sanitize_allowed_tools(tool.get("tools"), available_names, available_types)
            if inner:
                allowed.append({**tool, "tools": inner})
        elif tool_type in _WEB_SEARCH_TOOL_TYPES:
            if tool_type in available_types:
                allowed.append(tool)
        elif isinstance(tool.get("name"), str) and tool["name"] in available_names:
            allowed.append(tool)
    return allowed


def _repair_tool_choice(body: dict[str, Any]) -> None:
    choice = body.get("tool_choice")
    available_names, available_types = _available_tool_facts(body)
    has_tools = bool(available_names or available_types)
    if isinstance(choice, str):
        if choice == "required" and not has_tools:
            body["tool_choice"] = "auto"
        return
    if not isinstance(choice, dict):
        return
    choice_type = choice.get("type")
    if choice_type == "allowed_tools":
        allowed = _sanitize_allowed_tools(choice.get("tools"), available_names, available_types)
        if allowed:
            body["tool_choice"] = {**choice, "tools": allowed}
        else:
            body["tool_choice"] = "auto"
        return
    if isinstance(choice_type, str) and choice_type in _WEB_SEARCH_TOOL_TYPES:
        if choice_type not in available_types:
            body["tool_choice"] = "auto"
        return
    if isinstance(choice_type, str) and choice_type in _SUPPORTED_TOOL_TYPES:
        name = choice.get("name")
        if not has_tools or not isinstance(name, str) or name not in available_names:
            body["tool_choice"] = "auto"
        return
    body["tool_choice"] = "auto"


def repair_subscription_body(body: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``body`` reduced to inputs the ChatGPT plan route accepts."""
    repaired = {
        key: value
        for key, value in body.items()
        if key not in _UNSUPPORTED_BODY_FIELDS and value is not None
    }
    service_tier = repaired.get("service_tier")
    if service_tier is not None and service_tier not in ("auto", "default"):
        repaired.pop("service_tier", None)
    tools = repaired.get("tools")
    if isinstance(tools, list):
        sanitized_tools = _sanitize_tool_list(tools)
        if sanitized_tools:
            repaired["tools"] = sanitized_tools
        else:
            repaired.pop("tools", None)
    declared_tool_names = _collect_tool_names(repaired.get("tools"))
    input_value = repaired.get("input")
    if isinstance(input_value, str):
        # The subscription route requires the array form even for a plain prompt.
        repaired["input"] = [{"type": "message", "role": "user", "content": input_value}]
    elif isinstance(input_value, list):
        repaired_input, last_effort = _repair_input_items(input_value, declared_tool_names)
        repaired["input"] = repaired_input
        if last_effort:
            reasoning = repaired.get("reasoning")
            if isinstance(reasoning, dict):
                if not reasoning.get("effort"):
                    repaired["reasoning"] = {**reasoning, "effort": last_effort}
            elif reasoning is None:
                repaired["reasoning"] = {"effort": last_effort}
    _repair_tool_choice(repaired)
    include = repaired.get("include")
    if isinstance(include, list) and "output.encrypted_content" in include:
        filtered = [item for item in include if item != "output.encrypted_content"]
        if filtered:
            repaired["include"] = filtered
        else:
            repaired.pop("include", None)
    return repaired
