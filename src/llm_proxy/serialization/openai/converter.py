"""OpenAI message and content conversion functions.

Pure functions between the unified models and OpenAI message format, shared by
the provider serializer and the chat-completions request builder.
"""

from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import urlparse

from llm_proxy.core.utils import as_http_url, image_media_type_from_name, normalize_media_type
from llm_proxy.models import (
    AudioBlock,
    ContentBlock,
    ConversationContext,
    CustomToolUseBlock,
    DocumentBlock,
    FileBlock,
    ImageBlock,
    Message,
    RefusalBlock,
    ServerToolUseBlock,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    VideoBlock,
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
from llm_proxy.models.content_blocks.extended import RawBlock, RedactedThinkingBlock
from llm_proxy.observability.logger import get_logger
from llm_proxy.serialization._canonical_json import (
    canonical_json_string,
    canonical_json_string_if_parseable,
)
from llm_proxy.serialization._shared_conversion import try_convert_block
from llm_proxy.serialization._shared_degradation import (
    degrade_block_to_text,
    media_payload_placeholder,
    should_degrade_block,
)
from llm_proxy.serialization.content_parsers import (
    LiftedMediaPart,
    attach_prompt_cache_breakpoint,
    file_block_image_media_type,
    lift_tool_media,
    parse_image_block_anthropic,
    parse_text_block,
    tool_media_label,
)
from llm_proxy.serialization.context import BuildContext
from llm_proxy.serialization.responses_parts import audio_input_part, video_reference_part
from llm_proxy.serialization.responses_toolkit.namespace import (
    flatten_history_tool_name,
)
from llm_proxy.serialization.tool_arguments import (
    tool_arguments_json,
)

logger = get_logger(__name__)

# Tool result block types shared by isinstance checks in several functions.
_TOOL_RESULT_BLOCKS = (
    ToolResultBlock,
    WebSearchToolResultBlock,
    WebFetchToolResultBlock,
    CodeExecutionToolResultBlock,
    BashCodeExecutionToolResultBlock,
    TextEditorCodeExecutionToolResultBlock,
    ToolSearchToolResultBlock,
)

_DEGRADABLE_TOOL_RESULT_BLOCKS = (
    WebFetchToolResultBlock,
    CodeExecutionToolResultBlock,
    BashCodeExecutionToolResultBlock,
    TextEditorCodeExecutionToolResultBlock,
    ToolSearchToolResultBlock,
)


def _host_of(base_url: str | None) -> str:
    if not base_url:
        return ""
    try:
        return (urlparse(base_url).hostname or "").lower()
    except ValueError:
        return ""


def _supports_developer_role(context: BuildContext | None) -> bool:
    """Whether the Chat target is known to accept the ``developer`` role."""
    if context is None:
        return True
    if context.target_endpoint != "chat_completions":
        return True
    provider_type = context.provider_type or context.provider_name
    if provider_type == "openai":
        return True
    return provider_type == "openai-compatible" and _host_of(context.base_url) == "api.openai.com"


def _supports_native_custom_tools(context: BuildContext | None) -> bool:
    """Whether the Chat target carries native ``custom`` tool definitions/calls."""
    if context is None:
        return False
    if context.target_endpoint == "responses":
        return True
    provider_type = context.provider_type or context.provider_name
    if provider_type == "openai":
        return True
    return provider_type == "openai-compatible" and _host_of(context.base_url) == "api.openai.com"


def _supports_prompt_cache_breakpoint(context: BuildContext | None) -> bool:
    if context is None:
        return True
    if context.target_endpoint == "responses":
        return True
    provider_type = context.provider_type or context.provider_name
    if provider_type == "openai":
        return True
    return provider_type == "openai-compatible" and _host_of(context.base_url) == "api.openai.com"


def _effective_role_for_provider(role: str, context: BuildContext | None = None) -> str:
    """Role to send upstream, degrading ``developer`` only where unsupported."""
    if context is not None and context.role_override and role in ("system", "developer"):
        return context.role_override
    if role != "developer":
        return role
    if _supports_developer_role(context):
        return "developer"
    return "system"


def _file_block_data_uri(block: FileBlock) -> str | None:
    """The block's inline payload as a data URI, or None when it is not inline bytes.

    A provider-side ``file`` part may carry raw base64 instead of the documented
    data URI. Wrapping it needs a media type, which only the filename can supply.
    """
    file_data = block.file_data
    if not file_data or as_http_url(file_data):
        return None
    if _data_uri_media_type(file_data):
        return file_data
    media_type = image_media_type_from_name(block.filename)
    if media_type is None:
        return None
    return f"data:{media_type};base64,{file_data}"


def _file_block_is_image(block: FileBlock) -> bool:
    """Whether a ``file`` part carries an image, from its media type or its name."""
    return file_block_image_media_type(block) is not None


def _openai_tool_media_part(
    block: ContentBlock, provider_name: str, context: BuildContext | None = None
) -> LiftedMediaPart[dict[str, Any]] | None:
    """Render one tool-output block as the Chat Completions part that carries it.

    None means the target has no part for it, so the block degrades to text in the
    ``role="tool"`` message.
    """
    if isinstance(block, ImageBlock):
        if block.source.type not in ("base64", "url") or not block.source.data:
            return None
        part = _block_to_openai_part(block, provider_name, context)
        return None if part is None else LiftedMediaPart(part, is_image=True)
    if isinstance(block, FileBlock):
        part = _block_to_openai_part(block, provider_name, context)
        if part is None or part.get("type") not in ("file", "image_url"):
            return None
        return LiftedMediaPart(part, is_image=_file_block_is_image(block))
    if isinstance(block, (AudioBlock, VideoBlock, DocumentBlock)):
        part = _block_to_openai_part(block, provider_name, context)
        if part is None or part.get("type") == "text":
            return None
        return LiftedMediaPart(part, is_image=False)
    return None


def _lift_tool_result_media(
    msg: Message, context: BuildContext | None
) -> list[LiftedMediaPart[dict[str, Any]]]:
    """Media a Chat Completions tool message cannot carry.

    ``role="tool"`` accepts string content only, so images, files, audio and video
    inside multimodal tool outputs are surfaced in a following user turn.
    """
    provider_name = _context_provider_type(context)
    lifted: list[LiftedMediaPart[dict[str, Any]]] = []
    for block in msg.content:
        if not isinstance(block, ToolResultBlock) or not isinstance(block.content, list):
            continue
        _, media = lift_tool_media(
            block.content, lambda sub: _openai_tool_media_part(sub, provider_name, context)
        )
        lifted.extend(media)
    return lifted


def format_conversation(
    conv: ConversationContext, context: BuildContext | None = None
) -> list[dict[str, Any]]:
    """Convert ConversationContext to OpenAI messages format.

    Tool-result blocks become separate ``role="tool"`` messages: OpenAI format
    requires that, while the unified format allows them inside user messages.
    """
    result: list[dict[str, Any]] = []
    responses_target = context is not None and context.target_endpoint == "responses"
    pending_tool_media: list[LiftedMediaPart[dict[str, Any]]] = []

    def _flush_tool_media() -> None:
        if not pending_tool_media:
            return
        result.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": tool_media_label(pending_tool_media)},
                    *(part.part for part in pending_tool_media),
                ],
            }
        )
        pending_tool_media.clear()

    for sys_msg in conv.system_messages:
        msg_dict: dict[str, Any] = {
            "role": _effective_role_for_provider(sys_msg.role, context),
            "content": sys_msg.text_content,
        }
        if sys_msg.name is not None:
            msg_dict["name"] = sys_msg.name
        result.append(msg_dict)

    for msg in conv.messages:
        converted = _message_to_openai(msg, context)
        messages = converted if isinstance(converted, list) else [converted]
        for m in messages:
            if _is_empty_assistant_message(m):
                continue
            if m.get("role") != "tool":
                _flush_tool_media()
            result.append(m)
        if not responses_target:
            pending_tool_media.extend(_lift_tool_result_media(msg, context))

    _flush_tool_media()

    if _chat_target_forbids_file_with_media(_context_provider_type(context)):
        result = _split_mixed_file_and_media_messages(result)

    return result


def _context_provider_type(context: BuildContext | None) -> str:
    """Resolve the provider *type* (e.g. ``openrouter``) from a build context.

    ``provider_name`` is the operator-chosen label and may be arbitrary;
    ``provider_type`` carries the registered adapter type wire decisions key on.
    """
    if context is None:
        return "openai"
    return context.provider_type or context.provider_name


_CHAT_FILE_PART_TYPES = frozenset({"file"})
_CHAT_VISUAL_PART_TYPES = frozenset({"image_url", "video_url"})


def _chat_part_media_class(part: Any) -> str | None:
    """Classify a content part for the file/media co-occurrence rule."""
    if not isinstance(part, dict):
        return None
    part_type = part.get("type")
    if part_type in _CHAT_FILE_PART_TYPES:
        return "file"
    if part_type in _CHAT_VISUAL_PART_TYPES:
        return "visual"
    return None


def _split_mixed_file_and_media_messages(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Split user messages mixing a ``file`` part with image/video parts.

    Zhipu / Z.AI GLM reject a ``content`` array carrying ``file`` together with
    ``image_url`` / ``video_url``; text parts are neutral, so the message splits
    only at a file↔media boundary, preserving order.
    """
    split: list[dict[str, Any]] = []
    for message in messages:
        content = message.get("content")
        if message.get("role") != "user" or not isinstance(content, list):
            split.append(message)
            continue
        present = {part.get("type") for part in content if isinstance(part, dict)}
        if not (present & _CHAT_FILE_PART_TYPES and present & _CHAT_VISUAL_PART_TYPES):
            split.append(message)
            continue

        current: list[Any] = []
        current_class: str | None = None
        for part in content:
            media_class = _chat_part_media_class(part)
            if (
                current
                and current_class is not None
                and media_class is not None
                and media_class != current_class
            ):
                split.append({**message, "content": current})
                current = []
                current_class = None
            current.append(part)
            if media_class is not None:
                current_class = media_class
        if current:
            split.append({**message, "content": current})
    return split


def _is_empty_assistant_message(message: dict[str, Any]) -> bool:
    """True for an assistant message chat-completions providers cannot consume.

    Providers reject an assistant turn with no content and no tool calls, which
    arises when a Responses-API turn carried only encrypted reasoning (dropped
    for chat targets). Dropping such messages keeps the Chat Completions body
    valid; the reasoning survives on the internal ``ThinkingBlock`` for
    Responses round-trips. A non-empty ``reasoning_content``/``reasoning`` is
    kept (reasoning-capable providers such as DeepSeek accept it).
    """
    if message.get("role") != "assistant":
        return False
    if any(
        message.get(key) for key in ("content", "tool_calls", "function_call", "refusal", "audio")
    ):
        return False
    if message.get("reasoning_details"):
        # Details-only turn: OpenRouter returns encrypted/summary reasoning with
        # no plaintext, and the producing model requires the array back on the
        # next turn.
        return False
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    if reasoning.strip() == "tool call":
        return False
    return not reasoning.strip()


def _message_to_openai(
    msg: Message, context: BuildContext | None = None
) -> dict[str, Any] | list[dict[str, Any]]:
    """Convert one Message, splitting tool results into separate tool messages."""
    if msg.role == "tool":
        legacy_function = any(
            isinstance(block, ToolResultBlock) and block.extra.get("legacy_function")
            for block in msg.content
        )
        if legacy_function and (context is None or context.target_endpoint == "chat_completions"):
            block = next(
                b
                for b in msg.content
                if isinstance(b, ToolResultBlock) and b.extra.get("legacy_function")
            )
            return {
                "role": "function",
                "name": block.name or msg.name or "",
                "content": _tool_result_content_to_output_text(block.content),
            }
        return _tool_message_to_openai(msg)
    if msg.role == "developer":
        result = {
            "role": _effective_role_for_provider(msg.role, context),
            "content": content_to_openai_parts(msg.content, context),
        }
        if msg.name is not None:
            result["name"] = msg.name
        return result
    if msg.role == "user":
        return _user_message_to_openai(msg, context)
    if msg.role == "assistant":
        return _assistant_message_to_openai(msg, context)
    if msg.role == "system":
        if context is not None and context.role_override in ("system", "developer"):
            result = {
                "role": context.role_override,
                "content": content_to_openai_parts(msg.content, context),
            }
            if msg.name is not None:
                result["name"] = msg.name
            return result
        if context is not None and context.target_endpoint == "responses":
            result = {"role": "system", "content": content_to_openai_parts(msg.content, context)}
            if msg.name is not None:
                result["name"] = msg.name
            return result
        if _supports_developer_role(context):
            result = {"role": "system", "content": content_to_openai_parts(msg.content, context)}
            if msg.name is not None:
                result["name"] = msg.name
            return result
        # Mid-conversation system messages (Anthropic mid_conv_system) are not
        # supported by most OpenAI-format providers: degrade to a user message
        # wrapped in XML tags to preserve semantic intent.
        sys_text = _content_to_string(msg.content)
        if sys_text:
            wrapped = f"<system-prompt>\n{sys_text}\n</system-prompt>"
        else:
            wrapped = "<system-prompt></system-prompt>"
        return {"role": "user", "content": wrapped}

    return {"role": msg.role, "content": content_to_openai_parts(msg.content, context)}


def _tool_message_to_openai(msg: Message) -> dict[str, Any]:
    """Convert a tool message, concatenating text and degrading non-text blocks."""
    tool_msg: dict[str, Any] = {"role": msg.role}
    content_text = ""
    tool_call_id = ""
    for block in msg.content:
        if isinstance(block, ToolResultBlock):
            content_text = _tool_result_content_to_output_text(block.content)
            if block.is_error:
                content_text = f"Error: {content_text}"
            tool_call_id = block.tool_use_id
            break
        if isinstance(block, ToolUseBlock):
            tool_call_id = block.id
            break
    tool_msg["content"] = content_text
    tool_msg["tool_call_id"] = tool_call_id
    if msg.name is not None:
        tool_msg["name"] = msg.name
    return tool_msg


def _tool_result_content_to_output_text(content: Any) -> str:
    """Convert tool result content to one output string (text joined, non-text degraded).

    The string-only ``function_call_output.output`` field cannot carry images,
    so they become placeholders instead of being silently lost.
    """
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, TextBlock):
                if block.text:
                    parts.append(block.text)
            else:
                degraded = degrade_block_to_text(block)
                if degraded:
                    parts.append(degraded)
        return " ".join(parts)

    return str(content) if content is not None else ""


def _user_message_to_openai(
    msg: Message, context: BuildContext | None = None
) -> dict[str, Any] | list[dict[str, Any]]:
    """Convert a user message; embedded tool results become separate ``role="tool"``
    messages (Anthropic format nests tool results in user messages, OpenAI
    format requires them split out)."""
    tool_results: list[Any] = []
    other_blocks: list[Any] = []

    for block in msg.content:
        if isinstance(
            block,
            _TOOL_RESULT_BLOCKS,
        ):
            tool_results.append(block)
        else:
            other_blocks.append(block)

    if not tool_results:
        content = content_to_openai_parts(msg.content, context)
        result: dict[str, Any] = {"role": msg.role, "content": content}
        if msg.name is not None:
            result["name"] = msg.name
        return result

    result_messages: list[dict[str, Any]] = []

    # Tool results must immediately follow the assistant's tool_calls; a user
    # turn inserted before them makes Chat Completions reject the request.
    for tr in tool_results:
        tool_msg = _tool_result_to_openai_tool_message(tr, msg.name)
        result_messages.append(tool_msg)

    if other_blocks:
        user_content = content_to_openai_parts(other_blocks, context)
        user_msg: dict[str, Any] = {"role": "user", "content": user_content}
        if msg.name is not None:
            user_msg["name"] = msg.name
        result_messages.append(user_msg)

    return result_messages


def _tool_result_to_openai_tool_message(block: Any, name: str | None = None) -> dict[str, Any]:
    content = getattr(block, "content", "")
    if isinstance(content, list):
        content = _content_to_string(content)
    elif not isinstance(content, str):
        content = str(content) if content is not None else ""

    tool_msg: dict[str, Any] = {
        "role": "tool",
        "tool_call_id": getattr(block, "tool_use_id", ""),
        "content": content,
    }
    if name is not None:
        tool_msg["name"] = name
    if getattr(block, "is_error", False):
        tool_msg["content"] = f"Error: {content}"
    caller = getattr(block, "caller", None)
    if caller:
        tool_msg["caller"] = {"type": caller.type}
        if caller.tool_id:
            tool_msg["caller"]["tool_id"] = caller.tool_id
    return tool_msg


def _supports_mistral_prefix(context: BuildContext | None) -> bool:
    if context is None:
        return True
    return (
        context.target_endpoint == "chat_completions"
        and _context_provider_type(context) == "mistral"
    )


def _assistant_message_to_openai(
    msg: Message, context: BuildContext | None = None
) -> dict[str, Any] | list[dict[str, Any]]:
    """Convert an assistant message; ThinkingBlock rides as ``reasoning_content``
    and tool results become separate tool messages."""
    tool_result_blocks: list[Any] = []

    reasoning_parts: list[str] = []
    reasoning_signatures: list[str] = []
    reasoning_details: list[dict[str, Any]] = []
    content_parts: list[dict[str, Any]] = []
    tool_calls: list[dict[str, Any]] = []
    message: dict[str, Any] = {"role": msg.role}

    for block in msg.content:
        if isinstance(block, TextBlock):
            content_parts.append({"type": "text", "text": block.text})
        elif isinstance(block, ImageBlock):
            # Assistant images have no faithful wire shape on either target (chat
            # assistant content is text-only; Responses assistant input content
            # is ``output_text``/``refusal``); keep a placeholder instead of
            # dropping the block silently.
            degraded = degrade_block_to_text(block)
            if degraded:
                content_parts.append({"type": "text", "text": degraded})
        elif isinstance(block, ThinkingBlock):
            if block.thinking:
                reasoning_parts.append(block.thinking)
            if block.signature:
                reasoning_signatures.append(block.signature)
            details = block.extra.get("reasoning_details")
            if isinstance(details, list):
                reasoning_details.extend(details)
        elif isinstance(block, RedactedThinkingBlock):
            # The opaque payload is not text: sending it as ``reasoning_content``
            # would feed another vendor's ciphertext to the model as reasoning, and
            # the chat wire has no field that verifies it. The admission seam drops
            # the block for this wire; only its structured details survive.
            details = block.extra.get("reasoning_details")
            if isinstance(details, list):
                reasoning_details.extend(details)
        elif isinstance(block, (ToolUseBlock, ServerToolUseBlock)):
            # Flatten history call names on chat targets so they match the
            # flattened tool definitions sent upstream (models echo the history
            # name); Responses targets keep original names.
            tc_name = block.name
            if context is not None and context.namespace_map:
                tc_name = flatten_history_tool_name(
                    context.namespace_map,
                    tc_name,
                    namespace=getattr(block, "namespace", None),
                )
            if (
                isinstance(block, ToolUseBlock)
                and block.extra.get("legacy_function_call")
                and (context is None or context.target_endpoint == "chat_completions")
            ):
                message["function_call"] = {
                    "name": block.name,
                    "arguments": tool_arguments_json(block, canonical=False),
                }
                continue
            tc: dict[str, Any] = {
                "id": block.id,
                "type": "function",
                "function": {
                    "name": tc_name,
                    # Canonical arguments keep a re-encoded call byte-identical
                    # across turns so upstream prefix/prompt caches keep hitting.
                    "arguments": tool_arguments_json(block),
                },
            }
            if isinstance(block, ToolUseBlock) and block.extra.get("thought_signature"):
                tc["thought_signature"] = block.extra["thought_signature"]
            tool_calls.append(tc)
        elif isinstance(block, CustomToolUseBlock):
            if _supports_native_custom_tools(context):
                custom_name = flatten_history_tool_name(
                    context.namespace_map if context else None,
                    block.name,
                    namespace=(block.extra or {}).get("namespace"),
                )
                tool_calls.append(
                    {
                        "id": block.id,
                        "type": "custom",
                        "custom": {
                            "name": custom_name,
                            "input": block.input,
                        },
                    }
                )
            else:
                inner = block.input
                if isinstance(inner, str):
                    inner = canonical_json_string_if_parseable(inner)
                tool_calls.append(
                    {
                        "id": block.id,
                        "type": "function",
                        "function": {
                            "name": flatten_history_tool_name(
                                context.namespace_map if context else None, block.name
                            ),
                            "arguments": canonical_json_string({"content": inner}),
                        },
                    }
                )
        elif isinstance(block, AudioBlock):
            source = block.source
            if (
                source is not None
                and source.id
                and not source.data
                and context is not None
                and context.target_endpoint == "chat_completions"
                and _supports_native_custom_tools(context)
            ):
                message["audio"] = {"id": source.id}
            else:
                degraded = degrade_block_to_text(block)
                if degraded:
                    content_parts.append({"type": "text", "text": degraded})
        elif isinstance(block, RefusalBlock):
            if context is not None and context.target_endpoint == "responses":
                content_parts.append({"type": "refusal", "refusal": block.refusal})
            else:
                message["refusal"] = block.refusal
        elif isinstance(
            block,
            _TOOL_RESULT_BLOCKS,
        ):
            tool_result_blocks.append(block)

    non_empty_parts = [
        p
        for p in content_parts
        if p.get("type") != "text" or (isinstance(p.get("text"), str) and p["text"])
    ]
    has_tool_side = bool(tool_calls) or any(
        key in message for key in ("function_call", "refusal", "audio")
    )
    if not non_empty_parts and has_tool_side or not content_parts and has_tool_side:
        content_parts = []
    else:
        content_parts = non_empty_parts
    use_structured = tool_calls or any(p.get("type") != "text" for p in content_parts)

    result: dict[str, Any] = {"role": msg.role}

    if use_structured:
        if content_parts:
            result["content"] = content_parts
        elif has_tool_side:
            result["content"] = None
        if tool_calls:
            result["tool_calls"] = tool_calls
    else:
        text_content = " ".join(p.get("text", "") for p in content_parts if p.get("type") == "text")
        if text_content:
            result["content"] = text_content
        elif has_tool_side:
            result["content"] = None

    for key in ("function_call", "refusal", "audio"):
        if key in message:
            result[key] = message[key]

    if reasoning_parts:
        result["reasoning_content"] = " ".join(reasoning_parts)
    elif tool_calls:
        restored = _restore_reasoning_from_cache(
            tool_calls, tenant=context.tenant_id if context is not None else None
        )
        if restored:
            result["reasoning_content"] = restored
            logger.info(
                f"Converter: restored reasoning from cache for {len(tool_calls)} tool call(s)"
            )
    if reasoning_signatures:
        result["reasoning_signature"] = "".join(reasoning_signatures)
    if reasoning_details and (context is None or context.target_endpoint != "responses"):
        # OpenRouter's structured reasoning array, echoed verbatim: the client
        # sent it and the chat message schema tolerates the extra field (Responses
        # targets' items have no such key, so not for them).
        result["reasoning_details"] = reasoning_details

    if msg.name is not None:
        result["name"] = msg.name

    if msg.provider_extra and _supports_mistral_prefix(context):
        prefix = msg.provider_extra.get("prefix")
        if isinstance(prefix, bool):
            result["prefix"] = prefix

    if not tool_result_blocks:
        return result

    result_messages: list[dict[str, Any]] = [result]

    for tr in tool_result_blocks:
        tool_msg = _tool_result_to_openai_tool_message(tr, msg.name)
        result_messages.append(tool_msg)

    return result_messages


def _restore_reasoning_from_cache(
    tool_calls: list[dict[str, Any]], *, tenant: str | None = None
) -> str | None:
    from llm_proxy.core.reasoning_cache import get as _cache_get

    for tc in tool_calls:
        cid = tc.get("id")
        if cid:
            reasoning = _cache_get(cid, tenant=tenant)
            if reasoning:
                return reasoning
    return None


def _content_to_string(content: list[Any]) -> str:
    result: list[str] = []
    for block in content:
        if isinstance(block, TextBlock):
            result.append(block.text)
        elif isinstance(block, ToolResultBlock):
            if isinstance(block.content, str):
                result.append(block.content)
            elif isinstance(block.content, list):
                result.append(_content_to_string(block.content))
        elif isinstance(block, WebSearchResultContentBlock):
            result.append(f"[{block.title}]({block.url})")
        elif not isinstance(block, ImageBlock):
            # Chat Completions tool content is a string: a document, file, audio
            # or video has no structured slot there, so keep a placeholder rather
            # than dropping it silently. Images are lifted to a user turn instead.
            degraded = degrade_block_to_text(block)
            if degraded:
                result.append(degraded)
    return "".join(result)


def _make_media_url(source: Any, default_media_type: str) -> str:
    """Build a ``data:`` URL (defaulting the media type) or pass the raw URL/file id."""
    if source.type == "base64":
        media_type = source.media_type or default_media_type
        return f"data:{media_type};base64,{source.data}"
    return source.data


#: Chat Completions ``input_audio.format`` values OpenAI accepts (that part takes
#: these two containers only).
_CHAT_AUDIO_FORMATS: frozendict[str, str] = frozendict(
    {
        "audio/wav": "wav",
        "audio/x-wav": "wav",
        "audio/wave": "wav",
        "audio/mpeg": "mp3",
        "audio/mp3": "mp3",
    }
)


#: OpenRouter names raw PCM ``pcm16``/``pcm24``; the format states the sample layout.
#: ``audio/pcm`` names no depth at all, and ``audio/L16``/``audio/L24`` are big-endian
#: per RFC 3551 while the API reads little-endian samples, so none of the three can be
#: relabelled without risking garbled audio: they degrade instead.
_OPENROUTER_DEPTHLESS_PCM: frozenset[str] = frozenset({"pcm", "l16", "l24"})


def _openrouter_audio_format(media_type: str) -> str | None:
    """OpenRouter's container name for a media type, or None when it cannot be named.

    Its ``input_audio.format`` takes wav, mp3, aiff, aac, ogg, flac, m4a and
    pcm16/pcm24 (https://openrouter.ai/docs/guides/overview/multimodal/audio),
    so the container is derived instead of read from OpenAI's two-value enum.
    """
    container = media_type.rsplit("/", 1)[-1].lower().removeprefix("x-")
    if container in _OPENROUTER_DEPTHLESS_PCM:
        return None
    return {"mpeg": "mp3", "mp4": "m4a", "vorbis": "ogg", "wave": "wav"}.get(container, container)


def _chat_input_audio_part(block: AudioBlock, provider_name: str) -> dict[str, Any] | None:
    """Chat Completions ``input_audio`` part, or None when the wire cannot carry it.

    ``input_audio`` takes inline base64 only: a ``url`` or ``file_id`` source has
    no field there, and a container outside the provider's set cannot be named.
    """
    source = block.source
    if source.type != "base64" or not source.data:
        return None
    media_type = (source.media_type or "audio/wav").lower()
    if provider_name == "openrouter":
        audio_format = _openrouter_audio_format(media_type)
    else:
        audio_format = _CHAT_AUDIO_FORMATS.get(media_type)
    if audio_format is None:
        return None
    return {
        "type": "input_audio",
        "input_audio": {"data": source.data, "format": audio_format},
    }


# Per-provider document/file mapping on the Chat Completions wire.
#
# Chat Completions has no single ``file`` shape: OpenAI, OpenRouter and Zhipu
# (Z.AI) nest it under a ``file`` object, DeepSeek uses top-level keys, Mistral
# spells documents ``document_url``, and only some providers accept an external
# URL at all. ``_CHAT_FILE_TARGETS`` is the single source of truth for that
# matrix. A provider absent from the table has no document content part on its
# Chat Completions endpoint, so documents degrade per
# ``unsupported_block_policy``.
#
# Evidence (official docs):
# - OpenAI: ``file`` = {file_data (base64), file_id, filename}, PDF only, no URL
#   (https://developers.openai.com/api/docs/guides/file-inputs).
# - OpenRouter: ``file.file_data`` is documented as "base64 data URL or URL"
#   (https://openrouter.ai/docs/guides/overview/multimodal/pdfs).
# - Zhipu / Z.AI GLM: ``file`` accepts file_url / file_data / file_id
#   (https://docs.z.ai/api-reference/llm/chat-completion).
# - Mistral: ``{"type": "document_url", "document_url": <url-or-data-uri>}``
#   (https://docs.mistral.ai/studio/document-processing/document_qna).
# - DeepSeek: top-level ``file`` part for images and Files-API ids, no URL
#   (https://api-docs.deepseek.com/guides/vision).
# - xAI / Qwen / Moonshot / MiniMax: no document content part on
#   /chat/completions (documents only via Responses / file-extract APIs), so
#   they stay out of the table and degrade.
#
# GLM additionally forbids a ``file`` part in the same message as an image or
# video part; see ``no_file_with_media`` and
# ``_split_mixed_file_and_media_messages``.


@dataclass(frozen=True)
class _ChatFileTarget:
    """How one provider carries a document/file on the Chat Completions wire."""

    style: Literal["nested_file", "top_level_file", "document_url"]
    #: Field that may hold an external URL (``file_data`` / ``file_url`` /
    #: ``document_url``), or ``None`` when the provider rejects URL sources.
    url_field: str | None
    #: Whether a Files-API ``file_id`` reference is accepted.
    file_id: bool
    accepts_pdf: bool
    #: Non-PDF documents (docx, xlsx, text, …).
    accepts_other_documents: bool
    #: Images carried through the ``file`` part (normally ``image_url``).
    accepts_images: bool
    #: Whether a ``file`` part may not share a message with ``image_url`` /
    #: ``video_url`` (Zhipu / Z.AI GLM), requiring the message to be split.
    no_file_with_media: bool = False


_CHAT_FILE_TARGETS: frozendict[str, _ChatFileTarget] = frozendict(
    {
        # OpenAI Chat Completions: PDF only, base64 or Files-API id, never a URL.
        "openai": _ChatFileTarget(
            style="nested_file",
            url_field=None,
            file_id=True,
            accepts_pdf=True,
            accepts_other_documents=False,
            accepts_images=False,
        ),
        # The generic OpenAI-compatible adapter speaks the same wire shape as OpenAI
        # (its base URL is operator-supplied), so it inherits OpenAI's file rules.
        "openai-compatible": _ChatFileTarget(
            style="nested_file",
            url_field=None,
            file_id=True,
            accepts_pdf=True,
            accepts_other_documents=False,
            accepts_images=False,
        ),
        # OpenRouter's file parser accepts URLs in ``file_data`` and converts a
        # broad set of document types server-side.
        "openrouter": _ChatFileTarget(
            style="nested_file",
            url_field="file_data",
            file_id=True,
            accepts_pdf=True,
            accepts_other_documents=True,
            accepts_images=True,
        ),
        # Zhipu / Z.AI GLM: nested ``file`` object with a dedicated ``file_url``, and
        # a ``file`` part may not be mixed with an image/video part in one message.
        "zai": _ChatFileTarget(
            style="nested_file",
            url_field="file_url",
            file_id=True,
            accepts_pdf=True,
            accepts_other_documents=True,
            accepts_images=False,
            no_file_with_media=True,
        ),
        "zai-coding": _ChatFileTarget(
            style="nested_file",
            url_field="file_url",
            file_id=True,
            accepts_pdf=True,
            accepts_other_documents=True,
            accepts_images=False,
            no_file_with_media=True,
        ),
        "zhipu": _ChatFileTarget(
            style="nested_file",
            url_field="file_url",
            file_id=True,
            accepts_pdf=True,
            accepts_other_documents=True,
            accepts_images=False,
            no_file_with_media=True,
        ),
        "zhipu-coding": _ChatFileTarget(
            style="nested_file",
            url_field="file_url",
            file_id=True,
            accepts_pdf=True,
            accepts_other_documents=True,
            accepts_images=False,
            no_file_with_media=True,
        ),
        # Mistral: a flat ``document_url`` string (URL or base64 data URI).
        "mistral": _ChatFileTarget(
            style="document_url",
            url_field="document_url",
            file_id=False,
            accepts_pdf=True,
            accepts_other_documents=True,
            accepts_images=False,
        ),
        # DeepSeek: top-level file part, images and Files-API ids only.
        "deepseek": _ChatFileTarget(
            style="top_level_file",
            url_field=None,
            file_id=True,
            accepts_pdf=False,
            accepts_other_documents=False,
            accepts_images=True,
        ),
    }
)


def _chat_target_forbids_file_with_media(provider_name: str) -> bool:
    """Whether the provider rejects ``file`` alongside image/video parts."""
    target = _CHAT_FILE_TARGETS.get(provider_name)
    return target is not None and target.no_file_with_media


def chat_document_url_needs_download(provider_name: str) -> bool:
    """Whether URL document sources must be downloaded and inlined.

    True when the provider has no URL field on its ``file`` part but does accept
    the inlined form (OpenAI and the generic ``openai-compatible`` adapter carry
    base64 only). Providers taking a URL directly keep it; providers with no
    document part at all cannot be helped by inlining.
    """
    target = _CHAT_FILE_TARGETS.get(provider_name)
    if target is None or target.url_field is not None:
        return False
    return target.accepts_pdf or target.accepts_other_documents


def chat_file_media_type_accepted(provider_name: str, media_type: str) -> bool:
    target = _CHAT_FILE_TARGETS.get(provider_name)
    return target is not None and _accepts_chat_file_media_type(target, media_type)


def _accepts_chat_file_media_type(target: _ChatFileTarget, media_type: str) -> bool:
    normalized = normalize_media_type(media_type)
    if normalized.startswith("image/"):
        return target.accepts_images
    if normalized == "application/pdf":
        return target.accepts_pdf
    return target.accepts_other_documents


def _data_uri_media_type(value: str) -> str | None:
    """Return the media type of a ``data:`` URI, or None when it is not one."""
    if value[:5].lower() != "data:":
        return None
    header = value[5:].split(",", 1)[0]
    media_type = normalize_media_type(header)
    return media_type or None


def _render_chat_file_part(
    target: _ChatFileTarget,
    *,
    data_uri: str | None = None,
    url: str | None = None,
    file_id: str | None = None,
    filename: str | None = None,
) -> dict[str, Any] | None:
    """Render a document/file part for *target*, or None when unrepresentable.

    A URL source is refused when the provider has no URL field, and a
    ``file_id`` when the provider has no Files API; the caller then degrades the
    block instead of forwarding a field the upstream rejects.
    """
    if target.style == "document_url":
        value = url or data_uri
        if value is None:
            return None
        return {"type": "document_url", "document_url": value}

    file_dict: dict[str, Any] = {}
    has_content = False
    if url is not None:
        if target.url_field is None:
            return None
        file_dict[target.url_field] = url
        has_content = True
    elif data_uri is not None:
        file_dict["file_data"] = data_uri
        has_content = True
    if file_id is not None:
        if not target.file_id:
            return None
        file_dict["file_id"] = file_id
        has_content = True
    if not has_content:
        # ``filename`` alone is not a file input; degrade instead of emitting a
        # ``file`` part the upstream cannot resolve.
        return None
    if filename:
        file_dict["filename"] = filename
    if target.style == "top_level_file":
        return {"type": "file", **file_dict}
    return {"type": "file", "file": file_dict}


def _unrepresentable_media(
    block: ContentBlock,
    provider_name: str,
    context: BuildContext | None,
    *,
    reason: str,
) -> dict[str, Any]:
    """Degrade a media payload the target wire cannot carry, or fail under ``error``.

    ``drop``/``degrade`` keep the documented placeholder (ADR-0070: the client must
    see that media was sent rather than the block disappearing); ``error`` turns the
    same payload into a 400 naming the provider. The placeholder names the media
    type, never an upstream handle the receiving provider cannot resolve.
    """
    policy = context.unsupported_block_policy if context else "drop"
    text = media_payload_placeholder(
        block, provider_name=provider_name, policy=policy, reason=reason
    )
    logger.warning(
        "The target wire cannot carry this media payload, degrading to text",
        extra={"provider": provider_name, "reason": reason},
    )
    return {"type": "text", "text": text}


def _block_to_openai_part(
    block: Any, provider_name: str, context: BuildContext | None = None
) -> dict[str, Any] | None:
    """Convert one content block to an OpenAI part dict, or None when the caller
    must handle degradation."""
    converted = try_convert_block(block)
    if converted is not None:
        block = converted

    if isinstance(block, TextBlock):
        return {"type": "text", "text": block.text}

    if isinstance(block, ImageBlock):
        url = _make_media_url(block.source, "image/png")
        image_url: dict[str, Any] = {"url": url}
        # ``detail`` is an optional enum (auto/low/high); an explicit null is
        # off-schema for strict OpenAI-compatible providers, so omit it.
        if block.detail is not None:
            image_url["detail"] = block.detail
        return {"type": "image_url", "image_url": image_url}

    if isinstance(block, AudioBlock):
        part = _chat_input_audio_part(block, provider_name)
        if part is not None:
            return part
        return _unrepresentable_media(
            block,
            provider_name,
            context,
            reason=f"no inline {block.source.media_type or 'audio'} source field",
        )

    if isinstance(block, FileBlock):
        target = _CHAT_FILE_TARGETS.get(provider_name)
        file_url = block.file_url
        file_data = block.file_data
        # Chat Completions callers (and the pre-split Responses mapping)
        # put an external URL in ``file_data``; treat it as a URL source so
        # each provider gets it in the field it actually accepts.
        if as_http_url(file_data):
            file_url = file_url or file_data
            file_data = None
        data_uri = _file_block_data_uri(block) if file_data is not None else None
        media_type = _data_uri_media_type(data_uri) if data_uri is not None else None
        is_image = _file_block_is_image(block)
        # A provider whose ``file`` part cannot carry images must not receive one
        # through it (Mistral's ``document_url``, OpenAI's PDF-only ``file``):
        # fall through to ``image_url``, which every chat wire understands.
        if target is not None and (not is_image or target.accepts_images):
            target_file_data = data_uri
            if (
                target_file_data is not None
                and media_type is not None
                and not _accepts_chat_file_media_type(target, media_type)
            ):
                target_file_data = None
            part = _render_chat_file_part(
                target,
                data_uri=target_file_data,
                url=file_url,
                file_id=block.file_id,
                filename=block.filename,
            )
            if part is not None:
                return part
        # No usable ``file`` part (the provider has none, or rejects this source):
        # an image-bearing FileBlock rides as ``image_url`` instead of disappearing.
        if is_image:
            url = data_uri or file_url
            if url:
                image_url: dict[str, Any] = {"url": url}
                if block.detail in ("low", "high", "auto"):
                    image_url["detail"] = block.detail
                return {"type": "image_url", "image_url": image_url}
        # The provider has no ``file`` part for this source and it carries no image:
        # the policy decides, so ``error`` fails instead of the block vanishing.
        return _unrepresentable_media(
            block,
            provider_name,
            context,
            reason="no file part on this wire accepts the payload",
        )

    if isinstance(block, DocumentBlock):
        if block.source.type == "text":
            doc_data = block.source.data
            doc_text = doc_data if isinstance(doc_data, str) else str(doc_data)
            return {"type": "text", "text": doc_text}
        target = _CHAT_FILE_TARGETS.get(provider_name)
        # A provider whose file part carries no documents at all (DeepSeek is
        # images-only) must degrade a document block whatever its source type.
        if target is not None and (target.accepts_pdf or target.accepts_other_documents):
            if block.source.type == "base64":
                media_type = block.source.media_type or "application/pdf"
                if _accepts_chat_file_media_type(target, media_type):
                    part = _render_chat_file_part(
                        target,
                        data_uri=f"data:{media_type};base64,{block.source.data}",
                        filename=block.title,
                    )
                    if part is not None:
                        return part
            elif block.source.type == "url":
                # Anthropic URL document sources are PDFs. Providers without a
                # URL field refuse rather than mislabel the URL as base64.
                part = _render_chat_file_part(target, url=block.source.data, filename=block.title)
                if part is not None:
                    return part
            elif block.source.type == "file_id":
                part = _render_chat_file_part(
                    target, file_id=block.source.data, filename=block.title
                )
                if part is not None:
                    return part
        return _unrepresentable_media(
            block,
            provider_name,
            context,
            reason="no file part on this wire accepts the document",
        )

    if isinstance(block, VideoBlock):
        if block.source.type in ("url", "base64"):
            url = _make_media_url(block.source, "video/mp4")
            return {"type": "video_url", "video_url": {"url": url}}
        # A ``file_id`` / ``video_id`` reference resolves nowhere on this wire.
        return _unrepresentable_media(
            block,
            provider_name,
            context,
            reason="a video reference has no addressable field",
        )

    if isinstance(block, WebSearchResultContentBlock):
        return {"type": "text", "text": f"[{block.title}]({block.url})"}

    if isinstance(block, MidConversationSystemBlock):
        sys_text = _content_to_string(block.content)
        if sys_text:
            return {"type": "text", "text": sys_text}
        return None

    if isinstance(block, _DEGRADABLE_TOOL_RESULT_BLOCKS):
        result_text = (
            _content_to_string(block.content)
            if isinstance(block.content, list)
            else str(block.content or "")
        )
        if result_text:
            return {"type": "text", "text": result_text}
        return None

    if isinstance(block, SearchResultBlock):
        search_text = (
            _content_to_string(block.content)
            if isinstance(block.content, list)
            else str(block.content or "")
        )
        if search_text:
            return {"type": "text", "text": search_text}
        return None

    if isinstance(block, ContainerUploadBlock):
        upload_text = block.filename or block.file_id or "[Container upload]"
        return {"type": "text", "text": upload_text}

    if isinstance(block, ToolReferenceBlock):
        ref_text = block.tool_name or block.tool_id or "[Tool reference]"
        return {"type": "text", "text": ref_text}

    if isinstance(block, RawBlock):
        if block.provider_type.startswith("openai:"):
            return block.data
        return {"type": "text", "text": f"[Raw block: {block.provider_type}]"}

    return None


def _block_to_responses_part(block: Any) -> dict[str, Any] | None:
    """Responses content part for blocks whose Chat Completions shape loses
    information (no ``file_id`` image source, no ``file_url`` field, no per-file
    ``detail``). Returns None for blocks the chat shape represents faithfully;
    the provider serializer rewrites those part types afterwards.
    """
    if isinstance(block, ImageBlock) and block.source.type == "file_id":
        part: dict[str, Any] = {"type": "input_image", "file_id": block.source.data}
        if block.detail is not None:
            part["detail"] = block.detail
        return part

    if isinstance(block, FileBlock):
        part = {"type": "input_file"}
        for key, value in (
            ("file_url", block.file_url),
            ("file_data", block.file_data),
            ("file_id", block.file_id),
            ("filename", block.filename),
            ("detail", block.detail),
        ):
            if value is not None:
                part[key] = value
        return part

    if isinstance(block, DocumentBlock) and block.source.type in ("base64", "url", "file_id"):
        part = {"type": "input_file"}
        if block.source.type == "base64":
            media_type = block.source.media_type or "application/pdf"
            part["file_data"] = f"data:{media_type};base64,{block.source.data}"
        elif block.source.type == "url":
            part["file_url"] = block.source.data
        else:
            part["file_id"] = block.source.data
        if block.title:
            part["filename"] = block.title
        return part

    if isinstance(block, AudioBlock):
        return audio_input_part(block)

    if isinstance(block, VideoBlock):
        return video_reference_part(block)

    return None


def _document_content_to_parts(
    block: DocumentBlock, context: BuildContext | None
) -> list[dict[str, Any]]:
    """Convert an Anthropic ``document`` ``content`` source into OpenAI parts.

    ``DocumentSource.data`` holds a plain string or a list of ``text``/``image``
    chunks; the generic ``_block_to_openai_part`` path ``str()``-ed the list,
    dropping nested images, so parse the chunks through the normal path instead.
    """
    data = block.source.data
    if isinstance(data, str):
        return [{"type": "text", "text": data}] if data else []
    if not isinstance(data, list):
        return [{"type": "text", "text": str(data)}] if data else []

    nested: list[Any] = []
    for chunk in data:
        if isinstance(chunk, str):
            if chunk:
                nested.append(TextBlock(text=chunk))
            continue
        if not isinstance(chunk, dict):
            continue
        text_block = parse_text_block(chunk)
        if text_block is not None:
            nested.append(text_block)
            continue
        image_block = parse_image_block_anthropic(chunk)
        if image_block is not None:
            nested.append(image_block)
            continue
        # Unknown chunk type: keep a placeholder so nothing is lost silently.
        nested.append(TextBlock(text=f"[{chunk.get('type', 'content')}]"))

    if not nested:
        return []
    converted = content_to_openai_parts(nested, context)
    if isinstance(converted, str):
        return [{"type": "text", "text": converted}] if converted else []
    return converted


def content_to_openai_parts(
    content: list[Any], context: BuildContext | None = None
) -> list[dict[str, Any]] | str:
    """Convert content blocks to OpenAI parts (a plain string when text-only)."""
    parts: list[dict[str, Any]] = []
    policy = context.unsupported_block_policy if context else "drop"
    provider_name = _context_provider_type(context)
    supported_blocks = context.supported_content_blocks if context else frozenset()
    responses_target = context is not None and context.target_endpoint == "responses"
    # Explicit prompt-cache breakpoints are an OpenAI-dialect feature. Only the
    # native OpenAI provider/official host and Responses targets accept the
    # content-part field; every other Chat Completions provider rejects it.
    breakpoint_supported = _supports_prompt_cache_breakpoint(context)

    for block in content:
        if responses_target:
            if isinstance(block, VideoBlock) and block.source.type not in (
                "file_id",
                "video_id",
            ):
                # The Responses API accepts only a video reference; a URL or inline
                # payload has no part there, so the policy decides (and ``error``
                # fails instead of the later rewrite hiding the loss).
                parts.append(
                    _unrepresentable_media(
                        block,
                        provider_name,
                        context,
                        reason="the Responses API has no video part for a URL or inline payload",
                    )
                )
                continue
            # Blocks whose Chat Completions shape loses information (file_id
            # images, file URLs, file detail) are built directly in Responses
            # form while the block is still available.
            responses_part = _block_to_responses_part(block)
            if responses_part is not None:
                attach_prompt_cache_breakpoint(
                    responses_part, block, supported=breakpoint_supported
                )
                parts.append(responses_part)
                continue

        if isinstance(block, DocumentBlock) and block.source.type == "content":
            # ``content`` sources may carry a list of nested text/image chunks;
            # expand them into parts instead of str()-ing the list.
            parts.extend(_document_content_to_parts(block, context))
            continue

        if isinstance(block, ImageBlock) and block.source.type == "file_id":
            # Chat Completions has no file_id image source. Degrade instead of
            # emitting the raw id as an ``image_url`` (a bad URL upstream).
            parts.append(
                _unrepresentable_media(
                    block,
                    provider_name,
                    context,
                    reason="Chat Completions has no file_id image source",
                )
            )
            continue

        part = _block_to_openai_part(block, provider_name, context)
        if part is not None:
            attach_prompt_cache_breakpoint(part, block, supported=breakpoint_supported)
            parts.append(part)
        else:
            is_supported = supported_blocks is not None and type(block) in supported_blocks
            if not is_supported and not should_degrade_block(
                policy, block, provider_name, supported_blocks=supported_blocks
            ):
                continue
            degraded = degrade_block_to_text(block)
            if degraded:
                parts.append({"type": "text", "text": degraded})

    if len(parts) == 1 and parts[0].get("type") == "text" and set(parts[0]) <= {"type", "text"}:
        return parts[0].get("text", "")
    return parts
