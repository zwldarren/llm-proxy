"""OpenResponses wire format (``POST /v1/responses``) ↔ InternalRequest/InternalResponse.

Stored responses keep their input items so a ``previous_response_id`` continuation
replays them faithfully (see ``replay.replay_stored_response``)."""

import logging
import secrets
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from typing import Any

import orjson

from llm_proxy.core.reasoning_cache import try_cache_reasoning_from_responses_output
from llm_proxy.core.reasoning_credentials import (
    tag_credential,
    untag_block_credential,
)
from llm_proxy.core.thinking import normalize_thinking
from llm_proxy.core.utils import (
    create_image_source_from_url,
    generate_response_id,
    parse_data_uri,
)
from llm_proxy.models import (
    ContentBlock,
    ConversationContext,
    InternalRequest,
    InternalResponse,
    Message,
    SystemMessage,
    TextBlock,
    ToolChoice,
    ToolChoiceFunction,
    ToolChoiceSpec,
    ToolDefinition,
)
from llm_proxy.models.content_blocks import (
    TOOL_CALL_BLOCK_TYPES,
    AudioBlock,
    CustomToolUseBlock,
    DocumentBlock,
    FileBlock,
    ImageBlock,
    RedactedThinkingBlock,
    RefusalBlock,
    ServerToolUseBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    VideoBlock,
)
from llm_proxy.models.content_blocks.anthropic_builtin import (
    BashCodeExecutionToolResultBlock,
    CodeExecutionToolResultBlock,
    TextEditorCodeExecutionToolResultBlock,
    ToolSearchToolResultBlock,
    WebFetchToolResultBlock,
    WebSearchToolResultBlock,
)
from llm_proxy.models.params import GenerationParams, OpenAISpecificParams
from llm_proxy.models.tools import is_web_search_tool_name
from llm_proxy.models.types import ResponseFormat
from llm_proxy.protocols.openresponses.schemas import ResponsesRequest
from llm_proxy.protocols.openresponses.usage_payload import build_usage_payload
from llm_proxy.protocols.registry import register_protocol_serializer
from llm_proxy.protocols.serializer_base import ProtocolSerializer
from llm_proxy.serialization._shared_degradation import (
    document_output_placeholder,
    file_output_placeholder,
    media_output_placeholder,
)
from llm_proxy.serialization.content_parsers import (
    REDACTED_THINKING_TEXT,
    attach_prompt_cache_breakpoint,
    collapse_text_blocks,
    extract_image_reference,
    extract_prompt_cache_breakpoint,
    unparseable_image_placeholder,
)
from llm_proxy.serialization.format_context import FormatContext
from llm_proxy.serialization.openai.response_fields import RESPONSE_PASSTHROUGH_KEYS
from llm_proxy.serialization.responses_parts import audio_input_part, video_reference_part
from llm_proxy.serialization.responses_toolkit import (
    NamespaceMapping,
    extract_reasoning_text,
    extract_summary_text,
    flatten_history_tool_name,
    generate_item_id,
    restore_tool_name,
)
from llm_proxy.serialization.responses_toolkit import (
    parse_function_tool as _parse_tool,
)
from llm_proxy.serialization.tool_arguments import (
    RAW_ARGUMENTS_KEY,
    parse_wire_tool_arguments,
)

logger = logging.getLogger(__name__)

# Audio format to media type mapping for legacy ``input_audio.format`` strings.
_AUDIO_FORMAT_TO_MEDIA_TYPE: frozendict[str, str] = frozendict(
    {
        "wav": "audio/wav",
        "mp3": "audio/mpeg",
        "ogg": "audio/ogg",
        "flac": "audio/flac",
        "webm": "audio/webm",
        "mp4": "audio/mp4",
    }
)


def _audio_format_descriptor(raw_format: Any) -> tuple[str | None, dict[str, Any]]:
    """Read a Responses ``input_audio.format`` value into (media type, block extra).

    The object form (raw PCM's ``{"type": "audio/pcm", "sample_rate": 16000}``)
    is kept verbatim in ``AudioBlock.extra`` so a native Responses upstream gets
    its sample rate back; the legacy string form only names a container, which
    the media type already carries.
    """
    if isinstance(raw_format, dict):
        media_type = raw_format.get("type")
        kept = {key: value for key, value in raw_format.items() if value is not None}
        return (media_type if isinstance(media_type, str) else None), {"format": kept}
    if isinstance(raw_format, str) and raw_format:
        return _AUDIO_FORMAT_TO_MEDIA_TYPE.get(raw_format.lower(), f"audio/{raw_format}"), {}
    return None, {}


def _convert_input_part(part_dict: dict[str, Any]) -> ContentBlock | None:
    """Convert one OpenResponses input content part dict to a ContentBlock."""
    part_type = part_dict.get("type")
    cache_breakpoint = extract_prompt_cache_breakpoint(part_dict)
    if part_type in ("input_text", "output_text"):
        return TextBlock(text=part_dict.get("text", ""), prompt_cache_breakpoint=cache_breakpoint)
    if part_type == "reasoning_text":
        # Reasoning round-tripped from a prior item stays a ThinkingBlock so it serializes
        # back to reasoning_content.
        return ThinkingBlock(thinking=part_dict.get("text", ""))
    if part_type == "refusal":
        from llm_proxy.models import RefusalBlock

        return RefusalBlock(refusal=part_dict.get("refusal", ""))
    if part_type == "input_image":
        from llm_proxy.models.content_blocks import ImageBlock
        from llm_proxy.models.types import ImageSource

        image_url, detail = extract_image_reference(part_dict)
        file_id = part_dict.get("file_id") or ""
        if not image_url and file_id:
            # ``file_id`` instead of ``image_url``: keep a file_id source so the rebuild for a
            # Responses upstream re-emits it faithfully.
            return ImageBlock(
                source=ImageSource(type="file_id", data=file_id, media_type=None),
                detail=detail,
                prompt_cache_breakpoint=cache_breakpoint,
            )
        if not image_url:
            return unparseable_image_placeholder("input_image")
        source = create_image_source_from_url(image_url)
        if source is None:
            return unparseable_image_placeholder("input_image")
        return ImageBlock(source=source, detail=detail, prompt_cache_breakpoint=cache_breakpoint)
    if part_type == "input_file":
        from llm_proxy.models.content_blocks import FileBlock

        return FileBlock(
            file_data=part_dict.get("file_data"),
            file_id=part_dict.get("file_id"),
            file_url=part_dict.get("file_url"),
            filename=part_dict.get("filename"),
            detail=part_dict.get("detail"),
            prompt_cache_breakpoint=cache_breakpoint,
        )
    if part_type in ("input_video", "input_video_reference"):
        from llm_proxy.models.types import VideoSource

        file_id = part_dict.get("file_id") or ""
        video_id = part_dict.get("video_id") or ""
        video_url = part_dict.get("video_url") or ""
        extra = {}
        if part_dict.get("execution") is not None:
            extra["execution"] = part_dict["execution"]
        if video_id:
            return VideoBlock(
                source=VideoSource(type="video_id", data=video_id, media_type=None), extra=extra
            )
        if file_id:
            return VideoBlock(
                source=VideoSource(type="file_id", data=file_id, media_type=None), extra=extra
            )
        if not isinstance(video_url, str) or not video_url:
            return None
        if video_url[:5].lower() == "data:":
            parsed = parse_data_uri(video_url)
            if parsed is None:
                return TextBlock(text=video_url)
            media_type, data = parsed
            return VideoBlock(
                source=VideoSource(type="base64", data=data, media_type=media_type), extra=extra
            )
        return VideoBlock(
            source=VideoSource(type="url", data=video_url, media_type=None), extra=extra
        )
    if part_type == "input_audio":
        from llm_proxy.models.types import AudioSource

        file_id = part_dict.get("file_id") or ""
        audio_data = part_dict.get("audio_data") or ""
        audio_url = part_dict.get("audio_url") or ""
        media_type, format_extra = _audio_format_descriptor(part_dict.get("format"))

        if file_id:
            return AudioBlock(
                source=AudioSource(type="file_id", data=file_id, media_type=media_type),
                prompt_cache_breakpoint=cache_breakpoint,
                extra=format_extra,
            )
        if audio_data:
            return AudioBlock(
                source=AudioSource(
                    type="base64", data=audio_data, media_type=media_type or "audio/wav"
                ),
                prompt_cache_breakpoint=cache_breakpoint,
                extra=format_extra,
            )
        if not isinstance(audio_url, str) or not audio_url:
            return None
        if audio_url.startswith("data:"):
            data_uri = parse_data_uri(audio_url)
            data_mime_type, data = data_uri if data_uri else (None, audio_url)
            return AudioBlock(
                source=AudioSource(
                    type="base64",
                    data=data,
                    media_type=data_mime_type or media_type or "audio/wav",
                ),
                prompt_cache_breakpoint=cache_breakpoint,
                extra=format_extra,
            )
        return AudioBlock(
            source=AudioSource(type="url", data=audio_url, media_type=media_type),
            prompt_cache_breakpoint=cache_breakpoint,
            extra=format_extra,
        )
    return None


def _convert_input_content(content: Any) -> list[ContentBlock]:
    if content is None:
        return [TextBlock(text="")]
    if isinstance(content, str):
        return [TextBlock(text=content)]
    if not isinstance(content, list):
        return [TextBlock(text=str(content))]

    result: list[ContentBlock] = []
    for part in content:
        if hasattr(part, "type"):
            part_dict = part.model_dump() if hasattr(part, "model_dump") else dict(part)
        elif isinstance(part, dict):
            part_dict = part
        else:
            continue

        block = _convert_input_part(part_dict)
        if block is not None:
            result.append(block)
    return result if result else [TextBlock(text="")]


def _parse_tool_output_content(raw_output: Any) -> str | list[ContentBlock]:
    """Parse ``function_call_output.output`` into a string or multimodal block list.

    Text-only arrays collapse to a newline-joined string for downstream
    compatibility; arrays carrying images, files, or cache breakpoints stay
    structured so multimodal tool outputs survive across providers.
    """
    if isinstance(raw_output, str):
        return raw_output
    if not isinstance(raw_output, list):
        return str(raw_output) if raw_output else ""

    blocks: list[ContentBlock] = []
    for part in raw_output:
        if isinstance(part, str):
            blocks.append(TextBlock(text=part))
            continue
        if hasattr(part, "model_dump"):
            part_dict = part.model_dump()
        elif isinstance(part, dict):
            part_dict = part
        else:
            continue
        if part_dict.get("type") == "encrypted_content":
            continue
        block = _convert_input_part(part_dict)
        if block is not None:
            blocks.append(block)

    if not blocks:
        return ""
    collapsed = collapse_text_blocks(blocks)
    return blocks if collapsed is None else collapsed


def _tool_search_call_item(
    block_id: str | None,
    arguments: Any,
    *,
    client_executed: bool,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a ``tool_search_call`` input item preserving the dedicated wire fields."""
    meta = extra or {}
    item: dict[str, Any] = {"type": "tool_search_call"}
    item_id = meta.get("responses_id")
    if not item_id and not client_executed and block_id:
        item_id = block_id
    if isinstance(item_id, str) and item_id:
        item["id"] = item_id
    call_id = meta.get("responses_call_id")
    if call_id is None and client_executed:
        call_id = block_id
    if call_id is not None:
        item["call_id"] = call_id
    status = meta.get("responses_status")
    if client_executed:
        item["status"] = status if isinstance(status, str) and status else "completed"
    elif isinstance(status, str) and status:
        item["status"] = status
    execution = meta.get("responses_execution")
    if not isinstance(execution, str) or not execution:
        execution = "client" if client_executed else None
    if execution:
        item["execution"] = execution
    args = meta.get("responses_arguments", arguments)
    item["arguments"] = args if isinstance(args, dict) else (args if args is not None else {})
    return item


def _content_block_to_input_part(block: ContentBlock) -> dict[str, Any] | None:
    """Convert a content block into an OpenResponses input part."""
    if isinstance(block, TextBlock):
        text_part: dict[str, Any] = {"type": "input_text", "text": block.text}
        attach_prompt_cache_breakpoint(text_part, block)
        return text_part
    if isinstance(block, ImageBlock):
        source = block.source
        if source.type == "base64":
            media = source.media_type or "image/png"
            image_part: dict[str, Any] = {
                "type": "input_image",
                "image_url": f"data:{media};base64,{source.data}",
            }
        elif source.type == "file_id":
            image_part = {"type": "input_image", "file_id": source.data}
        else:
            image_part = {"type": "input_image", "image_url": source.data}
        if block.detail is not None:
            image_part["detail"] = block.detail
        attach_prompt_cache_breakpoint(image_part, block)
        return image_part
    if isinstance(block, AudioBlock):
        audio_part = audio_input_part(block, keep_remote_url=True)
        if audio_part is None:
            return None
        attach_prompt_cache_breakpoint(audio_part, block)
        return audio_part
    if isinstance(block, VideoBlock):
        reference = video_reference_part(block)
        if reference is not None:
            return reference
        source = block.source
        if source.type == "base64":
            media = source.media_type or "video/mp4"
            video_url = f"data:{media};base64,{source.data}"
        else:
            video_url = source.data
        return {"type": "input_video", "video_url": video_url}
    if isinstance(block, FileBlock):
        file_part: dict[str, Any] = {"type": "input_file"}
        for key, value in (
            ("file_data", block.file_data),
            ("file_url", block.file_url),
            ("file_id", block.file_id),
            ("filename", block.filename),
            ("detail", block.detail),
        ):
            if value is not None:
                file_part[key] = value
        if len(file_part) > 1:
            attach_prompt_cache_breakpoint(file_part, block)
            return file_part
    return None


def conversation_to_input_items(
    conversation: ConversationContext,
    *,
    exclude_system_text: str | None = None,
) -> list[dict[str, Any]]:
    """Convert a materialized conversation back into OpenResponses input items.

    Items are emitted in block order so a turn's reasoning, text and tool calls keep
    their original sequence. ``exclude_system_text`` skips the system message carrying
    the request ``instructions``, which the response's own field restores."""
    from llm_proxy.models import RefusalBlock
    from llm_proxy.models.content_blocks import RedactedThinkingBlock

    items: list[dict[str, Any]] = []

    skipped_excluded = False
    for sys_msg in getattr(conversation, "system_messages", None) or []:
        text = sys_msg.text_content
        if not text:
            continue
        if exclude_system_text is not None and not skipped_excluded and text == exclude_system_text:
            skipped_excluded = True
            continue
        sys_item: dict[str, Any] = {
            "type": "message",
            "role": getattr(sys_msg, "role", "system") or "system",
            "content": text,
        }
        if getattr(sys_msg, "name", None):
            sys_item["name"] = sys_msg.name
        items.append(sys_item)

    def content_part(block: ContentBlock) -> dict[str, Any] | None:
        part = _content_block_to_input_part(block)
        if part is not None:
            return part
        if isinstance(block, RefusalBlock):
            return {"type": "refusal", "refusal": block.refusal}
        if isinstance(block, DocumentBlock):
            if block.source.type == "base64":
                media_type = block.source.media_type or "application/pdf"
                document_part: dict[str, Any] = {
                    "type": "input_file",
                    "file_data": f"data:{media_type};base64,{block.source.data}",
                }
            elif block.source.type == "url":
                document_part = {"type": "input_file", "file_url": block.source.data}
            elif block.source.type == "file_id":
                document_part = {"type": "input_file", "file_id": block.source.data}
            elif block.source.type == "text":
                return {
                    "type": "input_text",
                    "text": str(block.source.data) if block.source.data else "",
                }
            else:
                return None
            if block.title:
                document_part["filename"] = block.title
            return document_part
        return None

    def emit_tool_result(block: ToolResultBlock) -> None:
        if block.discovered_tools is not None:
            meta = block.extra or {}
            output_item: dict[str, Any] = {
                "type": "tool_search_output",
                "id": meta.get("responses_id") or generate_item_id(),
                "call_id": meta.get("responses_call_id", block.tool_use_id),
                "status": meta.get("responses_status") or "completed",
                "execution": meta.get("responses_execution") or "client",
                "tools": block.discovered_tools,
            }
            items.append(output_item)
            return
        output_type = block.extra.get("responses_output_type", "function_call_output")
        output: Any = block.content
        if isinstance(output, list):
            collapsed = collapse_text_blocks(output, drop_empty=True)
            if collapsed is not None:
                output = collapsed
            else:
                output = [
                    part
                    for part in (_content_block_to_input_part(p) for p in output)
                    if part is not None
                ]
        output_item = {
            "type": output_type,
            "call_id": block.tool_use_id,
            "output": output,
        }
        if block.namespace:
            output_item["namespace"] = block.namespace
        if block.name:
            output_item["name"] = block.name
        items.append(output_item)

    def flush_message(role: str, phase: str | None, parts: list[dict[str, Any]]) -> None:
        if not parts or role not in ("user", "assistant", "system", "developer"):
            parts.clear()
            return
        output_parts = parts
        if role == "assistant":
            output_parts = [
                {**part, "type": "output_text"} if part.get("type") == "input_text" else part
                for part in parts
            ]
        content: Any = list(output_parts)
        if (
            role in ("system", "developer")
            and len(parts) == 1
            and parts[0] == {"type": "input_text", "text": parts[0].get("text", "")}
        ):
            content = parts[0]["text"]
        message_item: dict[str, Any] = {
            "type": "message",
            "role": role,
            "content": content,
        }
        if role == "assistant" and phase in ("commentary", "final_answer"):
            message_item["phase"] = phase
        items.append(message_item)
        parts.clear()

    for msg in conversation.messages:
        pending_parts: list[dict[str, Any]] = []
        for block in msg.content:
            if isinstance(block, ThinkingBlock):
                flush_message(msg.role, msg.phase, pending_parts)
                reasoning_item: dict[str, Any] = {"type": "reasoning", "summary": []}
                summary_text = block.summary_text
                content_text = "" if block.summary_only else block.thinking
                if content_text:
                    reasoning_item["content"] = [{"type": "reasoning_text", "text": content_text}]
                if summary_text is not None:
                    if summary_text:
                        reasoning_item["summary"] = [{"type": "summary_text", "text": summary_text}]
                elif block.thinking:
                    reasoning_item["summary"] = [{"type": "summary_text", "text": block.thinking}]
                    reasoning_item["content"] = [{"type": "reasoning_text", "text": block.thinking}]
                native_payload = block.signature or block.encrypted_content
                if native_payload:
                    reasoning_item["encrypted_content"] = tag_credential(
                        block.signature_origin, native_payload
                    )
                if (
                    reasoning_item["summary"]
                    or reasoning_item.get("content")
                    or reasoning_item.get("encrypted_content")
                ):
                    items.append(reasoning_item)
            elif isinstance(block, RedactedThinkingBlock) and block.data:
                flush_message(msg.role, msg.phase, pending_parts)
                items.append(
                    {
                        "type": "reasoning",
                        "content": [{"type": "reasoning_text", "text": REDACTED_THINKING_TEXT}],
                        "summary": [{"type": "summary_text", "text": REDACTED_THINKING_TEXT}],
                        "encrypted_content": tag_credential(block.signature_origin, block.data),
                    }
                )
            elif isinstance(block, ToolUseBlock):
                flush_message(msg.role, msg.phase, pending_parts)
                if block.name == "tool_search":
                    items.append(
                        _tool_search_call_item(
                            block.id,
                            block.input,
                            client_executed=True,
                            extra=block.extra,
                        )
                    )
                else:
                    raw_args = block.extra.get(RAW_ARGUMENTS_KEY)
                    function_call_item: dict[str, Any] = {
                        "type": "function_call",
                        "call_id": block.id,
                        "name": block.name,
                        "arguments": (
                            raw_args
                            if isinstance(raw_args, str)
                            else orjson.dumps(block.input).decode()
                        ),
                    }
                    if block.namespace:
                        function_call_item["namespace"] = block.namespace
                    if block.thought_signature:
                        function_call_item["thought_signature"] = tag_credential(
                            block.thought_signature_origin, block.thought_signature
                        )
                    items.append(function_call_item)
            elif isinstance(block, CustomToolUseBlock):
                flush_message(msg.role, msg.phase, pending_parts)
                custom_item: dict[str, Any] = {
                    "type": "custom_tool_call",
                    "call_id": block.id,
                    "name": block.name,
                    "input": block.input,
                }
                namespace = block.extra.get("namespace") if block.extra else None
                if isinstance(namespace, str) and namespace:
                    custom_item["namespace"] = namespace
                if block.extra.get("thought_signature"):
                    custom_item["thought_signature"] = tag_credential(
                        None, block.extra["thought_signature"]
                    )
                items.append(custom_item)
            elif isinstance(block, ServerToolUseBlock):
                flush_message(msg.role, msg.phase, pending_parts)
                if is_web_search_tool_name(block.name):
                    upstream_action = block.extra.get("responses_action") if block.extra else None
                    if not isinstance(upstream_action, dict):
                        query = block.input.get("query", "")
                        upstream_action = {
                            "type": "search",
                            "query": query,
                            "queries": [query] if query else [],
                        }
                    item = {
                        "type": "web_search_call",
                        "id": block.id,
                        "status": "completed",
                        "action": dict(upstream_action),
                    }
                elif block.name == "tool_search":
                    item = _tool_search_call_item(
                        block.id,
                        block.input.get("arguments", block.input),
                        client_executed=False,
                        extra=block.extra,
                    )
                    if block.extra and block.extra.get("responses_raw_arguments") is not None:
                        item["arguments"] = block.extra["responses_raw_arguments"]
                else:
                    item = {
                        "type": "custom_tool_call",
                        "call_id": block.id,
                        "name": block.name,
                        "input": (
                            orjson.dumps(block.input).decode()
                            if isinstance(block.input, (dict, list))
                            else block.input
                        ),
                    }
                items.append(item)
            elif isinstance(block, ToolResultBlock):
                flush_message(msg.role, msg.phase, pending_parts)
                emit_tool_result(block)
            elif (part := content_part(block)) is not None:
                pending_parts.append(part)
        flush_message(msg.role, msg.phase, pending_parts)
    return items


def _parse_tool_arguments(args: Any) -> tuple[dict[str, Any], str | None]:
    """Parse a ``function_call`` arguments value, preserving invalid strings."""
    return parse_wire_tool_arguments(args)


def _parse_tool_choice(choice: Any) -> ToolChoiceSpec | None:
    if choice is None:
        return None
    if isinstance(choice, str):
        return ToolChoice(mode=choice)
    # The schema parses ``tool_choice`` into pydantic models; normalize to a dict so the
    # handling below covers pydantic objects and raw dicts alike.
    if not isinstance(choice, dict):
        model_dump = getattr(choice, "model_dump", None)
        if callable(model_dump):
            choice = model_dump(exclude_none=True)
        else:
            return None
    if isinstance(choice, dict):
        tc_type = choice.get("type")
        if tc_type == "function":
            # Accept both the Responses shape ({type, name}) and the Chat shape
            # ({type, function: {name}}).
            name = choice.get("name") or (
                choice.get("function", {}).get("name", "")
                if isinstance(choice.get("function"), dict)
                else ""
            )
            return ToolChoiceFunction(name=name) if isinstance(name, str) and name else None
        if tc_type == "custom":
            name = choice.get("name", "")
            if isinstance(name, str) and name:
                from llm_proxy.models.tools import ToolChoiceCustom

                return ToolChoiceCustom(name=name)
            return None
        if tc_type == "allowed_tools":
            mode = choice.get("mode", "auto")
            tools = choice.get("tools", []) or []
            if mode in ("auto", "none", "required") and not tools:
                return ToolChoice(mode=mode)
            if tools and len(tools) == 1:
                single = tools[0]
                single_type = (
                    single.get("type")
                    if isinstance(single, dict)
                    else getattr(single, "type", None)
                )
                single_name = (
                    single.get("name", "")
                    if isinstance(single, dict)
                    else getattr(single, "name", "")
                )
                # Collapse to a named choice only for a real named function tool:
                # hosted-tool entries carry no ``name`` and must stay inside
                # ToolChoiceAllowedTools.
                if (
                    single_type in (None, "function")
                    and isinstance(single_name, str)
                    and single_name
                ):
                    return ToolChoiceFunction(name=single_name)
            from llm_proxy.models.tools import AllowedToolsConfig, ToolChoiceAllowedTools

            return ToolChoiceAllowedTools(
                allowed_tools=AllowedToolsConfig(mode=mode or "auto", tools=tools)
            )
        if isinstance(tc_type, str) and tc_type:
            # Every other object form (hosted tools, mcp, shell, apply_patch, future types) is
            # kept as-is; see ``ToolChoiceHosted``.
            from llm_proxy.models.tools import ToolChoiceHosted

            name = choice.get("name")
            params = {
                k: v for k, v in choice.items() if k not in ("type", "name") and v is not None
            }
            return ToolChoiceHosted(
                type=tc_type,
                name=name if isinstance(name, str) else None,
                params=params,
            )
    return None


def _tool_call_like_item_to_use_block(
    item_dict: dict[str, Any],
) -> ToolUseBlock | CustomToolUseBlock | None:
    """Map a tool-call-like input item to a ToolUseBlock, preserving wire metadata."""
    item_type = item_dict.get("type")
    if item_type is None and "role" in item_dict and "content" in item_dict:
        item_type = "message"
    call_id = item_dict.get("call_id")
    item_id = item_dict.get("id")
    namespace = item_dict.get("namespace")
    if item_type == "custom_tool_call":
        raw_input = item_dict.get("input", "")
        if not isinstance(raw_input, str):
            raw_input = orjson.dumps(raw_input).decode()
        extra: dict[str, Any] = {}
        if isinstance(namespace, str) and namespace:
            extra["namespace"] = namespace
        if item_dict.get("thought_signature"):
            extra["thought_signature"] = item_dict["thought_signature"]
        return CustomToolUseBlock(
            id=call_id or item_id or generate_item_id(),
            name=item_dict.get("name", ""),
            input=raw_input,
            extra=extra,
        )
    if item_type == "local_shell_call":
        action = item_dict.get("action")
        return ToolUseBlock(
            id=call_id or item_id or generate_item_id(),
            name="local_shell",
            input=action if isinstance(action, dict) else {"type": "exec"},
        )
    if item_type == "tool_search_call":
        args = item_dict.get("arguments")
        extra = {
            "responses_id": item_id,
            "responses_call_id": call_id,
            "responses_execution": item_dict.get("execution"),
            "responses_status": item_dict.get("status"),
            "responses_raw_arguments": args,
        }
        return ToolUseBlock(
            id=call_id or item_id or generate_item_id(),
            name="tool_search",
            input=args if isinstance(args, dict) else {},
            extra={k: v for k, v in extra.items() if v is not None},
        )
    return None


def _tool_output_like_item_to_result_block(item_dict: dict[str, Any]) -> ToolResultBlock | None:
    """Map a tool-output-like input item to a ToolResultBlock preserving its subtype."""
    item_type = item_dict.get("type")
    if item_type is None and "role" in item_dict and "content" in item_dict:
        item_type = "message"
    if item_type in ("custom_tool_call_output", "local_shell_call_output"):
        extra = {"responses_output_type": item_type}
        if item_dict.get("name"):
            extra["responses_name"] = item_dict["name"]
        return ToolResultBlock(
            tool_use_id=item_dict.get("call_id", ""),
            content=_parse_tool_output_content(item_dict.get("output", "")),
            namespace=item_dict.get("namespace"),
            name=item_dict.get("name"),
            extra=extra,
        )
    if item_type == "tool_search_output":
        tools = _discovered_tools_from_item(item_dict)
        extra = {
            "responses_id": item_dict.get("id"),
            "responses_call_id": item_dict.get("call_id"),
            "responses_execution": item_dict.get("execution"),
            "responses_status": item_dict.get("status"),
        }
        return ToolResultBlock(
            tool_use_id=item_dict.get("call_id") or item_dict.get("id") or generate_item_id(),
            content=orjson.dumps(tools).decode() if tools else "",
            discovered_tools=tools,
            extra={k: v for k, v in extra.items() if v is not None},
        )
    return None


def _agent_message_content_to_text(content: Any) -> str:
    """Join an ``agent_message`` content array's text; encrypted parts are skipped."""
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for part in content:
        if isinstance(part, dict) and part.get("type") == "input_text":
            text = part.get("text")
            if isinstance(text, str):
                parts.append(text)
    return "\n".join(parts)


def _flush_pending_assistant(
    pending_assistant_blocks: list[ContentBlock],
    pending_web_search_calls: list[tuple[str, str]],
    messages: list[Message],
    phase: str | None = None,
) -> None:
    if pending_assistant_blocks:
        messages.append(
            Message(role="assistant", content=list(pending_assistant_blocks), phase=phase)
        )
        pending_assistant_blocks.clear()
    for ws_call_id, ws_note in pending_web_search_calls:
        messages.append(
            Message(
                role="tool",
                content=[ToolResultBlock(tool_use_id=ws_call_id, content=ws_note)],
            )
        )
    pending_web_search_calls.clear()


def _flush_pending_turn(
    pending_assistant_blocks: list[ContentBlock],
    pending_web_search_calls: list[tuple[str, str]],
    messages: list[Message],
    pending_phase: list[str | None],
    pending_has_message: list[bool] | None = None,
) -> None:
    _flush_pending_assistant(
        pending_assistant_blocks, pending_web_search_calls, messages, pending_phase[0]
    )
    pending_phase[0] = None
    if pending_has_message is not None:
        pending_has_message[0] = False


def _process_message_item(
    item_dict: dict[str, Any],
    messages: list[Message],
    system_messages: list[SystemMessage],
    pending_assistant_blocks: list[ContentBlock],
    pending_web_search_calls: list[tuple[str, str]],
    pending_phase: list[str | None],
    pending_has_message: list[bool],
) -> None:
    role = item_dict.get("role", "")
    content = item_dict.get("content")
    if role == "system":
        _flush_pending_turn(
            pending_assistant_blocks,
            pending_web_search_calls,
            messages,
            pending_phase,
            pending_has_message,
        )
        content_blocks = _convert_input_content(content)
        messages.append(Message(role="system", content=content_blocks))
        return
    content_blocks = _convert_input_content(content)
    if role == "assistant":
        phase = item_dict.get("phase")
        if phase not in ("commentary", "final_answer"):
            phase = None
        if pending_has_message[0] or (
            phase is not None and pending_phase[0] is not None and pending_phase[0] != phase
        ):
            _flush_pending_turn(
                pending_assistant_blocks,
                pending_web_search_calls,
                messages,
                pending_phase,
                pending_has_message,
            )
        if phase is not None:
            pending_phase[0] = phase
        pending_has_message[0] = True
        pending_assistant_blocks.extend(content_blocks)
    else:
        _flush_pending_turn(
            pending_assistant_blocks,
            pending_web_search_calls,
            messages,
            pending_phase,
            pending_has_message,
        )
        messages.append(Message(role=role, content=content_blocks))


def _process_function_call_item(
    item_dict: dict[str, Any],
    pending_assistant_blocks: list[ContentBlock],
) -> None:
    parsed_args, raw_args = _parse_tool_arguments(item_dict.get("arguments", "{}"))
    extra: dict[str, Any] = (
        {"thought_signature": item_dict["thought_signature"]}
        if item_dict.get("thought_signature")
        else {}
    )
    if raw_args is not None:
        extra[RAW_ARGUMENTS_KEY] = raw_args
    block = ToolUseBlock(
        id=item_dict.get("call_id", generate_item_id()),
        name=item_dict.get("name", ""),
        input=parsed_args,
        extra=extra,
        namespace=item_dict.get("namespace"),
    )
    untag_block_credential(block)
    pending_assistant_blocks.append(block)


def _process_tool_call_like_item(
    item_dict: dict[str, Any],
    pending_assistant_blocks: list[ContentBlock],
) -> None:
    use_block = _tool_call_like_item_to_use_block(item_dict)
    if use_block is not None:
        pending_assistant_blocks.append(use_block)


def _discovered_tools_from_item(item_dict: dict[str, Any]) -> list[dict[str, Any]]:
    tools = item_dict.get("tools")
    if not isinstance(tools, list):
        return []
    return [tool for tool in tools if isinstance(tool, dict)]


def _convert_discovered_tools(
    declared_raw_tools: list[dict[str, Any]],
    discovered_raw_tools: list[dict[str, Any]],
) -> tuple[list[ToolDefinition], dict[str, list[str]]]:
    """Convert ``tool_search_output`` tools into internal definitions.

    Definitions that duplicate a declared or earlier discovered tool (same raw ``name``)
    are dropped. Returns the definitions plus the namespace mapping they introduce."""
    if not discovered_raw_tools:
        return [], {}
    names = {name for tool in declared_raw_tools if (name := _tool_entry_name(tool))}
    unique = _unique_raw_tools(discovered_raw_tools, names)
    if not unique:
        return [], {}
    from llm_proxy.protocols.openresponses.tool_converter import convert_responses_tools

    tools, mapping, _ = convert_responses_tools(unique)
    return tools, mapping.to_dict() if mapping is not None else {}


def attach_discovered_tools(request: Any, discovered_raw_tools: list[dict[str, Any]]) -> None:
    """Attach ``tool_search``-discovered tools to a parsed request.

    Discovered definitions are flattened like declared ones and merged into
    ``request._discovered_tools`` / ``request._namespace_map``, and the FormatContext
    namespace map, so response-side name restoration sees them."""
    if not discovered_raw_tools:
        return
    declared = list(getattr(request, "tools", None) or [])
    tools, discovered_namespace_map = _convert_discovered_tools(declared, discovered_raw_tools)
    if not tools:
        return
    existing = list(getattr(request, "_discovered_tools", None) or [])
    existing_names = {tool.name for tool in existing}
    existing.extend(tool for tool in tools if tool.name not in existing_names)
    request._discovered_tools = existing
    if discovered_namespace_map:
        merged = dict(getattr(request, "_namespace_map", None) or {})
        merged.update(discovered_namespace_map)
        request._namespace_map = merged
        from llm_proxy.protocols.openresponses.handler import update_format_context

        update_format_context(namespace_map=merged)


@dataclass
class DiscoveredToolsCollector:
    """Collects the tools ``tool_search_output`` items make callable.

    Shared by request-parse and stored-response replay so both attach discoveries the
    same way."""

    tools: list[dict[str, Any]] = field(default_factory=list)

    def collect(self, item_dict: dict[str, Any]) -> None:
        if item_dict.get("type") == "tool_search_output":
            self.tools.extend(_discovered_tools_from_item(item_dict))

    def attach_to(self, request: Any) -> None:
        attach_discovered_tools(request, self.tools)


def _process_function_call_output_item(
    item_dict: dict[str, Any],
    messages: list[Message],
) -> None:
    output = _parse_tool_output_content(item_dict.get("output", ""))
    messages.append(
        Message(
            role="tool",
            content=[
                ToolResultBlock(
                    tool_use_id=item_dict.get("call_id", ""),
                    content=output,
                    namespace=item_dict.get("namespace"),
                    name=item_dict.get("name"),
                )
            ],
        )
    )


def _process_tool_output_like_item(
    item_dict: dict[str, Any],
    messages: list[Message],
    discovered: DiscoveredToolsCollector | None = None,
) -> None:
    """Process a tool-output-like item; ``tool_search_output`` also yields discovered tools."""
    result_block = _tool_output_like_item_to_result_block(item_dict)
    if result_block is not None:
        messages.append(Message(role="tool", content=[result_block]))
    if discovered is not None:
        discovered.collect(item_dict)


def _process_reasoning_item(
    item_dict: dict[str, Any],
    pending_assistant_blocks: list[ContentBlock],
) -> None:
    content_text = extract_reasoning_text(item_dict.get("content", []))
    summary_text = extract_summary_text(item_dict.get("summary", []))
    encrypted = item_dict.get("encrypted_content")
    if (content_text or summary_text) == REDACTED_THINKING_TEXT and encrypted:
        redacted_block = RedactedThinkingBlock(data=encrypted)
        untag_block_credential(redacted_block)
        pending_assistant_blocks.append(redacted_block)
    elif content_text or summary_text or encrypted:
        if content_text:
            thinking_block = ThinkingBlock(
                thinking=content_text,
                summary_text=summary_text,
                encrypted_content=encrypted,
            )
        elif summary_text:
            thinking_block = ThinkingBlock(
                thinking=summary_text,
                summary_text=summary_text,
                summary_only=True,
                encrypted_content=encrypted,
            )
        else:
            thinking_block = ThinkingBlock(
                thinking="",
                summary_text=None,
                encrypted_content=encrypted,
            )
        untag_block_credential(thinking_block)
        pending_assistant_blocks.append(thinking_block)


def _process_compaction_item(
    item_dict: dict[str, Any],
    pending_assistant_blocks: list[ContentBlock],
) -> None:
    encrypted = item_dict.get("encrypted_content")
    if encrypted:
        # A compaction blob is an opaque credential like any other: its issuer
        # decides whether another vendor may see it (ADR-0072).
        compaction_block = ThinkingBlock(thinking="", encrypted_content=encrypted)
        untag_block_credential(compaction_block)
        pending_assistant_blocks.append(compaction_block)


def _process_agent_message_item(
    item_dict: dict[str, Any],
    messages: list[Message],
) -> None:
    text = _agent_message_content_to_text(item_dict.get("content", []))
    if text:
        messages.append(Message(role="user", content=[TextBlock(text=text)]))


def _web_search_result_json(sources: list[dict[str, str]]) -> str:
    """Result payload for a replayed ``web_search_call`` item.

    The item carries no result text, only the query and source URLs/titles, so emit the
    ``{"results": [...]}`` shape the proxy's own continuation sends."""
    return orjson.dumps(
        {
            "results": [
                {"url": source.get("url", ""), "title": source.get("title", ""), "snippet": ""}
                for source in sources
            ]
        }
    ).decode()


def _process_web_search_call_item(
    item_dict: dict[str, Any],
    pending_assistant_blocks: list[ContentBlock],
    pending_web_search_calls: list[tuple[str, str]],
) -> None:
    action = item_dict.get("action") or {}
    ws_query = ""
    sources: list[dict[str, str]] = []
    if isinstance(action, dict):
        ws_query = action.get("query") or ""
        if not ws_query:
            queries = action.get("queries")
            if isinstance(queries, list) and queries:
                first = queries[0]
                ws_query = str(first) if first else ""
        raw_sources = action.get("sources")
        if isinstance(raw_sources, list):
            for source in raw_sources:
                if not isinstance(source, dict):
                    continue
                title = source.get("title") or ""
                url = source.get("url") or ""
                if title or url:
                    sources.append({"url": url, "title": title})
    ws_call_id = item_dict.get("id") or generate_item_id()
    pending_assistant_blocks.append(
        ToolUseBlock(id=ws_call_id, name="web_search", input={"query": ws_query})
    )
    pending_web_search_calls.append((ws_call_id, _web_search_result_json(sources)))


def _tool_entry_name(tool: Any) -> str | None:
    """Return a tool entry's ``name`` for dicts, pydantic models and ``ToolDefinition``.

    ``ResponsesRequest.tools`` validates into pydantic models while ``additional_tools``
    carry raw dicts, and both are merged into ``request.tools``."""
    if hasattr(tool, "model_dump"):
        tool = tool.model_dump()
    name = tool.get("name") if isinstance(tool, dict) else getattr(tool, "name", None)
    if isinstance(name, str) and name:
        return name
    return None


def _unique_raw_tools(
    candidates: Iterable[Any],
    seen: set[str],
) -> list[dict[str, Any]]:
    """Filter ``candidates`` to named dicts whose name is not already in ``seen``.

    ``seen`` gains the accepted names, so one call dedupes within the list and against
    everything the caller has seen."""
    unique: list[dict[str, Any]] = []
    for tool in candidates:
        if not isinstance(tool, dict):
            continue
        name = _tool_entry_name(tool)
        if name is None or name in seen:
            continue
        seen.add(name)
        unique.append(tool)
    return unique


def _process_additional_tools_item(
    item_dict: dict[str, Any],
    request: Any,
) -> None:
    additional = item_dict.get("tools") or []
    if not additional:
        return
    if request.tools is None:
        request.tools = []
    existing_names = {name for tool in request.tools if (name := _tool_entry_name(tool))}
    new_tools = _unique_raw_tools(additional, existing_names)
    if new_tools:
        request.tools = [*request.tools, *new_tools]


def _dispatch_input_item(
    item_dict: dict[str, Any],
    messages: list[Message],
    system_messages: list[SystemMessage],
    pending_assistant_blocks: list[ContentBlock],
    pending_web_search_calls: list[tuple[str, str]],
    pending_phase: list[str | None],
    pending_has_message: list[bool],
    request: Any,
    seen_items: dict[str, dict[str, Any]],
    unresolved_refs: list[tuple[int, str]] | None = None,
    discovered: DiscoveredToolsCollector | None = None,
) -> None:
    """Dispatch a single input item dict to its processor.

    Shared by the main input loop and compaction-blob rehydration. ``unresolved_refs``
    records unresolvable ``item_reference`` items as ``(message_index, ref_id)`` pairs for
    the pipeline to splice in later; ``discovered`` receives ``tool_search_output`` tools."""
    item_type = item_dict.get("type")
    if item_type is None and "role" in item_dict and "content" in item_dict:
        # EasyInputMessage omits ``type: "message"``; recover it when a nested
        # validation miss caused ItemParam to fall back to raw dict.
        item_type = "message"

    if item_type == "item_reference":
        # Resolve against an earlier item of this input. With ``unresolved_refs`` an unknown
        # reference is recorded for the pipeline, which may find it in a previous response;
        # otherwise it is skipped with a warning.
        ref_id = item_dict.get("id") or ""
        referenced = seen_items.get(ref_id)
        if referenced is None:
            logger.warning("item_reference '%s' could not be resolved; skipping", ref_id)
            if unresolved_refs is not None:
                _flush_pending_turn(
                    pending_assistant_blocks,
                    pending_web_search_calls,
                    messages,
                    pending_phase,
                    pending_has_message,
                )
                unresolved_refs.append((len(messages), ref_id))
            return
        item_dict = referenced
        item_type = item_dict.get("type")
    if item_type is None and "role" in item_dict and "content" in item_dict:
        # EasyInputMessage omits ``type: "message"``; recover it when a nested
        # validation miss caused ItemParam to fall back to raw dict.
        item_type = "message"

    if item_type == "message":
        _process_message_item(
            item_dict,
            messages,
            system_messages,
            pending_assistant_blocks,
            pending_web_search_calls,
            pending_phase,
            pending_has_message,
        )
    elif item_type == "function_call":
        _process_function_call_item(item_dict, pending_assistant_blocks)
    elif item_type in ("custom_tool_call", "local_shell_call", "tool_search_call"):
        _process_tool_call_like_item(item_dict, pending_assistant_blocks)
    elif item_type == "function_call_output":
        _flush_pending_turn(
            pending_assistant_blocks,
            pending_web_search_calls,
            messages,
            pending_phase,
            pending_has_message,
        )
        _process_function_call_output_item(item_dict, messages)
    elif item_type in (
        "custom_tool_call_output",
        "local_shell_call_output",
        "tool_search_output",
    ):
        _flush_pending_turn(
            pending_assistant_blocks,
            pending_web_search_calls,
            messages,
            pending_phase,
            pending_has_message,
        )
        _process_tool_output_like_item(item_dict, messages, discovered)
    elif item_type == "reasoning":
        _process_reasoning_item(item_dict, pending_assistant_blocks)
    elif item_type in ("compaction", "compaction_summary", "context_compaction"):
        # Rehydrate proxy-produced compaction blobs into their items; foreign blobs (e.g.
        # Codex) stay opaque encrypted content.
        from llm_proxy.protocols.openresponses.compaction import decode_compaction_blob

        rehydrated = decode_compaction_blob(item_dict.get("encrypted_content") or "")
        if rehydrated is not None:
            for sub_item in rehydrated:
                _dispatch_input_item(
                    sub_item,
                    messages,
                    system_messages,
                    pending_assistant_blocks,
                    pending_web_search_calls,
                    pending_phase,
                    pending_has_message,
                    request,
                    seen_items,
                    unresolved_refs,
                    discovered,
                )
        else:
            _process_compaction_item(item_dict, pending_assistant_blocks)
    elif item_type == "agent_message":
        _flush_pending_turn(
            pending_assistant_blocks,
            pending_web_search_calls,
            messages,
            pending_phase,
            pending_has_message,
        )
        _process_agent_message_item(item_dict, messages)
    elif item_type == "web_search_call":
        _process_web_search_call_item(item_dict, pending_assistant_blocks, pending_web_search_calls)
    elif item_type == "additional_tools":
        _flush_pending_turn(
            pending_assistant_blocks,
            pending_web_search_calls,
            messages,
            pending_phase,
            pending_has_message,
        )
        _process_additional_tools_item(item_dict, request)

    # Index the item for later item_reference resolution.
    item_id = item_dict.get("id")
    if isinstance(item_id, str) and item_id:
        seen_items[item_id] = item_dict


def _convert_request_to_unified(
    request: Any, raw_text: dict[str, Any] | None = None
) -> InternalRequest:
    """Convert an OpenResponses request model to InternalRequest.

    ``raw_text`` is the wire ``text`` dict, passed separately because the schema flattens
    ``text.format`` into the ``TextFormatParam`` union and loses the JSON schema."""
    messages: list[Message] = []
    system_messages: list[SystemMessage] = []
    # ``item_reference`` entries unresolved within this input, as
    # (message_index, ref_id), for the pipeline to resolve against a stored response.
    unresolved_item_refs: list[tuple[int, str]] = []
    # Definitions discovered by ``tool_search_output`` items.
    discovered = DiscoveredToolsCollector()

    if request.instructions:
        system_messages.append(SystemMessage.from_text(role="system", text=request.instructions))

    if isinstance(request.input, str):
        messages.append(Message(role="user", content=[TextBlock(text=request.input)]))
    else:
        # Consecutive assistant-turn items (reasoning, message, function_call) merge into one
        # assistant Message: Chat represents a turn as a single message carrying
        # reasoning_content + content + tool_calls, while Responses splits it into items.
        # Merging avoids assistant messages with neither content nor tool_calls, which
        # providers reject.
        pending_assistant_blocks: list[ContentBlock] = []
        pending_web_search_calls: list[tuple[str, str]] = []
        # Mutable holder for the phase of the assistant turn being accumulated.
        pending_phase: list[str | None] = [None]
        pending_has_message: list[bool] = [False]
        # Items seen so far, by id, for ``item_reference`` resolution.
        seen_items: dict[str, dict[str, Any]] = {}

        for item in request.input:
            item_dict = item.model_dump() if hasattr(item, "model_dump") else dict(item)
            _dispatch_input_item(
                item_dict,
                messages,
                system_messages,
                pending_assistant_blocks,
                pending_web_search_calls,
                pending_phase,
                pending_has_message,
                request,
                seen_items,
                unresolved_item_refs,
                discovered,
            )

        _flush_pending_assistant(
            pending_assistant_blocks, pending_web_search_calls, messages, pending_phase[0]
        )

    tools: list[ToolDefinition] | None = None
    namespace_mapping = None
    preserved_tools: list[dict[str, Any]] = []
    raw_tools: list[dict[str, Any]] = []
    if request.tools:
        from llm_proxy.protocols.openresponses.tool_converter import (
            convert_responses_tools,
        )

        raw_tools = [
            t if isinstance(t, dict) else t.model_dump(exclude_none=True, by_alias=True)
            for t in request.tools
        ]
        tools, namespace_mapping, preserved_tools = convert_responses_tools(raw_tools)
        if not tools:
            tools = None

    # Discovered ``tool_search`` tools stay OUT of ``tools``: a native Responses provider
    # handles ``tool_search`` server-side and namespace specs are rejected at the top
    # level. ToolSearchStage appends them for every other provider.
    discovered_tools, discovered_namespace_map = _convert_discovered_tools(
        raw_tools, discovered.tools
    )
    namespace_map: dict[str, list[str]] = {}
    if namespace_mapping is not None:
        namespace_map.update(namespace_mapping.to_dict())
    namespace_map.update(discovered_namespace_map)

    tool_choice = _parse_tool_choice(request.tool_choice)
    if namespace_map and tool_choice is not None:
        from llm_proxy.models.tools import ToolChoiceCustom, ToolChoiceFunction, ToolChoiceNamed

        raw_choice = request.tool_choice
        raw_namespace = getattr(raw_choice, "namespace", None)
        if raw_namespace is None and isinstance(raw_choice, dict):
            raw_namespace = raw_choice.get("namespace")
        namespace_arg = raw_namespace if isinstance(raw_namespace, str) else None
        if isinstance(tool_choice, (ToolChoiceFunction, ToolChoiceNamed)):
            if tool_choice.name:
                tool_choice = ToolChoiceFunction(
                    name=flatten_history_tool_name(
                        namespace_map, tool_choice.name, namespace=namespace_arg
                    )
                )
        elif isinstance(tool_choice, ToolChoiceCustom):
            tool_choice = ToolChoiceCustom(
                name=flatten_history_tool_name(
                    namespace_map, tool_choice.name, namespace=namespace_arg
                )
            )

    openai_params = OpenAISpecificParams()
    has_openai_params = False

    for attr in (
        "store",
        "service_tier",
        "safety_identifier",
        "prompt_cache_key",
        "parallel_tool_calls",
    ):
        val = getattr(request, attr, None)
        if val is not None:
            setattr(openai_params, attr, val)
            has_openai_params = True
    if request.top_logprobs is not None:
        openai_params.top_logprobs = request.top_logprobs
        openai_params.logprobs = True
        has_openai_params = True
    if request.reasoning is not None and request.reasoning.effort is not None:
        openai_params.reasoning_effort = request.reasoning.effort
        has_openai_params = True
    if request.metadata:
        openai_params.metadata = request.metadata
        has_openai_params = True

    response_format = None
    # The real wire shape nests ``text.format``, while the Pydantic union flattens it and
    # drops the nested key. Supporting both keeps the JSON schema intact and avoids the
    # ``schema_`` alias unless ``by_alias=True`` is used.
    text_source = raw_text
    if text_source is None and request.text is not None:
        text_source = (
            request.text.model_dump(by_alias=True)
            if hasattr(request.text, "model_dump")
            else request.text
        )
    if isinstance(text_source, dict):
        # Real API: text.format; legacy flat: text itself.
        fmt_dict = text_source.get("format") or text_source
        if isinstance(fmt_dict, dict):
            fmt_type = fmt_dict.get("type", "text")
            json_schema: dict[str, Any] | None = None
            if fmt_type == "json_schema":
                # Internal convention (as in the Chat parser): the full wrapper
                # {name, description, schema, strict} lives in ``ResponseFormat.json_schema``.
                wrapper: dict[str, Any] = {k: v for k, v in fmt_dict.items() if k != "type"}
                # Guard against model_dump() with alias disabled producing schema_.
                if "schema_" in wrapper and "schema" not in wrapper:
                    wrapper["schema"] = wrapper.pop("schema_")
                json_schema = wrapper or None
            response_format = ResponseFormat(type=fmt_type, json_schema=json_schema)

    thinking = None
    if request.reasoning is not None:
        thinking = normalize_thinking(
            {"reasoning": request.reasoning.model_dump(exclude_none=True)}
        )

    params = GenerationParams(
        temperature=request.temperature,
        top_p=request.top_p,
        max_tokens=request.max_output_tokens,
        presence_penalty=request.presence_penalty,
        frequency_penalty=request.frequency_penalty,
        response_format=response_format,
        openai=openai_params if has_openai_params else None,
        thinking=thinking,
    )

    extra_fields: dict[str, Any] = {}
    if request.previous_response_id is not None:
        extra_fields["previous_response_id"] = request.previous_response_id
    # State the proxy cannot resolve locally is forwarded verbatim to native Responses
    # providers; the Chat builder strips it via _RESPONSES_ONLY_EXTRA_KEYS.
    if request.conversation is not None:
        extra_fields["conversation"] = request.conversation
    if request.prompt is not None:
        extra_fields["prompt"] = request.prompt
    if request.background is not None:
        extra_fields["background"] = request.background
    if request.max_tool_calls is not None:
        extra_fields["max_tool_calls"] = request.max_tool_calls
    if request.truncation is not None:
        extra_fields["truncation"] = request.truncation
    if request.include is not None:
        extra_fields["include"] = request.include
    # Forward ``include_obfuscation`` only. ``include_usage`` is deliberately not
    # forwarded: the Responses API rejects it with a 400, since usage always arrives in
    # response.completed.
    if (
        request.stream_options is not None
        and request.stream_options.include_obfuscation is not None
    ):
        extra_fields["stream_options"] = {
            "include_obfuscation": request.stream_options.include_obfuscation
        }
    if request.reasoning is not None:
        reasoning_dict = request.reasoning.model_dump(exclude_none=True)
        if reasoning_dict:
            extra_fields["reasoning"] = reasoning_dict

    # Forward the spec-shaped ``text`` config (``{format, verbosity}``). The flat legacy
    # shape is handled through ``response_format`` above.
    if isinstance(raw_text, dict) and ("format" in raw_text or "verbosity" in raw_text):
        text_extra = {k: v for k, v in raw_text.items() if v is not None}
        if text_extra:
            extra_fields["text"] = text_extra

    # Preserve Responses-only tools (file_search, code_interpreter, computer_use, mcp,
    # future built-ins) verbatim for a native provider; other providers must log their own
    # drop warning.
    if preserved_tools:
        extra_fields["responses_tools"] = preserved_tools

    # Preserve request fields the schema does not model (``extra="allow"``), such as
    # context_management, prompt_cache_options and moderation: a native provider must
    # receive them verbatim, and the other request builders strip the carrier key.
    model_extra = getattr(request, "model_extra", None)
    if isinstance(model_extra, dict) and model_extra:
        extra_fields["responses_raw_fields"] = dict(model_extra)

    # FormatContext is the canonical home of the namespace map; ``tool_search``
    # namespaces ride along so response-side name restoration sees them.
    if namespace_map:
        from llm_proxy.protocols.openresponses.handler import update_format_context

        update_format_context(namespace_map=namespace_map)

    req = InternalRequest(
        model=request.model,
        conversation=ConversationContext(system_messages=system_messages, messages=messages),
        tools=tools if tools else None,
        tool_choice=tool_choice,
        params=params,
        stream=request.stream,
        extra=extra_fields,
    )
    if namespace_map:
        # Provider serializers flatten history tool-call names with this map.
        req._namespace_map = namespace_map
    if discovered_tools:
        req._discovered_tools = discovered_tools
    if unresolved_item_refs:
        # Read by PreviousResponseResolutionStage once the previous response is materialized
        # into the conversation.
        req._unresolved_item_references = unresolved_item_refs
    if request.metadata and request.metadata.get("user"):
        req.user = request.metadata.get("user")
    return req


def _convert_usage(usage: dict[str, Any] | None) -> dict[str, Any]:
    if not usage:
        usage = {}

    # Spec: all five fields are required on ResponseResource.usage, so the builder
    # supplies zero-value defaults that provider details then override.
    input_details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details")
    output_details = usage.get("completion_tokens_details") or usage.get("output_tokens_details")
    return build_usage_payload(
        input_tokens=usage.get("prompt_tokens") or 0,
        output_tokens=usage.get("completion_tokens") or 0,
        total_tokens=usage.get("total_tokens"),
        input_details=input_details if isinstance(input_details, dict) else None,
        output_details=output_details if isinstance(output_details, dict) else None,
    )


def _content_blocks_to_text(blocks: list[Any]) -> str:
    parts: list[str] = []
    for b in blocks:
        if hasattr(b, "text"):
            parts.append(b.text)
        elif hasattr(b, "thinking"):
            parts.append(f"[thinking: {b.thinking}]")
        elif isinstance(b, dict):
            parts.append(b.get("text", b.get("title", str(b))))
        else:
            parts.append(str(b))
    return "\n".join(parts)


def web_search_declared_as_function(raw_tools: list[dict[str, Any]] | None) -> bool:
    """Whether the client declared ``web_search`` as a client-executed tool.

    Clients with their own search implementation declare it as a function tool and expect
    the call back; clients declaring the builtin expect a server-side ``web_search_call``."""
    if not raw_tools:
        return False
    for tool in raw_tools:
        if not isinstance(tool, dict):
            continue
        tool_type = tool.get("type")
        if tool_type in ("function", "custom") and tool.get("name") == "web_search":
            return True
        if tool_type == "namespace":
            for child in tool.get("tools") or []:
                if isinstance(child, dict) and child.get("name") == "web_search":
                    return True
    return False


def extract_custom_tool_names(raw_tools: list[dict[str, Any]]) -> set[str]:
    """Extract custom tool names from raw request tool dicts.

    Used to decide when a ``function_call`` should be emitted as a ``custom_tool_call``.
    Custom tools nested in ``namespace`` tools are flattened with the same naming scheme
    as ``convert_responses_tools``."""
    names: set[str] = set()
    namespace_mapping: NamespaceMapping | None = None
    for tool in raw_tools:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") == "custom":
            name = tool.get("name", "")
            if name:
                names.add(name)
        elif tool.get("type") == "namespace":
            ns_name = tool.get("name", "")
            if not ns_name:
                continue
            if namespace_mapping is None:
                namespace_mapping = NamespaceMapping()
            for child in tool.get("tools") or []:
                if isinstance(child, dict) and child.get("type") == "custom":
                    child_name = child.get("name", "")
                    if child_name:
                        names.add(namespace_mapping.flatten(ns_name, child_name))
    return names


def match_custom_tool_name(name: str, custom_names: set[str]) -> str | None:
    """Match a name against the custom tool names, tolerating short names.

    Models often echo the short history name (``exec``) instead of the flattened
    ``functions__exec``. Suffix candidates are tried in sorted order, so an ambiguous
    match is deterministic and logged."""
    if not name:
        return None
    if name in custom_names:
        return name
    matches = sorted(flat for flat in custom_names if flat.endswith("__" + name))
    if len(matches) > 1:
        logger.warning(
            "Short tool name '%s' matches multiple custom tools %s; using '%s'",
            name,
            matches,
            matches[0],
        )
    return matches[0] if matches else None


def unwrap_custom_tool_arguments(arguments: str) -> str:
    """Extract the raw input string from JSON-wrapped function-tool arguments.

    The Anthropic bridge turns custom tools into function tools, so the model returns one
    of a plain JSON string, ``{"input": ...}``, ``{"content": ...}`` or
    ``{"value": ...}``. Any other shape is returned unchanged for the client."""
    if not arguments:
        return ""
    try:
        parsed = orjson.loads(arguments)
        if isinstance(parsed, str):
            return parsed
        if isinstance(parsed, dict):
            for key in ("input", "content", "value"):
                if key in parsed:
                    return str(parsed[key])
    except orjson.JSONDecodeError, TypeError, ValueError:
        pass
    return arguments


def _resolve_format_context(context: FormatContext | None) -> FormatContext:
    if context is None:
        try:
            from llm_proxy.protocols.openresponses.handler import get_format_context

            ctx = get_format_context()
            if ctx is not None:
                context = ctx
        except ImportError:
            logger.debug(
                "Could not import get_format_context from openresponses handler; "
                "proceeding without format context."
            )
    if context is None:
        context = FormatContext()
    return context


#: Reason reported when a failed web search carries no usable error payload.
WEB_SEARCH_ERROR_FALLBACK: tuple[str, str] = ("unavailable", "Web search failed")


def parse_web_search_error(content: Any) -> tuple[str, str] | None:
    """Return the ``(error_code, error_message)`` behind a failed web search.

    The interceptor encodes a failure as a ``web_search_tool_result_error`` object or the
    JSON string holding it; ``None`` means the content is not such an object."""
    payload = content
    if isinstance(payload, str):
        try:
            payload = orjson.loads(payload)
        except orjson.JSONDecodeError:
            return None
    if not isinstance(payload, dict) or payload.get("type") != "web_search_tool_result_error":
        return None
    code = payload.get("error_code")
    message = payload.get("error_message")
    fallback_code, fallback_message = WEB_SEARCH_ERROR_FALLBACK
    return (
        code if isinstance(code, str) and code else fallback_code,
        message if isinstance(message, str) and message else fallback_message,
    )


def _collect_web_search_results(output: list[Any]) -> dict[str, dict[str, Any]]:
    web_search_results: dict[str, dict[str, Any]] = {}
    for block in output:
        if isinstance(block, WebSearchToolResultBlock):
            sources: list[dict[str, str]] = []
            if isinstance(block.content, list):
                for item in block.content:
                    if isinstance(item, dict):
                        sources.append(
                            {
                                "url": str(item.get("url", "")),
                                "title": str(item.get("title", "")),
                            }
                        )
            entry: dict[str, Any] = {
                "sources": sources,
                "is_error": block.is_error,
            }
            if block.is_error:
                # A failed search has no sources: keep the reason so the call can report it.
                code, message = parse_web_search_error(block.content) or WEB_SEARCH_ERROR_FALLBACK
                entry["error_code"] = code
                entry["error_message"] = message
            web_search_results[block.tool_use_id] = entry
    return web_search_results


def normalize_responses_annotation(citation: dict[str, Any]) -> dict[str, Any] | None:
    """Normalize a citation/annotation dict into Responses ``UrlCitationBody`` shape."""
    ctype = citation.get("type")
    if ctype == "url_citation":
        inner = citation.get("url_citation")
        source = inner if isinstance(inner, dict) else citation
        return {
            "type": "url_citation",
            "url": source.get("url", ""),
            "start_index": source.get("start_index", 0),
            "end_index": source.get("end_index", 0),
            "title": source.get("title", ""),
        }
    if isinstance(ctype, str) and ctype and citation.get("url"):
        # The annotation union has no location-citation type, so URL/title evidence from
        # Anthropic-native citations projects onto url_citation; without a real URL the
        # annotation would carry fabricated offsets, so it is dropped.
        return {
            "type": "url_citation",
            "url": citation.get("url"),
            "start_index": 0,
            "end_index": 0,
            "title": citation.get("title") or citation.get("document_title", ""),
        }
    if ctype in ("file_citation", "container_file_citation", "file_path"):
        return dict(citation)
    return None


def _format_text_block(
    block: TextBlock, include: list[str] | None, response: InternalResponse
) -> dict[str, Any]:
    annotations: list[dict[str, Any]] = []
    if block.citations:
        for citation in block.citations:
            if not isinstance(citation, dict):
                continue
            normalized = normalize_responses_annotation(citation)
            if normalized is not None:
                annotations.append(normalized)
    text_part: dict[str, Any] = {
        "type": "output_text",
        "text": block.text,
        "annotations": annotations,
        "logprobs": [],
    }
    if include and "message.output_text.logprobs" in include:
        logprobs_list: list[dict[str, Any]] = []
        if response.logprobs and response.logprobs.content:
            logprobs_list = [
                {
                    "token": t.token,
                    "logprob": t.logprob,
                    "bytes": t.bytes,
                    "top_logprobs": [
                        {"token": x.token, "logprob": x.logprob, "bytes": x.bytes}
                        for x in (t.top_logprobs or [])
                    ],
                }
                for t in response.logprobs.content
            ]
        text_part["logprobs"] = logprobs_list
    phase = block.phase if block.phase in ("commentary", "final_answer") else "final_answer"
    return {
        "type": "message",
        "id": generate_item_id(),
        "status": "completed",
        "role": "assistant",
        "phase": phase,
        "content": [text_part],
    }


def _format_thinking_block(
    block: ThinkingBlock | RedactedThinkingBlock,
    include: list[str] | None,
    *,
    stateless: bool = False,
) -> dict[str, Any]:
    """Format a thinking block as a completed reasoning item.

    ``content`` (``reasoning_text``) and ``summary`` (``summary_text``) stay separate
    when the source carried both; an explicit encrypted credential is always emitted."""
    del include, stateless
    text = REDACTED_THINKING_TEXT if isinstance(block, RedactedThinkingBlock) else block.thinking
    origin = block.signature_origin
    summary_text = getattr(block, "summary_text", None)
    summary_only = bool(getattr(block, "summary_only", False))
    if summary_text is None:
        content_parts = [{"type": "reasoning_text", "text": text}] if text else []
        summary_parts = [{"type": "summary_text", "text": text}] if text else []
    else:
        source_text = text if isinstance(block, RedactedThinkingBlock) else block.thinking
        content_text = "" if summary_only else source_text
        content_parts = [{"type": "reasoning_text", "text": content_text}] if content_text else []
        summary_parts = [{"type": "summary_text", "text": summary_text}] if summary_text else []
    reasoning_item: dict[str, Any] = {
        "type": "reasoning",
        "id": generate_item_id(),
        "status": "completed",
        "content": content_parts,
        "summary": summary_parts,
    }
    native_payload = getattr(block, "signature", None) or getattr(block, "data", None)
    encrypted = getattr(block, "encrypted_content", None)
    if native_payload:
        reasoning_item["encrypted_content"] = tag_credential(origin, native_payload)
    elif encrypted:
        reasoning_item["encrypted_content"] = tag_credential(origin, encrypted)
    return reasoning_item


def _format_tool_use_block(
    block: ToolUseBlock | ServerToolUseBlock | CustomToolUseBlock,
    include: list[str] | None,
    web_search_results: dict[str, dict[str, Any]],
    context: FormatContext,
) -> dict[str, Any]:
    name = block.name
    if is_web_search_tool_name(name):
        args = block.input
        query = args.get("query", "") if isinstance(args, dict) else ""
        result_data = web_search_results.get(block.id)
        if not result_data and web_search_declared_as_function(context.tools):
            # web_search declared as a client function tool (e.g. Hermes Agent): emit a
            # function_call so the client runs the search; a web_search_call would make it think
            # the search already ran.
            if isinstance(args, dict):
                args_str = orjson.dumps(args).decode()
            elif isinstance(args, str):
                args_str = args
            else:
                args_str = "{}"
            return {
                "type": "function_call",
                "id": generate_item_id(),
                "call_id": block.id,
                "name": name,
                "arguments": args_str,
                "status": "completed",
            }

        # Interceptor-executed search or a builtin declaration: report a completed
        # web_search_call. An upstream-executed search re-emits its full action (query, and
        # sources when included) verbatim.
        ws_item: dict[str, Any] = {
            "type": "web_search_call",
            "id": f"ws_{secrets.token_hex(12)}",
            "status": "failed" if result_data and result_data.get("is_error") else "completed",
        }
        upstream_action = None
        if isinstance(block, (ToolUseBlock, ServerToolUseBlock)) and block.extra:
            upstream_action = block.extra.get("responses_action")
        if isinstance(upstream_action, dict):
            ws_item["action"] = dict(upstream_action)
        else:
            ws_item["action"] = {
                "type": "search",
                "query": query,
                "queries": [query] if query else [],
            }
        if result_data:
            if result_data.get("is_error"):
                # The reason travels on the action, as in the streaming shape.
                ws_item["action"]["error_code"] = result_data["error_code"]
                ws_item["action"]["error_message"] = result_data["error_message"]
            else:
                if include and "web_search_call.action.sources" in include:
                    ws_item["action"]["sources"] = result_data["sources"]
                if include and "web_search_call.results" in include:
                    ws_item["results"] = result_data["sources"]
        return ws_item

    if name == "tool_search":
        meta = block.extra or {}
        ts_args = block.input
        if isinstance(ts_args, str):
            try:
                ts_args = orjson.loads(ts_args)
            except orjson.JSONDecodeError:
                logger.warning(
                    "Failed to parse tool_search arguments as JSON: %s",
                    ts_args[:200],
                )
                ts_args = {}
        if "responses_raw_arguments" in meta:
            ts_args = meta["responses_raw_arguments"]
        elif (
            isinstance(block, ServerToolUseBlock)
            and not meta
            and isinstance(block.input, dict)
            and set(block.input) == {"arguments"}
        ):
            ts_args = block.input["arguments"]
        if isinstance(block, ServerToolUseBlock) and not meta:
            return {
                "type": "tool_search_call",
                "id": block.id,
                "arguments": ts_args if isinstance(ts_args, dict) else {},
            }
        item: dict[str, Any] = {
            "type": "tool_search_call",
            "id": meta.get("responses_id") or generate_item_id(),
            "arguments": ts_args if isinstance(ts_args, dict) else {},
        }
        if isinstance(block, ToolUseBlock) and not isinstance(block, ServerToolUseBlock):
            item["call_id"] = meta.get("responses_call_id", block.id)
        elif meta.get("responses_call_id") is not None:
            item["call_id"] = meta["responses_call_id"]
        if "responses_status" in meta:
            item["status"] = meta["responses_status"]
        if "responses_execution" in meta:
            item["execution"] = meta["responses_execution"]
        elif isinstance(block, ToolUseBlock) and not isinstance(block, ServerToolUseBlock):
            item["status"] = item.get("status", "completed")
            item["execution"] = item.get("execution", "client")
        return item

    display_name, namespace = restore_tool_name(context.namespace_map, block.name)
    block_namespace = getattr(block, "namespace", None)
    if not block_namespace and isinstance(block, CustomToolUseBlock):
        block_namespace = (block.extra or {}).get("namespace")
    if block_namespace:
        namespace = block_namespace
        mapped = context.namespace_map.get(display_name) if context.namespace_map else None
        if mapped and len(mapped) >= 2 and mapped[0] == block_namespace:
            display_name = mapped[-1]

    raw_args = block.extra.get(RAW_ARGUMENTS_KEY)
    if isinstance(raw_args, str):
        args = raw_args
    else:
        args = block.input
        if isinstance(args, dict):
            args = orjson.dumps(args).decode()

    # Keep the custom tool type when the request declared this name as a custom tool;
    # matching tolerates the short history name (``exec``) instead of the flattened
    # ``functions__exec``.
    item_type = "function_call"
    if isinstance(block, CustomToolUseBlock) or (
        context.tools
        and match_custom_tool_name(name, extract_custom_tool_names(context.tools)) is not None
    ):
        item_type = "custom_tool_call"

    func_call_item: dict[str, Any] = {
        "type": item_type,
        "id": generate_item_id(),
        "call_id": block.id,
        "name": display_name,
        "status": "completed",
    }
    if namespace:
        func_call_item["namespace"] = namespace
    if item_type == "custom_tool_call":
        # Unwrap the {"content": ...} wrapper the function-tool conversion added, leaving the
        # raw text the client expects as ``input``.
        func_call_item["input"] = unwrap_custom_tool_arguments(args)
    else:
        func_call_item["arguments"] = args
    if isinstance(block, ToolUseBlock) and block.extra.get("thought_signature"):
        func_call_item["thought_signature"] = tag_credential(
            block.thought_signature_origin, block.extra["thought_signature"]
        )
    return func_call_item


def _format_refusal_block(
    block: RefusalBlock, output: list[dict[str, Any]]
) -> dict[str, Any] | None:
    msg_content: list[dict[str, Any]] = [{"type": "refusal", "refusal": block.refusal}]
    if output and output[-1]["type"] == "message":
        output[-1]["content"].extend(msg_content)
        return None
    return {
        "type": "message",
        "id": generate_item_id(),
        "status": "completed",
        "role": "assistant",
        "phase": "final_answer",
        "content": msg_content,
    }


def _format_output_audio_block(block: AudioBlock) -> dict[str, Any] | None:
    """Render an AudioBlock as the spec's ``output_audio`` item.

    ``ResponseOutputAudio.data`` must be base64 audio and the item has no URL or
    reference field, so a ``url``/``file_id`` source returns None and the caller keeps
    the text placeholder instead of losing the turn.
    """
    source = block.source
    if source.type != "base64":
        return None
    if not source.data and not source.transcript:
        return None
    return {
        "type": "output_audio",
        "data": source.data,
        "transcript": source.transcript or "",
    }


def _format_media_block(
    block: ImageBlock | AudioBlock | VideoBlock | DocumentBlock | FileBlock,
) -> dict[str, Any]:
    """Render a media block the Responses wire cannot carry as a text item.

    The spec has no output part for generated video or for a model-produced image
    (image generation is its own item type), so the media type or reference is
    surfaced as ``output_text`` instead of dropping the block. Audio has a native
    slot (``output_audio``) and only reaches here when its source cannot fill it.
    """
    if isinstance(block, DocumentBlock):
        text = document_output_placeholder(block)
    elif isinstance(block, FileBlock):
        text = file_output_placeholder(block)
    else:
        text = media_output_placeholder(block)
    return {
        "type": "message",
        "id": generate_item_id(),
        "status": "completed",
        "role": "assistant",
        "phase": "final_answer",
        "content": [{"type": "output_text", "text": text}],
    }


def _format_tool_result_block(block: Any) -> dict[str, Any] | None:
    # Web search results are already emitted as web_search_call items.
    if isinstance(block, WebSearchToolResultBlock):
        return None
    if isinstance(block, ToolSearchToolResultBlock):
        tools = block.content
        if isinstance(tools, str):
            try:
                tools = orjson.loads(tools)
            except orjson.JSONDecodeError:
                logger.warning(
                    "Failed to parse tool_search result as JSON: %s",
                    tools[:200],
                )
                tools = []
        meta = block.extra or {}
        item: dict[str, Any] = {
            "type": "tool_search_output",
            "id": meta.get("responses_id") or generate_item_id(),
            "call_id": meta.get("responses_call_id", block.tool_use_id),
            "status": meta.get("responses_status") or "completed",
            "execution": meta.get("responses_execution") or "client",
            "tools": tools,
        }
        return item
    content = block.content
    if isinstance(content, list):
        content = _content_blocks_to_text(content)
    elif not isinstance(content, str):
        content = str(content)
    meta = getattr(block, "extra", None) or {}
    output_type = meta.get("responses_output_type", "function_call_output")
    item = {
        "type": output_type,
        "id": meta.get("responses_id") or generate_item_id(),
        "call_id": block.tool_use_id,
        "output": content,
        "status": "completed",
    }
    if getattr(block, "namespace", None):
        item["namespace"] = block.namespace
    if getattr(block, "name", None):
        item["name"] = block.name
    return item


def _format_output_item(
    block: Any,
    output: list[dict[str, Any]],
    include: list[str] | None,
    response: InternalResponse,
    web_search_results: dict[str, dict[str, Any]],
    context: FormatContext,
) -> dict[str, Any] | None:
    """Convert one output block to a Responses item.

    None when the block is already represented by an earlier item (web search results) or
    was merged into the trailing message (refusals)."""
    if isinstance(block, TextBlock):
        return _format_text_block(block, include, response)
    if isinstance(block, (ThinkingBlock, RedactedThinkingBlock)):
        return _format_thinking_block(block, include, stateless=context.store is False)
    if isinstance(block, TOOL_CALL_BLOCK_TYPES):
        return _format_tool_use_block(block, include, web_search_results, context)
    if isinstance(block, RefusalBlock):
        return _format_refusal_block(block, output)
    if isinstance(block, AudioBlock):
        audio_item = _format_output_audio_block(block)
        if audio_item is not None:
            return audio_item
        return _format_media_block(block)
    if isinstance(block, (ImageBlock, VideoBlock, DocumentBlock, FileBlock)):
        return _format_media_block(block)
    if isinstance(
        block,
        (
            ToolResultBlock,
            WebSearchToolResultBlock,
            WebFetchToolResultBlock,
            CodeExecutionToolResultBlock,
            BashCodeExecutionToolResultBlock,
            TextEditorCodeExecutionToolResultBlock,
            ToolSearchToolResultBlock,
        ),
    ):
        return _format_tool_result_block(block)
    return None


def incomplete_reason_from_finish(finish_reason: str | None) -> str | None:
    """Map a finish reason to ``incomplete_details.reason``, or None for a complete turn."""
    if finish_reason == "content_filter":
        return "content_filter"
    if finish_reason == "length":
        return "max_output_tokens"
    return None


def _build_status_and_error(
    response: InternalResponse,
) -> tuple[str, dict[str, Any] | None, dict[str, Any] | None]:
    status = "completed"
    error: dict[str, Any] | None = None
    incomplete_details: dict[str, Any] | None = None
    finish_reason = response.finish_reason
    if finish_reason in ("length", "content_filter"):
        status = "incomplete"
        provider_reason = (response.provider_info or {}).get("incomplete_reason")
        incomplete_reason = provider_reason or incomplete_reason_from_finish(finish_reason)
        incomplete_details = {"reason": incomplete_reason}
    elif finish_reason == "schema_enforcement_failed":
        status = "failed"
        error = {
            "code": "schema_enforcement_failed",
            "message": "Provider response failed schema enforcement.",
            "type": "invalid_request_error",
            "param": None,
        }
    elif finish_reason == "error":
        status = "failed"
        # A 2xx response object whose status is failed/cancelled must surface the upstream
        # error instead of masquerading as a completion; the provider serializer carries that
        # payload through provider_info.
        upstream_error = (response.provider_info or {}).get("upstream_error")
        if isinstance(upstream_error, dict) and (
            upstream_error.get("message") or upstream_error.get("code")
        ):
            error = {
                "code": upstream_error.get("code") or "provider_error",
                "message": upstream_error.get("message")
                or "Provider returned an error finish reason.",
                "type": upstream_error.get("type") or "provider_error",
                "param": upstream_error.get("param"),
            }
        else:
            error = {
                "code": "provider_error",
                "message": "Provider returned an error finish reason.",
                "type": "provider_error",
                "param": None,
            }
    return status, error, incomplete_details


def _build_usage(response: InternalResponse) -> dict[str, Any]:
    if not response.usage:
        return _convert_usage(None)
    usage_payload: dict[str, Any] = {
        "prompt_tokens": response.usage.input_tokens,
        "completion_tokens": response.usage.output_tokens,
        "total_tokens": (
            response.usage.total_tokens
            if response.usage.total_tokens is not None
            else response.usage.input_tokens + response.usage.output_tokens
        ),
    }
    # Fold provider-canonical fields into the OpenAI-dialect details objects.
    prompt_details = (
        asdict(response.usage.prompt_tokens_details) if response.usage.prompt_tokens_details else {}
    )
    if response.usage.cache_read_input_tokens:
        prompt_details["cached_tokens"] = max(
            prompt_details.get("cached_tokens") or 0,
            response.usage.cache_read_input_tokens,
        )
    if response.usage.cache_creation_input_tokens:
        prompt_details["cache_write_tokens"] = response.usage.cache_creation_input_tokens
    # The long-lifetime slice of those writes (OpenAI prices a 12-hour write above a
    # 30-minute one); nested under the write it belongs to, never added to it.
    long_writes = (
        response.usage.prompt_tokens_details.cache_write_long_tokens
        if response.usage.prompt_tokens_details
        else None
    )
    long_ttl = (
        response.usage.prompt_tokens_details.cache_write_long_ttl
        if response.usage.prompt_tokens_details
        else None
    )
    if long_writes and long_ttl != "1h":
        prompt_details["cache_write_tokens_details"] = {"ttl_12h_tokens": long_writes}
    # The canonical record's snake_case keys duplicate what the client reads under
    # ``input_tokens_details``; leaving both would report one fact twice.
    prompt_details.pop("cache_write_long_tokens", None)
    prompt_details.pop("cache_write_long_ttl", None)
    if prompt_details:
        usage_payload["prompt_tokens_details"] = prompt_details
    completion_details = (
        asdict(response.usage.completion_tokens_details)
        if response.usage.completion_tokens_details
        else {}
    )
    if response.usage.reasoning_tokens:
        completion_details["reasoning_tokens"] = max(
            completion_details.get("reasoning_tokens") or 0,
            response.usage.reasoning_tokens,
        )
    if completion_details:
        usage_payload["completion_tokens_details"] = completion_details
    return _convert_usage(usage_payload)


def _build_response_resource(
    context: FormatContext,
    response_id: str,
    response_model: str,
    created_at: int,
    completed_at: int | None,
    status: str,
    output: list[dict[str, Any]],
    error: dict[str, Any] | None,
    usage: dict[str, Any],
    incomplete_details: dict[str, Any] | None,
    provider_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    resource: dict[str, Any] = {
        "id": response_id,
        "object": "response",
        "created_at": created_at,
        "completed_at": completed_at,
        "status": status,
        "model": response_model,
        "previous_response_id": context.previous_response_id,
        "instructions": context.instructions,
        "output": output,
        "error": error,
        # Echo the request's raw tool declarations: ResponseResource carries the effective
        # tool set.
        "tools": [t for t in (context.tools or []) if isinstance(t, dict)],
        "tool_choice": context.tool_choice if context.tool_choice is not None else "auto",
        "truncation": context.truncation or "disabled",
        "parallel_tool_calls": (
            True if context.parallel_tool_calls is None else context.parallel_tool_calls
        ),
        "text": context.text or {"format": {"type": "text"}},
        # Spec: top_p/temperature are required numbers on ResponseResource; default 1.0.
        "top_p": context.top_p if context.top_p is not None else 1.0,
        "presence_penalty": (
            context.presence_penalty if context.presence_penalty is not None else 0.0
        ),
        "frequency_penalty": (
            context.frequency_penalty if context.frequency_penalty is not None else 0.0
        ),
        "top_logprobs": context.top_logprobs or 0,
        "temperature": context.temperature if context.temperature is not None else 1.0,
        "reasoning": context.reasoning,
        "usage": usage,
        "max_output_tokens": context.max_output_tokens,
        "max_tool_calls": context.max_tool_calls,
        "store": context.store or False,
        "background": context.background or False,
        "service_tier": context.service_tier or "default",
        "metadata": context.metadata or {},
        "safety_identifier": context.safety_identifier,
        "prompt_cache_key": context.prompt_cache_key,
        "incomplete_details": incomplete_details,
    }

    # Echo upstream response-level fields the internal model does not carry, so the
    # converted path matches the tiers that forward the raw body untouched.
    for passthrough_key in RESPONSE_PASSTHROUGH_KEYS:
        value = (provider_info or {}).get(passthrough_key)
        # ``access_programs`` is required (nullable) on the official Response, so it is always
        # present; the rest appear only when set.
        if value is not None or passthrough_key == "access_programs":
            resource[passthrough_key] = value

    return resource


@register_protocol_serializer("openresponses")
class OpenResponsesProtocolSerializer(ProtocolSerializer):
    @property
    def protocol_name(self) -> str:
        return "openresponses"

    def parse_request(self, data: dict[str, Any]) -> InternalRequest:
        """Parse an OpenResponses request dict; ``raw_text`` keeps the nested ``text.format``."""
        request = ResponsesRequest.model_validate(data)
        return _convert_request_to_unified(request, raw_text=data.get("text"))

    def format_response(
        self, response: InternalResponse, context: FormatContext | None = None
    ) -> dict[str, Any]:
        if not isinstance(response, InternalResponse):
            logger.error("Invalid response type: %s", type(response).__name__)
            return {"error": "Invalid response type"}

        context = _resolve_format_context(context)
        response_id = response.id or generate_response_id()
        response_model = response.model or "unknown"
        created_at = response.created_at or int(time.time())

        # First pass: collect web search results keyed by tool_use_id
        web_search_results = _collect_web_search_results(response.output)

        # Second pass: build output items
        output: list[dict[str, Any]] = []
        for block in response.output:
            item = _format_output_item(
                block, output, context.include, response, web_search_results, context
            )
            if item is not None:
                output.append(item)

        if not output:
            output.append(
                {
                    "type": "message",
                    "id": generate_item_id(),
                    "status": "completed",
                    "role": "assistant",
                    "phase": "final_answer",
                    "content": [{"type": "output_text", "text": ""}],
                }
            )

        # Re-insert raw upstream items with no internal block equivalent (local_shell_call,
        # agent_message, compaction, ...), keeping the round-trip lossless. ``position``
        # counts the converted blocks before the item; earlier insertions shift later ones.
        raw_output = getattr(response, "raw_output", None)
        if raw_output:
            for inserted, (position, raw_item) in enumerate(
                sorted(raw_output, key=lambda pair: pair[0])
            ):
                output.insert(min(position + inserted, len(output)), dict(raw_item))

        status, error, incomplete_details = _build_status_and_error(response)
        # Spec: an item ending in a terminal incomplete state MUST be the last one emitted,
        # and the response MUST be incomplete. ``output_audio`` carries no status field.
        if status == "incomplete" and output and "status" in output[-1]:
            output[-1]["status"] = "incomplete"

        completed_at = int(time.time()) if status != "in_progress" else None

        usage = _build_usage(response)

        # Cache reasoning by call_id for the next turn; a write failure must never fail the
        # response.
        try_cache_reasoning_from_responses_output(
            output,
            response_id,
            logger_prefix="Serializer",
            tenant=getattr(context, "tenant_id", None),
        )

        return _build_response_resource(
            context,
            response_id=response_id,
            response_model=response_model,
            created_at=created_at,
            completed_at=completed_at,
            status=status,
            output=output,
            error=error,
            usage=usage,
            incomplete_details=incomplete_details,
            provider_info=response.provider_info or {},
        )


__all__ = [
    "OpenResponsesProtocolSerializer",
    "_convert_input_content",
    "conversation_to_input_items",
    "_parse_tool",
    "_parse_tool_arguments",
    "extract_custom_tool_names",
    "unwrap_custom_tool_arguments",
]
