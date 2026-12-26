"""OpenAI response formatting for ``OpenAIProtocolSerializer``."""

import logging
import time
from typing import TYPE_CHECKING, Any

import orjson

from llm_proxy.core.exceptions import ProviderError
from llm_proxy.core.reasoning_credentials import tag_credential
from llm_proxy.models import (
    AudioBlock,
    ContentBlock,
    FileBlock,
    ImageBlock,
    InternalResponse,
    RedactedThinkingBlock,
    RefusalBlock,
    TextBlock,
    ThinkingBlock,
    VideoBlock,
)
from llm_proxy.models.finish_reasons import to_openai_finish_reason
from llm_proxy.models.types import ChoiceLogprobs, TokenLogprob
from llm_proxy.serialization._shared_degradation import (
    document_output_placeholder,
    file_output_placeholder,
    media_output_placeholder,
)
from llm_proxy.serialization.content_parsers import REDACTED_THINKING_TEXT
from llm_proxy.serialization.openai.annotations import (
    annotation_visible_link,
    normalize_chat_annotation,
)
from llm_proxy.serialization.tool_arguments import tool_arguments_json

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from llm_proxy.serialization.format_context import FormatContext


def _citation_to_annotation(citation) -> dict[str, Any]:
    if isinstance(citation, dict):
        return citation
    ann: dict[str, Any] = {"type": getattr(citation, "type", "char_location")}
    for attr in [
        "cited_text",
        "document_index",
        "document_title",
        "start_char_index",
        "end_char_index",
        "start_page_number",
        "end_page_number",
        "start_block_index",
        "end_block_index",
        "encrypted_index",
        "title",
        "url",
        "search_result_index",
        "source",
    ]:
        val = getattr(citation, attr, None)
        if val is not None:
            ann[attr] = val
    return ann


def _format_token_logprob(token: TokenLogprob, *, include_top: bool) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "token": token.token,
        "logprob": token.logprob,
        "bytes": token.bytes,
    }
    if include_top:
        entry["top_logprobs"] = [
            _format_token_logprob(candidate, include_top=False)
            for candidate in (token.top_logprobs or [])
        ]
    return entry


def _format_choice_logprobs(logprobs: ChoiceLogprobs | None) -> dict[str, Any] | None:
    if logprobs is None:
        return None
    return {
        "content": (
            [_format_token_logprob(t, include_top=True) for t in logprobs.content]
            if logprobs.content is not None
            else None
        ),
        "refusal": (
            [_format_token_logprob(t, include_top=True) for t in logprobs.refusal]
            if logprobs.refusal is not None
            else None
        ),
    }


class OpenAIFormattingMixin:
    def format_response(
        self, response: InternalResponse, context: FormatContext | None = None
    ) -> dict[str, Any]:
        if response.status == "error" or response.finish_reason == "error":
            upstream = response.provider_info.get("upstream_error")
            upstream = upstream if isinstance(upstream, dict) else {}
            raise ProviderError(
                message=upstream.get("message") or "Provider returned a failed response.",
                error_type=upstream.get("type") or "api_error",
                param=upstream.get("param"),
                code=upstream.get("code") or "provider_error",
                status_code=502,
                provider_name=(response.provider_info or {}).get("provider"),
                original_error=upstream or None,
            )

        choices: list[dict[str, Any]] = []

        if response.choices:
            for record in sorted(response.choices, key=lambda choice: choice.index):
                message = self._format_output_to_message(record.output, None)
                if record.index == 0 and response.provider_info.get("server_tool_calls"):
                    message["server_tool_calls"] = response.provider_info["server_tool_calls"]
                message = self._maybe_attach_global_annotations(message, record.output, response)
                finish_reason = (
                    record.finish_reason
                    if record.finish_reason is not None
                    else response.finish_reason or "stop"
                )
                choices.append(
                    {
                        "index": record.index,
                        "message": message,
                        "logprobs": _format_choice_logprobs(record.logprobs),
                        "finish_reason": to_openai_finish_reason(finish_reason),
                    }
                )
        else:
            # Legacy carriers: a primary output plus optional extra choices.
            all_outputs: list[list[ContentBlock]] = []
            if response.output and response.choices_outputs:
                all_outputs = [response.output, *response.choices_outputs]
            elif response.choices_outputs:
                all_outputs = list(response.choices_outputs)
            else:
                all_outputs = [response.output]
            choice_meta = response.choices_metadata
            for i, output in enumerate(all_outputs):
                message = self._format_output_to_message(output, response)
                if i == 0 and response.provider_info.get("server_tool_calls"):
                    message["server_tool_calls"] = response.provider_info["server_tool_calls"]
                if i == 0:
                    finish_reason = response.finish_reason or "stop"
                    logprobs = response.logprobs
                else:
                    meta = choice_meta[i - 1] if i - 1 < len(choice_meta) else None
                    finish_reason = (
                        meta.finish_reason
                        if meta is not None and meta.finish_reason is not None
                        else response.finish_reason or "stop"
                    )
                    logprobs = meta.logprobs if meta is not None else None
                choices.append(
                    {
                        "index": i,
                        "message": message,
                        "logprobs": _format_choice_logprobs(logprobs),
                        "finish_reason": to_openai_finish_reason(finish_reason),
                    }
                )

        result: dict[str, Any] = {
            "id": response.id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": response.model,
            "choices": choices,
        }

        if response.usage:
            usage_dict: dict[str, Any] = {
                "prompt_tokens": response.usage.input_tokens,
                "completion_tokens": response.usage.output_tokens,
                "total_tokens": response.usage.total_tokens,
            }
            completion_details = response.usage.completion_tokens_details
            reasoning_tokens = completion_details.reasoning_tokens if completion_details else None
            if reasoning_tokens is None:
                reasoning_tokens = response.usage.reasoning_tokens
            if completion_details is not None or reasoning_tokens is not None:
                usage_dict["completion_tokens_details"] = {
                    k: v
                    for k, v in [
                        (
                            "accepted_prediction_tokens",
                            completion_details.accepted_prediction_tokens
                            if completion_details
                            else None,
                        ),
                        (
                            "audio_tokens",
                            completion_details.audio_tokens if completion_details else None,
                        ),
                        (
                            "image_tokens",
                            completion_details.image_tokens if completion_details else None,
                        ),
                        ("reasoning_tokens", reasoning_tokens),
                        (
                            "rejected_prediction_tokens",
                            completion_details.rejected_prediction_tokens
                            if completion_details
                            else None,
                        ),
                        (
                            "text_tokens",
                            completion_details.text_tokens if completion_details else None,
                        ),
                    ]
                    if v is not None
                }
            prompt_details = response.usage.prompt_tokens_details
            cached_tokens = prompt_details.cached_tokens if prompt_details else None
            if cached_tokens is None:
                cached_tokens = response.usage.cache_read_input_tokens
            cache_write_tokens = prompt_details.cache_write_tokens if prompt_details else None
            if cache_write_tokens is None:
                cache_write_tokens = response.usage.cache_creation_input_tokens
            cache_write_long_tokens = (
                prompt_details.cache_write_long_tokens if prompt_details else None
            )
            cache_write_long_ttl = prompt_details.cache_write_long_ttl if prompt_details else None
            cache_write_details = (
                {"ttl_12h_tokens": cache_write_long_tokens}
                if cache_write_long_tokens and cache_write_long_ttl != "1h"
                else None
            )
            if prompt_details is not None or cached_tokens or cache_write_tokens:
                usage_dict["prompt_tokens_details"] = {
                    k: v
                    for k, v in [
                        ("audio_tokens", prompt_details.audio_tokens if prompt_details else None),
                        ("cached_tokens", cached_tokens),
                        ("image_tokens", prompt_details.image_tokens if prompt_details else None),
                        ("text_tokens", prompt_details.text_tokens if prompt_details else None),
                        ("cache_write_tokens", cache_write_tokens),
                        ("cache_write_tokens_details", cache_write_details),
                        ("video_tokens", prompt_details.video_tokens if prompt_details else None),
                    ]
                    if v is not None
                }
            result["usage"] = usage_dict

        if response.provider_info.get("system_fingerprint"):
            result["system_fingerprint"] = response.provider_info["system_fingerprint"]

        if response.provider_info.get("service_tier"):
            result["service_tier"] = response.provider_info["service_tier"]

        if response.provider_info.get("moderation") is not None:
            result["moderation"] = response.provider_info["moderation"]

        return result

    @staticmethod
    def _maybe_attach_global_annotations(
        message: dict[str, Any], output: list[ContentBlock], response: InternalResponse
    ) -> dict[str, Any]:
        if message.get("annotations"):
            return message
        extras = response.provider_info.get("annotations") or []
        if not extras or not any(isinstance(b, TextBlock) and b.text for b in output):
            return message
        reported = {
            id(citation)
            for block in output
            if isinstance(block, TextBlock)
            for citation in (block.citations or [])
        }
        extras = [c for c in extras if id(c) not in reported]
        annotations = []
        for citation in extras:
            annotation = normalize_chat_annotation(citation)
            if annotation is not None:
                annotations.append(annotation)
            elif (link := annotation_visible_link(citation)) is not None:
                message["content"] = (
                    f"{message.get('content')} {link}" if message.get("content") else link
                )
        if annotations:
            message["annotations"] = annotations
        return message

    def format_content_blocks(self, blocks: list[ContentBlock]) -> Any:
        from llm_proxy.serialization.openai.converter import content_to_openai_parts

        if not blocks:
            return None
        return content_to_openai_parts(blocks)

    def _format_output_to_message(
        self, output: list[ContentBlock], response: InternalResponse | None = None
    ) -> dict[str, Any]:
        """Format output blocks as an OpenAI message.

        Blocks with no Chat equivalent become structured text so nothing is
        dropped when routing Anthropic provider output to this protocol.
        """
        from llm_proxy.models import (
            CustomToolUseBlock,
            DocumentBlock,
            ServerToolUseBlock,
            ToolResultBlock,
            ToolUseBlock,
        )
        from llm_proxy.models.content_blocks.anthropic_builtin import (
            BashCodeExecutionToolResultBlock,
            CodeExecutionToolResultBlock,
            ContainerUploadBlock,
            SearchResultBlock,
            TextEditorCodeExecutionToolResultBlock,
            ToolReferenceBlock,
            ToolSearchToolResultBlock,
            WebFetchToolResultBlock,
            WebSearchResultContentBlock,
            WebSearchToolResultBlock,
        )

        message: dict[str, Any] = {"role": "assistant"}

        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        collected_annotations: list[dict[str, Any]] = []
        fallback_links: list[str] = []
        collected_reasoning_details: list[dict[str, Any]] = []
        text_length = 0
        # Ordered ``(tool-call count, segment)`` pairs, applied after the loop so
        # interleaved segments keep their position instead of overwriting.
        reasoning_segments: list[tuple[int, ThinkingBlock | RedactedThinkingBlock]] = []

        for block in output:
            match block:
                case TextBlock():
                    offset = text_length + (1 if text_parts else 0)
                    text_parts.append(block.text)
                    text_length = offset + len(block.text)
                    if block.citations:
                        for citation in block.citations:
                            raw_citation = _citation_to_annotation(citation)
                            annotation = normalize_chat_annotation(raw_citation, offset=offset)
                            if annotation is not None:
                                collected_annotations.append(annotation)
                            elif (link := annotation_visible_link(raw_citation)) is not None:
                                fallback_links.append(link)
                case ToolUseBlock():
                    if block.extra.get("legacy_function_call"):
                        message["function_call"] = {
                            "name": block.name,
                            "arguments": tool_arguments_json(block, canonical=False),
                        }
                    else:
                        tc: dict[str, Any] = {
                            "id": block.id,
                            "type": "function",
                            "function": {
                                "name": block.name,
                                "arguments": tool_arguments_json(block),
                            },
                        }
                        if block.thought_signature:
                            tc["thought_signature"] = tag_credential(
                                block.thought_signature_origin, block.thought_signature
                            )
                        tool_calls.append(tc)
                case CustomToolUseBlock():
                    tool_calls.append(
                        {
                            "id": block.id,
                            "type": "custom",
                            "custom": {"name": block.name, "input": block.input},
                        }
                    )
                case ThinkingBlock():
                    reasoning_segments.append((len(tool_calls), block))
                    details = block.extra.get("reasoning_details")
                    if isinstance(details, list):
                        collected_reasoning_details.extend(details)
                case RedactedThinkingBlock():
                    reasoning_segments.append((len(tool_calls), block))
                    details = block.extra.get("reasoning_details")
                    if isinstance(details, list):
                        collected_reasoning_details.extend(details)
                case RefusalBlock():
                    message["refusal"] = block.refusal
                case AudioBlock():
                    source = block.source
                    complete_audio = (
                        source is not None
                        and source.type == "base64"
                        and isinstance(source.id, str)
                        and isinstance(source.data, str)
                        and isinstance(source.expires_at, int)
                        and not isinstance(source.expires_at, bool)
                        and isinstance(source.transcript, str)
                    )
                    if complete_audio:
                        message["audio"] = {
                            "id": source.id,
                            "data": source.data,
                            "expires_at": source.expires_at,
                            "transcript": source.transcript,
                        }
                    else:
                        text_parts.append(media_output_placeholder(block))
                case ServerToolUseBlock():
                    text_parts.append(
                        orjson.dumps(
                            {
                                "type": "server_tool_use",
                                "id": block.id,
                                "name": block.name,
                                "input": block.input,
                            }
                        ).decode()
                    )
                case WebSearchToolResultBlock():
                    text_parts.append(self._format_anthropic_block_as_text("web_search", block))
                case WebFetchToolResultBlock():
                    text_parts.append(self._format_anthropic_block_as_text("web_fetch", block))
                case WebSearchResultContentBlock():
                    text_parts.append(
                        orjson.dumps({"url": block.url, "title": block.title}).decode()
                    )
                case (
                    CodeExecutionToolResultBlock()
                    | BashCodeExecutionToolResultBlock()
                    | TextEditorCodeExecutionToolResultBlock()
                ):
                    text_parts.append(self._format_code_execution_block(block))
                case SearchResultBlock():
                    texts = []
                    if block.content:
                        for cb in block.content:
                            if isinstance(cb, TextBlock):
                                texts.append(cb.text)
                    text_parts.append(
                        orjson.dumps(
                            {
                                "title": block.title,
                                "content": texts,
                                "file_id": block.file_id,
                            }
                        ).decode()
                    )
                case ContainerUploadBlock():
                    text_parts.append(f"[container_upload: {block.filename or block.file_id}]")
                case ToolReferenceBlock():
                    text_parts.append(f"[tool_reference: {block.tool_name or block.tool_id}]")
                case ToolSearchToolResultBlock():
                    text_parts.append(self._format_anthropic_block_as_text("tool_search", block))
                case ImageBlock():
                    image_url = self._format_image_block(block)
                    if image_url:
                        text_parts.append(f"![image]({image_url})")
                    else:
                        # A ``file_id`` image has no URL the Chat wire can render; keep
                        # the reference (ADR-0071) instead of losing the turn's image.
                        text_parts.append(media_output_placeholder(block))
                case VideoBlock():
                    # Chat Completions has no video output slot: keep the URL (or the
                    # media type) visible rather than dropping the block.
                    text_parts.append(media_output_placeholder(block))
                case DocumentBlock():
                    text_parts.append(document_output_placeholder(block))
                case FileBlock():
                    text_parts.append(file_output_placeholder(block))
                case ToolResultBlock():
                    if isinstance(block.content, str):
                        text_parts.append(block.content)
                    else:
                        texts: list[str] = []
                        for cb in block.content:
                            if isinstance(cb, TextBlock):
                                if cb.text:
                                    texts.append(cb.text)
                            elif isinstance(cb, RefusalBlock):
                                if cb.refusal:
                                    texts.append(f"[Refusal: {cb.refusal}]")
                            else:
                                texts.append(str(cb))
                        text_parts.append(" ".join(texts))

        if fallback_links:
            text_parts.append(" ".join(fallback_links))
        if text_parts:
            message["content"] = " ".join(text_parts)
        else:
            message["content"] = None

        if tool_calls:
            message["tool_calls"] = tool_calls

        if response is not None:
            if "reasoning_content" not in message:
                reasoning = response.get_thinking_content()
                if reasoning:
                    message["reasoning_content"] = reasoning
            if "refusal" not in message:
                refusal = response.get_refusal()
                if refusal:
                    message["refusal"] = refusal
            if not collected_annotations:
                extra_annotations = response.provider_info.get("annotations", [])
                reported = {
                    id(citation)
                    for block in output
                    if isinstance(block, TextBlock)
                    for citation in (block.citations or [])
                }
                extra_annotations = [c for c in extra_annotations if id(c) not in reported]
                if extra_annotations:
                    for citation in extra_annotations:
                        annotation = normalize_chat_annotation(citation)
                        if annotation is not None:
                            collected_annotations.append(annotation)
                        elif (link := annotation_visible_link(citation)) is not None:
                            fallback_links.append(link)
                    if fallback_links:
                        link_text = " ".join(fallback_links)
                        message["content"] = (
                            f"{message['content']} {link_text}"
                            if message.get("content")
                            else link_text
                        )

        if collected_annotations:
            message["annotations"] = collected_annotations

        if collected_reasoning_details:
            message["reasoning_details"] = collected_reasoning_details

        if reasoning_segments:
            self._apply_reasoning_segments(message, reasoning_segments)

        return message

    @staticmethod
    def _apply_reasoning_segments(
        message: dict[str, Any],
        segments: list[tuple[int, ThinkingBlock | RedactedThinkingBlock]],
    ) -> None:
        """Write ``(after_tool_calls, block)`` segments onto a Chat message in place.

        A single segment uses the flat ``reasoning_content`` / ``reasoning_signature`` /
        ``reasoning_is_redacted`` / ``encrypted_content`` fields. Two or more also carry a
        ``reasoning_segments`` array read back by ``parse_reasoning_segments``, while
        ``reasoning_content`` keeps the concatenated text for clients that drop unknown fields."""
        if len(segments) == 1:
            block = segments[0][1]
            if isinstance(block, RedactedThinkingBlock):
                message["reasoning_content"] = REDACTED_THINKING_TEXT
                message["reasoning_is_redacted"] = True
                if block.data:
                    # The opaque payload is the only value a client can echo back
                    # for a valid redacted block; the text is a display marker.
                    message["encrypted_content"] = tag_credential(
                        block.signature_origin, block.data
                    )
                return
            if block.thinking:
                message["reasoning_content"] = block.thinking
            if block.signature:
                message["reasoning_signature"] = tag_credential(
                    block.signature_origin, block.signature
                )
            if block.encrypted_content:
                message["encrypted_content"] = tag_credential(
                    block.signature_origin, block.encrypted_content
                )
            return

        serialized: list[dict[str, Any]] = []
        text_parts: list[str] = []
        for position, block in segments:
            if isinstance(block, RedactedThinkingBlock):
                entry: dict[str, Any] = {
                    "type": "redacted",
                    "data": tag_credential(block.signature_origin, block.data),
                }
                text_parts.append(REDACTED_THINKING_TEXT)
            else:
                entry: dict[str, Any] = {"type": "thinking", "text": block.thinking}
                if block.signature:
                    entry["signature"] = tag_credential(block.signature_origin, block.signature)
                if block.encrypted_content:
                    entry["encrypted_content"] = tag_credential(
                        block.signature_origin, block.encrypted_content
                    )
                if block.thinking:
                    text_parts.append(block.thinking)
            if position > 0:
                # Tool calls preceding this segment, which the parse side
                # re-interleaves on; omitted when zero to keep the common
                # leading-reasoning shape.
                entry["after_tool_calls"] = position
            serialized.append(entry)
        message["reasoning_segments"] = serialized
        if text_parts:
            message["reasoning_content"] = "\n".join(text_parts)

    @staticmethod
    def _format_anthropic_block_as_text(block_type: str, block) -> str:
        """Serialize an Anthropic-only tool result block as structured JSON text."""
        content = getattr(block, "content", "")
        if isinstance(content, list):
            content = str(content)
        return orjson.dumps(
            {
                "type": f"{block_type}_result",
                "tool_use_id": getattr(block, "tool_use_id", ""),
                "content": content,
            }
        ).decode()

    @staticmethod
    def _format_code_execution_block(block) -> str:
        """Wrap code execution output in a markdown fence; Anthropic has no Chat equivalent."""
        content = getattr(block, "content", "")
        return f"```\n{content}\n```"

    def _format_image_block(self, block) -> str | None:
        """Return a data URL for base64, the URL for url, and None for file_id."""
        source = block.source
        match source.type:
            case "base64":
                media_type = source.media_type or "image/png"
                return f"data:{media_type};base64,{source.data}"
            case "url":
                return source.data
            case "file_id":
                return None
