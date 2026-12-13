"""OpenAI response formatting for ``OpenAIProtocolSerializer``."""

import copy
import logging
from typing import TYPE_CHECKING, Any

import orjson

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
from llm_proxy.models.types import ChoiceLogprobs
from llm_proxy.serialization._shared_degradation import (
    document_output_placeholder,
    file_output_placeholder,
    media_output_placeholder,
)
from llm_proxy.serialization.content_parsers import REDACTED_THINKING_TEXT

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


class OpenAIFormattingMixin:
    def format_response(
        self, response: InternalResponse, context: FormatContext | None = None
    ) -> dict[str, Any]:
        import time

        choices: list[dict[str, Any]] = []
        num_choices = 1
        if context is not None and context.n is not None and context.n > 0:
            num_choices = context.n

        # Guard against an empty primary output with non-empty choices_outputs.
        all_outputs: list[list[ContentBlock]] = []
        if response.output and response.choices_outputs:
            all_outputs = [response.output, *response.choices_outputs]
        elif response.choices_outputs:
            all_outputs = list(response.choices_outputs)
        else:
            all_outputs = [response.output]

        # Pre-format so deepcopy works on plain dicts, not live block objects.
        formatted_messages: list[dict[str, Any]] = [
            self._format_output_to_message(out, response) for out in all_outputs
        ]

        choice_meta = response.choices_metadata

        for i in range(num_choices):
            if i < len(formatted_messages):
                message = copy.deepcopy(formatted_messages[i])
            else:
                # The provider returned fewer distinct outputs than requested n;
                # remaining choices duplicate the last real output.
                logger.warning(
                    "Provider returned %d distinct outputs but n=%d was requested; "
                    "duplicating last output for remaining choices",
                    len(formatted_messages),
                    num_choices,
                )
                message = copy.deepcopy(formatted_messages[-1])

            if i == 0:
                finish_reason = response.finish_reason or "stop"
            elif i - 1 < len(choice_meta) and choice_meta[i - 1].finish_reason is not None:
                finish_reason = choice_meta[i - 1].finish_reason
            else:
                finish_reason = response.finish_reason or "stop"
            # Canonical extras (Anthropic ``compaction``/``stop_sequence``, the
            # internal ``context_length`` sentinel) are not in the OpenAI enum.
            finish_reason = to_openai_finish_reason(finish_reason)

            if i == 0 and response.provider_info.get("server_tool_calls"):
                message["server_tool_calls"] = response.provider_info["server_tool_calls"]

            choice_entry: dict[str, Any] = {
                "index": i,
                "message": message,
                # ``logprobs`` is required (nullable) on a Chat Completions
                # choice, and real OpenAI emits it on every choice.
                "logprobs": None,
                "finish_reason": finish_reason,
            }
            choices.append(choice_entry)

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
            # Thinking tokens live in the canonical flat field (the dialect alias
            # is cleared at parse time, ADR-0025); fold it back into the
            # OpenAI-dialect object, mirroring the cache-read fold below.
            reasoning_tokens = completion_details.reasoning_tokens if completion_details else None
            if reasoning_tokens is None:
                reasoning_tokens = response.usage.reasoning_tokens
            # A reported zero is still a report: emit the details object when
            # there is one, but do not fabricate it from an absent value.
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
                        ("reasoning_tokens", reasoning_tokens),
                        (
                            "rejected_prediction_tokens",
                            completion_details.rejected_prediction_tokens
                            if completion_details
                            else None,
                        ),
                    ]
                    if v is not None
                }
            # Cache reads arrive either in the dialect details object or in the flat
            # canonical field (Anthropic/Gemini/Ollama); fold the flat one in so clients
            # read ``cached_tokens`` regardless of provider.
            prompt_details = response.usage.prompt_tokens_details
            cached_tokens = prompt_details.cached_tokens if prompt_details else None
            if cached_tokens is None:
                cached_tokens = response.usage.cache_read_input_tokens
            # Cache writes live in ``cache_creation_input_tokens`` on the canonical
            # record; report the same split here so cache accounting does not
            # depend on the transport.
            cache_write_tokens = prompt_details.cache_write_tokens if prompt_details else None
            if cache_write_tokens is None:
                cache_write_tokens = response.usage.cache_creation_input_tokens
            # The long-lifetime slice of that write, the one part upstreams price
            # apart (OpenAI bills a 12-hour write above a 30-minute one); nested
            # because it is a subset of the write, not another write.
            cache_write_long_tokens = (
                prompt_details.cache_write_long_tokens if prompt_details else None
            )
            cache_write_details = (
                {"ttl_12h_tokens": cache_write_long_tokens} if cache_write_long_tokens else None
            )
            # Only emit the details object for a provider-sent object or observed
            # cache activity; a reported zero stays in the canonical record.
            if prompt_details is not None or cached_tokens or cache_write_tokens:
                usage_dict["prompt_tokens_details"] = {
                    k: v
                    for k, v in [
                        ("audio_tokens", prompt_details.audio_tokens if prompt_details else None),
                        ("cached_tokens", cached_tokens),
                        ("cache_write_tokens", cache_write_tokens),
                        ("cache_write_tokens_details", cache_write_details),
                    ]
                    if v is not None
                }
            result["usage"] = usage_dict

        if response.provider_info.get("system_fingerprint"):
            result["system_fingerprint"] = response.provider_info["system_fingerprint"]

        if response.provider_info.get("service_tier"):
            result["service_tier"] = response.provider_info["service_tier"]

        # Echo the upstream's top-level moderation result (input + output).
        if response.provider_info.get("moderation") is not None:
            result["moderation"] = response.provider_info["moderation"]

        if response.logprobs or choice_meta:
            for i, choice in enumerate(choices):
                logprobs_for_choice: ChoiceLogprobs | None = None
                if i == 0:
                    logprobs_for_choice = response.logprobs
                elif i - 1 < len(choice_meta):
                    logprobs_for_choice = choice_meta[i - 1].logprobs

                if logprobs_for_choice:
                    logprobs_dict: dict[str, Any] = {}
                    if logprobs_for_choice.content:
                        logprobs_dict["content"] = [
                            {
                                "token": t.token,
                                "logprob": t.logprob,
                                **({"bytes": t.bytes} if t.bytes is not None else {}),
                            }
                            for t in logprobs_for_choice.content
                        ]
                    if logprobs_for_choice.refusal:
                        logprobs_dict["refusal"] = [
                            {
                                "token": t.token,
                                "logprob": t.logprob,
                                **({"bytes": t.bytes} if t.bytes is not None else {}),
                            }
                            for t in logprobs_for_choice.refusal
                        ]
                    if logprobs_dict:
                        choice["logprobs"] = logprobs_dict

        return result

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
        collected_reasoning_details: list[dict[str, Any]] = []
        # Ordered ``(tool-call count, segment)`` pairs, applied after the loop so
        # interleaved segments keep their position instead of overwriting.
        reasoning_segments: list[tuple[int, ThinkingBlock | RedactedThinkingBlock]] = []

        for block in output:
            match block:
                case TextBlock():
                    text_parts.append(block.text)
                    if block.citations:
                        collected_annotations.extend(
                            _citation_to_annotation(c) for c in block.citations
                        )
                case ToolUseBlock():
                    tc: dict[str, Any] = {
                        "id": block.id,
                        "type": "function",
                        "function": {
                            "name": block.name,
                            "arguments": orjson.dumps(block.input).decode(),
                        },
                    }
                    if block.thought_signature:
                        tc["thought_signature"] = tag_credential(
                            block.thought_signature_origin, block.thought_signature
                        )
                    tool_calls.append(tc)
                case CustomToolUseBlock():
                    # Chat clients only understand ``type: "function"`` calls, so re-wrap
                    # freeform input in the custom-tool bridge's ``{"content": ...}``
                    # envelope (mirror of OpenAIToolsHandler._custom_tool_to_function).
                    tool_calls.append(
                        {
                            "id": block.id,
                            "type": "function",
                            "function": {
                                "name": block.name,
                                "arguments": orjson.dumps({"content": block.input}).decode(),
                            },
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
                    if block.source:
                        message["audio"] = {
                            "id": block.source.id if hasattr(block.source, "id") else None,
                            "data": block.source.data if block.source.type == "base64" else None,
                            "expires_at": (
                                block.source.expires_at
                                if hasattr(block.source, "expires_at")
                                else None
                            ),
                            "transcript": (
                                block.source.transcript
                                if hasattr(block.source, "transcript")
                                else None
                            ),
                        }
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

        has_refusal = "refusal" in message

        if text_parts:
            message["content"] = " ".join(text_parts)
        else:
            message["content"] = None

        # OpenAI API requires content to be None when refusal is present
        if has_refusal:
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
                    has_refusal = True
                    message["content"] = None
            if "audio" not in message:
                audio = response.get_audio()
                if audio:
                    message["audio"] = audio
            if not collected_annotations:
                extra_annotations = response.provider_info.get("annotations", [])
                if extra_annotations:
                    collected_annotations = list(extra_annotations)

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
