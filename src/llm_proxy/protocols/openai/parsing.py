"""OpenAI-format request parsing for ``OpenAIProtocolSerializer``.

Content parsing is shared with the provider side through
``llm_proxy.serialization.content_parsers``.
"""

import logging
from typing import Any

from llm_proxy.core.reasoning_credentials import untag_block_credential
from llm_proxy.core.thinking import normalize_thinking
from llm_proxy.models import (
    AudioBlock,
    ContentBlock,
    ConversationContext,
    CustomToolUseBlock,
    FunctionTool,
    GenerationParams,
    InternalRequest,
    Message,
    OpenAISpecificParams,
    RefusalBlock,
    RequestMetadata,
    ResponseFormat,
    StreamOptions,
    SystemMessage,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from llm_proxy.models.tools import (
    DEPRECATED_HOSTED_TOOL_TYPES,
    AllowedToolsConfig,
    HostedTool,
    ToolChoice,
    ToolChoiceAllowedTools,
    ToolChoiceCustom,
    ToolChoiceFunction,
    ToolChoiceHosted,
    ToolDefinition,
    is_provider_hosted_tool_type,
)
from llm_proxy.models.tools.openai_builtin import WebSearchTool
from llm_proxy.models.types import AudioSource
from llm_proxy.serialization.content_parsers import (
    parse_audio_block_anthropic,
    parse_audio_block_openai,
    parse_file_block_openai,
    parse_image_block_openai,
    parse_reasoning_segments,
    parse_text_block,
    parse_video_block_anthropic,
    parse_video_block_openai,
    tool_call_thought_signature,
    unparseable_image_placeholder,
)
from llm_proxy.serialization.responses_toolkit import (
    parse_function_tool,
    read_tool_controls,
)
from llm_proxy.serialization.tool_arguments import (
    RAW_ARGUMENTS_KEY,
    parse_wire_tool_arguments,
)

logger = logging.getLogger(__name__)


def _interleave_reasoning_blocks(
    content_blocks: list[ContentBlock],
    reasoning_segments: list[tuple[Any, int]],
) -> list[ContentBlock]:
    """Re-interleave reasoning blocks with tool calls in the emitted order.

    ``after_tool_calls`` records how many tool calls preceded a segment, so segment ``n``
    lands right after the n-th tool call; flattening every reasoning block to the front
    would reorder an interleaved ``thinking -> tool -> thinking`` history. Only
    ``tool_use`` / ``custom_tool_use`` count, since those are what the formatter emits as
    wire ``tool_calls``."""
    if not reasoning_segments:
        return content_blocks
    by_position: dict[int, list[ContentBlock]] = {}
    for block, position in reasoning_segments:
        by_position.setdefault(position, []).append(block)

    result: list[ContentBlock] = list(by_position.get(0, []))
    tool_seen = 0
    for block in content_blocks:
        result.append(block)
        if isinstance(block, (ToolUseBlock, CustomToolUseBlock)):
            tool_seen += 1
            result.extend(by_position.get(tool_seen, []))
    highest = max(by_position, default=0)
    for position in range(tool_seen + 1, highest + 1):
        result.extend(by_position[position])
    return result


class OpenAIParsingMixin:
    @staticmethod
    def _known_request_fields() -> set[str]:
        return {
            "model",
            "messages",
            "temperature",
            "top_p",
            "max_tokens",
            "max_completion_tokens",
            "stop",
            "presence_penalty",
            "frequency_penalty",
            "n",
            "stream",
            "stream_options",
            "tools",
            "tool_choice",
            "functions",
            "function_call",
            "parallel_tool_calls",
            "user",
            "request_id",
            "response_format",
            "seed",
            "logprobs",
            "top_logprobs",
            "service_tier",
            "verbosity",
            "store",
            "metadata",
            "prompt_cache_key",
            "prompt_cache_retention",
            "safety_identifier",
            "audio",
            "modalities",
            "reasoning_effort",
            "prediction",
            "web_search_options",
            "thinking",
            "logit_bias",
        }

    def parse_request(self, data: dict[str, Any]) -> InternalRequest:
        from llm_proxy.core.exceptions import ValidationError

        try:
            model = data["model"]
        except KeyError as e:
            raise ValidationError(f"Missing required field: {e}") from e

        messages = data.get("messages", [])
        conversation = self.parse_conversation(messages)

        params = self._parse_params(data)

        metadata = RequestMetadata(
            request_id=data.get("request_id"),
            user=data.get("user"),
        )

        # include_usage defaults to False, matching the OpenAI default: the
        # proxy does not request the terminal usage chunk on the client's
        # behalf. Without usage, billing falls back to token estimation.
        stream_opts = None
        stream_options = data.get("stream_options")
        if stream_options:
            stream_opts = StreamOptions(
                include_usage=stream_options.get("include_usage", False),
                include_obfuscation=stream_options.get("include_obfuscation"),
            )

        extra = {
            k: v for k, v in data.items() if k not in self._known_request_fields() and v is not None
        }
        if data.get("parallel_tool_calls") is False:
            extra["disable_parallel_tool_use"] = True

        tools = self._parse_tools(data.get("tools"))
        raw_functions = data.get("functions")
        if not tools and isinstance(raw_functions, list):
            legacy_tools: list[ToolDefinition] = []
            for entry in raw_functions:
                if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
                    continue
                legacy_tools.append(
                    FunctionTool(
                        name=entry["name"],
                        description=entry.get("description"),
                        parameters=entry.get("parameters") or {"type": "object"},
                    )
                )
            tools = legacy_tools or None
        if isinstance(raw_functions, list) and raw_functions:
            extra["_legacy_functions"] = raw_functions
        tool_choice = self._parse_tool_choice(data.get("tool_choice"))
        raw_function_call = data.get("function_call")
        if tool_choice is None and raw_function_call is not None:
            tool_choice = self._parse_legacy_function_call(raw_function_call)
        if raw_function_call is not None:
            extra["_legacy_function_call"] = raw_function_call

        return InternalRequest(
            model=model,
            conversation=conversation,
            params=params,
            tools=tools,
            tool_choice=tool_choice,
            n=data.get("n"),
            stream=bool(data.get("stream")),
            stream_options=stream_opts,
            metadata=metadata,
            extra=extra,
        )

    def parse_conversation(self, messages: list[dict]) -> ConversationContext:
        """Map OpenAI messages (developer treated as system) to a ConversationContext."""
        system_messages: list[SystemMessage] = []
        conv_messages: list[Message] = []
        # tool_call_id → function name, used to fill ToolResultBlock.name.
        tool_call_id_to_name: dict[str, str] = {}
        for msg in messages:
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    if isinstance(tc, dict) and tc.get("type") == "function":
                        func = tc.get("function") or {}
                        tc_id = tc.get("id", "")
                        func_name = func.get("name", "")
                        if tc_id and func_name:
                            tool_call_id_to_name[tc_id] = func_name

        seen_conversation_message = False
        legacy_call_counter = 0
        legacy_call_by_name: dict[str, str] = {}
        last_legacy_call: tuple[str, str] | None = None
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content")
            name = msg.get("name")

            if role in ("system", "developer") and not seen_conversation_message:
                text_content = self._extract_text_content(content)
                system_messages.append(
                    SystemMessage.from_text(role=role, text=text_content, name=name)
                )
                continue
            seen_conversation_message = True

            if role in ("system", "developer"):
                conv_messages.append(
                    Message(
                        role=role,
                        content=self.parse_content_blocks(content),
                        name=name,
                    )
                )
                continue

            if role == "function":
                func_name = name or (last_legacy_call[1] if last_legacy_call else "")
                call_id = legacy_call_by_name.get(func_name or "", "")
                if not call_id and last_legacy_call:
                    call_id = last_legacy_call[0]
                content_blocks = self.parse_content_blocks(content)
                if all(isinstance(b, TextBlock) for b in content_blocks):
                    result_content: str | list[ContentBlock] = " ".join(
                        b.text for b in content_blocks if isinstance(b, TextBlock)
                    )
                else:
                    result_content = content_blocks
                conv_messages.append(
                    Message(
                        role="tool",
                        content=[
                            ToolResultBlock(
                                tool_use_id=call_id,
                                content=result_content,
                                name=func_name or None,
                                extra={"legacy_function": True},
                            )
                        ],
                        name=name,
                    )
                )
                continue

            if role == "tool":
                tool_call_id = msg.get("tool_call_id", "")
                content_blocks = self.parse_content_blocks(content)
                func_name = tool_call_id_to_name.get(tool_call_id, name)
                # Multimodal tool results stay structured for upstreams that
                # accept content arrays (Responses ``function_call_output.output``,
                # Gemini ``functionResponse.parts``); plain text stays a string.
                tool_content: str | list[ContentBlock]
                if any(not isinstance(b, TextBlock) for b in content_blocks):
                    tool_content = content_blocks
                else:
                    tool_content = " ".join(
                        b.text for b in content_blocks if isinstance(b, TextBlock)
                    )
                conv_messages.append(
                    Message(
                        role="tool",
                        content=[
                            ToolResultBlock(
                                tool_use_id=tool_call_id,
                                content=tool_content,
                                name=func_name,
                            ),
                        ],
                        name=name,
                    )
                )
                continue

            content_blocks = self.parse_content_blocks(content)

            if role == "assistant":
                legacy_call = msg.get("function_call")
                if isinstance(legacy_call, dict):
                    legacy_call_counter += 1
                    call_id = f"call_legacy_{legacy_call_counter}"
                    func_name = legacy_call.get("name", "")
                    args_str = legacy_call.get("arguments", "{}")
                    args, raw_args = parse_wire_tool_arguments(args_str)
                    extra: dict[str, Any] = {"legacy_function_call": True}
                    if raw_args is not None:
                        extra[RAW_ARGUMENTS_KEY] = raw_args
                    content_blocks.append(
                        ToolUseBlock(
                            id=call_id,
                            name=func_name,
                            input=args,
                            extra=extra,
                        )
                    )
                    last_legacy_call = (call_id, func_name)
                    if func_name:
                        legacy_call_by_name[func_name] = call_id

                tool_calls = msg.get("tool_calls")

                if tool_calls:
                    for tc in tool_calls:
                        if not isinstance(tc, dict):
                            continue
                        tc_type = tc.get("type")
                        if tc_type == "function":
                            func = tc.get("function") or {}
                            args_str = func.get("arguments", "{}")
                            args, raw_args = parse_wire_tool_arguments(args_str)
                            signature, signature_origin = tool_call_thought_signature(tc)
                            extra = {"thought_signature": signature} if signature else {}
                            if raw_args is not None:
                                extra[RAW_ARGUMENTS_KEY] = raw_args
                            tool_block = ToolUseBlock(
                                id=tc.get("id", ""),
                                name=func.get("name", ""),
                                input=args,
                                extra=extra,
                                thought_signature_origin=signature_origin,
                            )
                            untag_block_credential(tool_block)
                            content_blocks.append(tool_block)
                        elif tc_type == "custom":
                            custom = tc.get("custom") or {}
                            content_blocks.append(
                                CustomToolUseBlock(
                                    id=tc.get("id", ""),
                                    name=custom.get("name", ""),
                                    input=custom.get("input", ""),
                                )
                            )

                # Reasoning precedes the answer text, so it goes at the front of
                # the block list: appending would emit model_output before
                # thought on the Gemini Interactions variant, which rejects it.
                reasoning_segments = parse_reasoning_segments(msg)
                reasoning_details = msg.get("reasoning_details")
                if isinstance(reasoning_details, list) and reasoning_details:
                    # OpenRouter's structured reasoning array: clients echo it back, and
                    # models that emit encrypted or summarized entries reject a history
                    # without it. It can arrive with no plaintext reasoning at all.
                    if reasoning_segments:
                        reasoning_segments[0][0].extra["reasoning_details"] = reasoning_details
                    else:
                        reasoning_segments = [
                            (
                                ThinkingBlock(
                                    thinking="",
                                    extra={"reasoning_details": reasoning_details},
                                ),
                                0,
                            )
                        ]
                content_blocks = _interleave_reasoning_blocks(content_blocks, reasoning_segments)

                refusal = msg.get("refusal")
                if refusal and isinstance(refusal, str):
                    content_blocks.append(RefusalBlock(refusal=refusal))

                audio_data = msg.get("audio")
                if audio_data and isinstance(audio_data, dict):
                    audio_bytes = audio_data.get("data") or ""
                    audio_id = audio_data.get("id")
                    audio_type = "base64" if audio_bytes else "file_id"
                    content_blocks.append(
                        AudioBlock(
                            source=AudioSource(
                                type=audio_type,
                                data=audio_bytes if audio_type == "base64" else "",
                                media_type="audio/wav",
                                id=audio_id,
                                expires_at=audio_data.get("expires_at"),
                                transcript=audio_data.get("transcript"),
                            )
                        )
                    )

                # OpenAI sets content=None alongside tool_calls;
                # parse_content_blocks turns that into one empty TextBlock.

                provider_extra = None
                if role == "assistant" and isinstance(msg.get("prefix"), bool):
                    provider_extra = {"prefix": msg["prefix"]}

            else:
                provider_extra = None

            conv_messages.append(
                Message(
                    role=role,
                    content=content_blocks,
                    name=name,
                    provider_extra=provider_extra,
                )
            )

        return ConversationContext(system_messages=system_messages, messages=conv_messages)

    def _extract_text_content(self, content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return " ".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
        return str(content) if content else ""

    def parse_content_blocks(self, content: Any) -> list[ContentBlock]:
        """Map text, image_url, input_audio, file and refusal parts to blocks."""
        if content is None:
            return [TextBlock(text="")]

        if isinstance(content, str):
            return [TextBlock(text=content)]

        if isinstance(content, list):
            blocks: list[ContentBlock] = []
            for part in content:
                if isinstance(part, str):
                    blocks.append(TextBlock(text=part))
                elif isinstance(part, dict):
                    block = parse_text_block(part)
                    if block:
                        blocks.append(block)
                        continue
                    if part.get("type") == "image_url":
                        # A malformed or URL-encoded source cannot be
                        # represented upstream, so it degrades to a placeholder.
                        block = parse_image_block_openai(part)
                        blocks.append(
                            block if block else unparseable_image_placeholder("image_url")
                        )
                        continue
                    block = parse_audio_block_openai(part)
                    if block:
                        blocks.append(block)
                        continue
                    # Anthropic-shaped audio (``{"type": "audio", "source": …}``)
                    # keeps its payload when the request is translated to a wire that
                    # can carry it, mirroring the Anthropic video block below.
                    block = parse_audio_block_anthropic(part)
                    if block:
                        blocks.append(block)
                        continue
                    block = parse_file_block_openai(part)
                    if block:
                        blocks.append(block)
                        continue
                    block = parse_video_block_openai(part)
                    if block:
                        blocks.append(block)
                        continue
                    # An Anthropic-shaped video block (MiniMax declares one on
                    # its Anthropic-compatible wire) stays a video, not text.
                    block = parse_video_block_anthropic(part)
                    if block:
                        blocks.append(block)
                        continue
                    if part.get("type") == "refusal":
                        blocks.append(RefusalBlock(refusal=part.get("refusal", "")))
                        continue
                    # Catch-all for Anthropic-native blocks that reach this
                    # serializer.
                    text = self._degrade_anthropic_block(part)
                    if text:
                        blocks.append(TextBlock(text=text))
            return blocks if blocks else [TextBlock(text="")]

        return [TextBlock(text=str(content))]

    def _parse_params(self, data: dict[str, Any]) -> GenerationParams:
        max_completion_tokens = data.get("max_completion_tokens")
        # max_completion_tokens is OpenAI's preferred alias for max_tokens, but provider
        # builders read only the common field, so mirror it there when the client omits
        # ``max_tokens``. An explicit ``max_tokens`` always wins.
        max_tokens = data.get("max_tokens")
        if max_tokens is None and max_completion_tokens is not None:
            max_tokens = max_completion_tokens

        openai_specific = OpenAISpecificParams(
            max_completion_tokens=max_completion_tokens,
            logprobs=data.get("logprobs"),
            top_logprobs=data.get("top_logprobs"),
            service_tier=data.get("service_tier"),
            verbosity=data.get("verbosity"),
            store=data.get("store"),
            metadata=data.get("metadata"),
            prompt_cache_key=data.get("prompt_cache_key"),
            prompt_cache_retention=data.get("prompt_cache_retention"),
            safety_identifier=data.get("safety_identifier"),
            audio=data.get("audio"),
            modalities=data.get("modalities"),
            reasoning_effort=data.get("reasoning_effort"),
            prediction=data.get("prediction"),
            web_search_options=data.get("web_search_options"),
            parallel_tool_calls=data.get("parallel_tool_calls"),
            logit_bias=data.get("logit_bias"),
        )
        if not any(v is not None for v in vars(openai_specific).values()):
            openai_specific = None

        response_format = None
        rf = data.get("response_format")
        if rf:
            rf_type = rf.get("type", "text")
            if rf_type == "json_schema":
                response_format = ResponseFormat(
                    type=rf_type,
                    json_schema=rf.get("json_schema"),
                )
            else:
                response_format = ResponseFormat(type=rf_type, json_schema=None)

        stop = data.get("stop")
        if isinstance(stop, str):
            stop = [stop]

        return GenerationParams(
            max_tokens=max_tokens,
            temperature=data.get("temperature"),
            top_p=data.get("top_p"),
            stop=stop,
            frequency_penalty=data.get("frequency_penalty"),
            presence_penalty=data.get("presence_penalty"),
            seed=data.get("seed"),
            response_format=response_format,
            openai=openai_specific,
            thinking=normalize_thinking(data),
        )

    @staticmethod
    def _parse_legacy_function_call(raw: Any) -> Any:
        if isinstance(raw, str):
            if raw in ("auto", "none"):
                return ToolChoice(mode=raw)
            return ToolChoiceFunction(name=raw)
        if isinstance(raw, dict) and isinstance(raw.get("name"), str):
            return ToolChoiceFunction(name=raw["name"])
        return None

    def _parse_tools(self, tools: list[dict] | None) -> list[ToolDefinition] | None:
        if not tools:
            return None

        result: list[ToolDefinition] = []
        for tool in tools:
            tool_type = tool.get("type", "function")
            if tool_type == "function":
                # parse_function_tool also reads the Responses-only controls
                # (allowed_callers / defer_loading / async / output_schema), so a
                # Responses-shaped tool still round-trips through this protocol.
                result.append(parse_function_tool(tool))
            elif tool_type == "custom":
                from llm_proxy.models import CustomTool

                custom = tool.get("custom", {}) or {}
                format_info = custom.get("format", {}) or {}
                grammar_info = format_info.get("grammar") or {}
                result.append(
                    CustomTool(
                        name=custom.get("name", ""),
                        description=custom.get("description"),
                        format_type=format_info.get("type"),
                        grammar_definition=grammar_info.get("definition")
                        if format_info.get("type") == "grammar"
                        else None,
                        grammar_syntax=grammar_info.get("syntax")
                        if format_info.get("type") == "grammar"
                        else None,
                        **read_tool_controls(tool),
                    )
                )
            elif tool_type in ("web_search", "web_search_preview"):
                # LiteLLM pattern: built-in web search in the tools array.
                loc = tool.get("user_location")
                approx = (
                    loc.get("approximate")
                    if isinstance(loc, dict) and isinstance(loc.get("approximate"), dict)
                    else {}
                )
                allowed_domains = tool.get("allowed_domains")
                blocked_domains = tool.get("blocked_domains")
                filters = tool.get("filters")
                if isinstance(filters, dict):
                    if allowed_domains is None:
                        allowed_domains = filters.get("allowed_domains")
                    if blocked_domains is None:
                        blocked_domains = filters.get("blocked_domains")
                raw_ws = tool.get("web_search")
                user_loc = None
                if isinstance(loc, dict):
                    user_loc = {
                        "type": loc.get("type", "approximate"),
                        **{
                            k: loc.get(k) if loc.get(k) is not None else approx.get(k)
                            for k in ("city", "country", "region", "timezone")
                        },
                    }
                result.append(
                    WebSearchTool(
                        name="web_search",
                        type=tool_type,
                        search_context_size=tool.get("search_context_size"),
                        allowed_domains=allowed_domains,
                        blocked_domains=blocked_domains,
                        user_location=user_loc,
                        external_web_access=tool.get("external_web_access"),
                        return_token_budget=tool.get("return_token_budget"),
                        search_content_types=tool.get("search_content_types"),
                        image_settings=tool.get("image_settings"),
                        max_uses=tool.get("max_uses"),
                        provider_options=dict(raw_ws) if isinstance(raw_ws, dict) else None,
                    )
                )
            elif is_provider_hosted_tool_type(tool_type):
                # Provider-hosted tools (google_search, x_search, web_extractor, ...) run
                # upstream, so the declaration is carried to a wire that understands it
                # (``serialization.hosted_tools``) rather than dropped here.
                if (reason := DEPRECATED_HOSTED_TOOL_TYPES.get(tool_type)) is not None:
                    logger.warning(
                        "Tool type %r is deprecated upstream: %s",
                        tool_type,
                        reason,
                    )
                result.append(HostedTool.from_wire(tool))
            else:
                # Keep the declaration: it reaches the model only if a provider
                # dialect forwards it.
                logger.warning(
                    "Preserving unknown tool type %r verbatim; it is dropped "
                    "unless the selected provider forwards it",
                    tool_type,
                )
                result.append(HostedTool.from_wire(tool))
        return result if result else None

    def _parse_tool_choice(self, tool_choice: Any | None) -> Any:
        match tool_choice:
            case None:
                return None
            case str() as mode:
                return ToolChoice(mode=mode)
            case {"type": "function", "function": {"name": str(name)}} if name:
                return ToolChoiceFunction(name=name)
            case {"type": "function", "name": str(name)} if name:
                return ToolChoiceFunction(name=name)
            case {"type": "custom", "custom": {"name": str(name)}} if name:
                return ToolChoiceCustom(name=name)
            case {"type": "custom", "name": str(name)} if name:
                return ToolChoiceCustom(name=name)
            case {"type": "allowed_tools"} as tc:
                inner = tc.get("allowed_tools")
                source = inner if isinstance(inner, dict) else tc
                mode = source.get("mode") or "auto"
                raw_tools = source.get("tools") or []
                normalized_tools: list[dict[str, Any]] = []
                for entry in raw_tools:
                    if not isinstance(entry, dict):
                        continue
                    if (
                        entry.get("type") == "function"
                        and isinstance(entry.get("function"), dict)
                        and isinstance(entry["function"].get("name"), str)
                    ):
                        normalized_tools.append(
                            {"type": "function", "name": entry["function"]["name"]}
                        )
                    elif (
                        entry.get("type") == "custom"
                        and isinstance(entry.get("custom"), dict)
                        and isinstance(entry["custom"].get("name"), str)
                    ):
                        normalized_tools.append({"type": "custom", "name": entry["custom"]["name"]})
                    else:
                        normalized_tools.append(dict(entry))
                if mode in ("auto", "none", "required") and not normalized_tools:
                    return ToolChoice(mode=mode)
                return ToolChoiceAllowedTools(
                    allowed_tools=AllowedToolsConfig(mode=mode, tools=normalized_tools)
                )
            case {"type": str(tc_type)} as tc if tc_type:
                name = tc.get("name")
                params = {
                    k: v for k, v in tc.items() if k not in ("type", "name") and v is not None
                }
                return ToolChoiceHosted(
                    type=tc_type,
                    name=name if isinstance(name, str) else None,
                    params=params,
                )
            case _:
                return tool_choice

    @staticmethod
    def _degrade_anthropic_block(part: dict[str, Any]) -> str | None:
        """Degrade an Anthropic-native content block to text for parse_content_blocks."""
        block_type = part.get("type", "")
        if not block_type or block_type in (
            "text",
            "image_url",
            "input_audio",
            "file",
            "refusal",
            "video_url",
        ):
            return None

        match block_type:
            case "tool_use" | "server_tool_use":
                name = part.get("name", "")
                inp = part.get("input", {})
                return f"[{block_type}: {name}({inp})]"
            case "thinking":
                thinking = part.get("thinking", "")
                return f"[thinking: {thinking}]"
            case "redacted_thinking":
                return "[redacted_thinking]"
            case "document":
                source = part.get("source", {})
                data = source.get("data", "") if isinstance(source, dict) else ""
                media_type = source.get("media_type", "") if isinstance(source, dict) else ""
                title = part.get("title", "")
                parts = []
                if title:
                    parts.append(f"title={title}")
                if media_type:
                    parts.append(f"media_type={media_type}")
                if data:
                    text = data[:200]
                    parts.append(f"data={text}")
                return f"[document: {', '.join(parts)}]" if parts else "[document]"
            case _:
                content = part.get("content")
                if content is not None:
                    if isinstance(content, str):
                        return content
                    if isinstance(content, list):
                        texts = []
                        for item in content:
                            if isinstance(item, dict):
                                texts.append(
                                    item.get("text", "") or item.get("data", "") or str(item)
                                )
                            elif isinstance(item, str):
                                texts.append(item)
                        return " ".join(texts) if texts else f"[{block_type}]"

                url = part.get("url", "")
                title = part.get("title", "")
                if url or title:
                    parts = []
                    if title:
                        parts.append(f"title={title}")
                    if url:
                        parts.append(f"url={url}")
                    return f"[{block_type}: {', '.join(parts)}]"

                return f"[{block_type}]"
