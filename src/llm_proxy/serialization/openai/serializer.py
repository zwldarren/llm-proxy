"""OpenAI provider serializer.

Registered here (ADR-0003); targets the Responses API dialect.
"""

from dataclasses import replace
from typing import Any
from uuid import uuid4

import orjson

from llm_proxy.core.exceptions import ProviderError
from llm_proxy.core.thinking import resolve_thinking, thinking_config_to_reasoning_effort
from llm_proxy.core.utils import generate_response_id
from llm_proxy.models import (
    AudioBlock,
    ChoiceLogprobs,
    CustomTool,
    CustomToolUseBlock,
    DocumentBlock,
    FileBlock,
    ImageBlock,
    InternalRequest,
    InternalResponse,
    RedactedThinkingBlock,
    RefusalBlock,
    ServerToolUseBlock,
    TextBlock,
    ThinkingBlock,
    TokenLogprob,
    ToolResultBlock,
    ToolUseBlock,
    VideoBlock,
)
from llm_proxy.models.tools import (
    AnthropicWebSearchTool,
    FunctionTool,
    HostedTool,
    OpenAIToolSearchTool,
    OpenAIWebSearchTool,
    ToolChoice,
    ToolChoiceAllowedTools,
    ToolChoiceCustom,
    ToolChoiceFunction,
    ToolChoiceHosted,
    ToolChoiceNamed,
)
from llm_proxy.models.tools.openai_builtin import (
    normalized_user_location,
    with_web_search_options,
)
from llm_proxy.models.types import Usage
from llm_proxy.observability.logger import get_logger
from llm_proxy.serialization._shared_degradation import media_payload_placeholder
from llm_proxy.serialization.content_parsers import REDACTED_THINKING_TEXT
from llm_proxy.serialization.context import BuildContext
from llm_proxy.serialization.hosted_tools import (
    anthropic_web_search_to_openai,
    normalize_responses_web_search_tool,
    responses_hosted_type_supported,
)
from llm_proxy.serialization.openai.converter import (
    _assistant_message_to_openai,
    _effective_role_for_provider,
    _message_to_openai,
    content_to_openai_parts,
)
from llm_proxy.serialization.openai.response_fields import RESPONSE_PASSTHROUGH_KEYS
from llm_proxy.serialization.providers.base import ProviderSerializer
from llm_proxy.serialization.providers.registry import register_provider_serializer
from llm_proxy.serialization.responses_parts import audio_input_part
from llm_proxy.serialization.responses_toolkit import (
    extract_reasoning_text,
    extract_summary_text,
    write_tool_controls,
)
from llm_proxy.serialization.usage import parse_usage as parse_wire_usage

logger = get_logger(__name__)


def parse_usage_from_response(response: dict[str, Any]) -> Usage | None:
    """Extract ``Usage`` from an OpenAI Responses API response body.

    Shared by the full response parser and the native passthrough path (usage
    only, for billing). The responses dialect's extraction, including billable
    web-search calls reported as output items, lives in the intake adapter
    (ADR-0025).
    """
    return parse_wire_usage("responses", response)


def _audio_placeholder(part: dict[str, Any]) -> str:
    """Text placeholder for an audio content part with no Responses destination.

    The flat Responses form (``input_audio`` with ``audio_url``/``file_id``) is
    forwarded by ``_normalize_responses_part``; what lands here is the nested
    Chat Completions form, which has no addressable audio. Inline ``data:`` URLs
    are deliberately not echoed (a base64 payload would be injected into the
    prompt as text).
    """
    if part.get("type") == "audio_url":
        payload = part.get("audio_url")
        url = payload.get("url") if isinstance(payload, dict) else payload
        if isinstance(url, str) and url and not url.startswith("data:"):
            return f"[Audio: {url}]"
        return "[Audio]"
    payload = part.get("input_audio")
    audio_format = payload.get("format") if isinstance(payload, dict) else None
    return f"[Audio: {audio_format}]" if audio_format else "[Audio]"


def _reject_unaddressable_tool_media(blocks: list[Any], context: BuildContext) -> None:
    """Fail under ``error`` when a tool result carries video (audio is supported)."""
    if context.unsupported_block_policy != "error":
        return
    for block in blocks:
        if isinstance(block, VideoBlock):
            media_payload_placeholder(
                block,
                provider_name=context.provider_name,
                policy="error",
                reason="function_call_output.output has no video part",
            )


@register_provider_serializer("openai")
class OpenAIResponsesProviderSerializer(ProviderSerializer):
    _DEFAULT_PROVIDER_NAME = "openai"
    supported_content_blocks = frozenset(
        {
            TextBlock,
            ImageBlock,
            AudioBlock,
            FileBlock,
            DocumentBlock,
            ToolUseBlock,
            ToolResultBlock,
            ThinkingBlock,
            RedactedThinkingBlock,
            RefusalBlock,
        }
    )

    def build_provider_request(self, request, context=None):
        """Forward stream_options to the Responses API, which only understands
        ``include_obfuscation``; ``include_usage`` (a chat field) is rejected
        with 400 "Unknown parameter" (usage always rides response.completed)."""
        body = super().build_provider_request(request, context)
        stream_options = body.get("stream_options")
        if isinstance(stream_options, dict):
            # Drop any other stream_options fields (see docstring).
            include_obfuscation = stream_options.get("include_obfuscation")
            if include_obfuscation is not None:
                body["stream_options"] = {"include_obfuscation": include_obfuscation}
            else:
                body.pop("stream_options", None)
        return body

    def _build_provider_request(
        self, request: InternalRequest, context: BuildContext
    ) -> dict[str, Any]:
        """Build the OpenAI Responses request, emitting native ``input`` items.

        Assistant turns become separate ``reasoning`` + ``message`` +
        ``function_call`` items (the API rejects ``tool_calls`` on message
        items); reasoning items carry ``summary`` and, when available,
        ``encrypted_content`` so multi-turn tool-calling context survives; tool
        results become ``function_call_output`` items keyed by ``call_id``.
        """
        if request.n is not None and request.n > 1:
            raise ProviderError(
                message=(
                    "OpenAI Responses API returns a single response; n > 1 is "
                    "not supported by this endpoint."
                ),
                error_type="invalid_request_error",
                status_code=400,
                provider_name=self.provider_name,
            )

        openai_params = request.params.openai
        if openai_params is not None and (
            openai_params.audio is not None
            or any(
                isinstance(mode, str) and mode.lower() == "audio"
                for mode in (openai_params.modalities or [])
            )
        ):
            raise ProviderError(
                message=(
                    "Chat Completions audio output parameters (audio/modalities) have "
                    "no equivalent on the OpenAI Responses target."
                ),
                error_type="invalid_request_error",
                status_code=400,
                provider_name=self.provider_name,
            )

        items: list[dict[str, Any]] = []

        for sys_msg in request.conversation.system_messages:
            item: dict[str, Any] = {
                "type": "message",
                "role": _effective_role_for_provider(sys_msg.role, context),
                "content": sys_msg.text_content,
            }
            # ``name`` is a legacy Chat Completions field with no Responses
            # equivalent; dropped rather than forwarded as an unknown field.
            items.append(item)

        for msg in request.conversation.messages:
            if msg.role == "assistant":
                items.extend(self._assistant_message_to_items(msg, context))
                continue

            # ``function_call_output.output`` accepts content-part arrays, so
            # tool results emit from the blocks directly; the Chat Completions
            # converter would flatten images/files to a text placeholder.
            tool_results = [b for b in msg.content if isinstance(b, ToolResultBlock)]
            if tool_results:
                # Function outputs must follow the call immediately; a residual user
                # message inserted before them breaks the call/output pairing.
                for block in tool_results:
                    items.append(self._tool_result_to_function_call_output(block, context))
                remaining = [b for b in msg.content if not isinstance(b, ToolResultBlock)]
                if remaining:
                    converted = _message_to_openai(replace(msg, content=remaining), context)
                    for cm in converted if isinstance(converted, list) else [converted]:
                        items.append(self._chat_message_to_item(cm))
                continue

            converted = _message_to_openai(msg, context)
            if isinstance(converted, list):
                for cm in converted:
                    items.append(self._chat_message_to_item(cm))
            else:
                items.append(self._chat_message_to_item(converted))

        body: dict[str, Any] = {
            "model": context.model or request.model,
            "input": items,
        }

        if context.stream:
            body["stream"] = True

        if (
            context.stream
            and request.stream_options is not None
            and request.stream_options.include_obfuscation is not None
        ):
            body["stream_options"] = {
                "include_obfuscation": request.stream_options.include_obfuscation
            }

        if request.params.temperature is not None:
            body["temperature"] = request.params.temperature
        if request.params.top_p is not None:
            body["top_p"] = request.params.top_p
        # Prefer the common max_tokens; fall back to the OpenAI-specific
        # max_completion_tokens (o-series alias).
        if request.params.max_tokens is not None:
            body["max_output_tokens"] = request.params.max_tokens
        elif request.params.openai and request.params.openai.max_completion_tokens is not None:
            body["max_output_tokens"] = request.params.openai.max_completion_tokens
        # ``stop`` has no Responses equivalent and the API rejects unknown
        # top-level fields, so it is dropped (Chat Completions clients only).
        if request.params.stop is not None:
            logger.debug("Dropping 'stop' for a Responses-API request: not supported upstream")

        # response_format -> Responses ``text.format`` (Structured Outputs).
        self._apply_response_format(body, request.params.response_format)

        # ``web_search_options`` is a chat field with no Responses equivalent;
        # the hosted tool it stands for is what this wire consumes.
        tools_for_body = with_web_search_options(
            request.tools,
            request.chat_web_search_options,
        )
        if tools_for_body:
            tools_list = self._build_tools(tools_for_body, context)
            if tools_list:
                body["tools"] = tools_list
        # Responses-only tools (file_search, code_interpreter, computer_use,
        # mcp) preserved verbatim by the protocol layer must join the top-level
        # tools list, not leak as a pseudo key.
        responses_tools = request.extra.get("responses_tools")
        if responses_tools:
            body.setdefault("tools", []).extend(responses_tools)
        if request.tool_choice:
            body["tool_choice"] = self._build_tool_choice(request.tool_choice)

        # Build reasoning dict from thinking config + extra
        reasoning = self._build_reasoning(request)
        if reasoning:
            body["reasoning"] = reasoning

        if request.extra:
            for k, v in request.extra.items():
                if v is not None and k not in (
                    "reasoning",
                    "responses_tools",
                    "responses_raw_fields",
                    "background_options",
                    "_system_blocks",
                    "_legacy_functions",
                    "_legacy_function_call",
                ):
                    body[k] = v

        # Raw request fields the Responses schema does not model
        # (context_management, prompt_cache_options, ...) merged verbatim;
        # rebuilt keys above win on collision.
        raw_fields = request.extra.get("responses_raw_fields")
        if isinstance(raw_fields, dict):
            for k, v in raw_fields.items():
                if v is not None and k not in body:
                    body[k] = v

        # OpenAISpecificParams fields the Responses API accepts; unsupported
        # ones (seed, n, logit_bias, penalties, prediction, modalities, audio,
        # prompt_cache_retention) are intentionally left dropped.
        self._apply_openai_specific(body, request)

        return body

    @staticmethod
    def _apply_response_format(body: dict[str, Any], response_format: Any) -> None:
        """Map unified ``ResponseFormat`` to the Responses ``text.format``.

        ``json_object`` -> ``{type: "json_object"}``; ``json_schema`` -> the
        named-schema format; ``text`` -> default (no ``text.format`` emitted).
        """
        if response_format is None:
            return
        rf_type = getattr(response_format, "type", None)
        if rf_type == "json_object":
            body["text"] = {"format": {"type": "json_object"}}
        elif rf_type == "json_schema":
            js = getattr(response_format, "json_schema", None)
            fmt: dict[str, Any] = {"type": "json_schema"}
            if isinstance(js, dict):
                # Chat Completions shape: {name, description, schema, strict}.
                schema = js.get("schema")
                # Tolerate a bare schema dict (no nested "schema" key).
                if schema is None and js.get("type") not in (None, "json_schema"):
                    schema = js
                if schema is not None:
                    fmt["schema"] = schema
                if js.get("name") is not None:
                    fmt["name"] = js["name"]
                if "description" in js and js["description"] is not None:
                    fmt["description"] = js["description"]
                if "strict" in js:
                    fmt["strict"] = js["strict"]
            body["text"] = {"format": fmt}
        elif rf_type == "text":
            return

    def _apply_openai_specific(self, body: dict[str, Any], request: InternalRequest) -> None:
        """Emit OpenAISpecificParams fields the Responses API accepts.

        Applied after the ``extra`` passthrough so ``include`` merges rather
        than being overwritten.
        """
        oai = request.params.openai
        if oai is not None:
            if oai.store is not None:
                body["store"] = oai.store
            if oai.metadata is not None:
                body["metadata"] = oai.metadata
            if oai.service_tier is not None:
                body["service_tier"] = oai.service_tier
            if oai.safety_identifier is not None:
                body["safety_identifier"] = oai.safety_identifier
            if oai.parallel_tool_calls is not None:
                body["parallel_tool_calls"] = oai.parallel_tool_calls
            # verbosity lives under ``text.verbosity`` here; merge rather than
            # overwrite (``text`` may already carry ``format`` from
            # response_format or a client-supplied ``text``).
            if oai.verbosity is not None:
                text_config = body.get("text")
                if text_config is None:
                    body["text"] = {"verbosity": oai.verbosity}
                elif isinstance(text_config, dict) and "verbosity" not in text_config:
                    text_config["verbosity"] = oai.verbosity
            # logprobs: ``top_logprobs`` (0-20) plus an ``include`` entry
            # requesting the logprobs payload.
            if oai.top_logprobs is not None:
                body["top_logprobs"] = oai.top_logprobs
                self._merge_include(body, "message.output_text.logprobs")
            elif oai.logprobs:
                self._merge_include(body, "message.output_text.logprobs")

        # prompt_cache_key: client-provided wins; otherwise derive a session id
        # from Anthropic client metadata (Claude Code sends
        # ``user_..._session_<id>``) so conversation-level prompt caches stay
        # warm. Outside the ``oai`` block: Anthropic-protocol clients carry no
        # OpenAISpecificParams at all. Same exposure class as the client-provided
        # field (third-party emulation already sees it via client passthrough).
        from llm_proxy.core.conversation_key import prompt_cache_key_from_request

        prompt_cache_key = prompt_cache_key_from_request(request)
        if prompt_cache_key is not None:
            body["prompt_cache_key"] = prompt_cache_key

        # ``user`` is deprecated on the Responses API but still accepted; map
        # the end-user identifier from request metadata (safety_identifier above
        # covers the non-deprecated path).
        user = getattr(request.metadata, "user", None)
        if user is not None and "user" not in body:
            body["user"] = user

    @staticmethod
    def _merge_include(body: dict[str, Any], entry: str) -> None:
        existing = body.get("include")
        if existing is None:
            body["include"] = [entry]
        elif isinstance(existing, list) and entry not in existing:
            existing.append(entry)
        elif isinstance(existing, str) and existing != entry:
            body["include"] = [existing, entry]

    def _chat_message_to_item(self, cm: dict[str, Any]) -> dict[str, Any]:
        """Convert a non-assistant Chat Completions message to a Responses item.

        ``_message_to_openai`` already applied role degradation (e.g.
        ``developer`` stays ``developer`` for the Responses target, mid-conversation
        ``system`` degrades to a wrapped user message) and split tool results out
        of user messages, so here we only translate the resulting chat message
        shapes into Responses ``message`` / ``function_call_output`` items.
        """
        role = cm.get("role", "")
        if role == "tool":
            return {
                "type": "function_call_output",
                "call_id": cm.get("tool_call_id", ""),
                "output": cm.get("content", ""),
            }
        return {
            "type": "message",
            "role": role,
            "content": self._normalize_responses_content(cm.get("content", ""), role),
        }

    def _tool_result_to_function_call_output(
        self, block: Any, context: BuildContext
    ) -> dict[str, Any]:
        """Build a ``function_call_output`` item from a tool-result block.

        The Responses API accepts a string or an array of ``input_text`` /
        ``input_image`` / ``input_file`` content parts, so multimodal tool
        results survive instead of being flattened to a text placeholder by the
        string-only Chat Completions path.
        """
        content = getattr(block, "content", "")
        if isinstance(content, list):
            _reject_unaddressable_tool_media(content, context)
            output_parts: list[dict[str, Any]] = []
            for item in content:
                if isinstance(item, AudioBlock):
                    audio_part = audio_input_part(item)
                    if audio_part is not None:
                        output_parts.append(audio_part)
                    else:
                        output_parts.append(
                            {
                                "type": "input_text",
                                "text": media_payload_placeholder(
                                    item,
                                    provider_name=context.provider_name,
                                    policy=context.unsupported_block_policy,
                                    reason="audio source has no Responses input_audio field",
                                ),
                            }
                        )
                    continue
                converted = content_to_openai_parts([item], context)
                if isinstance(converted, str):
                    parts: Any = [{"type": "text", "text": converted}]
                elif isinstance(converted, list):
                    parts = converted
                else:
                    parts = [converted]
                normalized = self._normalize_responses_content(parts, "user")
                if isinstance(normalized, list):
                    output_parts.extend(
                        self._tool_output_part(part)
                        for part in normalized
                        if isinstance(part, dict)
                    )
            output: Any = output_parts
        elif content is None:
            output = ""
        else:
            output = str(content)

        if getattr(block, "is_error", False):
            if isinstance(output, str):
                output = f"Error: {output}"
            elif isinstance(output, list):
                output = [{"type": "input_text", "text": "Error: "}, *output]

        discovered = getattr(block, "discovered_tools", None)
        if discovered is not None:
            meta = getattr(block, "extra", None) or {}
            item = {
                "type": "tool_search_output",
                "call_id": meta.get("responses_call_id", getattr(block, "tool_use_id", "")),
                "status": meta.get("responses_status") or "completed",
                "execution": meta.get("responses_execution") or "client",
                "tools": discovered,
            }
            if meta.get("responses_id"):
                item["id"] = meta["responses_id"]
            return item
        meta = getattr(block, "extra", None) or {}
        item = {
            "type": meta.get("responses_output_type", "function_call_output"),
            "call_id": getattr(block, "tool_use_id", ""),
            "output": output,
        }
        namespace = getattr(block, "namespace", None)
        if namespace:
            item["namespace"] = namespace
        name = getattr(block, "name", None) or meta.get("responses_name")
        if name and meta.get("responses_output_type"):
            item["name"] = name
        return item

    @staticmethod
    def _tool_output_part(part: dict[str, Any]) -> dict[str, Any]:
        """Keep a tool-output content part inside the types the wire accepts.

        ``function_call_output.output`` takes ``input_text``/``input_image``/
        ``input_file``; audio and video references are accepted only in a user
        message's content array, so they degrade to text. ``error`` fails the
        request before this point, in ``_reject_unaddressable_tool_media``.
        """
        part_type = part.get("type")
        if part_type == "input_audio":
            if part.get("audio_url") or part.get("file_id"):
                return part
            return {"type": "input_text", "text": _audio_placeholder(part)}
        if part_type == "input_video_reference":
            return {"type": "input_text", "text": "[Video]"}
        return part

    def _normalize_responses_content(self, content: Any, role: str) -> Any:
        """Translate Chat Completions content parts to Responses part types.

        Chat part types are rejected here with 400 ("Invalid value: 'text'" /
        "'image_url'" / ...) and media payloads nest differently; Responses
        spells ``input_text`` (``output_text`` on assistant messages),
        ``input_image``, ``input_file``, ``input_audio``. Strings and parts
        already in Responses form pass through.
        """
        if not isinstance(content, list):
            return content
        text_target = "output_text" if role == "assistant" else "input_text"
        return [
            self._normalize_responses_part(part, text_target) if isinstance(part, dict) else part
            for part in content
        ]

    @staticmethod
    def _normalize_responses_part(part: dict[str, Any], text_target: str) -> dict[str, Any]:
        """Translate one Chat Completions content part to its Responses shape."""
        part_type = part.get("type")

        if part_type == "text":
            return {**part, "type": text_target}

        if part_type == "image_url":
            # CC nests {"url", "detail"} under ``image_url``; Responses takes a
            # scalar URL string plus sibling ``detail``.
            payload = part.get("image_url")
            url = payload.get("url") if isinstance(payload, dict) else payload
            detail = payload.get("detail") if isinstance(payload, dict) else part.get("detail")
            image: dict[str, Any] = {"type": "input_image", "image_url": url}
            if detail is not None:
                image["detail"] = detail
            if part.get("prompt_cache_breakpoint"):
                image["prompt_cache_breakpoint"] = part["prompt_cache_breakpoint"]
            return image

        if part_type == "file":
            # CC nests the descriptor under ``file``; Responses expects the
            # file_data / file_id / filename fields at the part's top level.
            payload = part.get("file")
            if not isinstance(payload, dict):
                return {**{k: v for k, v in part.items() if k != "file"}, "type": "input_file"}
            normalized: dict[str, Any] = {
                "type": "input_file",
                **{k: v for k, v in payload.items() if v is not None},
            }
            if part.get("prompt_cache_breakpoint"):
                normalized["prompt_cache_breakpoint"] = part["prompt_cache_breakpoint"]
            return normalized

        if part_type == "video_url":
            # No video input type on the Responses API ("Invalid value:
            # 'video_url'"); degrade to text with the URL visible instead of a 400.
            payload = part.get("video_url")
            url = payload.get("url") if isinstance(payload, dict) else payload
            return {"type": text_target, "text": f"[Video: {url}]" if url else "[Video]"}

        if part_type == "audio_url":
            # Chat Completions spelling produced by the converter. An inline data
            # URL is exactly the Responses ``input_audio.audio_url`` payload, so
            # it survives; a remote URL has no Responses equivalent and degrades.
            payload = part.get("audio_url")
            url = payload.get("url") if isinstance(payload, dict) else payload
            if isinstance(url, str) and url.startswith("data:"):
                return {"type": "input_audio", "audio_url": url}
            return {"type": text_target, "text": _audio_placeholder(part)}

        if part_type == "input_audio":
            # Flat Responses form (``audio_url``/``file_id`` plus an optional
            # format object) passes through; the nested Chat Completions form
            # carries no addressable audio and degrades to text.
            if part.get("audio_url") or part.get("file_id"):
                return part
            return {"type": text_target, "text": _audio_placeholder(part)}

        return part

    def _assistant_message_to_items(self, msg: Any, context: BuildContext) -> list[dict[str, Any]]:
        """Convert an assistant Message into Responses items in block order.

        Contiguous visible content shares a ``message`` item; reasoning, tool
        calls and tool results stay at their original positions. Reasoning
        plaintext rides both ``summary`` and ``content`` for Responses dialects.
        """
        items: list[dict[str, Any]] = []
        visible_blocks: list[Any] = []

        def flush_visible_blocks() -> None:
            if not visible_blocks:
                return
            converted = _assistant_message_to_openai(
                replace(msg, content=list(visible_blocks)), context
            )
            visible_blocks.clear()
            if isinstance(converted, list):
                assistant_msg = converted[0]
                extra = converted[1:]
            else:
                assistant_msg = converted
                extra = []
            content = self._normalize_responses_content(assistant_msg.get("content"), "assistant")
            if content:
                message_item: dict[str, Any] = {
                    "type": "message",
                    "role": "assistant",
                    "content": content,
                }
                phase = getattr(msg, "phase", None)
                if phase in ("commentary", "final_answer"):
                    message_item["phase"] = phase
                items.append(message_item)
            for tm in extra:
                items.append(
                    {
                        "type": "function_call_output",
                        "call_id": tm.get("tool_call_id", ""),
                        "output": tm.get("content", ""),
                    }
                )

        def append_tool_call(block: Any) -> None:
            if (
                isinstance(block, (ToolUseBlock, ServerToolUseBlock))
                and block.name == "tool_search"
            ):
                meta = block.extra or {}
                args = meta.get("responses_raw_arguments", block.input)
                if isinstance(args, dict) and set(args) == {"arguments"}:
                    args = args["arguments"]
                item: dict[str, Any] = {
                    "type": "tool_search_call",
                    "arguments": args if isinstance(args, dict) else {},
                }
                if meta.get("responses_id"):
                    item["id"] = meta["responses_id"]
                if meta.get("responses_call_id") is not None:
                    item["call_id"] = meta["responses_call_id"]
                elif isinstance(block, ToolUseBlock) and not isinstance(block, ServerToolUseBlock):
                    item["call_id"] = block.id
                if meta.get("responses_status"):
                    item["status"] = meta["responses_status"]
                if meta.get("responses_execution"):
                    item["execution"] = meta["responses_execution"]
                items.append(item)
                return
            converted = _assistant_message_to_openai(replace(msg, content=[block]), context)
            assistant_msg = converted[0] if isinstance(converted, list) else converted
            for tc in assistant_msg.get("tool_calls", []):
                tc_type = tc.get("type")
                if tc_type == "function":
                    func = tc.get("function", {})
                    if func.get("name"):
                        item = {
                            "type": "function_call",
                            "call_id": tc.get("id", ""),
                            "name": func["name"],
                            "arguments": func.get("arguments", ""),
                        }
                        namespace = getattr(block, "namespace", None) or tc.get("namespace")
                        if namespace and (
                            context.namespace_map is None
                            or func["name"] == getattr(block, "name", None)
                        ):
                            item["namespace"] = namespace
                        items.append(item)
                elif tc_type == "custom":
                    custom = tc.get("custom", {})
                    if custom.get("name"):
                        item = {
                            "type": "custom_tool_call",
                            "call_id": tc.get("id", ""),
                            "name": custom["name"],
                            "input": custom.get("input", ""),
                        }
                        namespace = getattr(block, "namespace", None) or (
                            (getattr(block, "extra", None) or {}).get("namespace")
                        )
                        if namespace and (
                            context.namespace_map is None
                            or custom["name"] == getattr(block, "name", None)
                        ):
                            item["namespace"] = namespace
                        items.append(item)

        for block in msg.content:
            if isinstance(block, ThinkingBlock):
                flush_visible_blocks()
                ri: dict[str, Any] = {"type": "reasoning", "summary": []}
                summary_text = block.summary_text
                if summary_text is None:
                    if block.thinking:
                        ri["summary"] = [{"type": "summary_text", "text": block.thinking}]
                        ri["content"] = [{"type": "reasoning_text", "text": block.thinking}]
                else:
                    content_text = "" if block.summary_only else block.thinking
                    if content_text:
                        ri["content"] = [{"type": "reasoning_text", "text": content_text}]
                    if summary_text:
                        ri["summary"] = [{"type": "summary_text", "text": summary_text}]
                encrypted = block.encrypted_content
                if (
                    not encrypted
                    and block.signature
                    and block.signature_origin
                    and block.signature_origin == (context.provider_type or context.provider_name)
                ):
                    # A Responses blob bridged onto Anthropic's ``signature``
                    # carrier returns untagged to its issuer; restore its wire field.
                    encrypted = block.signature
                if encrypted:
                    ri["encrypted_content"] = encrypted
                if ri["summary"] or ri.get("encrypted_content"):
                    items.append(ri)
            elif isinstance(block, RedactedThinkingBlock):
                flush_visible_blocks()
                if block.data:
                    items.append(
                        {
                            "type": "reasoning",
                            "summary": [{"type": "summary_text", "text": REDACTED_THINKING_TEXT}],
                            "encrypted_content": block.data,
                        }
                    )
            elif isinstance(block, ToolResultBlock):
                flush_visible_blocks()
                items.append(self._tool_result_to_function_call_output(block, context))
            elif isinstance(block, (ToolUseBlock, ServerToolUseBlock, CustomToolUseBlock)):
                flush_visible_blocks()
                append_tool_call(block)
            else:
                visible_blocks.append(block)

        flush_visible_blocks()
        return items

    @staticmethod
    def _build_reasoning(request: InternalRequest) -> dict[str, Any] | None:
        """Build the Responses ``reasoning`` dict: effort from the unified thinking
        config (``resolve_thinking`` is the single source of truth) merged with
        mode/context/summary and other fields from extra."""
        reasoning: dict[str, Any] = {}

        thinking = resolve_thinking(request)
        if thinking is not None:
            effort = thinking_config_to_reasoning_effort(thinking)
            if effort is not None:
                reasoning["effort"] = effort

        # From extra: forward all non-None fields (mode, context, summary,
        # provider-specific or future options), letting the thinking config
        # supply ``effort`` when not already set.
        extra_reasoning = request.extra.get("reasoning")
        if isinstance(extra_reasoning, dict):
            for key, val in extra_reasoning.items():
                if val is not None and (key != "effort" or "effort" not in reasoning):
                    reasoning[key] = val

        return reasoning if reasoning else None

    def _build_tools(
        self, tools: list, context: BuildContext | None = None
    ) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for tool in tools:
            if isinstance(tool, FunctionTool):
                tool_def: dict[str, Any] = {
                    "type": "function",
                    "name": tool.name,
                    "parameters": tool.parameters,
                }
                if tool.description:
                    tool_def["description"] = tool.description
                if tool.strict_provided or tool.strict:
                    tool_def["strict"] = tool.strict
                write_tool_controls(tool_def, tool)
                if tool.output_schema is not None:
                    tool_def["output_schema"] = tool.output_schema
                result.append(tool_def)
            elif isinstance(tool, OpenAIWebSearchTool):
                # Preserve the client's requested tool type. Newer controls
                # (filters, external_web_access, return_token_budget,
                # image_settings) are only valid on ``web_search``; the dated
                # spellings providers ship (DeepSeek's ``web_search_2025_08_26``)
                # are the same modern tool. ``web_search_preview`` is legacy and
                # drops them rather than sending unknown fields.
                ws_def: dict[str, Any] = {"type": tool.type}
                if tool.search_context_size is not None:
                    ws_def["search_context_size"] = tool.search_context_size
                if tool.search_content_types is not None:
                    ws_def["search_content_types"] = tool.search_content_types
                if tool.user_location is not None:
                    ws_def["user_location"] = normalized_user_location(tool)
                if tool.type != "web_search_preview":
                    if tool.external_web_access is not None:
                        ws_def["external_web_access"] = tool.external_web_access
                    if tool.return_token_budget is not None:
                        ws_def["return_token_budget"] = tool.return_token_budget
                    if tool.image_settings is not None:
                        ws_def["image_settings"] = tool.image_settings
                    # OpenAI spells the domain lists under a ``filters`` wrapper.
                    filters: dict[str, Any] = {}
                    if tool.allowed_domains:
                        filters["allowed_domains"] = tool.allowed_domains
                    if tool.blocked_domains:
                        filters["blocked_domains"] = tool.blocked_domains
                    if filters:
                        ws_def["filters"] = filters
                elif any(
                    value is not None
                    for value in (
                        tool.external_web_access,
                        tool.return_token_budget,
                        tool.image_settings,
                        tool.allowed_domains,
                        tool.blocked_domains,
                    )
                ):
                    logger.debug(
                        "Dropping web_search controls unsupported by the legacy "
                        "web_search_preview tool type"
                    )
                if context is not None and context.provider_type:
                    ws_def = normalize_responses_web_search_tool(ws_def, context.provider_type)
                result.append(ws_def)
            elif isinstance(tool, AnthropicWebSearchTool):
                # Mirror of the Anthropic serializer's projection: a
                # Messages-protocol client declares ``web_search_20250305`` and
                # the hosted tool on this wire is ``web_search``.
                ws_def = anthropic_web_search_to_openai(tool)
                if context is not None and context.provider_type:
                    ws_def = normalize_responses_web_search_tool(ws_def, context.provider_type)
                result.append(ws_def)
            elif isinstance(tool, HostedTool):
                # The dialect table decides whether this upstream understands
                # the tool; an aggregator with no dialect keeps the client's
                # declaration verbatim.
                provider_type = context.provider_type if context is not None else ""
                if responses_hosted_type_supported(provider_type, tool.type):
                    result.append({"type": tool.type, **tool.params})
                else:
                    logger.warning(
                        "Dropping hosted tool "
                        f"{tool.type!r} for provider {provider_type or 'unknown'!r}: not "
                        "accepted on the Responses wire"
                    )
            elif isinstance(tool, OpenAIToolSearchTool):
                result.append({"type": "tool_search", **tool.params})
            elif isinstance(tool, CustomTool):
                # Responses targets carry custom tools natively (flat format).
                tool_def: dict[str, Any] = {
                    "type": "custom",
                    "name": tool.name,
                }
                if tool.description:
                    tool_def["description"] = tool.description
                if tool.format_type:
                    # Responses API custom tools use the flat grammar shape
                    # ({"type": "grammar", "definition": ..., "syntax": ...});
                    # the wrapped {"grammar": {...}} shape is rejected.
                    format_dict: dict[str, Any] = {"type": tool.format_type}
                    if tool.format_type == "grammar" and tool.grammar_definition:
                        format_dict["definition"] = tool.grammar_definition
                        if tool.grammar_syntax:
                            format_dict["syntax"] = tool.grammar_syntax
                    tool_def["format"] = format_dict
                write_tool_controls(tool_def, tool)
                result.append(tool_def)
        return result

    def _build_tool_choice(self, tool_choice: Any) -> Any:
        if isinstance(tool_choice, ToolChoice):
            # Anthropic spells "must call some tool" as ``any``; OpenAI ``required``.
            return "required" if tool_choice.mode == "any" else tool_choice.mode
        if isinstance(tool_choice, (ToolChoiceFunction, ToolChoiceNamed)):
            return {"type": "function", "name": tool_choice.name}
        if isinstance(tool_choice, ToolChoiceAllowedTools):
            # Forward the full allowed_tools shape so the hard constraint is
            # enforced provider-side.
            return {
                "type": "allowed_tools",
                "tools": tool_choice.allowed_tools.tools,
                "mode": tool_choice.allowed_tools.mode,
            }
        if isinstance(tool_choice, ToolChoiceCustom):
            return {"type": "custom", "name": tool_choice.name}
        if isinstance(tool_choice, ToolChoiceHosted):
            return tool_choice.to_wire_dict()
        if isinstance(tool_choice, str):
            return "required" if tool_choice == "any" else tool_choice
        if isinstance(tool_choice, dict):
            return tool_choice
        return tool_choice

    def parse_provider_response(
        self, response: dict[str, Any], model: str | None = None, **_kwargs: Any
    ) -> InternalResponse:
        output: list[Any] = []
        finish_reason = None
        provider_info: dict[str, Any] = {"provider": "openai"}
        # Items with no internal ContentBlock equivalent, recorded as
        # (position, item) so formatters re-insert them verbatim and the native
        # round-trip stays lossless (Codex item types like local_shell_call /
        # agent_message / image_generation_call / compaction must not drop).
        raw_output: list[tuple[int, dict[str, Any]]] = []

        for item in response.get("output", []):
            item_type = item.get("type", "")
            if item_type == "message":
                content = item.get("content", [])
                phase = item.get("phase")
                phase = phase if phase in ("commentary", "final_answer") else None
                for part in content:
                    if isinstance(part, dict):
                        if part.get("type") == "output_text":
                            text = part.get("text", "")
                            if text:
                                citations = [
                                    dict(a)
                                    for a in (part.get("annotations") or [])
                                    if isinstance(a, dict)
                                ] or None
                                output.append(
                                    TextBlock(text=text, citations=citations, phase=phase)
                                )
                        elif part.get("type") == "refusal":
                            refusal = part.get("refusal", "")
                            if refusal:
                                output.append(RefusalBlock(refusal=refusal, phase=phase))
            elif item_type == "reasoning":
                content_text = extract_reasoning_text(item.get("content", []))
                summary_text = extract_summary_text(item.get("summary", []))
                thinking = content_text or summary_text
                encrypted = item.get("encrypted_content")
                if thinking == REDACTED_THINKING_TEXT and encrypted:
                    output.append(RedactedThinkingBlock(data=encrypted))
                elif thinking or encrypted:
                    output.append(
                        ThinkingBlock(
                            thinking=thinking,
                            summary_text=summary_text if content_text else None,
                            summary_only=bool(summary_text and not content_text),
                            encrypted_content=encrypted,
                        )
                    )
            elif item_type == "function_call":
                from llm_proxy.serialization.tool_arguments import (
                    RAW_ARGUMENTS_KEY,
                    parse_wire_tool_arguments,
                )

                args_input, raw_args = parse_wire_tool_arguments(item.get("arguments", "{}"))
                extra_args = {RAW_ARGUMENTS_KEY: raw_args} if raw_args is not None else {}
                output.append(
                    ToolUseBlock(
                        id=item.get("call_id", str(uuid4())),
                        name=item.get("name", ""),
                        input=args_input,
                        extra=extra_args,
                        namespace=item.get("namespace"),
                    )
                )
            elif item_type == "custom_tool_call":
                raw_input = item.get("input")
                extra: dict[str, Any] = {}
                if item.get("namespace"):
                    extra["namespace"] = item["namespace"]
                output.append(
                    CustomToolUseBlock(
                        id=item.get("call_id", item.get("id") or str(uuid4())),
                        name=item.get("name", ""),
                        input=(
                            raw_input
                            if isinstance(raw_input, str)
                            else orjson.dumps(raw_input).decode()
                        ),
                        extra=extra,
                    )
                )
            elif item_type == "tool_search_call":
                meta: dict[str, Any] = {}
                if item.get("id"):
                    meta["responses_id"] = item["id"]
                if "call_id" in item:
                    meta["responses_call_id"] = item.get("call_id")
                if item.get("status") is not None:
                    meta["responses_status"] = item["status"]
                if item.get("execution") is not None:
                    meta["responses_execution"] = item["execution"]
                if "arguments" in item:
                    meta["responses_raw_arguments"] = item.get("arguments")
                output.append(
                    ServerToolUseBlock(
                        id=item.get("id") or item.get("call_id") or str(uuid4()),
                        name="tool_search",
                        input=item.get("arguments")
                        if isinstance(item.get("arguments"), dict)
                        else {},
                        extra=meta,
                    )
                )
            elif item_type == "tool_search_output":
                from llm_proxy.models.content_blocks.anthropic_builtin import (
                    ToolSearchToolResultBlock,
                )

                meta = {}
                if item.get("id"):
                    meta["responses_id"] = item["id"]
                if item.get("call_id") is not None:
                    meta["responses_call_id"] = item.get("call_id")
                if item.get("status") is not None:
                    meta["responses_status"] = item["status"]
                if item.get("execution") is not None:
                    meta["responses_execution"] = item["execution"]
                output.append(
                    ToolSearchToolResultBlock(
                        tool_use_id=item.get("call_id") or item.get("id") or "",
                        content=item.get("tools") or [],
                        extra=meta,
                    )
                )
            elif item_type == "web_search_call":
                action = item.get("action", {})
                if isinstance(action, dict):
                    query = action.get("query", "") or ""
                    queries = action.get("queries", [])
                    if not query and queries:
                        query = queries[0]
                else:
                    action = {}
                    query = ""
                output.append(
                    ServerToolUseBlock(
                        id=item.get("id", f"ws_{uuid4().hex}"),
                        name="web_search",
                        input={"query": query},
                        # Preserve the full upstream action (query/queries and,
                        # via include, sources/results) so the non-streaming
                        # formatter re-emits it verbatim.
                        extra={"responses_action": action} if action else {},
                    )
                )
            else:
                # No internal equivalent (local_shell_call, agent_message, ...):
                # keep the raw item for verbatim protocol re-emission.
                raw_output.append((len(output), dict(item)))

        service_tier = response.get("service_tier")
        if isinstance(service_tier, str) and service_tier:
            provider_info["service_tier"] = service_tier

        incomplete_details = response.get("incomplete_details")
        incomplete_reason = None
        if isinstance(incomplete_details, dict):
            raw_reason = incomplete_details.get("reason")
            if isinstance(raw_reason, str) and raw_reason:
                incomplete_reason = raw_reason
                provider_info["incomplete_reason"] = raw_reason

        response_status = response.get("status", "completed")
        if response_status in ("incomplete", "incomplete_max_output_tokens"):
            finish_reason = "content_filter" if incomplete_reason == "content_filter" else "length"
        elif response_status in ("failed", "cancelled"):
            # A failure/cancellation can arrive inside an HTTP 2xx object. It
            # must surface as a failed response, not a successful empty
            # completion that hides the upstream error: the error payload rides
            # provider_info and the protocol formatter emits status=failed + error.
            finish_reason = "error"

        if finish_reason == "error":
            upstream_error = response.get("error")
            provider_info["upstream_error"] = (
                dict(upstream_error) if isinstance(upstream_error, dict) else None
            )

        for passthrough_key in RESPONSE_PASSTHROUGH_KEYS:
            value = response.get(passthrough_key)
            if value is not None:
                provider_info[passthrough_key] = value

        if finish_reason is None:
            has_tool_calls = any(isinstance(b, (ToolUseBlock, CustomToolUseBlock)) for b in output)
            finish_reason = "tool_calls" if has_tool_calls else "stop"

        # Logprobs live on output_text parts (requested via top_logprobs +
        # include: message.output_text.logprobs).

        def parse_token_logprob(entry: dict[str, Any]) -> TokenLogprob:
            top = entry.get("top_logprobs") or []
            return TokenLogprob(
                token=entry.get("token", ""),
                logprob=entry.get("logprob", 0.0),
                bytes=entry.get("bytes"),
                top_logprobs=[
                    TokenLogprob(
                        token=t.get("token", ""),
                        logprob=t.get("logprob", 0.0),
                        bytes=t.get("bytes"),
                    )
                    for t in top
                    if isinstance(t, dict)
                ]
                or None,
            )

        logprobs_content: list[TokenLogprob] | None = None
        for item in response.get("output", []):
            if item.get("type") != "message":
                continue
            for part in item.get("content", []):
                if not isinstance(part, dict) or part.get("type") != "output_text":
                    continue
                part_logprobs = part.get("logprobs")
                if not isinstance(part_logprobs, list) or not part_logprobs:
                    continue
                if logprobs_content is None:
                    logprobs_content = []
                logprobs_content.extend(
                    parse_token_logprob(entry) for entry in part_logprobs if isinstance(entry, dict)
                )

        usage = parse_usage_from_response(response)

        return InternalResponse(
            id=response.get("id") or generate_response_id(),
            model=model or "unknown",
            output=output,
            usage=usage,
            finish_reason=finish_reason,
            status="error" if finish_reason == "error" else "completed",
            logprobs=ChoiceLogprobs(content=logprobs_content) if logprobs_content else None,
            raw_output=raw_output or None,
            provider_info=provider_info,
        )

    def get_chunk_converter(self, model: str = "", request_id: str = "", issuer: str = ""):
        """Converter from OpenAI Responses SSE events into canonical
        ``chat.completion.chunk`` dicts."""
        from llm_proxy.serialization.openai.streaming_converter import (
            OpenAIResponsesChunkConverter,
        )

        return OpenAIResponsesChunkConverter(model=model, request_id=request_id, issuer=issuer)
