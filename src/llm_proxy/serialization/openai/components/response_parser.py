import uuid
from typing import Any

from llm_proxy.core.utils import create_image_source_from_url, generate_response_id
from llm_proxy.models import (
    AudioBlock,
    ChoiceData,
    ContentBlock,
    CustomToolUseBlock,
    ImageBlock,
    InternalResponse,
    RefusalBlock,
    TextBlock,
    ThinkingBlock,
    ToolUseBlock,
)
from llm_proxy.models.types import (
    AudioSource,
    ChoiceLogprobs,
    TokenLogprob,
    Usage,
)
from llm_proxy.observability.logger import get_logger
from llm_proxy.serialization.content_parsers import (
    thinking_chunk_content,
    tool_call_thought_signature,
)
from llm_proxy.serialization.openai.components.request_builder import (
    OpenAIRequestBuilder,
)
from llm_proxy.serialization.tool_arguments import (
    RAW_ARGUMENTS_KEY,
    parse_wire_tool_arguments,
)
from llm_proxy.serialization.usage import parse_usage as parse_wire_usage

logger = get_logger(__name__)


class OpenAIResponseParser:
    """Parses OpenAI Chat Completions response dicts into InternalResponse."""

    def __init__(self, request_builder: OpenAIRequestBuilder | None = None) -> None:
        self._request_builder = request_builder or OpenAIRequestBuilder()

    def parse(
        self,
        response: dict[str, Any],
        model: str | None = None,
        **kwargs: Any,
    ) -> InternalResponse:
        choices = response.get("choices", [])
        output: list[ContentBlock] = []
        finish_reason = None
        logprobs = None
        annotations = None
        choice_records: list[ChoiceData] = []

        provider_info: dict[str, Any] = {"provider": "openai"}

        if choices:
            native_finish_reasons: list[str] = []
            for idx, choice in enumerate(choices):
                if choice is None:
                    choice = {}
                message = choice.get("message") or {}

                # Detect and cache the reasoning field preference from the first
                # choice. The convention belongs to the *model*: cached under the
                # routed model id, plus the upstream-reported model when different.
                if idx == 0:
                    base_url = kwargs.get("base_url")
                    # Function-level import: serialization modules must not
                    # import provider packages at module scope (the adapter
                    # registry pulls serialization back in — circular).
                    from llm_proxy.providers.reasoning import detect_reasoning_field_in_message

                    detected_field = detect_reasoning_field_in_message(message)
                    if detected_field and base_url is not None:
                        self._request_builder.record_reasoning_field_preference(
                            base_url,
                            detected_field,
                            model=model,
                            response_model=response.get("model"),
                        )

                # Provider-specific per-choice finish reasons (OpenRouter).
                native_finish = choice.get("native_finish_reason")
                if native_finish and isinstance(native_finish, str):
                    native_finish_reasons.append(native_finish)

                choice_output = self._parse_message_content(message)
                choice_annotations = self._parse_annotations(message)
                if choice_annotations:
                    # Attach citations to the primary TextBlock so OpenResponses and
                    # Anthropic formatters emit url_citation / citations on cross-protocol hops.
                    for block in choice_output:
                        if isinstance(block, TextBlock) and block.citations is None:
                            block.citations = choice_annotations
                            break
                choice_finish = choice.get("finish_reason")
                choice_logprobs = self._parse_logprobs(choice)
                raw_index = choice.get("index", idx)
                choice_index = (
                    raw_index
                    if isinstance(raw_index, int) and not isinstance(raw_index, bool)
                    else idx
                )
                choice_records.append(
                    ChoiceData(
                        index=choice_index,
                        output=choice_output,
                        finish_reason=choice_finish,
                        logprobs=choice_logprobs,
                        annotations=choice_annotations,
                    )
                )
                if idx == 0:
                    output = choice_output
                    finish_reason = choice_finish
                    logprobs = choice_logprobs
                    annotations = choice_annotations
                    server_tool_calls = message.get("server_tool_calls")
                    if isinstance(server_tool_calls, list) and server_tool_calls:
                        provider_info["server_tool_calls"] = server_tool_calls

            if native_finish_reasons:
                provider_info["native_finish_reasons"] = native_finish_reasons

        usage = self.parse_usage(response)

        # The upstream-reported model wins (OpenRouter may return the actual
        # model that served the request).
        upstream_model = response.get("model")
        if upstream_model:
            model = upstream_model

        if response.get("system_fingerprint"):
            provider_info["system_fingerprint"] = response.get("system_fingerprint")
        if response.get("service_tier"):
            provider_info["service_tier"] = response.get("service_tier")
        # Moderated completions: the top-level ``moderation`` result object
        # must reach the client or the Chat response silently loses it.
        if response.get("moderation") is not None:
            provider_info["moderation"] = response.get("moderation")
        # Z.ai / Zhipu return search results in a top-level ``web_search`` list.
        if not annotations and isinstance(response.get("web_search"), list):
            zai_annotations = [
                {
                    "type": "url_citation",
                    "url_citation": {
                        "url": url,
                        "title": str(item.get("title") or ""),
                    },
                }
                for item in response["web_search"]
                if isinstance(item, dict) and (url := item.get("link") or item.get("url"))
            ]
            if zai_annotations:
                annotations = zai_annotations
                for block in output:
                    if isinstance(block, TextBlock) and block.citations is None:
                        block.citations = zai_annotations
                        break
        if annotations:
            provider_info["annotations"] = annotations

        return InternalResponse(
            id=response.get("id") or generate_response_id(),
            model=model or "unknown",
            output=output,
            usage=usage,
            finish_reason=finish_reason,
            provider_info=provider_info,
            logprobs=logprobs,
            choices=choice_records,
        )

    def _parse_message_content(self, message: dict[str, Any]) -> list[Any]:
        output: list[Any] = []

        # Reasoning leads an assistant turn on every client wire (Anthropic
        # rejects a history whose thinking block follows text/tool blocks).
        reasoning_content = message.get("reasoning_content")
        if reasoning_content is None:
            reasoning_content = message.get("reasoning")
        reasoning_details = message.get("reasoning_details")
        if isinstance(reasoning_details, list) and reasoning_details:
            # Structured array alongside (or instead of) the plaintext field.
            output.append(
                ThinkingBlock(
                    thinking=reasoning_content or "",
                    extra={"reasoning_details": reasoning_details},
                )
            )
        elif reasoning_content:
            output.append(ThinkingBlock(thinking=reasoning_content))

        content = message.get("content")
        if content:
            if isinstance(content, str):
                output.append(TextBlock(text=content))
            elif isinstance(content, list):
                texts: list[str] = []

                def flush_text() -> None:
                    if texts:
                        output.append(TextBlock(text=" ".join(texts)))
                        texts.clear()

                for part in content:
                    # Mistral reasoning models return content chunks: a leading
                    # ``thinking`` chunk (TextChunks inside) then ``text`` chunks.
                    if isinstance(part, dict) and part.get("type") == "thinking":
                        thinking_text, signature = thinking_chunk_content(part)
                        if thinking_text or signature:
                            flush_text()
                            output.append(
                                ThinkingBlock(thinking=thinking_text, signature=signature)
                            )
                        continue
                    match part:
                        case {"type": "text", "text": str(t)}:
                            texts.append(t)
                        case {"type": "image_url", "image_url": {"url": str(url)}}:
                            texts.append(f"![image]({url})")
                        case {"type": "image_url"}:
                            texts.append("[image]")
                        case {"type": "refusal", "refusal": str(r)}:
                            texts.append(r)
                        case dict():
                            texts.append(str(part))
                        case _:
                            texts.append(str(part))
                flush_text()

        legacy_call = message.get("function_call")
        if isinstance(legacy_call, dict):
            name = legacy_call.get("name", "")
            args = legacy_call.get("arguments", "{}")
            input_dict, raw_args = parse_wire_tool_arguments(args)
            extra: dict[str, Any] = {"legacy_function_call": True}
            if raw_args is not None:
                extra[RAW_ARGUMENTS_KEY] = raw_args
            output.append(
                ToolUseBlock(
                    id=f"call_legacy_{uuid.uuid4().hex[:24]}",
                    name=name,
                    input=input_dict,
                    extra=extra,
                )
            )

        tool_calls = message.get("tool_calls")
        if tool_calls:
            output.extend(self._parse_tool_calls(tool_calls))

        refusal = message.get("refusal")
        if refusal:
            output.append(RefusalBlock(refusal=refusal))

        audio = message.get("audio")
        if audio and isinstance(audio, dict):
            output.append(
                AudioBlock(
                    source=AudioSource(
                        type="base64",
                        data=audio.get("data", "") or "",
                        media_type="audio/wav",
                        id=audio.get("id"),
                        expires_at=audio.get("expires_at"),
                        transcript=audio.get("transcript"),
                    )
                )
            )

        # OpenRouter image generation via chat completions.
        images = message.get("images")
        if images and isinstance(images, list):
            for img in images:
                if isinstance(img, dict) and img.get("type") == "image_url":
                    image_url = img.get("image_url") or {}
                    url = image_url.get("url", "")
                    source = create_image_source_from_url(url)
                    if source:
                        output.append(ImageBlock(source=source))
                    else:
                        logger.warning("Failed to create image source from URL", extra={"url": url})
                else:
                    logger.debug("Skipping unexpected image format in response", extra={"img": img})

        return output

    @staticmethod
    def _parse_tool_calls(tool_calls: list[dict[str, Any]]) -> list[Any]:
        output: list[Any] = []
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            match tc.get("type"):
                case "function":
                    func = tc.get("function") or {}
                    args = func.get("arguments", "{}")
                    input_dict, raw_args = parse_wire_tool_arguments(args)
                    extra: dict[str, Any] = {}
                    signature, signature_origin = tool_call_thought_signature(tc)
                    if signature:
                        extra["thought_signature"] = signature
                    if raw_args is not None:
                        extra[RAW_ARGUMENTS_KEY] = raw_args
                    output.append(
                        ToolUseBlock(
                            id=tc.get("id", str(uuid.uuid4())),
                            name=func.get("name", "") if func else "",
                            input=input_dict,
                            extra=extra,
                            thought_signature_origin=signature_origin,
                        )
                    )
                case "custom":
                    custom = tc.get("custom") or {}
                    output.append(
                        CustomToolUseBlock(
                            id=tc.get("id", str(uuid.uuid4())),
                            name=custom.get("name", ""),
                            input=custom.get("input", ""),
                        )
                    )
        return output

    @staticmethod
    def _parse_logprobs(choice: dict[str, Any]) -> ChoiceLogprobs | None:
        choice_logprobs = choice.get("logprobs")
        if not isinstance(choice_logprobs, dict):
            return None

        def parse_token(entry: dict[str, Any]) -> TokenLogprob:
            top_raw = entry.get("top_logprobs")
            top = (
                [
                    TokenLogprob(
                        token=t.get("token", ""),
                        logprob=t.get("logprob", 0.0),
                        bytes=t.get("bytes"),
                    )
                    for t in top_raw
                    if isinstance(t, dict)
                ]
                if isinstance(top_raw, list)
                else None
            )
            raw_bytes = entry.get("bytes")
            return TokenLogprob(
                token=entry.get("token", ""),
                logprob=entry.get("logprob", 0.0),
                bytes=raw_bytes if isinstance(raw_bytes, list) else None,
                top_logprobs=top,
            )

        content_raw = choice_logprobs.get("content")
        refusal_raw = choice_logprobs.get("refusal")
        content_logprobs = (
            [parse_token(t) for t in content_raw if isinstance(t, dict)]
            if isinstance(content_raw, list)
            else None
        )
        refusal_logprobs = (
            [parse_token(t) for t in refusal_raw if isinstance(t, dict)]
            if isinstance(refusal_raw, list)
            else None
        )
        if not any(k in choice_logprobs for k in ("content", "refusal")):
            return None
        return ChoiceLogprobs(content=content_logprobs, refusal=refusal_logprobs)

    @staticmethod
    def _parse_annotations(message: dict[str, Any]) -> list[dict[str, Any]] | None:
        raw = message.get("annotations")
        if raw and isinstance(raw, list):
            return raw
        return None

    @staticmethod
    def parse_usage(response: dict[str, Any]) -> Usage | None:
        """Parse usage from a Chat Completions response body.

        Public: the wire-reuse response tier reuses this for billing parity
        (``OpenAICompatibleBase._parse_passthrough_usage``). Delegates to usage
        intake, which owns the chat wire dialect (envelope, SGLang reasoning
        fold, DeepSeek cache fold, nested-to-flat cache lift, provider-reported
        cost; ADR-0025).
        """
        return parse_wire_usage("chat", response)

    @staticmethod
    def known_response_fields() -> set[str]:
        """Fields that are handled explicitly in responses."""
        return {
            "id",
            "model",
            "choices",
            "usage",
            "system_fingerprint",
            "service_tier",
            "moderation",
            "object",
            "created",
        }


__all__ = ["OpenAIResponseParser"]
