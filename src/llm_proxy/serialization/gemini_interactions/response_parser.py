"""Response parser for the Gemini Interactions API serializer.

Parses an Interaction resource (``steps[]``) into ``InternalResponse``:
``model_output`` items become text/image/audio/video blocks, ``thought`` steps
ThinkingBlocks, ``function_call`` steps ToolUseBlocks that carry the built-in
steps preceding them in ``extra``, and ``google_search_call`` steps web-search
counts. Generated ``document`` items have no internal block and are dropped.
Finish reasons derive from ``interaction.status``; failures raise ``ProviderError``.
"""

import logging
from typing import Any

from llm_proxy.core.exceptions import ProviderError
from llm_proxy.core.reasoning_credentials import GEMINI_ISSUER
from llm_proxy.core.utils import generate_response_id
from llm_proxy.models import (
    AudioBlock,
    ContentBlock,
    ImageBlock,
    InternalResponse,
    TextBlock,
    ThinkingBlock,
    ToolUseBlock,
    VideoBlock,
)
from llm_proxy.models.types import AudioSource, ImageSource, Usage, VideoSource
from llm_proxy.serialization.gemini_interactions.annotations import (
    content_annotations_to_openai,
)
from llm_proxy.serialization.gemini_interactions.code_execution import (
    format_code_execution_call,
    format_code_execution_result,
)
from llm_proxy.serialization.gemini_interactions.finish_reason import (
    FAILED_STATUSES,
    STATUS_TO_FINISH_REASON,
    interaction_error_message,
)
from llm_proxy.serialization.gemini_interactions.tool_steps import (
    google_search_request_count,
    replay_step,
)
from llm_proxy.serialization.gemini_interactions.usage import (
    interactions_billable_token_counts,
    interactions_normalize_usage,
    interactions_web_search_requests,
)

logger = logging.getLogger(__name__)


def _item_annotations_to_openai(item: dict[str, Any], text: str) -> list[dict[str, Any]] | None:
    raw_annotations = item.get("annotations") or []
    if not raw_annotations:
        return None
    return content_annotations_to_openai(raw_annotations, text)


class GeminiInteractionsResponseParserMixin:
    def parse_provider_response(
        self, response: dict[str, Any], model: str | None = None, **kwargs: Any
    ) -> InternalResponse:
        status = response.get("status")
        if status in FAILED_STATUSES:
            message = interaction_error_message(response)
            raise ProviderError(
                message=message or f"Gemini interaction ended with status={status!r}",
                error_type="api_error",
                status_code=502,
                provider_name="gemini-interactions",
                original_error=response,
            )

        output: list[ContentBlock] = []
        search_steps: list[dict[str, Any]] = []
        search_suggestions: list[Any] = []
        # Built-in tool steps that precede the next function_call: stateless
        # replay needs them verbatim, so they ride the call's ``extra`` and the
        # adapter caches them for the next turn.
        builtin_steps: list[dict[str, Any]] = []
        # The API rejects a function_call step without a thought signature, and
        # the signature lives on the preceding ``thought`` step: track the latest
        # and attach it to the calls that follow. The adapter caches it by tool
        # call id for the next request.
        last_thought_signature: str | None = None
        call_index = 0

        for step in response.get("steps", []) or []:
            if not isinstance(step, dict):
                continue
            step_type = step.get("type")
            replayed_builtin = replay_step(step)
            if replayed_builtin is not None:
                builtin_steps.append(replayed_builtin)

            if step_type == "model_output":
                for item in step.get("content", []) or []:
                    block = self._content_item_to_block(item)
                    if block is not None:
                        output.append(block)
            elif step_type == "thought":
                signature = step.get("signature") or None
                if signature:
                    last_thought_signature = signature
                summary = step.get("summary") or []
                texts = [
                    c.get("text", "")
                    for c in summary
                    if isinstance(c, dict) and c.get("type") == "text" and c.get("text")
                ]
                if texts:
                    output.append(
                        ThinkingBlock(
                            thinking="\n".join(texts),
                            signature=signature,
                            signature_origin=GEMINI_ISSUER if signature else None,
                        )
                    )
            elif step_type == "function_call":
                name = step.get("name", "")
                block = ToolUseBlock(
                    id=step.get("id") or f"{name}_call_{call_index}",
                    name=name,
                    input=step.get("arguments") or {},
                )
                call_index += 1
                extra: dict[str, Any] = {}
                signature = step.get("signature") or last_thought_signature
                if signature:
                    extra["thought_signature"] = signature
                if builtin_steps:
                    extra["gemini_tool_parts"] = list(builtin_steps)
                    builtin_steps.clear()
                block.extra = extra
                output.append(block)
            elif step_type == "google_search_call":
                search_steps.append(step)
            elif step_type == "google_search_result":
                result_items = step.get("result")
                if isinstance(result_items, list):
                    for item in result_items:
                        if isinstance(item, dict) and item.get("search_suggestions") is not None:
                            search_suggestions.append(item["search_suggestions"])
            elif step_type == "code_execution_call":
                code_text = format_code_execution_call(step.get("arguments"))
                if code_text:
                    output.append(TextBlock(text=code_text))
            elif step_type == "code_execution_result":
                result_text = format_code_execution_result(
                    step.get("result"), is_error=bool(step.get("is_error"))
                )
                if result_text:
                    output.append(TextBlock(text=result_text))

        usage = None
        step_requests = google_search_request_count(search_steps)
        web_search_requests = step_requests
        raw_usage = response.get("usage")
        if isinstance(raw_usage, dict):
            raw_usage = interactions_normalize_usage(raw_usage)
            # The usage block is the authoritative search count; the step list is
            # the fallback and may surface more queries than grounding_tool_count.
            web_search_requests = max(step_requests, interactions_web_search_requests(raw_usage))
            input_tokens, output_tokens = interactions_billable_token_counts(
                raw_usage, has_search_grounding=web_search_requests > 0
            )
            usage = Usage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=raw_usage.get("total_tokens"),
                cache_read_input_tokens=raw_usage.get("total_cached_tokens") or None,
                reasoning_tokens=raw_usage.get("total_thought_tokens") or None,
            )

        if web_search_requests > 0:
            if usage is None:
                usage = Usage()
            usage.web_search_requests = web_search_requests

        # The live API reports ``requires_action`` for function_call responses
        # in non-streaming mode but ``completed`` in streaming mode; derive the
        # finish reason from the accumulated output so both shapes map to
        # ``tool_calls`` consistently.
        if status == "requires_continuation":
            logger.warning(
                "Gemini interaction ended with status=requires_continuation: Long Decode "
                "needs a follow-up request with continuation_token, which the proxy does "
                "not chain; returning the partial turn as finish_reason=length"
            )
        finish_reason = STATUS_TO_FINISH_REASON.get(status)
        if finish_reason == "stop" and any(isinstance(block, ToolUseBlock) for block in output):
            finish_reason = "tool_calls"

        provider_info: dict[str, Any] = {"provider": "gemini-interactions"}
        if response.get("continuation_token"):
            provider_info["continuationToken"] = response["continuation_token"]
        if search_suggestions:
            # Search Suggestions HTML must be rendered alongside grounded results;
            # preserve it on the internal response for logging/projection.
            provider_info["search_suggestions"] = search_suggestions
        return InternalResponse(
            id=response.get("id") or generate_response_id(),
            model=model or "unknown",
            output=output,
            usage=usage,
            finish_reason=finish_reason,
            provider_info=provider_info,
        )

    @staticmethod
    def _content_item_to_block(item: dict[str, Any]) -> ContentBlock | None:
        if not isinstance(item, dict):
            return None
        item_type = item.get("type")
        if item_type == "text":
            text = item.get("text", "")
            annotations = _item_annotations_to_openai(item, text)
            return TextBlock(text=text, citations=annotations)
        if item_type == "image":
            data = item.get("data")
            if data:
                return ImageBlock(
                    source=ImageSource(
                        type="base64",
                        data=data,
                        media_type=item.get("mime_type") or "image/png",
                    )
                )
            uri = item.get("uri")
            if uri:
                return ImageBlock(
                    source=ImageSource(type="file_id", data=uri, media_type=item.get("mime_type"))
                )
            return None
        if item_type == "audio":
            data = item.get("data")
            if data:
                return AudioBlock(
                    source=AudioSource(
                        type="base64",
                        data=data,
                        media_type=item.get("mime_type") or "audio/l16",
                    )
                )
            uri = item.get("uri")
            if uri:
                return AudioBlock(
                    source=AudioSource(type="file_id", data=uri, media_type=item.get("mime_type"))
                )
            return None
        if item_type == "video":
            data = item.get("data")
            if data:
                return VideoBlock(
                    source=VideoSource(
                        type="base64",
                        data=data,
                        media_type=item.get("mime_type") or "video/mp4",
                    )
                )
            uri = item.get("uri")
            if uri:
                return VideoBlock(
                    source=VideoSource(type="file_id", data=uri, media_type=item.get("mime_type"))
                )
            return None
        # document and unknown item types have no dedicated internal block;
        # fall back to text when a text representation exists.
        text = item.get("text")
        if text:
            return TextBlock(text=text)
        return None
