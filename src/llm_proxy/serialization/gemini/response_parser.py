from typing import Any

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
from llm_proxy.models.finish_reasons import map_finish_reason
from llm_proxy.models.types import AudioSource, ImageSource, VideoSource
from llm_proxy.serialization.gemini.annotations import extract_gemini_annotations
from llm_proxy.serialization.gemini.code_execution import extract_code_execution_text
from llm_proxy.serialization.usage import parse_usage as parse_wire_usage


def _part_field(part_data: Any, camel: str, snake: str) -> str:
    """Return a part field by its REST API (camelCase) name, with a
    snake_case fallback for fixtures/SDKs that pre-normalize."""
    if not isinstance(part_data, dict):
        return ""
    return part_data.get(camel) or part_data.get(snake) or ""


def _mime_of(part_data: Any) -> str:
    return _part_field(part_data, "mimeType", "mime_type")


def _uri_of(part_data: Any) -> str:
    """Return the URI of a fileData part (``fileUri`` in the REST API)."""
    return _part_field(part_data, "fileUri", "file_uri")


class GeminiResponseParserMixin:
    def parse_provider_response(
        self, response: dict[str, Any], model: str | None = None, **kwargs: Any
    ) -> InternalResponse:
        candidates = response.get("candidates", [])
        output: list[ContentBlock] = []
        finish_reason = None
        provider_info: dict[str, Any] = {"provider": "gemini"}

        if candidates:
            candidate = candidates[0]
            content = candidate.get("content", {})
            parts = content.get("parts", [])

            text_parts: list[str] = []
            # A text-part thoughtSignature belongs to the response as a whole (it
            # rides the last part); the TextBlock keeps it for history replay.
            text_signature: str | None = None
            # ``toolCall``/``toolResponse`` parts are the built-in tools' invocation
            # log; they precede their functionCall and replay verbatim.
            pending_tool_parts: list[dict[str, Any]] = []
            call_index = 0
            for part in parts:
                if not isinstance(part, dict):
                    continue

                if part.get("thought") is True:
                    thought_text = part.get("text")
                    sig = part.get("thoughtSignature") or part.get("thought_signature")
                    if isinstance(thought_text, str) and thought_text:
                        output.append(
                            ThinkingBlock(
                                thinking=thought_text,
                                signature=sig,
                                signature_origin=GEMINI_ISSUER if sig else None,
                            )
                        )
                    elif sig:
                        output.append(
                            ThinkingBlock(
                                thinking="",
                                signature=sig,
                                signature_origin=GEMINI_ISSUER,
                            )
                        )
                    continue

                match part:
                    case {"text": str(text)}:
                        text_parts.append(text)
                        sig = part.get("thoughtSignature") or part.get("thought_signature")
                        if sig:
                            text_signature = sig
                    case {"toolCall": _} | {"toolResponse": _}:
                        pending_tool_parts.append(part)
                    case {"functionCall": fc}:
                        sig = part.get("thoughtSignature") or part.get("thought_signature")
                        extra: dict[str, Any] = {"thought_signature": sig}
                        if pending_tool_parts:
                            extra["gemini_tool_parts"] = list(pending_tool_parts)
                            pending_tool_parts.clear()
                        name = fc.get("name", "")
                        call_id = fc.get("id") or f"{name}_call_{call_index}"
                        call_index += 1
                        output.append(
                            ToolUseBlock(
                                # The correlation id the client echoes back in
                                # FunctionResponse; unique per parallel call.
                                id=call_id,
                                name=name,
                                input=fc.get("args", {}),
                                extra=extra,
                            )
                        )
                    case {"executableCode": _} | {"codeExecutionResult": _}:
                        text = extract_code_execution_text(part)
                        if text:
                            text_parts.append(text)
                    case {"inlineData": inline} if _mime_of(inline).startswith("audio/"):
                        output.append(
                            AudioBlock(
                                source=AudioSource(
                                    type="base64",
                                    data=inline.get("data", ""),
                                    media_type=_mime_of(inline),
                                )
                            )
                        )
                    case {"inlineData": inline} if _mime_of(inline).startswith("video/"):
                        output.append(
                            VideoBlock(
                                source=VideoSource(
                                    type="base64",
                                    data=inline.get("data", ""),
                                    media_type=_mime_of(inline),
                                )
                            )
                        )
                    case {"inlineData": inline}:
                        output.append(
                            ImageBlock(
                                source=ImageSource(
                                    type="base64",
                                    data=inline.get("data", ""),
                                    media_type=_mime_of(inline),
                                )
                            )
                        )
                    case {"fileData": fd} if _mime_of(fd).startswith("audio/"):
                        output.append(
                            AudioBlock(
                                source=AudioSource(
                                    type="file_id",
                                    data=_uri_of(fd),
                                    media_type=_mime_of(fd),
                                )
                            )
                        )
                    case {"fileData": fd} if _mime_of(fd).startswith("video/"):
                        output.append(
                            VideoBlock(
                                source=VideoSource(
                                    type="file_id",
                                    data=_uri_of(fd),
                                    media_type=_mime_of(fd),
                                )
                            )
                        )
                    case {"fileData": fd}:
                        output.append(
                            ImageBlock(
                                source=ImageSource(
                                    type="file_id",
                                    data=_uri_of(fd),
                                    media_type=_mime_of(fd),
                                )
                            )
                        )
                    case _:
                        pass

            text = "".join(text_parts)
            annotations: list[dict[str, Any]] = []
            if text:
                annotations = extract_gemini_annotations(candidate, text)

            if text_parts:
                last_thinking = max(
                    (i for i, block in enumerate(output) if isinstance(block, ThinkingBlock)),
                    default=-1,
                )
                first_tool = next(
                    (i for i, block in enumerate(output) if isinstance(block, ToolUseBlock)),
                    len(output),
                )
                output.insert(
                    min(first_tool, last_thinking + 1),
                    TextBlock(
                        text=text,
                        citations=annotations or None,
                        signature=text_signature,
                        signature_origin=GEMINI_ISSUER if text_signature else None,
                    ),
                )

            gemini_reason = candidate.get("finishReason")
            finish_reason = map_finish_reason(gemini_reason, "gemini", "openai")
            if gemini_reason:
                provider_info["native_finish_reason"] = gemini_reason
            # Gemini ends function-call turns with STOP; promote to the OpenAI
            # convention, mirroring the gemini_interactions parser.
            if finish_reason == "stop" and any(isinstance(b, ToolUseBlock) for b in output):
                finish_reason = "tool_calls"

            if annotations:
                provider_info["annotations"] = annotations

            # Long decode: the turn stopped at the per-request cap and can be
            # resumed by echoing this token back verbatim.
            if candidate.get("continuationToken"):
                provider_info["continuationToken"] = candidate["continuationToken"]
            if candidate.get("finishMessage"):
                provider_info["finishMessage"] = candidate["finishMessage"]
            if pending_tool_parts:
                # Invocations with no function call after them (a grounding-only
                # turn) have no id to key a replay on; they are log-only.
                provider_info["toolParts"] = pending_tool_parts

            if "citationMetadata" in candidate:
                provider_info["citationMetadata"] = candidate["citationMetadata"]
            if "groundingMetadata" in candidate:
                provider_info["groundingMetadata"] = candidate["groundingMetadata"]
            if "safetyRatings" in candidate:
                provider_info["safety_ratings"] = candidate["safetyRatings"]
            if "avgLogprobs" in candidate:
                provider_info["avgLogprobs"] = candidate["avgLogprobs"]
            if "logprobsResult" in candidate:
                provider_info["logprobsResult"] = candidate["logprobsResult"]
            grounding_supports = candidate.get("groundingSupports")
            if not isinstance(grounding_supports, list) and isinstance(
                candidate.get("groundingMetadata"), dict
            ):
                grounding_supports = candidate["groundingMetadata"].get("groundingSupports")
            if isinstance(grounding_supports, list) and grounding_supports:
                provider_info["groundingSupports"] = grounding_supports

        if "promptFeedback" in response:
            provider_info["promptFeedback"] = response["promptFeedback"]
            prompt_feedback = response["promptFeedback"]
            block_reason = (
                prompt_feedback.get("blockReason") if isinstance(prompt_feedback, dict) else None
            )
            if (
                finish_reason is None
                and isinstance(block_reason, str)
                and block_reason
                and block_reason != "BLOCK_REASON_UNSPECIFIED"
            ):
                finish_reason = "content_filter"
        if "modelVersion" in response:
            provider_info["modelVersion"] = response["modelVersion"]

        # One parse through the intake seam (ADR-0025): it reads ``usageMetadata``
        # and the candidates for native-search grounding, which changes how
        # tool-use prompt tokens are billed.
        usage = parse_wire_usage("gemini", response)

        return InternalResponse(
            # The correlation id is ``responseId`` (no ``id`` field); ``id`` stays
            # a defensive fallback for fixtures.
            id=response.get("responseId") or response.get("id") or generate_response_id(),
            model=model or "unknown",
            output=output,
            usage=usage,
            finish_reason=finish_reason,
            provider_info=provider_info,
        )
