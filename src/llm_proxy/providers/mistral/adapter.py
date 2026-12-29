"""Mistral provider adapter — OpenAI-compatible Chat Completions.

Mistral serves the OpenAI Chat Completions wire format at
``https://api.mistral.ai/v1`` (docs.mistral.ai migration guide: a base-URL and
model-name swap); embeddings come from the shared base class. No native Anthropic
Messages or OpenAI Responses endpoints, so no passthrough protocols are declared.
Reasoning models (``reasoning_effort`` on Mistral Small 2603 / Medium 3.5 /
Large 4, ``zai-glm-5-3``, and the deprecated Magistral 2507/2509) carry thinking
as ``content`` parts: ``{"type": "thinking", "thinking": [{"type": "text", ...}],
"signature": ...}`` rather than a flat ``reasoning_content`` field. Only the old
Magistral 2506 format used inline ``thinking`` tags in a string.
"""

from typing import Any

from llm_proxy.core.adapter import register_adapter
from llm_proxy.core.request_type import RequestType
from llm_proxy.providers.openai_compatible._base import OpenAICompatibleBase
from llm_proxy.serialization.content_parsers import thinking_chunk_content


def _uses_thinking_content(model: str | None) -> bool:
    """Whether this model replays reasoning as assistant ``content`` chunks."""
    if not model:
        return False
    base = str(model).lower().rsplit("/", 1)[-1]
    return not (base.startswith("magistral") and "2506" in base)


def _move_reasoning_into_content_chunks(body: dict[str, Any]) -> dict[str, Any]:
    """Move a replayed assistant's reasoning into Mistral's ``thinking`` chunk.

    The API schema has no assistant ``reasoning_content`` field; reasoning is
    replayed as a leading ``type: thinking`` content part (with its ``signature``
    when one was returned). The old Magistral 2506 inline-tag format is the one
    model family that keeps the flat field.
    """
    messages = body.get("messages")
    if not isinstance(messages, list):
        return body
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        reasoning = message.pop("reasoning_content", None)
        signature = message.pop("reasoning_signature", None)
        if not reasoning and not signature:
            continue
        content = message.get("content")
        if isinstance(content, list):
            parts = list(content)
        elif isinstance(content, str):
            parts = [{"type": "text", "text": content}] if content else []
        elif content is None:
            parts = []
        else:
            parts = [{"type": "text", "text": str(content)}]
        thinking_chunk: dict[str, Any] = {
            "type": "thinking",
            "thinking": [{"type": "text", "text": reasoning or ""}],
        }
        if isinstance(signature, str) and signature:
            thinking_chunk["signature"] = signature
        message["content"] = [thinking_chunk, *parts]
    return body


@register_adapter("mistral")
class MistralAdapter(OpenAICompatibleBase):
    _DEFAULT_PROVIDER_NAME = "mistral"

    #: Branding for the admin provider catalog (GET /api/config/provider-types).
    DISPLAY_NAME_EN = "Mistral"
    DISPLAY_NAME_ZH = "Mistral"
    LOBE_ICON_ID = "mistral"
    LOBE_ICON_VARIANT = "color"

    DEFAULT_BASE_URL = "https://api.mistral.ai/v1"

    #: Documented Mistral chat switch, exempt from ``unknown_fields_policy``
    #: stripping/rejection.
    EXEMPT_EXTRA_KEYS = {
        RequestType.CHAT: frozenset({"prompt_mode"}),
    }

    def _build_request_body(self, request: Any) -> dict[str, Any]:
        body = super()._build_request_body(request)
        if _uses_thinking_content(body.get("model") or request.model):
            return _move_reasoning_into_content_chunks(body)
        return body

    def _stream_transform_chunk(
        self, chunk: dict[str, Any], context: dict[str, Any]
    ) -> dict[str, Any] | None:
        normalized = super()._stream_transform_chunk(chunk, context)
        if normalized is None:
            return None
        choices = normalized.get("choices")
        if not isinstance(choices, list):
            return normalized
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta")
            if isinstance(delta, dict) and isinstance(delta.get("content"), list):
                self._split_content_chunks(delta, delta["content"])
        return normalized

    def _split_content_chunks(self, delta: dict[str, Any], content: list[Any]) -> None:
        """Normalize Mistral's streamed content chunks onto canonical delta fields.

        Reasoning models stream ``content`` as ThinkChunk/TextChunk arrays; the
        converted tiers need ``reasoning_content`` + ``reasoning_signature`` and a
        plain string answer.
        """
        thinking_parts: list[str] = []
        text_parts: list[str] = []
        signature: str | None = None
        for part in content:
            if not isinstance(part, dict):
                continue
            part_type = part.get("type")
            if part_type == "thinking":
                text, sig = thinking_chunk_content(part)
                if text:
                    thinking_parts.append(text)
                if sig and signature is None:
                    signature = sig
            elif part_type == "text":
                text = part.get("text")
                if isinstance(text, str):
                    text_parts.append(text)
        if thinking_parts:
            existing = delta.get("reasoning_content")
            thinking = "".join(thinking_parts)
            delta["reasoning_content"] = (
                f"{existing}{thinking}" if isinstance(existing, str) else thinking
            )
            if signature:
                delta["reasoning_signature"] = signature
                delta["signature_origin"] = self.credential_issuer
            delta["content"] = "".join(text_parts)
        elif text_parts:
            delta["content"] = "".join(text_parts)


__all__ = ["MistralAdapter"]
