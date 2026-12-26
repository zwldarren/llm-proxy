"""Mistral provider adapter — OpenAI-compatible Chat Completions.

Mistral serves the OpenAI Chat Completions wire format at
``https://api.mistral.ai/v1`` (docs.mistral.ai migration guide: a base-URL and
model-name swap); embeddings come from the shared base class. No native Anthropic
Messages or OpenAI Responses endpoints, so no passthrough protocols are declared.
The deprecated Magistral 2507/2509 native-reasoning models use a ``content``
array with ``thinking`` parts instead of a flat ``reasoning_content`` field.
"""

from typing import Any

from llm_proxy.core.adapter import register_adapter
from llm_proxy.core.request_type import RequestType
from llm_proxy.providers.openai_compatible._base import OpenAICompatibleBase


def _uses_magistral_thinking_content(model: str | None) -> bool:
    if not model:
        return False
    base = str(model).lower().rsplit("/", 1)[-1]
    return base.startswith("magistral") and "2506" not in base


def _move_reasoning_into_magistral_content(body: dict[str, Any]) -> dict[str, Any]:
    messages = body.get("messages")
    if not isinstance(messages, list):
        return body
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        reasoning = message.pop("reasoning_content", None)
        if not reasoning:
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
        message["content"] = [
            {"type": "thinking", "thinking": [{"type": "text", "text": reasoning}]},
            *parts,
        ]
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
        if _uses_magistral_thinking_content(body.get("model") or request.model):
            return _move_reasoning_into_magistral_content(body)
        return body


__all__ = ["MistralAdapter"]
