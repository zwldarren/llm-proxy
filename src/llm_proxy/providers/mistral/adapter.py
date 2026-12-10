"""Mistral provider adapter — OpenAI-compatible Chat Completions.

Mistral serves the OpenAI Chat Completions wire format at
``https://api.mistral.ai/v1`` (docs.mistral.ai migration guide: a base-URL and
model-name swap); embeddings come from the shared base class. No native Anthropic
Messages or OpenAI Responses endpoints, so no passthrough protocols are declared.
"""

from llm_proxy.core.adapter import register_adapter
from llm_proxy.core.request_type import RequestType
from llm_proxy.providers.openai_compatible._base import OpenAICompatibleBase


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


__all__ = ["MistralAdapter"]
