"""xAI (Grok) provider adapter — Chat Completions + native Responses passthrough.

xAI serves Chat Completions at ``{base_url}/chat/completions`` and OpenAI Responses
at ``{base_url}/responses``, stateful by default (``store`` true, responses kept 30
days and retrievable via ``GET /v1/responses/{id}``, ``previous_response_id``
continuation supported). OpenResponses clients forward verbatim (ADR-0002). The
Responses URL derives from the configured base URL so relays work;
``endpoint_base_urls["responses"]`` overrides it.
"""

from llm_proxy.core.adapter import register_adapter
from llm_proxy.providers.openai_compatible._native import NativePassthroughChatBase


@register_adapter("xai")
class XAIAdapter(NativePassthroughChatBase):
    _DEFAULT_PROVIDER_NAME = "xai"

    #: Branding for the admin provider catalog (GET /api/config/provider-types).
    DISPLAY_NAME_EN = "xAI (Grok)"
    DISPLAY_NAME_ZH = "xAI (Grok)"
    LOBE_ICON_ID = "xai"
    LOBE_ICON_VARIANT = "mono"

    DEFAULT_BASE_URL = "https://api.x.ai/v1"

    #: xAI speaks the Responses API natively from the same root as Chat Completions,
    #: so the URL derives from base_url and needs no constant.
    native_protocols = frozenset({"openresponses"})


__all__ = ["XAIAdapter"]
