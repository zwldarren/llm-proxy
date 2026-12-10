"""Z.AI provider adapter (international GLM platform, pay-as-you-go).

The general Z.AI API documents only the OpenAI-compatible Chat Completions endpoint
at ``https://api.z.ai/api/paas/v4``; Anthropic Messages and Responses are documented
exclusively for the GLM Coding Plan, so this adapter declares no native passthrough.
Coding Plan subscribers use the ``zai-coding`` provider type.
"""

from llm_proxy.core.adapter import register_adapter
from llm_proxy.providers.openai_compatible._glm import GLMBase


@register_adapter("zai")
class ZAIAdapter(GLMBase):
    _DEFAULT_PROVIDER_NAME = "zai"

    #: Branding for the admin provider catalog (GET /api/config/provider-types).
    DISPLAY_NAME_EN = "Z.AI"
    DISPLAY_NAME_ZH = "Z.AI"
    LOBE_ICON_ID = "zai"
    LOBE_ICON_VARIANT = "mono"

    DEFAULT_BASE_URL = "https://api.z.ai/api/paas/v4"


__all__ = ["ZAIAdapter"]
