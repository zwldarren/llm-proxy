"""Z.AI GLM Coding Plan provider adapter (subscription endpoint).

The Coding Plan serves Chat Completions at
``https://api.z.ai/api/coding/paas/v4/chat/completions``, Anthropic Messages at
``https://api.z.ai/api/anthropic/v1/messages`` and Responses at
``https://api.z.ai/api/v1/responses``. Anthropic and OpenResponses clients forward
verbatim (ADR-0002). Pay-as-you-go Z.AI keys use the ``zai`` provider type.
"""

from llm_proxy.core.adapter import register_adapter
from llm_proxy.providers.openai_compatible._glm import GLMBase


@register_adapter("zai-coding")
class ZAICodingAdapter(GLMBase):
    _DEFAULT_PROVIDER_NAME = "zai-coding"

    #: Branding for the admin provider catalog (GET /api/config/provider-types).
    DISPLAY_NAME_EN = "Z.AI Coding Plan"
    DISPLAY_NAME_ZH = "Z.AI Coding Plan"
    LOBE_ICON_ID = "zai"
    LOBE_ICON_VARIANT = "mono"

    DEFAULT_BASE_URL = "https://api.z.ai/api/coding/paas/v4"

    native_protocols = frozenset({"anthropic", "openresponses"})

    #: Native endpoints live on different roots than the coding chat base.
    ANTHROPIC_MESSAGES_URL = "https://api.z.ai/api/anthropic/v1/messages"
    RESPONSES_URL = "https://api.z.ai/api/v1/responses"


__all__ = ["ZAICodingAdapter"]
