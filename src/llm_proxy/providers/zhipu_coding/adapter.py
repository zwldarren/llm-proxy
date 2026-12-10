"""智谱 GLM Coding Plan provider adapter (subscription endpoint).

The Coding Plan serves Chat Completions at
``https://open.bigmodel.cn/api/coding/paas/v4/chat/completions``, Anthropic Messages
at ``https://open.bigmodel.cn/api/anthropic/v1/messages`` and Responses at
``https://open.bigmodel.cn/api/v1/responses``. Anthropic and OpenResponses clients
forward verbatim (ADR-0002). Pay-as-you-go 智谱 keys use the ``zhipu`` provider type.
"""

from llm_proxy.core.adapter import register_adapter
from llm_proxy.providers.openai_compatible._glm import GLMBase


@register_adapter("zhipu-coding")
class ZhipuCodingAdapter(GLMBase):
    _DEFAULT_PROVIDER_NAME = "zhipu-coding"

    #: Branding for the admin provider catalog (GET /api/config/provider-types).
    DISPLAY_NAME_EN = "Zhipu Coding Plan"
    DISPLAY_NAME_ZH = "智谱 GLM Coding Plan"
    LOBE_ICON_ID = "zhipu"
    LOBE_ICON_VARIANT = "color"

    DEFAULT_BASE_URL = "https://open.bigmodel.cn/api/coding/paas/v4"

    native_protocols = frozenset({"anthropic", "openresponses"})

    #: Native endpoints live on different roots than the coding chat base.
    ANTHROPIC_MESSAGES_URL = "https://open.bigmodel.cn/api/anthropic/v1/messages"
    RESPONSES_URL = "https://open.bigmodel.cn/api/v1/responses"


__all__ = ["ZhipuCodingAdapter"]
