"""智谱 Zhipu provider adapter (bigmodel.cn, pay-as-you-go).

The general 智谱 platform serves Chat Completions at
``https://open.bigmodel.cn/api/paas/v4/chat/completions`` (thinking mode streams
``reasoning_content``, so the default reasoning-field handling applies) and Anthropic
Messages at ``https://open.bigmodel.cn/api/anthropic/v1/messages``, which Anthropic
clients forward verbatim (ADR-0002). The Anthropic path documents ``x-api-key`` auth;
``GLMBase._build_headers`` sends ``x-api-key`` and ``Authorization: Bearer``. GLM
Coding Plan subscribers use the ``zhipu-coding`` provider type.
"""

from llm_proxy.core.adapter import register_adapter
from llm_proxy.providers.openai_compatible._glm import GLMBase


@register_adapter("zhipu")
class ZhipuAdapter(GLMBase):
    _DEFAULT_PROVIDER_NAME = "zhipu"

    #: Branding for the admin provider catalog (GET /api/config/provider-types).
    DISPLAY_NAME_EN = "Zhipu (BigModel)"
    DISPLAY_NAME_ZH = "智谱 (BigModel)"
    LOBE_ICON_ID = "zhipu"
    LOBE_ICON_VARIANT = "color"

    DEFAULT_BASE_URL = "https://open.bigmodel.cn/api/paas/v4"

    native_protocols = frozenset({"anthropic"})

    #: The Anthropic endpoint lives on a different root than the /paas/v4 base.
    ANTHROPIC_MESSAGES_URL = "https://open.bigmodel.cn/api/anthropic/v1/messages"


__all__ = ["ZhipuAdapter"]
