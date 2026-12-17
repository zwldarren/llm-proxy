"""Moonshot AI (Kimi) provider adapter — Chat Completions + native Anthropic passthrough.

Moonshot serves Chat Completions at ``{base_url}/chat/completions``
(``https://api.moonshot.ai/v1`` by default; ``https://api.moonshot.cn/v1`` via a
base_url override) and native Anthropic Messages at
``https://api.moonshot.ai/anthropic/v1/messages`` with Bearer auth, used by the
Claude Code integration. Anthropic clients forward verbatim (ADR-0002); Chat
Completions never does, since ``kimi`` models already match
``REASONING_ECHO_MODEL_MARKERS``. Kimi Code subscription keys use a separate
endpoint layout: use the ``kimi-code`` provider type.
"""

from typing import Any

from llm_proxy.core.adapter import register_adapter
from llm_proxy.providers.openai_compatible._native import NativePassthroughChatBase
from llm_proxy.serialization.hosted_tools import normalize_responses_web_search_tools_in_body


@register_adapter("moonshot")
class MoonshotAdapter(NativePassthroughChatBase):
    _DEFAULT_PROVIDER_NAME = "moonshot"

    #: Branding for the admin provider catalog (GET /api/config/provider-types).
    DISPLAY_NAME_EN = "Moonshot (Kimi)"
    DISPLAY_NAME_ZH = "Moonshot (Kimi)"
    LOBE_ICON_ID = "moonshot"
    LOBE_ICON_VARIANT = "mono"

    DEFAULT_BASE_URL = "https://api.moonshot.ai/v1"

    native_protocols = frozenset({"anthropic", "openresponses"})

    #: The Anthropic endpoint lives on a different root than the /v1 chat base.
    ANTHROPIC_MESSAGES_URL = "https://api.moonshot.ai/anthropic/v1/messages"

    def native_body_hook(self, body: dict[str, Any]) -> dict[str, Any]:
        body = super().native_body_hook(body)
        return normalize_responses_web_search_tools_in_body(body, "moonshot")


__all__ = ["MoonshotAdapter"]
