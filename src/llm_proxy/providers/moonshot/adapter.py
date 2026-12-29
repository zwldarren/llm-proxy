"""Moonshot AI (Kimi) provider adapter — Chat Completions + native Anthropic passthrough.

Moonshot serves Chat Completions at ``{base_url}/chat/completions``
(``https://api.moonshot.ai/v1`` by default; ``https://api.moonshot.cn/v1`` via a
base_url override) and native Anthropic Messages at
``{root}/anthropic/v1/messages`` with Bearer auth, used by the Claude Code
integration. Anthropic clients forward verbatim (ADR-0002); Chat Completions
never does, since ``kimi`` models already match ``REASONING_ECHO_MODEL_MARKERS``.
Kimi Code subscription keys use a separate endpoint layout: use the
``kimi-code`` provider type.
"""

from typing import Any

from llm_proxy.core.adapter import register_adapter
from llm_proxy.providers.openai_compatible._kimi import (
    apply_kimi_k2_thinking_disable,
    apply_kimi_k3_constraints,
    is_anthropic_messages_body,
)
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

    #: The Anthropic endpoint hangs off the site root, so custom/relay hosts
    #: (including ``api.moonshot.cn``) move with ``base_url``.
    NATIVE_ROOT_STRIPS_V1 = True
    RESPONSES_ON_CHAT_BASE = True
    ANTHROPIC_MESSAGES_PATH = "/anthropic/v1/messages"

    def _build_request_body(self, request: Any) -> dict[str, Any]:
        body = super()._build_request_body(request)
        body = apply_kimi_k3_constraints(body, request.model)
        return apply_kimi_k2_thinking_disable(body, request)

    def native_body_hook(self, body: dict[str, Any]) -> dict[str, Any]:
        body = super().native_body_hook(body)
        body = normalize_responses_web_search_tools_in_body(body, "moonshot")
        return apply_kimi_k3_constraints(body, anthropic_messages=is_anthropic_messages_body(body))


__all__ = ["MoonshotAdapter"]
