"""Kimi Code provider adapter — Moonshot's coding subscription.

Kimi Code is the subscription tier of Moonshot's Kimi models (included with Kimi
Membership). It serves Chat Completions at ``https://api.kimi.com/coding/v1`` and
native Anthropic Messages; ``_build_headers`` sends both ``x-api-key`` and
``Authorization: Bearer`` because the Anthropic SDK documents the former. There is
no OpenAI Responses endpoint, so no Responses passthrough is declared.
Pay-as-you-go Moonshot keys belong to the ``moonshot`` provider type.
"""

from typing import Any

from llm_proxy.core.adapter import register_adapter
from llm_proxy.providers.openai_compatible._kimi import (
    apply_kimi_k2_thinking_disable,
    apply_kimi_k3_constraints,
    is_anthropic_messages_body,
)
from llm_proxy.providers.openai_compatible._native import NativePassthroughChatBase


@register_adapter("kimi-code")
class KimiCodeAdapter(NativePassthroughChatBase):
    _DEFAULT_PROVIDER_NAME = "kimi-code"

    #: Branding for the admin provider catalog (GET /api/config/provider-types).
    DISPLAY_NAME_EN = "Kimi Code"
    DISPLAY_NAME_ZH = "Kimi Code"
    LOBE_ICON_ID = "kimi"
    LOBE_ICON_VARIANT = "color"
    SUPPORTS_QUOTA = True

    DEFAULT_BASE_URL = "https://api.kimi.com/coding/v1"

    native_protocols = frozenset({"anthropic"})

    #: The Messages endpoint hangs off the same root as the chat base, so it derives
    #: as ``{base_url}/messages`` and follows relay base_url overrides.
    ANTHROPIC_MESSAGES_PATH = "/messages"

    def _build_request_body(self, request: Any) -> dict[str, Any]:
        body = super()._build_request_body(request)
        body = apply_kimi_k3_constraints(body, request.model)
        return apply_kimi_k2_thinking_disable(body, request)

    def native_body_hook(self, body: dict[str, Any]) -> dict[str, Any]:
        body = super().native_body_hook(body)
        return apply_kimi_k3_constraints(body, anthropic_messages=is_anthropic_messages_body(body))

    def _build_headers(
        self,
        auth_header: str | None = None,
        auth_prefix: str | None = None,
    ) -> dict[str, str]:
        headers = super()._build_headers(auth_header, auth_prefix)
        if self._api_key:
            headers.setdefault("x-api-key", self._api_key)
        return headers


__all__ = ["KimiCodeAdapter"]
