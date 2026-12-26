"""MiniMax provider adapter — Chat Completions + native Anthropic/Responses passthrough.

MiniMax serves Chat Completions at ``{base_url}/chat/completions``, Anthropic
Messages (M-series models only, plus ``/count_tokens``) at
``https://api.minimax.io/anthropic/v1/messages``, and stateless Responses at
``{base_url}/responses``. Anthropic and OpenResponses clients forward verbatim
(ADR-0002); the Anthropic root differs from the chat base, hence
``ANTHROPIC_MESSAGES_URL``. ``service_tier`` uses MiniMax's
``standard``/``priority`` (see ``providers.minimax.wire``), thinking parameters
pass through (ADR-0063), and Chat Completions reports failures in the body
(``base_resp``) rather than the status line (see ``providers.minimax.errors``).
"""

from typing import Any

from llm_proxy.core.adapter import register_adapter
from llm_proxy.core.request_type import RequestType
from llm_proxy.providers.minimax.errors import base_resp_error
from llm_proxy.providers.minimax.wire import normalize_service_tier
from llm_proxy.providers.openai_compatible._native import NativePassthroughChatBase

#: Fields MiniMax's token counter accepts. The Anthropic beta fields the proxy
#: forwards on Messages (``context_management``, ``compaction``, ``mcp_servers``,
#: ``speed``) would be rejected.
_COUNT_TOKENS_FIELDS = (
    "model",
    "messages",
    "system",
    "tools",
    "tool_choice",
    "thinking",
    "output_config",
)


@register_adapter("minimax")
class MiniMaxAdapter(NativePassthroughChatBase):
    _DEFAULT_PROVIDER_NAME = "minimax"

    #: Branding for the admin provider catalog (GET /api/config/provider-types).
    DISPLAY_NAME_EN = "MiniMax"
    DISPLAY_NAME_ZH = "MiniMax"
    LOBE_ICON_ID = "minimax"
    LOBE_ICON_VARIANT = "color"

    DEFAULT_BASE_URL = "https://api.minimax.io/v1"

    native_protocols = frozenset({"anthropic", "openresponses"})

    #: Anthropic Messages lives on the site root (``{root}/anthropic/v1/messages``),
    #: like DeepSeek; US Hosting moves the host with ``base_url``.
    ANTHROPIC_MESSAGES_PATH = "/anthropic/v1/messages"

    def _native_root_base_url(self) -> str:
        """Site root hosting the native Anthropic endpoints.

        The chat base carries a ``/v1`` alias that the Anthropic path does not;
        stripping it keeps US Hosting and relay hosts in sync.
        """
        base = self._base_url or self.DEFAULT_BASE_URL
        if base.endswith("/v1"):
            base = base[: -len("/v1")]
        return base

    def _responses_url(self, model: str | None = None) -> str:
        """Responses rides the configured chat base (including its ``/v1`` alias)."""
        if "responses" in self._endpoint_base_urls:
            return self._resolve_endpoint_url("responses", "", model=model)
        return f"{self._base_url or self.DEFAULT_BASE_URL}/responses"

    #: ``reasoning_split`` is MiniMax's own output switch: with it off, thinking
    #: stays inside ``content`` wrapped in ``<think>`` tags rather than moving to
    #: ``reasoning_content``. Exempt so it survives ``unknown_fields_policy``.
    EXEMPT_EXTRA_KEYS = {
        RequestType.CHAT: frozenset({"reasoning_split"}),
    }

    def native_body_hook(self, body: dict[str, Any]) -> dict[str, Any]:
        """Apply shared Anthropic structural repairs and ``service_tier`` mapping."""
        body = super().native_body_hook(body)
        normalize_service_tier(body)
        return body

    def _build_request_body(self, request: Any) -> dict[str, Any]:
        body = super()._build_request_body(request)
        self._apply_anthropic_service_tier(body, request)
        normalize_service_tier(body)
        return body

    @staticmethod
    def _apply_anthropic_service_tier(body: dict[str, Any], request: Any) -> None:
        """Carry an Anthropic client's ``standard_only`` onto the chat wire.

        Only an OpenAI client's tier rides into ``service_tier`` otherwise;
        ``standard_only`` means MiniMax's ``standard``, so it is translated
        rather than dropped.
        """
        if body.get("service_tier") is not None:
            return
        params = getattr(request, "params", None)
        anthropic = getattr(params, "anthropic", None) if params is not None else None
        tier = getattr(anthropic, "service_tier", None) if anthropic is not None else None
        if tier is not None:
            body["service_tier"] = tier

    def _check_upstream_body_error(self, body: dict[str, Any]) -> None:
        """Chat Completions answers HTTP 200 with the failure in ``base_resp``;
        without this a rate limit or auth failure would look like an empty success.
        """
        error = base_resp_error(body)
        if error is not None:
            raise error

    async def count_tokens(self, body: dict[str, Any]) -> dict[str, Any]:
        """Forward a token count to MiniMax's Anthropic-compatible endpoint.

        Returns the raw upstream ``{"input_tokens": N}`` so the protocol endpoint
        reports the provider's real tokenizer count; the body is trimmed to the
        documented fields. Callers duck-type on ``hasattr(adapter, "count_tokens")``.
        """
        payload = {k: v for k, v in body.items() if k in _COUNT_TOKENS_FIELDS}
        url = self._count_tokens_url()
        return await self._post_json_with_retry(url, self._build_headers(), payload)

    def _count_tokens_url(self) -> str:
        """The token-count endpoint next to the resolved Anthropic endpoint."""
        return f"{self._anthropic_messages_url().rstrip('/')}/count_tokens"

    async def input_tokens(self, body: dict[str, Any]) -> dict[str, Any]:
        """MiniMax serves ``POST /v1/responses/input_tokens`` next to Responses;
        its ``{"input_tokens": N}`` is the provider's own count.
        """
        url = f"{self._responses_url().rstrip('/')}/input_tokens"
        return await self._post_json_with_retry(url, self._build_headers(), body)


__all__ = ["MiniMaxAdapter"]
