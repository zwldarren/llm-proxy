"""OpenCode Go provider adapter (the subscription lane).

Serves the Go subscription catalog (models.dev entry ``opencode-go``) on the v2 Go
root, shaped like the Zen lane: each wire dialect hangs off its own path segment
(``/openai/v1/chat/completions``, ``/openai/v1/responses``,
``/anthropic/v1/messages``, ``/google/v1beta/models/{model}:generateContent``,
``/systemone/v1/systemone``) and the model list lives at ``/v1/models``. Go serves
OpenAI Responses natively, including for models the Zen lane only serves over Chat
Completions; its per-model dialects come from the Go catalog entry, which disagrees
with the Console entry on purpose (``minimax-m2.7`` / ``qwen3.8-max`` are Anthropic
Messages here, Chat Completions there). The legacy flat root is
``https://opencode.ai/zen/go/v1`` via ``base_url``.
"""

from llm_proxy.core.adapter import register_adapter
from llm_proxy.providers.opencode.adapter import OpenCodeGatewayAdapter


@register_adapter("opencode-go")
class OpenCodeGoAdapter(OpenCodeGatewayAdapter):
    _DEFAULT_PROVIDER_NAME = "opencode-go"

    #: Branding for the admin provider catalog (GET /api/config/provider-types).
    DISPLAY_NAME_EN = "OpenCode Go"
    DISPLAY_NAME_ZH = "OpenCode Go"
    LOBE_ICON_ID = "opencode"
    LOBE_ICON_VARIANT = "color"
    SUPPORTS_QUOTA = True

    DEFAULT_BASE_URL = "https://opencode.ai/inference/go"

    #: The Go subscription models have their own catalog entry.
    CATALOG_ENTRY = "opencode-go"

    #: The Go docs ask clients to identify with their own User-Agent rather than a
    #: generic SDK name; Zen keeps the CLI stamp because its free tier only accepts
    #: the OpenCode identity.
    IDENTIFY_AS_LLM_PROXY = True


__all__ = ["OpenCodeGoAdapter"]
