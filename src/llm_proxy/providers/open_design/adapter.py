"""OpenDesign Router provider adapter.

One Bearer-authenticated root (``https://amr-link.open-design.ai/v1``) serves Chat
Completions (``/chat/completions``), OpenAI Responses (``/responses``) and
Anthropic Messages (``/messages``); Claude Code's
``https://amr-link.open-design.ai`` base reaches the same Messages route through
``/v1/messages``. There is no System One or Google route. Anthropic and
OpenResponses clients forward verbatim (ADR-0002); every other protocol is
translated to Chat Completions.
"""

from llm_proxy.core.adapter import register_adapter
from llm_proxy.providers.openai_compatible._native import NativePassthroughChatBase


@register_adapter("open-design")
class OpenDesignAdapter(NativePassthroughChatBase):
    _DEFAULT_PROVIDER_NAME = "open-design"

    #: Branding for the admin provider catalog (GET /api/config/provider-types).
    DISPLAY_NAME_EN = "OpenDesign Router"
    DISPLAY_NAME_ZH = "OpenDesign Router"
    LOBE_ICON_ID = None

    DEFAULT_BASE_URL = "https://amr-link.open-design.ai/v1"

    native_protocols = frozenset({"anthropic", "openresponses"})

    #: Both native endpoints hang off the same root as the chat base.
    ANTHROPIC_MESSAGES_PATH = "/messages"
    RESPONSES_PATH = "/responses"


__all__ = ["OpenDesignAdapter"]
