"""SGLang provider adapter — OpenAI-compatible Chat Completions with opt-in native
Anthropic/Responses passthrough.

The engine (``python -m sglang.launch_server``, default port 30000) speaks Chat
Completions under ``/v1`` with ``reasoning_content``, the codebase default, so the
shared serializer covers it; it also serves ``/v1/messages`` (v0.5.8/0.5.9+) and
``/v1/responses``. Both are opt-in (see ``NATIVE_PASSTHROUGH_DEFAULT``), and native
auth is Bearer only: the engine rejects ``x-api-key`` on its own. ``reasoning_tokens``
arrives as a top-level ``usage`` field and is folded into
``completion_tokens_details`` for billing on both paths; engine-specific parameters
ride ``InternalRequest.extra`` (see ``DEFAULT_UNKNOWN_FIELDS_POLICY``).
"""

from llm_proxy.core.adapter import register_adapter
from llm_proxy.providers.openai_compatible._native import NativePassthroughChatBase


@register_adapter("sglang")
class SGLangAdapter(NativePassthroughChatBase):
    _DEFAULT_PROVIDER_NAME = "sglang"

    #: Branding for the admin provider catalog (GET /api/config/provider-types).
    #: No Lobe icon exists for SGLang; the catalog degrades to the type name.
    DISPLAY_NAME_EN = "SGLang"
    DISPLAY_NAME_ZH = "SGLang"
    LOBE_ICON_ID = None

    DEFAULT_BASE_URL = "http://localhost:30000/v1"

    #: Protocols the engine serves natively on the same port. The ``openai``
    #: (Chat Completions) protocol is deliberately absent: it already rides the
    #: wire-reuse tier, which keeps the reasoning-field repair on the path.
    native_protocols = frozenset({"anthropic", "openresponses"})

    #: Native endpoints hang off the same ``/v1`` root as Chat Completions.
    ANTHROPIC_MESSAGES_PATH = "/messages"
    RESPONSES_PATH = "/responses"

    #: Opt-in: see the module docstring for why the native tier is off by
    #: default (endpoint added in v0.5.8/0.5.9, ignored thinking budget and
    #: cache_control, narrower Responses tool coverage).
    NATIVE_PASSTHROUGH_DEFAULT = False

    #: SGLang accepts-and-ignores unknown fields, so engine-specific sampling
    #: extensions (``top_k``/``min_p``/``separate_reasoning``/
    #: ``chat_template_kwargs``/…) must reach it unchanged. Keeps ``passthrough``
    #: explicit alongside the base default; an explicit global
    #: ``unknown_fields_policy`` still wins.
    DEFAULT_UNKNOWN_FIELDS_POLICY = "passthrough"


__all__ = ["SGLangAdapter"]
