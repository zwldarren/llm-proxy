"""vLLM provider adapter — OpenAI-compatible Chat Completions with opt-in native
Anthropic/Responses passthrough.

The engine (``vllm serve``, default port 8000) speaks Chat Completions under ``/v1``
and serves ``/v1/messages`` (v0.15.0+) and ``/v1/responses``, both mounted
unconditionally. Native passthrough is opt-in (see ``NATIVE_PASSTHROUGH_DEFAULT``)
because those endpoints ignore ``thinking``/``budget_tokens``, reject PDF
``document`` blocks, and serve Responses statelessly unless
``VLLM_ENABLE_RESPONSES_API_STORE=1``. Responses carry ``reasoning`` as of v0.11.1
while request messages may still echo ``reasoning_content``, so the per-model field
preference learned by the shared serializer (``llm_proxy.providers.reasoning``,
ADR-0013) holds for old and new builds. Engine-specific parameters (``top_k``,
``structured_outputs``, ``chat_template_kwargs``, ...) ride ``InternalRequest.extra``
(see ``DEFAULT_UNKNOWN_FIELDS_POLICY``). Native auth is Bearer only.
"""

from typing import Any

from llm_proxy.core.adapter import register_adapter
from llm_proxy.core.exceptions import ValidationError
from llm_proxy.providers.openai_compatible._native import NativePassthroughChatBase


@register_adapter("vllm")
class VLLMAdapter(NativePassthroughChatBase):
    _DEFAULT_PROVIDER_NAME = "vllm"

    #: Branding for the admin provider catalog (GET /api/config/provider-types).
    DISPLAY_NAME_EN = "vLLM"
    DISPLAY_NAME_ZH = "vLLM"
    LOBE_ICON_ID = "vllm"
    LOBE_ICON_VARIANT = "color"

    DEFAULT_BASE_URL = "http://localhost:8000/v1"

    #: Protocols the engine serves natively on the same port. The ``openai``
    #: (Chat Completions) protocol is deliberately absent: it already rides the
    #: wire-reuse tier, which keeps the reasoning-field repair on the path.
    native_protocols = frozenset({"anthropic", "openresponses"})

    #: Native endpoints hang off the same ``/v1`` root as Chat Completions.
    ANTHROPIC_MESSAGES_PATH = "/messages"
    RESPONSES_PATH = "/responses"

    #: Opt-in: see the module docstring for why the native tier is off by
    #: default (endpoint added in v0.15.0, silently ignored thinking budget,
    #: stateless Responses API).
    NATIVE_PASSTHROUGH_DEFAULT = False

    #: vLLM accepts-and-ignores unknown fields, so engine-specific sampling
    #: extensions (``top_k``/``min_p``/``guided_json``/``chat_template_kwargs``/…)
    #: must reach it unchanged. Keeps ``passthrough`` explicit alongside the
    #: base default; an explicit global ``unknown_fields_policy`` still wins.
    DEFAULT_UNKNOWN_FIELDS_POLICY = "passthrough"

    def native_body_hook(self, body: dict[str, Any]) -> dict[str, Any]:
        body = super().native_body_hook(body)
        max_tokens = body.get("max_tokens")
        if isinstance(max_tokens, int) and not isinstance(max_tokens, bool) and max_tokens == 0:
            raise ValidationError(
                message=(
                    "vLLM rejects Anthropic max_tokens=0; use max_tokens=1 for a "
                    "cache pre-warm request."
                ),
                status_code=400,
            )
        return body


__all__ = ["VLLMAdapter"]
