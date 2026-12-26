"""xAI (Grok) provider adapter — Chat Completions + native Responses passthrough.

xAI serves Chat Completions at ``{base_url}/chat/completions`` and OpenAI Responses
at ``{base_url}/responses``, stateful by default (``store`` true, responses kept 30
days and retrievable via ``GET /v1/responses/{id}``, ``previous_response_id``
continuation supported). OpenResponses clients forward verbatim (ADR-0002). The
Responses URL derives from the configured base URL so relays work;
``endpoint_base_urls["responses"]`` overrides it.
"""

import re
from typing import Any

from llm_proxy.core.adapter import register_adapter
from llm_proxy.models import InternalRequest
from llm_proxy.providers.openai_compatible._native import NativePassthroughChatBase
from llm_proxy.serialization.hosted_tools import normalize_responses_web_search_tools_in_body

# Current Grok reasoning families; old non-reasoning grok-2 models still accept stop.
_REASONING_MODEL_RE = re.compile(r"grok-(?:3-mini|[4-9])(?:$|[-.])")
_UNSUPPORTED_SAMPLING_FIELDS = ("presence_penalty", "frequency_penalty")


def _is_reasoning_model(model: str | None) -> bool:
    if not model:
        return False
    base = str(model).lower().rsplit("/", 1)[-1]
    return _REASONING_MODEL_RE.prefixmatch(base) is not None


@register_adapter("xai")
class XAIAdapter(NativePassthroughChatBase):
    _DEFAULT_PROVIDER_NAME = "xai"

    #: Branding for the admin provider catalog (GET /api/config/provider-types).
    DISPLAY_NAME_EN = "xAI (Grok)"
    DISPLAY_NAME_ZH = "xAI (Grok)"
    LOBE_ICON_ID = "xai"
    LOBE_ICON_VARIANT = "mono"

    DEFAULT_BASE_URL = "https://api.x.ai/v1"

    #: xAI speaks the Responses API natively from the same root as Chat Completions,
    #: so the URL derives from base_url and needs no constant.
    native_protocols = frozenset({"openresponses"})

    def _build_request_body(self, request: InternalRequest) -> dict[str, Any]:
        body = super()._build_request_body(request)
        model = body.get("model") or request.model
        for key in _UNSUPPORTED_SAMPLING_FIELDS:
            body.pop(key, None)
        if _is_reasoning_model(model):
            body.pop("stop", None)
        return body

    def native_body_hook(self, body: dict[str, Any]) -> dict[str, Any]:
        body = super().native_body_hook(body)
        return normalize_responses_web_search_tools_in_body(body, "xai")

    def accepts_upstream_response_id(self, request: InternalRequest) -> bool:
        """xAI's ``/responses`` is stateful: an id it minted is still resolvable.

        The rebuilt body is Chat-shaped (``is_native_responses_upstream`` stays
        False), so a materialized history still forces the converted path.
        """
        return True


__all__ = ["XAIAdapter"]
