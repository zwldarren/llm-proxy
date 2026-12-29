"""DeepSeek provider adapter — Chat Completions base + native Anthropic/Responses passthrough.

DeepSeek serves three wire protocols natively: Chat Completions at
``{base_url}/chat/completions``, Anthropic Messages at
``{root}/anthropic/v1/messages``, and stateless OpenAI Responses at
``{root}/responses`` (no ``previous_response_id``, ``store`` always false, no
``[DONE]``: the stream ends with ``response.completed`` / ``.incomplete`` /
``.failed``). Anthropic and OpenResponses clients forward verbatim (ADR-0002);
Chat Completions never takes that tier, so the reasoning-echo guarantee keeps
applying. The machinery is in ``NativePassthroughChatBase``.
"""

from typing import Any

from llm_proxy.core.adapter import register_adapter
from llm_proxy.core.exceptions import ValidationError
from llm_proxy.core.thinking import is_thinking_explicitly_disabled
from llm_proxy.models import InternalRequest
from llm_proxy.providers.openai_compatible._native import NativePassthroughChatBase


@register_adapter("deepseek")
class DeepSeekAdapter(NativePassthroughChatBase):
    _DEFAULT_PROVIDER_NAME = "deepseek"

    #: Branding for the admin provider catalog (GET /api/config/provider-types).
    DISPLAY_NAME_EN = "DeepSeek"
    DISPLAY_NAME_ZH = "DeepSeek"
    LOBE_ICON_ID = "deepseek"
    LOBE_ICON_VARIANT = "color"
    SUPPORTS_QUOTA = True

    DEFAULT_BASE_URL = "https://api.deepseek.com/v1"

    #: Protocols DeepSeek speaks natively alongside Chat Completions. ``openai`` is
    #: deliberately absent: it already rides the wire-reuse tier, and staying off the
    #: verbatim path preserves the reasoning-echo guarantee (see
    #: ``_requires_reasoning_echo``).
    native_protocols = frozenset({"anthropic", "openresponses"})

    #: Native endpoints live at the site root; strip the ``/v1`` compatibility alias
    #: off the chat base URL.
    NATIVE_ROOT_STRIPS_V1 = True
    ANTHROPIC_MESSAGES_PATH = "/anthropic/v1/messages"
    RESPONSES_PATH = "/responses"

    def _requires_reasoning_echo(self, request: InternalRequest) -> bool:
        """DeepSeek always enforces thinking-mode reasoning echo.

        Every model served here lives on ``api.deepseek.com``, where thinking-mode
        validation rejects tool-call assistant messages without ``reasoning_content``
        (HTTP 400); the base class instead matches model-name markers.
        """
        return True

    def _build_request_body(self, request: Any) -> dict[str, Any]:
        body = super()._build_request_body(request)
        if is_thinking_explicitly_disabled(request):
            # DeepSeek's Chat disable switch is ``thinking.type``; its effort
            # field documents only low/high/max.
            thinking = body.get("thinking")
            merged = dict(thinking) if isinstance(thinking, dict) else {}
            merged["type"] = "disabled"
            body["thinking"] = merged
            body.pop("reasoning_effort", None)
        response_format = body.get("response_format")
        if isinstance(response_format, dict) and response_format.get("type") == "json_schema":
            raise ValidationError(
                message=(
                    "DeepSeek Chat Completions only supports response_format.type "
                    "'text' or 'json_object', not 'json_schema'."
                ),
                status_code=400,
            )
        return body


__all__ = ["DeepSeekAdapter"]
