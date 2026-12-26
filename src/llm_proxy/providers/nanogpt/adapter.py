"""NanoGPT provider adapter.

Reasoning normalization and ``ThinkingBlock`` extraction live in
``NanoGPTProviderSerializer``; this adapter adds streaming pricing metadata.
"""

from typing import Any

from llm_proxy.core.adapter import register_adapter
from llm_proxy.core.request_type import RequestType
from llm_proxy.observability.logger import get_logger
from llm_proxy.providers.nanogpt.pricing import extract_nanogpt_pricing
from llm_proxy.providers.openai_compatible._native import NativePassthroughChatBase

logger = get_logger(__name__)


@register_adapter("nanogpt")
class NanoGPTAdapter(NativePassthroughChatBase):
    _DEFAULT_PROVIDER_NAME = "nanogpt"

    #: Branding for the admin provider catalog (GET /api/config/provider-types).
    DISPLAY_NAME_EN = "NanoGPT"
    DISPLAY_NAME_ZH = "NanoGPT"
    LOBE_ICON_ID = None

    DEFAULT_BASE_URL = "https://api.nano-gpt.com/api/v1"
    native_protocols = frozenset({"openresponses"})
    # Multi-provider router: client fingerprint headers describe the client's
    # original target, not the routed upstream.
    FORWARD_CLIENT_HEADERS = False
    # NanoGPT always expects assistant reasoning as the `reasoning` field.
    _REASONING_FIELD = "reasoning"

    #: NanoGPT documents OpenRouter-compatible ``reasoning`` object support.
    REASONING_OBJECT = True

    #: Documented NanoGPT extension kept even when policy is ``ignore``/``error``.
    EXEMPT_EXTRA_KEYS = {
        RequestType.CHAT: frozenset({"include_reasoning"}),
    }

    def _post_process_chat_response(self, response: dict[str, Any], result: Any) -> Any:
        result = super()._post_process_chat_response(response, result)
        pricing = extract_nanogpt_pricing(response)
        if not pricing:
            return result
        usage = getattr(result, "usage", None)
        if usage is not None:
            if "input_tokens" in pricing:
                usage.input_tokens = pricing["input_tokens"]
            if "output_tokens" in pricing:
                usage.output_tokens = pricing["output_tokens"]
            usage.total_tokens = usage.input_tokens + usage.output_tokens
        for key, value in pricing.items():
            if key in ("input_tokens", "output_tokens"):
                continue
            result.provider_info[key] = value
        return result

    async def _native_completion(self, request: Any) -> Any:
        result = await super()._native_completion(request)
        body = result.provider_info.get("_raw_response_body")
        if isinstance(body, dict):
            result = self._post_process_chat_response(body, result)
        return result

    def _stream_transform_chunk(
        self, chunk: dict[str, Any], context: dict[str, Any]
    ) -> dict[str, Any] | None:
        # Records the reasoning-field preference per model and normalizes
        # ``reasoning`` -> ``reasoning_content`` before the client sees it.
        super()._stream_transform_chunk(chunk, context)

        pricing = extract_nanogpt_pricing(chunk)
        if pricing:
            if "usage" not in chunk or chunk["usage"] is None:
                chunk["usage"] = {}

            usage = chunk["usage"]
            if "input_tokens" in pricing:
                usage["prompt_tokens"] = pricing["input_tokens"]
            if "output_tokens" in pricing:
                usage["completion_tokens"] = pricing["output_tokens"]
            if "prompt_tokens" in usage and "completion_tokens" in usage:
                usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
            # Carry the full pricing envelope plus provider-specific sub-fields.
            for key, value in pricing.items():
                if key in ("input_tokens", "output_tokens"):
                    continue
                usage[key] = value

        return chunk


__all__ = ["NanoGPTAdapter"]
