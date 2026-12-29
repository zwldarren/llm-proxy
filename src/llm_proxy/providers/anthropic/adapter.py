"""Anthropic provider implementation using native HTTP calls."""

import time
from collections.abc import AsyncIterator
from typing import Any

import orjson

from llm_proxy.core.adapter import register_adapter
from llm_proxy.core.conversion import plan_conversion
from llm_proxy.core.exceptions import ProviderError
from llm_proxy.core.reasoning_admission import WireDialect
from llm_proxy.models import (
    ConversionTier,
    InternalRequest,
    InternalResponse,
    Usage,
)
from llm_proxy.models.provider import ProviderModelInfo
from llm_proxy.observability.logger import get_logger
from llm_proxy.providers.anthropic.client_headers import (
    get_client_headers,
    merge_client_headers,
)
from llm_proxy.providers.base import BaseHttpProvider, extract_rate_limit_headers
from llm_proxy.providers.capabilities import ChatCapabilityMixin
from llm_proxy.serialization.anthropic import (
    normalize_native_anthropic_body,
    parse_usage_and_provider_extras,
)
from llm_proxy.serialization.providers import get_provider_serializer
from llm_proxy.streaming.sse_parse import parse_sse_data_line

logger = get_logger(__name__)

_serializer = get_provider_serializer("anthropic")


#: Beta header that lets legacy extended thinking interleave between tool calls.
_INTERLEAVED_THINKING_BETA = "interleaved-thinking-2025-05-14"


def needs_interleaved_thinking_beta(body: dict[str, Any]) -> bool:
    """Whether this Messages body uses legacy ``thinking.type = enabled``.

    Adaptive thinking interleaves without the beta; the beta is accepted and
    ignored where it has no effect, so only the legacy enabled form needs it.
    """
    thinking = body.get("thinking")
    return isinstance(thinking, dict) and str(thinking.get("type", "")).lower() == "enabled"


def merge_anthropic_beta(headers: dict[str, str], beta: str) -> dict[str, str]:
    """Add ``beta`` to the ``anthropic-beta`` header list, deduplicated."""
    key = next((name for name in headers if name.lower() == "anthropic-beta"), "anthropic-beta")
    existing = headers.get(key) or ""
    values = [value.strip() for value in existing.split(",") if value.strip()]
    if beta.lower() not in {value.lower() for value in values}:
        values.append(beta)
    headers[key] = ",".join(values)
    return headers


@register_adapter("anthropic")
class AnthropicAdapter(ChatCapabilityMixin, BaseHttpProvider):
    _DEFAULT_PROVIDER_NAME = "anthropic"

    REASONING_WIRE = WireDialect.ANTHROPIC_MESSAGES

    #: Branding for the admin provider catalog (GET /api/config/provider-types).
    DISPLAY_NAME_EN = "Anthropic"
    DISPLAY_NAME_ZH = "Anthropic"
    LOBE_ICON_ID = "anthropic"
    LOBE_ICON_VARIANT = "color"

    DEFAULT_BASE_URL = "https://api.anthropic.com"
    CHAT_ENDPOINT = "/v1/messages"
    COUNT_TOKENS_ENDPOINT = "/v1/messages/count_tokens"

    EXTRA_HEADERS = {"anthropic-version": "2023-06-01"}
    AUTH_HEADER = "x-api-key"
    AUTH_PREFIX = ""

    def _build_headers(
        self,
        auth_header: str | None = None,
        auth_prefix: str | None = None,
    ) -> dict[str, str]:
        """Build upstream headers, merging captured Claude Code client headers.

        Client fingerprint headers captured by the anthropic protocol layer are
        forwarded (see ``merge_client_headers`` for precedence); auth headers
        always come from provider config.
        """
        headers = super()._build_headers(auth_header, auth_prefix)
        merge_client_headers(headers, get_client_headers())
        body = getattr(self, "_request_body_for_beta", None)
        if isinstance(body, dict) and needs_interleaved_thinking_beta(body):
            merge_anthropic_beta(headers, _INTERLEAVED_THINKING_BETA)
        return headers

    def _stream_raw_sse(self, url: str, body: dict[str, Any], cancel_token=None):
        """Build headers with the body in scope so the interleaved beta can ride."""
        self._request_body_for_beta = body
        try:
            return super()._stream_raw_sse(url, body, cancel_token)
        finally:
            self._request_body_for_beta = None

    def native_body_hook(self, body: dict[str, Any]) -> dict[str, Any]:
        """Structural message repairs (cc-switch parity) for native bodies."""
        return normalize_native_anthropic_body(body)

    def _stream_body(self, request: InternalRequest) -> dict[str, Any]:
        # Bodies arrive fully prepared: the passthrough seam handles native
        # bodies, rebuilt bodies pass through unchanged.
        outbound = self._build_outbound_body(request, request_type="chat")
        if outbound.json_body is None:
            raise ValueError("outbound.json_body must not be None for chat requests")
        return outbound.json_body

    async def chat_completion(self, request: InternalRequest, **_kwargs: Any) -> InternalResponse:
        url = self._stream_url(request)
        body = self._stream_body(request)
        self._request_body_for_beta = body
        try:
            headers = self._build_headers()
        finally:
            self._request_body_for_beta = None

        response = await self._post_json_response_with_retry(url, headers, body)
        raw = response.json()
        if plan_conversion(self, request).response_mode == ConversionTier.NATIVE_PASSTHROUGH:
            result = self._build_passthrough_response(raw, request)
            # Verbatim bodies never become blocks, so write the reasoning cache
            # straight from the wire shape (a later Kimi/DeepSeek turn restores it).
            from llm_proxy.core.reasoning_cache import try_cache_reasoning_from_anthropic_body

            try_cache_reasoning_from_anthropic_body(raw, tenant=request.tenant_id)
        else:
            result = self._parse_response(
                _serializer,
                raw,
                model=request.model,
                request_id=request.request_id,
                request=request,
            )
            from llm_proxy.core.reasoning_cache import try_cache_reasoning_from_response

            try_cache_reasoning_from_response(result, tenant=request.tenant_id)
        result.provider_info["_rate_limit_headers"] = extract_rate_limit_headers(
            getattr(response, "headers", None)
        )
        return result

    native_protocols = frozenset({"anthropic"})

    def _parse_passthrough_usage(
        self, body: dict[str, Any], request: InternalRequest
    ) -> tuple[Usage | None, dict[str, Any]]:
        """Anthropic usage parsing: cache-token folding + billing extras."""
        return parse_usage_and_provider_extras(body)

    def _native_stream_request(self, request: InternalRequest) -> tuple[str, dict[str, Any]]:
        """URL + body for the native Anthropic Messages stream."""
        url = self._stream_url(request)
        body = self._stream_body(request)
        body["stream"] = True
        return url, body

    async def count_tokens(self, body: dict[str, Any]) -> dict[str, Any]:
        """Forward a ``/v1/messages/count_tokens`` request to the upstream.

        Returns the raw upstream body (``{"input_tokens": N}``) so the protocol
        endpoint reports the provider's real tokenizer count, not an estimate.
        Callers duck-type on ``hasattr(adapter, "count_tokens")``.
        """
        # The count endpoint always rides the provider base URL: a custom
        # ``chat_completion`` endpoint_base_urls override points at the chat
        # path, so the count path must not be appended there.
        url = f"{self._base_url}{self.COUNT_TOKENS_ENDPOINT}"
        return await self._post_json_with_retry(url, self._build_headers(), body)

    async def stream_chat_completion_native(
        self,
        request: InternalRequest,
        cancel_token=None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        url, body = self._native_stream_request(request)
        return self._with_retry_generator(
            lambda: self._stream_raw_sse(url, body, cancel_token),
            cancel_token=cancel_token,
        )

    async def stream_chat_completion(
        self,
        request: InternalRequest,
        cancel_token=None,
        context: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[str | dict[str, Any]]:
        """Stream a chat completion, converting Anthropic SSE to OpenAI chunks.

        The adapter owns SSE framing; event-to-chunk conversion lives in
        ``AnthropicChunkConverter`` in the serialization layer.
        """
        response_id = request.request_id or f"msg_{int(time.time())}"
        model = request.model or ""

        converter = _serializer.get_chunk_converter(
            model=model, request_id=response_id, issuer=self.credential_issuer
        )
        url, body = self._native_stream_request(request)

        async def _stream_generator():
            try:
                async for frame in self._stream_raw_sse(url, body, cancel_token):
                    data_str = _extract_data_from_sse_frame(frame)
                    if data_str is None:
                        continue

                    try:
                        event = orjson.loads(data_str)
                    except orjson.JSONDecodeError:
                        continue

                    chunk = converter.convert_chunk(event)
                    if chunk is not None:
                        yield chunk

                    event_type = event.get("type", "")
                    if event_type == "message_stop":
                        yield "[DONE]"
                        return

                # No message_stop: flush pending stop_reason + usage as final chunks.
                for final_chunk in converter.finalize_chunks():
                    yield final_chunk
                yield "[DONE]"

            except ProviderError:
                raise
            except Exception as e:
                error = await self._handle_http_error(e)
                raise error from e

        return self._with_retry_generator(_stream_generator, cancel_token=cancel_token)

    def _parse_model(self, raw: dict[str, Any]) -> ProviderModelInfo:
        return ProviderModelInfo(
            id=raw.get("id", ""),
            name=raw.get("display_name", raw.get("id", "")),
            description=(f"Created: {raw.get('created_at')}" if raw.get("created_at") else None),
            owned_by=raw.get("owner"),
        )


def _extract_data_from_sse_frame(frame: str) -> str | None:
    """Join every ``data:`` line of an SSE frame (multi-line JSON payloads included)."""
    parts: list[str] = []
    for line in frame.splitlines():
        payload = parse_sse_data_line(line)
        if payload is not None:
            parts.append(payload)
    return "\n".join(parts) or None


__all__ = [
    "AnthropicAdapter",
    "merge_anthropic_beta",
    "needs_interleaved_thinking_beta",
]
