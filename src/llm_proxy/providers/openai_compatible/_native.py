"""Chat Completions base with optional native Anthropic/Responses passthrough.

Generalizes the DeepSeek adapter's passthrough pattern (ADR-0002) for upstreams
that expose native Anthropic Messages and/or OpenAI Responses endpoints alongside
Chat Completions. A concrete adapter declares its native endpoints as data:
``native_protocols`` (subset of ``{"anthropic", "openresponses"}``),
``ANTHROPIC_MESSAGES_URL`` / ``RESPONSES_URL`` (full default URLs, since native
endpoints often live on another root), or the ``*_PATH`` constants appended to
``_native_root_base_url()``; None on both the URL and the path means the protocol
is not natively supported. ``endpoint_base_urls`` overrides (keys
``anthropic_messages`` / ``responses``) always win over the class constants, and
``native_passthrough: false`` disables the tier. Chat Completions frames never
take it, so the reasoning-echo guarantee keeps applying.
"""

from collections.abc import AsyncIterator
from typing import Any

from llm_proxy.core.conversion import plan_conversion, prepare_native_body
from llm_proxy.models import ConversionTier, InternalRequest, InternalResponse, Usage
from llm_proxy.providers.anthropic.client_headers import (
    get_client_headers as get_anthropic_client_headers,
)
from llm_proxy.providers.anthropic.client_headers import (
    merge_client_headers as merge_anthropic_client_headers,
)
from llm_proxy.providers.base import extract_rate_limit_headers
from llm_proxy.providers.headers import merge_passthrough_headers
from llm_proxy.providers.openai.client_headers import (
    get_client_headers as get_openai_client_headers,
)
from llm_proxy.providers.openai_compatible._base import OpenAICompatibleBase
from llm_proxy.serialization.anthropic import (
    normalize_native_anthropic_body,
    parse_usage_and_provider_extras,
)
from llm_proxy.serialization.openai.serializer import parse_usage_from_response


class NativePassthroughChatBase(OpenAICompatibleBase):
    """OpenAI-compatible chat base + declared native Anthropic/Responses endpoints."""

    #: Full default URL of the native Anthropic Messages endpoint. None falls
    #: back to ``{native_root}{ANTHROPIC_MESSAGES_PATH}``.
    ANTHROPIC_MESSAGES_URL: str | None = None
    #: Anthropic path appended to ``_native_root_base_url()`` when the URL constant
    #: is None. None means the provider has no native Anthropic endpoint.
    ANTHROPIC_MESSAGES_PATH: str | None = None
    #: Full default URL of the native OpenAI Responses endpoint. None falls
    #: back to ``{native_root}{RESPONSES_PATH}``.
    RESPONSES_URL: str | None = None
    #: Responses path appended to ``_native_root_base_url()`` when the URL is None.
    RESPONSES_PATH = "/responses"

    #: Strip a trailing ``/v1`` off the chat base when deriving native endpoints.
    NATIVE_ROOT_STRIPS_V1: bool = False
    #: Keep Responses on the configured chat base even when the root strips ``/v1``.
    RESPONSES_ON_CHAT_BASE: bool = False

    #: Whether captured client fingerprint headers are merged into upstream
    #: requests. Adapters fronting a multi-provider router opt out.
    FORWARD_CLIENT_HEADERS: bool = True

    # ``_native_passthrough_enabled`` / ``NATIVE_PASSTHROUGH_DEFAULT`` live on
    # OpenAICompatibleBase (shared with the chat-completions native stream tier),
    # and both the request and the stream side honor the flag.

    def supports_native_request(
        self, protocol_name: str | None, request: InternalRequest | None = None
    ) -> bool:
        if not self._native_passthrough_enabled():
            return False
        return super().supports_native_request(protocol_name, request)

    def supports_native_streaming(self, protocol_name: str) -> bool:
        if not self._native_passthrough_enabled():
            return False
        return super().supports_native_streaming(protocol_name)

    def _parse_passthrough_usage(
        self, body: dict[str, Any], request: InternalRequest
    ) -> tuple[Usage | None, dict[str, Any]]:
        """Usage parsing per protocol: Anthropic cache folding, Responses, or chat."""
        if request.protocol_name == "anthropic":
            return parse_usage_and_provider_extras(body)
        if request.protocol_name == "openresponses":
            return parse_usage_from_response(body), {}
        # Chat Completions (response wire-reuse tier): defer to the chat parser
        # for billing parity with the fully parsed path.
        return super()._parse_passthrough_usage(body, request)

    def _chat_base_url(self) -> str:
        return self._base_url or self.DEFAULT_BASE_URL

    def _native_root_base_url(self) -> str:
        """Root that path-derived native endpoints hang off.

        Defaults to the configured Chat Completions base URL (xAI and MiniMax share
        that root for Responses). Adapters whose native endpoints live elsewhere set
        ``NATIVE_ROOT_STRIPS_V1`` or override this (Qwen strips two aliases).
        """
        base = self._chat_base_url()
        if self.NATIVE_ROOT_STRIPS_V1 and base.endswith("/v1"):
            return base[: -len("/v1")]
        return base

    def _anthropic_messages_url(self, model: str | None = None) -> str:
        if "anthropic_messages" in self._endpoint_base_urls:
            return self._resolve_endpoint_url("anthropic_messages", "", model=model)
        if self.ANTHROPIC_MESSAGES_URL:
            return self.ANTHROPIC_MESSAGES_URL
        if self.ANTHROPIC_MESSAGES_PATH is not None:
            return f"{self._native_root_base_url()}{self.ANTHROPIC_MESSAGES_PATH}"
        raise NotImplementedError(
            f"{self.provider_name} has no native Anthropic Messages endpoint configured"
        )

    def _responses_url(self, model: str | None = None) -> str:
        if "responses" in self._endpoint_base_urls:
            return self._resolve_endpoint_url("responses", "", model=model)
        if self.RESPONSES_URL:
            return self.RESPONSES_URL
        base = (
            self._chat_base_url() if self.RESPONSES_ON_CHAT_BASE else self._native_root_base_url()
        )
        return f"{base}{self.RESPONSES_PATH}"

    def _build_headers(
        self,
        auth_header: str | None = None,
        auth_prefix: str | None = None,
    ) -> dict[str, str]:
        """Build upstream headers, merging captured client fingerprint headers.

        On the native passthrough paths, headers captured by the protocol layers
        (Claude Code, Codex, ...) are forwarded per ``merge_client_headers``: existing
        keys win except ``anthropic-version``, and the ``claude-code-20250219`` beta
        marker is injected only for Claude Code clients. The Chat Completions
        translation path has captured nothing and merges nothing.

        Multi-provider routers set ``FORWARD_CLIENT_HEADERS = False``: the fingerprint
        identifies the client's original target, not the routed upstream.
        """
        headers = super()._build_headers(auth_header, auth_prefix)
        if self.FORWARD_CLIENT_HEADERS:
            merge_anthropic_client_headers(headers, get_anthropic_client_headers())
            merge_passthrough_headers(headers, get_openai_client_headers())
        return headers

    def native_body_hook(self, body: dict[str, Any]) -> dict[str, Any]:
        """Repair Anthropic-shaped native bodies; Responses-shaped ones pass untouched."""
        return normalize_native_anthropic_body(body)

    def _native_request_parts(
        self, request: InternalRequest, *, stream: bool
    ) -> tuple[str, dict[str, Any]]:
        """(url, body) for the native endpoint matching the client protocol.

        Single dispatch site for the pairing used by the non-streaming and streaming
        passthrough paths. Body preparation (copy, None-strip, routed model, stream
        flag, message repairs) is owned by the passthrough seam.
        """
        body = prepare_native_body(self, request, stream=stream)
        protocol = request.protocol_name
        if protocol == "anthropic":
            return (
                self._anthropic_messages_url(model=request.model),
                body,
            )
        if protocol == "openresponses":
            return (
                self._responses_url(model=request.model),
                body,
            )
        raise NotImplementedError(
            f"{self.provider_name} does not support native requests for '{protocol}'"
        )

    async def chat_completion(self, request: InternalRequest, **kwargs: Any) -> InternalResponse:
        # response_mode is NATIVE_PASSTHROUGH exactly when the request body goes
        # out verbatim (capability + veto + stash folded in by the seam).
        if plan_conversion(self, request).response_mode == ConversionTier.NATIVE_PASSTHROUGH:
            return await self._native_completion(request)
        return await super().chat_completion(request, **kwargs)

    async def _native_completion(self, request: InternalRequest) -> InternalResponse:
        """POST the raw body to the native endpoint and carry the response verbatim."""
        url, body = self._native_request_parts(request, stream=False)
        # Header customization (client fingerprint merge, Anthropic-style
        # ``x-api-key``) happens in ``_build_headers`` so ``_stream_raw_sse``, which
        # builds its own headers, stays consistent.
        response = await self._post_json_response_with_retry(url, self._build_headers(), body)
        raw_body = response.json()
        result = self._build_passthrough_response(raw_body, request)
        if isinstance(raw_body, dict):
            self._cache_native_reasoning(raw_body, request)
            result = self._post_process_chat_response(raw_body, result)
        result.provider_info["_rate_limit_headers"] = extract_rate_limit_headers(
            getattr(response, "headers", None)
        )
        return result

    @staticmethod
    def _cache_native_reasoning(raw_body: dict[str, Any], request: InternalRequest) -> None:
        """Write the reasoning cache from a verbatim native response body.

        Verbatim bodies never become internal blocks; cache the plaintext now so
        a later DeepSeek/Kimi turn can restore a tool turn's dropped reasoning.
        """
        from llm_proxy.core.reasoning_cache import (
            try_cache_reasoning_from_anthropic_body,
            try_cache_reasoning_from_responses_output,
        )

        if request.protocol_name == "anthropic":
            try_cache_reasoning_from_anthropic_body(raw_body, tenant=request.tenant_id)
        elif request.protocol_name == "openresponses":
            try_cache_reasoning_from_responses_output(
                raw_body.get("output"),
                raw_body.get("id", "") or "",
                logger_prefix="NativePassthrough",
                tenant=request.tenant_id,
            )

    async def stream_chat_completion_native(
        self,
        request: InternalRequest,
        cancel_token=None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Stream protocol-native SSE blocks verbatim from the native endpoint.

        Only called when ``plan_conversion`` (stream_mode) accepted the request.
        Chat Completions (openai) frames delegate to OpenAICompatibleBase;
        Anthropic/Responses frames use the declared native endpoints.
        """
        if request.protocol_name == "openai":
            return await super().stream_chat_completion_native(
                request, cancel_token=cancel_token, **kwargs
            )
        url, body = self._native_request_parts(request, stream=True)
        return self._with_retry_generator(
            lambda: self._stream_raw_sse(url, body, cancel_token),
            cancel_token=cancel_token,
        )


__all__ = ["NativePassthroughChatBase"]
