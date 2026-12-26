"""Chat Completions base adapter — shared base for DeepSeek and openai-compatible."""

from collections.abc import AsyncIterator
from typing import Any

from llm_proxy.core.adapter import register_adapter
from llm_proxy.core.conversion import plan_conversion
from llm_proxy.core.reasoning_cache import (
    try_cache_reasoning_from_chat_completion_body,
    try_cache_reasoning_from_response,
)
from llm_proxy.core.request_type import RequestType
from llm_proxy.http.client import AsyncSession  # noqa: F401 — imported for test mocking
from llm_proxy.models import (
    ConversionTier,
    InternalImageEditRequest,
    InternalImageRequest,
    InternalImageResponse,
    InternalRequest,
    InternalResponse,
)
from llm_proxy.providers.base import BaseHttpProvider, extract_rate_limit_headers
from llm_proxy.providers.capabilities import (
    AudioCapabilityMixin,
    ChatCapabilityMixin,
    EmbeddingCapabilityMixin,
    ImageCapabilityMixin,
    RerankCapabilityMixin,
)
from llm_proxy.providers.reasoning import (
    REASONING_ECHO_MODEL_MARKERS,
    detect_reasoning_field_in_response_body,
    detect_reasoning_field_in_stream_chunk,
    ensure_reasoning_echo,
    normalize_reasoning_in_response_body,
    normalize_reasoning_in_stream_chunk,
)
from llm_proxy.serialization.context import BuildContext
from llm_proxy.serialization.openai.components.request_builder import OpenAIRequestBuilder
from llm_proxy.serialization.openai.components.response_parser import OpenAIResponseParser
from llm_proxy.serialization.providers import get_provider_serializer
from llm_proxy.serialization.usage.folds import fold_top_level_reasoning_tokens


@register_adapter("openai-compatible")
class OpenAICompatibleBase(
    ChatCapabilityMixin,
    EmbeddingCapabilityMixin,
    RerankCapabilityMixin,
    ImageCapabilityMixin,
    AudioCapabilityMixin,
    BaseHttpProvider,
):
    """Base adapter for Chat Completions API format providers.

    Registered as the generic ``openai-compatible`` provider type and used as the
    base for DeepSeekAdapter, OpenRouterAdapter, etc. Inherits the OpenAI-shaped
    wire format for every capability; the endpoint constants below select the
    default paths, and adapters override the ones their upstream does not serve.
    """

    _DEFAULT_PROVIDER_NAME = "openai-compatible"

    #: Branding for the admin provider catalog (GET /api/config/provider-types).
    DISPLAY_NAME_EN = "OpenAI Compatible"
    DISPLAY_NAME_ZH = "OpenAI 兼容"
    LOBE_ICON_ID = "openai"
    LOBE_ICON_VARIANT = "mono"

    DEFAULT_BASE_URL = "https://api.openai.com/v1"
    _REASONING_FIELD: str | None = None
    # Model-name markers that require DeepSeek-style reasoning echo on
    # tool-call turns (HTTP 400 otherwise). Adapters may override.
    REASONING_ECHO_MODEL_MARKERS: tuple[str, ...] = REASONING_ECHO_MODEL_MARKERS
    CHAT_ENDPOINT = "/chat/completions"
    EMBEDDINGS_ENDPOINT = "/embeddings"
    RERANK_ENDPOINT = "/rerank"
    IMAGES_ENDPOINT = "/images/generations"
    IMAGES_EDITS_ENDPOINT = "/images/edits"
    SPEECH_ENDPOINT = "/audio/speech"
    TRANSCRIPTION_ENDPOINT = "/audio/transcriptions"
    TRANSLATION_ENDPOINT = "/audio/translations"

    def _is_jina_rerank_upstream(self) -> bool:
        from urllib.parse import urlparse

        urls = [self._base_url or ""]
        rerank_override = (
            self._endpoint_base_urls.get("rerank") if self._endpoint_base_urls else None
        )
        if isinstance(rerank_override, str):
            urls.append(rerank_override)
        return any((urlparse(url).hostname or "").endswith("jina.ai") for url in urls if url)

    def _exempt_keys_for(
        self, request_type: RequestType, extra_keys: set[str] | None = None
    ) -> set[str]:
        keys = super()._exempt_keys_for(request_type, extra_keys)
        if request_type == RequestType.RERANK:
            if self._is_jina_rerank_upstream():
                keys |= {"max_doc_length", "return_embeddings"}
            elif getattr(self, "_adapter_type", None) != "openrouter":
                # Cohere-v1-compatible/generic rerank upstreams document these
                # ranking controls; the Cohere provider rejects them explicitly.
                keys |= {"rank_fields", "max_chunks_per_doc"}
        return keys

    def _get_serializer(self):
        cached = self.__dict__.get("_chat_serializer")
        if cached is not None:
            return cached
        from llm_proxy.core.exceptions import ConfigurationError

        try:
            serializer = get_provider_serializer(self._adapter_type)
        except ConfigurationError:
            # Most OpenAI-compatible adapters share the OpenRouter dialect
            # serializer; only providers with a dedicated serializer (NanoGPT,
            # Chutes, ...) hit their own registration by adapter type.
            serializer = get_provider_serializer("openrouter")
        self._chat_serializer = serializer
        return serializer

    def _build_chat_raw(self, request: InternalRequest, context: BuildContext) -> dict[str, Any]:
        return self._get_serializer().build_provider_request(request, context)

    def _build_request_body(self, request: InternalRequest) -> dict[str, Any]:
        outbound = self._build_outbound_body(request, request_type="chat")
        if outbound.json_body is None:
            raise ValueError("Expected JSON body for chat request")
        body = outbound.json_body
        builder = self._get_request_builder()
        body = builder.normalize_max_tokens_for_provider(body, self._adapter_type)
        preferred = self._reasoning_field_preference()
        model = body.get("model")
        body = builder.normalize_reasoning_for_request(body, self._base_url, preferred, model=model)
        body = self._enforce_reasoning_echo(body, request, preferred, model=model)
        return self._force_include_usage(body)

    @staticmethod
    def _force_include_usage(body: dict[str, Any]) -> dict[str, Any]:
        """Force ``stream_options.include_usage`` on streaming bodies (ADR-0008).

        The client must not be able to disable the terminal usage chunk: without it
        billing degrades to token estimation. Every tier's streaming body converges
        here, so the rule lives here. The nested ``stream_options`` dict is rebuilt
        rather than mutated because on the wire-reuse tier it is shared with the
        stashed raw protocol body (ADR-0005, ADR-0011).
        """
        if not body.get("stream"):
            return body
        stream_options = dict(body.get("stream_options") or {})
        stream_options["include_usage"] = True
        body["stream_options"] = stream_options
        return body

    def _enforce_reasoning_echo(
        self,
        body: dict[str, Any],
        request: InternalRequest,
        preferred: str | None,
        model: str | None = None,
    ) -> dict[str, Any]:
        """Apply the DeepSeek-style reasoning echo guarantee for this request.

        Runs after ``normalize_reasoning_for_request`` so the placeholder lands in
        the field the upstream model expects (``reasoning`` for OpenRouter/NanoGPT,
        ``reasoning_content`` otherwise).
        """
        if not self._requires_reasoning_echo(request):
            return body
        builder = self._get_request_builder()
        preferred_field = preferred or builder.get_reasoning_field_preference(
            self._base_url, model=model
        )
        field = "reasoning" if preferred_field == "reasoning" else "reasoning_content"
        return ensure_reasoning_echo(body, field, request)

    def _requires_reasoning_echo(self, request: InternalRequest) -> bool:
        """Whether this request's model needs the reasoning echo guarantee.

        Default: any model whose name contains a known marker (``deepseek``,
        ``kimi``). Adapters for platforms that always enforce the rule override
        this to return True.
        """
        model = (request.model or "").lower()
        return any(marker in model for marker in self.REASONING_ECHO_MODEL_MARKERS)

    def _reasoning_field_preference(self) -> str | None:
        """The provider's preferred assistant reasoning field name.

        ``None`` means "use the detected/cached preference, defaulting to
        ``reasoning_content``". Adapters for providers that always expect
        ``reasoning`` (OpenRouter, NanoGPT) override this.
        """
        return self._REASONING_FIELD

    def _get_request_builder(self) -> OpenAIRequestBuilder:
        """The request builder this adapter's serializer composes.

        One instance, owned by the serializer: it carries the per-model reasoning
        field preference cache (ADR-0013), so an adapter that built its own would
        record every learned convention into a throwaway.
        """
        return self._get_serializer().request_builder

    def _stream_body(self, request: InternalRequest) -> dict[str, Any]:
        return self._build_request_body(request)

    async def _prepare_chat_request(self, request: InternalRequest) -> None:
        """Async preprocessing shared by every chat-body build path.

        Inlines URL document sources for Chat Completions targets whose ``file``
        part accepts only base64 (OpenAI / ``openai-compatible``). The body builder
        is synchronous, so the download happens here, before the body is built.
        """
        from llm_proxy.serialization.openai.converter import chat_document_url_needs_download

        if not chat_document_url_needs_download(self._adapter_type):
            return

        from llm_proxy.serialization.openai.url_inline import inline_chat_document_urls

        client = await self._get_client()
        await inline_chat_document_urls(request, provider_type=self._adapter_type, client=client)

    def record_reasoning_field_preference(
        self,
        detected: str | None,
        *,
        model: str | None = None,
        response_model: Any = None,
    ) -> None:
        """Teach the request side which reasoning field the upstream model uses.

        Runs on the response side (streaming chunks, the wire-reuse body) before the
        unconditional ``reasoning`` -> ``reasoning_content`` rename hides the
        provider's original field name. The preference is cached per routed model;
        ``response_model`` covers aliasing when the upstream reports another id.
        """
        if detected is None:
            return
        builder = self._get_request_builder()
        builder.record_reasoning_field_preference(
            self._base_url,
            detected,
            model=model,
            response_model=response_model,
        )

    async def chat_completion(self, request: InternalRequest, **kwargs: Any) -> InternalResponse:
        url = self._resolve_endpoint_url("chat_completion", self.CHAT_ENDPOINT, model=request.model)
        headers = self._build_headers()
        await self._prepare_chat_request(request)
        body = self._build_request_body(request)

        response = await self._post_json_response_with_retry(url, headers, body)
        response_data = response.json()
        # Some upstreams answer 200 and carry the failure in the body (MiniMax's
        # ``base_resp``); the hook turns that into an error before parsing.
        self._check_upstream_body_error(response_data)
        plan = plan_conversion(self, request, context=self._build_chat_context(request))
        if plan.response_mode == ConversionTier.WIRE_REUSE:
            # Response wire-reuse: the upstream answered in the client's own
            # protocol, so the raw body rides verbatim. Load-bearing transforms
            # still run, mirroring the streaming path: the reasoning-field rename,
            # model aliasing and usage extraction (inside _build_passthrough_response).
            self.record_reasoning_field_preference(
                detect_reasoning_field_in_response_body(response_data),
                model=request.model,
                response_model=response_data.get("model"),
            )
            normalize_reasoning_in_response_body(response_data)
            result = self._build_passthrough_response(
                response_data, request, tier=ConversionTier.WIRE_REUSE
            )
            # Verbatim bodies never become parsed blocks, so write the reasoning
            # cache straight from the wire shape. Never fatal.
            try_cache_reasoning_from_chat_completion_body(response_data, tenant=request.tenant_id)
        else:
            result = self._parse_response(
                self._get_serializer(),
                response_data,
                model=request.model,
                request_id=request.request_id,
                request=request,
                base_url=self._base_url,
            )
            try_cache_reasoning_from_response(result, tenant=request.tenant_id)
        # Runs on both tiers: provider metadata extraction (e.g. OpenRouter
        # cost fields for billing) only needs the raw body + provider_info.
        result = self._post_process_chat_response(response_data, result)
        result.provider_info["_rate_limit_headers"] = extract_rate_limit_headers(
            getattr(response, "headers", None)
        )
        return result

    def _parse_passthrough_usage(
        self, body: dict[str, Any], request: InternalRequest
    ) -> tuple[Any, dict[str, Any]]:
        """Chat-shaped usage extraction for the wire-reuse response tier.

        Reuses the chat response parser's usage routine so billing matches the
        parsed tier by construction (DeepSeek cache-hit folding, web-search
        counts). The base default (``parse_usage_from_response``) is
        Responses-API-shaped and would read zeros from a Chat Completions usage
        object.
        """
        return OpenAIResponseParser.parse_usage(body), {}

    def _post_process_chat_response(
        self, response: dict[str, Any], result: InternalResponse
    ) -> InternalResponse:
        return result

    def _stream_transform_chunk(
        self, chunk: dict[str, Any], context: dict[str, Any]
    ) -> dict[str, Any] | None:
        self._check_upstream_body_error(chunk)
        self.record_reasoning_field_preference(
            detect_reasoning_field_in_stream_chunk(chunk),
            model=context.get("model"),
            response_model=chunk.get("model"),
        )
        chunk = normalize_reasoning_in_stream_chunk(chunk)
        usage = chunk.get("usage")
        if isinstance(usage, dict):
            # SGLang reports the count top-level; fold it into the OpenAI-dialect
            # block the client-visible chunk carries. Billing does not depend on
            # this fold (ADR-0025).
            chunk["usage"] = fold_top_level_reasoning_tokens(usage)
        return chunk

    async def stream_chat_completion(
        self,
        request: InternalRequest,
        cancel_token: Any | None = None,
        context: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[str | dict[str, Any]]:
        if context is None:
            context = {"model": request.model}
        else:
            context["model"] = request.model
        await self._prepare_chat_request(request)
        return await ChatCapabilityMixin.stream_chat_completion(
            self, request, cancel_token=cancel_token, context=context, **kwargs
        )

    #: Default of the ``native_passthrough`` provider-metadata switch. Adapters
    #: whose upstream deviates from the wire format set this to False, making
    #: ``native_passthrough: true`` an explicit opt-in.
    NATIVE_PASSTHROUGH_DEFAULT: bool = True

    def _native_passthrough_enabled(self) -> bool:
        """Kill switch for every native tier (request, response, stream)."""
        return bool(self._extra_config.get("native_passthrough", self.NATIVE_PASSTHROUGH_DEFAULT))

    def supports_native_streaming(self, protocol_name: str) -> bool:
        if protocol_name == "openai":
            # This adapter family speaks Chat Completions SSE natively, so the
            # openai client protocol can be served verbatim: frames are forwarded
            # untouched except the bookkeeping in
            # NativePassthroughHandler.handle_native_openai_chunk.
            return self._native_passthrough_enabled()
        return super().supports_native_streaming(protocol_name)

    def native_streaming_veto(self, request: InternalRequest) -> bool:
        # Reasoning-echo models (DeepSeek-style) stay on the converted path: the
        # streaming transformer's accumulation feeds the reasoning cache that
        # ``_enforce_reasoning_echo`` reads when building the next turn.
        #
        # The echo guarantee belongs to the body this family *rebuilds*, so a native
        # Anthropic Messages / Responses body is out of scope: it forwards the
        # client's own reasoning blocks and the native tier caches reasoning from
        # the terminal snapshot or accumulated frames. Vetoing those protocols too
        # would strand the request side on a native body that the converted stream
        # posts to the Chat Completions endpoint.
        if request.protocol_name != "openai":
            return super().native_streaming_veto(request)
        return self._requires_reasoning_echo(request) or super().native_streaming_veto(request)

    async def stream_chat_completion_native(
        self,
        request: InternalRequest,
        cancel_token=None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Stream Chat Completions SSE blocks verbatim from the upstream.

        The body is built by the regular converted-path builder, so provider request
        logic (reasoning normalization and echo) still applies; only the response
        side skips the per-chunk transformer round-trip (ADR-0017).
        """
        url = self._stream_url(request)
        await self._prepare_chat_request(request)
        body = self._stream_body(request)
        return self._with_retry_generator(
            lambda: self._stream_raw_sse(url, body, cancel_token),
            cancel_token=cancel_token,
        )

    async def image_generation(
        self, request: InternalImageRequest, **kwargs: Any
    ) -> InternalImageResponse:
        url = self._image_generation_url(model=request.model)
        headers = self._build_headers()
        outbound = self._build_outbound_body(request, request_type="image_generation")
        if outbound.json_body is None:
            raise ValueError("Expected JSON body for image generation request")
        response = await self._post_json_response_with_retry(url, headers, outbound.json_body)
        result = self.from_image_provider_format(response.json())
        result.provider_info["_rate_limit_headers"] = extract_rate_limit_headers(
            getattr(response, "headers", None)
        )
        return result

    async def image_edit(
        self, request: InternalImageEditRequest, **kwargs: Any
    ) -> InternalImageResponse:
        url = self._image_edit_url(model=request.model)
        headers = self._build_headers()
        outbound = self._build_outbound_body(request, request_type="image_edit")
        if outbound.form_data is not None:
            headers.pop("Content-Type", None)

            async def _make_form_request():
                client = await self._get_client()
                response = await client.post(
                    url,
                    headers=headers,
                    data=outbound.form_data,
                    files=outbound.files,
                )
                await self._check_response_status(response)
                return response

            response = await self._with_retry(_make_form_request)
        else:
            if outbound.json_body is None:
                raise ValueError("Expected JSON or multipart body for image edit request")
            response = await self._post_json_response_with_retry(url, headers, outbound.json_body)
        result = self.from_image_edit_provider_format(response.json())
        result.provider_info["_rate_limit_headers"] = extract_rate_limit_headers(
            getattr(response, "headers", None)
        )
        return result


__all__ = ["OpenAICompatibleBase"]
