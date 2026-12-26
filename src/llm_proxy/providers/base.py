"""Base class for native provider implementations."""

from abc import ABC
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, ClassVar, TypeVar, cast

import orjson
from orjson import JSONDecodeError

from llm_proxy.config.types.provider import ProviderConfig
from llm_proxy.core.adapter import AdapterConfig, BaseAdapter
from llm_proxy.core.conversion import (
    plan_conversion,
    prepare_native_body,
    prepare_wire_reuse_body,
)
from llm_proxy.core.errors.utils import extract_retry_after
from llm_proxy.core.exceptions import ProviderError
from llm_proxy.core.reasoning_admission import (
    AdmissionProfile,
    ThinkingAdmission,
    WireDialect,
    profile_for,
    sanitize_conversation,
    sanitize_wire_body,
)
from llm_proxy.core.reasoning_credentials import stamp_credential_origins
from llm_proxy.core.request_type import RequestType
from llm_proxy.core.role_preferences import apply_role_override
from llm_proxy.core.utils import optional_int, quiet_aclose
from llm_proxy.http.client import AsyncSession
from llm_proxy.models import (
    ConversionTier,
    InternalResponse,
    Usage,
)
from llm_proxy.observability.logger import get_logger
from llm_proxy.providers.components import ErrorTranslator, HttpTransport, RetryPolicy
from llm_proxy.serialization.openai.serializer import parse_usage_from_response
from llm_proxy.serialization.providers.field_utils import INTERNAL_EXTRA_KEYS

if TYPE_CHECKING:
    from llm_proxy.models import (
        InternalRequest,
    )
    from llm_proxy.models.provider import ProviderModelInfo, ProviderModelPricing

logger = get_logger(__name__)

#: Module prefix of the capability mixins. ``__init_subclass__`` uses it to
#: detect misordered bases without importing the mixin classes (capabilities/*
#: already import this module — a reverse import would be circular).
_CAPABILITY_MODULE_PREFIX = "llm_proxy.providers.capabilities."


# Informational end-to-end response headers worth forwarding to the caller
# (upstream response headers pass through minus hop-by-hop headers).
_PASSTHROUGH_RESPONSE_HEADERS = frozenset(
    {
        "retry-after",
        "x-request-id",
        # Anthropic returns ``request-id`` (no x- prefix); Claude Code reads it
        # for diagnostics.
        "request-id",
        "openai-version",
        "openai-processing-ms",
        # OpenRouter returns the id of the generation it created for every
        # endpoint; ``GET /api/v1/generation?id=`` reconciles it against the
        # provider's own usage and cost record.
        "x-generation-id",
    }
)

#: OpenRouter response-cache headers (status/age/ttl/source id), reported on
#: responses served from its cache. Prefix-matched so a new cache header is
#: forwarded without another edit here.
_PASSTHROUGH_RESPONSE_HEADER_PREFIXES = (
    "x-ratelimit-",
    "ratelimit-",
    "anthropic-ratelimit-",
    "x-openrouter-cache-",
)


def extract_rate_limit_headers(headers) -> dict[str, str]:
    """Capture upstream rate-limit and informational headers for passthrough."""
    if not headers:
        return {}
    captured: dict[str, str] = {}
    for key, value in headers.items():
        lower = key.lower()
        if lower in _PASSTHROUGH_RESPONSE_HEADERS or lower.startswith(
            _PASSTHROUGH_RESPONSE_HEADER_PREFIXES
        ):
            captured[key] = value
    return captured


T = TypeVar("T")


def _admitted_request(adapter: BaseAdapter, request: Any) -> Any:
    """``request`` with its history limited to what the target dialect admits.

    Cheap enough to run per build (a shallow copy of the conversation) and it
    must not mutate the caller's request: the fallback chain sanitizes the same
    history again for the next provider.
    """
    wire = adapter.resolve_reasoning_wire(request)
    if wire is None:
        return request
    conversation = sanitize_conversation(
        request.conversation, adapter.target_admission(wire, request)
    )
    return replace(request, conversation=conversation)


@dataclass
class OutboundBody:
    """The final outbound body for a provider request.

    Exactly one of ``json_body`` or ``form_data`` is set, depending on the
    endpoint type; ``files`` holds multipart uploads when present.
    """

    json_body: dict[str, Any] | None = None
    form_data: dict[str, Any] | None = None
    files: Any = None

    def __post_init__(self) -> None:
        if (self.json_body is None) == (self.form_data is None):
            raise ValueError("Exactly one of json_body or form_data must be set")


# Stream timeouts: read_timeout resets on each data chunk (idle timeout)
STREAM_READ_TIMEOUT = 600.0  # 10 min idle


class BaseHttpProvider(BaseAdapter, ABC):
    """Base class for native provider implementations.

    Streaming uses the template method pattern via ``stream_chat_completion``
    with hooks: _stream_url, _stream_headers, _stream_body,
    _stream_filter_line, _stream_transform_chunk, _stream_finalize. Gemini,
    Ollama, NanoGPT and OpenAI Responses implement streaming themselves.
    """

    _DEFAULT_PROVIDER_NAME: str = ""
    DEFAULT_BASE_URL: str = ""

    _adapter_type: str = ""

    AUTH_HEADER: str = "Authorization"
    AUTH_PREFIX: str = "Bearer"
    EXTRA_HEADERS: dict[str, str] = {}

    _api_key: str | None = None

    #: Request fields this upstream documents as supported even though they arrive
    #: through ``InternalRequest.extra``, keyed by ``RequestType``. Declared keys stay
    #: exempt under the ``ignore`` and ``error`` unknown-fields policies; empty by
    #: default, and an adapter that documents nothing for a type omits the key.
    EXEMPT_EXTRA_KEYS: dict[RequestType, frozenset[str]] = {}

    #: Value used when the operator configured no global policy. An explicit
    #: ``server_params.unknown_fields_policy`` always wins; this defaults to
    #: ``passthrough`` (ADR-0063) so chat thinking keys and provider extensions pass
    #: through unless narrowed by policy.
    DEFAULT_UNKNOWN_FIELDS_POLICY: ClassVar[str] = "passthrough"
    #: Default policy for non-chat endpoints (System One, Decisions, Rerank,
    #: Embeddings, Images, Audio), which merge ``extra`` over multi-provider
    #: union schemas and isolate per-provider fields via ``EXEMPT_EXTRA_KEYS``.
    DEFAULT_NONCHAT_UNKNOWN_FIELDS_POLICY: ClassVar[str] = "ignore"
    #: Block-policy counterpart of :attr:`DEFAULT_UNKNOWN_FIELDS_POLICY`.
    DEFAULT_UNSUPPORTED_BLOCK_POLICY: ClassVar[str] = "drop"

    def __init__(self, config: AdapterConfig | None = None, **kwargs: Any):
        """Initialize shared transport, error translation, and retry policy.

        Adapters need no ``__init__`` boilerplate: with keyword construction
        (``config is None``), ``provider_name`` defaults to the adapter's
        declared ``_DEFAULT_PROVIDER_NAME`` and ``base_url`` to
        ``DEFAULT_BASE_URL``, both overridable via kwargs.
        """
        if config is None:
            kwargs.setdefault("provider_name", self._DEFAULT_PROVIDER_NAME)
            config = AdapterConfig.from_kwargs(**kwargs)

        provider_name = config.provider_name
        api_key = config.get_api_key() if isinstance(config, ProviderConfig) else config.api_key
        base_url = config.base_url
        connect_timeout = config.connect_timeout
        read_timeout = config.read_timeout
        max_retries = config.max_retries
        custom_headers = config.custom_headers
        http_client = config.http_client
        extra = config.extra

        # Preserve the class-level _provider_name (set by @register_adapter)
        # before the instance attribute overrides it: it is the adapter type
        # name used for serializer lookup.
        class_level_name = type(self)._provider_name
        if class_level_name:
            self._adapter_type = class_level_name
        elif self._DEFAULT_PROVIDER_NAME:
            self._adapter_type = self._DEFAULT_PROVIDER_NAME

        self._provider_name = provider_name
        self._api_key = api_key
        resolved_base_url = base_url or self.DEFAULT_BASE_URL
        if resolved_base_url:
            normalized_base_url = resolved_base_url.rstrip("/")
            # Tolerate provider configs that double-write /v1 ("{base}/v1"
            # combined with endpoint paths that already carry /v1).
            while normalized_base_url.endswith("/v1/v1"):
                normalized_base_url = normalized_base_url[: -len("/v1")]
            self._base_url = normalized_base_url
        else:
            self._base_url = None
        self._connect_timeout = connect_timeout
        self._read_timeout = read_timeout
        self._max_retries = max_retries
        self._custom_headers = custom_headers or {}
        self._endpoint_base_urls = extra.get("endpoint_base_urls", {})
        self._extra_config = extra
        # Informational/rate-limit headers from the most recent streaming
        # upstream response, for the API layer to forward once the
        # StreamingResponse exists.
        self._stream_response_headers: dict[str, str] = {}

        self._transport = HttpTransport(
            provider_name=self._provider_name,
            connect_timeout=connect_timeout,
            read_timeout=read_timeout,
            http_client=http_client,
            disable_http2=config.disable_http2,
            max_connections=config.max_connections,
            max_keepalive=config.max_keepalive,
        )
        self._error_translator = ErrorTranslator(
            provider_name=self._provider_name,
        )
        self._retry = RetryPolicy(
            max_retries=max_retries,
            provider_name=self._provider_name or "",
            error_translator=self._error_translator,
        )

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Fail fast when a capability mixin is placed after the base class.

        Adapter correctness depends on base-class order
        ``(*CapabilityMixins, BaseHttpProvider)``: a mixin placed after
        ``BaseHttpProvider`` is silently shadowed by ``BaseAdapter``'s
        ``NotImplementedError`` stubs.
        """
        super().__init_subclass__(**kwargs)
        mro = cls.__mro__
        provider_idx = mro.index(BaseHttpProvider)
        misplaced = [
            base.__name__
            for base in mro[provider_idx + 1 :]
            if base.__module__.startswith(_CAPABILITY_MODULE_PREFIX)
        ]
        if misplaced:
            raise TypeError(
                f"{cls.__name__}: capability mixins ({', '.join(misplaced)}) "
                "must precede BaseHttpProvider in the base-class list — "
                "otherwise BaseAdapter's NotImplementedError stubs shadow "
                "their implementations. "
                "Use class ...(ChatCapabilityMixin, ..., BaseHttpProvider)."
            )

    @property
    def provider_name(self) -> str:
        return self._provider_name or self._DEFAULT_PROVIDER_NAME

    @property
    def base_url(self) -> str | None:
        return self._base_url

    def _wrap_parse_error(self, exception: Exception, raw_response: Any) -> ProviderError:
        return ProviderError(
            message=f"Failed to parse provider response: {exception}",
            error_type="api_error",
            status_code=500,
            provider_name=self.provider_name,
            original_error={"raw_response": raw_response, "parse_error": str(exception)},
        )

    async def _get_client(self) -> AsyncSession:
        client = getattr(self, "_http_client", None)
        if client is not None:
            return client
        return await self._transport.get_client()

    async def close(self) -> None:
        await self._transport.close()

    def set_retry_recorder(self, recorder: Any) -> None:
        """Forward a retry-attempt recorder to this adapter's RetryPolicy."""
        self._retry.set_recorder(recorder)

    def _build_headers(
        self,
        auth_header: str | None = None,
        auth_prefix: str | None = None,
    ) -> dict[str, str]:
        if auth_header is None:
            auth_header = self.AUTH_HEADER
        if auth_prefix is None:
            auth_prefix = self.AUTH_PREFIX
        headers: dict[str, str] = {"Content-Type": "application/json"}
        headers.update(self.EXTRA_HEADERS)
        if self._custom_headers:
            headers.update(self._custom_headers)
        if self._api_key and auth_header:
            headers[auth_header] = f"{auth_prefix} {self._api_key}".strip()
        return headers

    async def _with_retry(
        self,
        operation: Callable[[], Awaitable[T]],
        retryable_errors: set[str] | None = None,
    ) -> T:
        return await self._retry.execute(operation, retryable_errors)

    def _with_retry_generator(
        self,
        generator_factory: Callable[[], AsyncIterator[T]],
        retryable_errors: set[str] | None = None,
        cancel_token=None,
    ) -> AsyncIterator[T]:
        return self._retry.execute_generator(
            generator_factory, retryable_errors=retryable_errors, cancel_token=cancel_token
        )

    async def _handle_http_error(self, error: Exception) -> ProviderError:
        return await self._error_translator.translate_error(error)

    async def _post_json(
        self, url: str, headers: dict[str, str], body: dict[str, Any]
    ) -> dict[str, Any]:
        client = await self._get_client()
        response = await client.post(url, headers=headers, json=body)
        await self._check_response_status(response)
        return response.json()

    async def _post_json_with_retry(
        self, url: str, headers: dict[str, str], body: dict[str, Any]
    ) -> dict[str, Any]:
        return await self._with_retry(lambda: self._post_json(url, headers, body))

    async def _post_response_with_retry(
        self,
        url: str,
        headers: dict[str, str],
        *,
        json_body: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        files: Any = None,
    ) -> Any:
        """POST and check status, retrying retryable failures on a fresh client.

        ``json_body`` selects JSON; otherwise ``data``/``files`` select multipart.
        """

        async def _make_request():
            client = await self._get_client()
            if json_body is not None:
                response = await client.post(url, headers=headers, json=json_body)
            else:
                response = await client.post(url, headers=headers, data=data, files=files)
            await self._check_response_status(response)
            return response

        return await self._with_retry(_make_request)

    async def _post_json_response_with_retry(
        self, url: str, headers: dict[str, str], body: dict[str, Any]
    ) -> Any:
        """Post JSON and return the raw HTTP response so callers can read headers."""
        return await self._post_response_with_retry(url, headers, json_body=body)

    async def _post_raw(self, url: str, headers: dict[str, str], body: dict[str, Any]) -> bytes:
        client = await self._get_client()
        response = await client.post(url, headers=headers, json=body)
        await self._check_response_status(response)
        content = response.content
        if content is None:
            raise ProviderError(
                message="Empty response body",
                error_type="api_error",
                status_code=response.status_code,
                provider_name=self.provider_name,
            )
        return content

    async def _post_raw_with_retry(
        self, url: str, headers: dict[str, str], body: dict[str, Any]
    ) -> bytes:
        return await self._with_retry(lambda: self._post_raw(url, headers, body))

    async def _raise_for_stream_status(self, response) -> None:
        if response.status_code is None or response.status_code < 400:
            return
        await response.aread()
        raw_text = response.text
        try:
            error_body = orjson.loads(raw_text)
        except JSONDecodeError:
            msg = (
                raw_text[:500]
                if raw_text
                else f"HTTP {response.status_code}: Empty error response body"
            )
            error_body = {"error": {"message": msg}}
        error = self._parse_error_response(response.status_code, error_body)
        # Preserve upstream Retry-After so the retry policy can honor it.
        retry_after = extract_retry_after(response.headers)
        if retry_after is not None:
            if error.original_error is None or not isinstance(error.original_error, dict):
                error.original_error = {}
            error.original_error["retry_after"] = retry_after
        raise error

    async def _iter_stream_lines(self, response, cancel_token=None) -> AsyncIterator[str]:
        lines = cast(AsyncIterator[bytes], response.iter_lines())
        try:
            async for line in lines:
                if cancel_token and cancel_token.is_set():
                    logger.debug(f"{self.provider_name} stream cancelled")
                    break
                # Yield blank lines too: SSE consumers need the block delimiter.
                yield line.decode("utf-8") if isinstance(line, bytes) else line
        finally:
            # Close the inner iterator explicitly instead of abandoning it to
            # asyncio's async-gen GC finalizer (see quiet_aclose).
            await quiet_aclose(lines)

    def _stash_stream_response_headers(self, response) -> None:
        # Stash upstream response headers (request-id, ratelimit-*, ...) so the
        # API layer can forward them once the StreamingResponse exists.
        self._stream_response_headers = extract_rate_limit_headers(
            getattr(response, "headers", None)
        )

    def pop_stream_response_headers(self) -> dict[str, str]:
        """Take, and clear, the headers captured when the stream started."""
        headers, self._stream_response_headers = self._stream_response_headers, {}
        return headers

    def _stream_raw_sse(
        self,
        url: str,
        body: dict[str, Any],
        cancel_token=None,
    ) -> AsyncIterator[str]:
        """Forward upstream SSE blocks verbatim (one complete block per yield).

        Reads ``response.iter_lines()`` directly to preserve the empty-line
        delimiter that terminates each SSE block (see llm_proxy.core.conversion).
        """
        headers = self._build_headers()
        stream_timeout = self._get_stream_timeout()

        async def _generator():
            client = await self._get_client()
            try:
                async with self._streaming_post(
                    client,
                    url,
                    headers=headers,
                    json=body,
                    timeout=stream_timeout,
                ) as response:
                    await self._raise_for_stream_status(response)
                    self._stash_stream_response_headers(response)

                    buf: list[str] = []
                    async for raw_line in response.iter_lines():
                        if cancel_token and cancel_token.is_set():
                            logger.debug(f"{self.provider_name} stream cancelled")
                            break
                        line_str = (
                            raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
                        )
                        for part in line_str.split("\n"):
                            if part == "":
                                if buf:
                                    yield "\n".join(buf) + "\n\n"
                                    buf = []
                            else:
                                buf.append(part)
                    if buf and not (cancel_token and cancel_token.is_set()):
                        yield "\n".join(buf) + "\n\n"

            except ProviderError:
                raise
            except Exception as e:
                error = await self._handle_http_error(e)
                raise error from e

        return _generator()

    def _parse_response(
        self,
        serializer,
        response: dict[str, Any],
        *,
        model: str,
        request_id: str | None = None,
        request: InternalRequest | None = None,
        **kwargs: Any,
    ) -> InternalResponse:
        # Stamp the response-side tier for observability (the mirror of
        # request.conversion_tier); the passthrough chokepoint stamps
        # NATIVE_PASSTHROUGH instead.
        if request is not None:
            request.response_tier = ConversionTier.FULL_CONVERSION
        try:
            result = serializer.parse_provider_response(response, model=model, **kwargs)
        except Exception as e:
            raise self._wrap_parse_error(e, response) from e
        if request_id:
            result.request_id = request_id
        # A credential this response carries was minted by this upstream: record
        # it so a later request can tell it from another vendor's (ADR-0072).
        stamp_credential_origins(result.output, self.credential_issuer)
        return result

    def _check_upstream_body_error(self, body: dict[str, Any]) -> None:
        """Raise when the upstream answered HTTP 200 with an in-body error.

        Some upstreams report failures in the body instead of the status line
        (MiniMax carries the error code in ``base_resp``). Called on the
        non-streaming body and on every converted stream chunk.
        """

    def _get_serializer(self):
        """Return the serializer for this provider.

        Keyed by ``_adapter_type`` (the @register_adapter name, e.g. "ollama"),
        not ``provider_name``, which may be a display label like "Ollama Cloud".
        """
        from llm_proxy.serialization.providers import get_provider_serializer

        return get_provider_serializer(self._adapter_type)

    def _build_chat_context(self, request: Any) -> Any:
        from llm_proxy.serialization.context import BuildContext

        serializer = self._get_serializer()
        supported = serializer.supported_content_blocks
        return BuildContext.from_request(
            request,
            base_url=self._base_url,
            provider_name=self.provider_name,
            provider_type=self._adapter_type,
            target_endpoint=self._target_endpoint(),
            unknown_fields_policy=self._resolve_field_policy(RequestType.CHAT),
            unsupported_block_policy=self._resolve_block_policy(),
            supported_content_blocks=supported,
            compatible_protocols=serializer.compatible_protocols,
            # Provider-metadata kill switch for the response-side WIRE_REUSE
            # tier (same pattern as the native_passthrough kill switch).
            response_passthrough=bool(self._extra_config.get("response_passthrough", True)),
            reasoning_object=self.REASONING_OBJECT,
        )

    # Defaults raise so the dispatch below fails loudly when an adapter reaches
    # an endpoint without the matching capability mixin. The mixins
    # (ChatCapabilityMixin etc.) provide the real implementations and must
    # precede this class in the adapter's base list (see __init_subclass__).

    def _build_chat_raw(self, request: Any, context: Any) -> dict[str, Any]:
        raise NotImplementedError(
            f"{type(self).__name__}: include ChatCapabilityMixin or override _build_chat_raw"
        )

    def _build_embedding_raw(self, request: Any) -> dict[str, Any]:
        raise NotImplementedError(
            f"{type(self).__name__}: include EmbeddingCapabilityMixin "
            "or override _build_embedding_raw"
        )

    def _build_rerank_raw(self, request: Any) -> dict[str, Any]:
        raise NotImplementedError(
            f"{type(self).__name__}: include RerankCapabilityMixin or override _build_rerank_raw"
        )

    def _build_systemone_raw(self, request: Any) -> dict[str, Any]:
        raise NotImplementedError(
            f"{type(self).__name__}: include SystemOneCapabilityMixin "
            "or override _build_systemone_raw"
        )

    def _build_decisions_raw(self, request: Any) -> dict[str, Any]:
        raise NotImplementedError(
            f"{type(self).__name__}: include DecisionsCapabilityMixin "
            "or override _build_decisions_raw"
        )

    def _build_speech_raw(self, request: Any) -> dict[str, Any]:
        raise NotImplementedError(
            f"{type(self).__name__}: include AudioCapabilityMixin or override _build_speech_raw"
        )

    def _build_image_raw(self, request: Any) -> dict[str, Any]:
        raise NotImplementedError(
            f"{type(self).__name__}: include ImageCapabilityMixin or override _build_image_raw"
        )

    def _build_image_edit_raw(self, request: Any) -> tuple[dict[str, Any], Any]:
        raise NotImplementedError(
            f"{type(self).__name__}: include ImageCapabilityMixin or override _build_image_edit_raw"
        )

    def _build_transcription_raw(
        self, request: Any, stream: bool = False
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        raise NotImplementedError(
            f"{type(self).__name__}: include AudioCapabilityMixin "
            "or override _build_transcription_raw"
        )

    def _build_translation_raw(self, request: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        raise NotImplementedError(
            f"{type(self).__name__}: include AudioCapabilityMixin "
            "or override _build_translation_raw"
        )

    def _build_outbound_body(
        self,
        request: Any,
        *,
        request_type: str,
        exempt_keys: set[str] | None = None,
        stream: bool = False,
    ) -> OutboundBody:
        """The single chokepoint: build raw body, merge extra, apply field policy.

        Chat passes ``merge_extra=False`` because chat serializers already merge
        ``request.extra``; every other branch merges here.
        """

        rt = RequestType(request_type)
        # Fields this upstream documents as supported must not be stripped just
        # because the client supplied them through ``extra`` (see EXEMPT_EXTRA_KEYS).
        exempt = self._exempt_keys_for(rt, exempt_keys)

        def _finalize(body: dict[str, Any], merge_extra: bool = True) -> dict[str, Any]:
            return self._finalize_body(
                body,
                request,
                exempt_keys=exempt,
                merge_extra=merge_extra,
                request_type=rt,
            )

        if rt == RequestType.CHAT:
            ctx = self._build_chat_context(request)
            chat_exempt = set(exempt)
            if self.REASONING_OBJECT:
                # The unified reasoning object is emitted deliberately by the
                # builder; the client's original ``reasoning`` dict rides
                # ``extra`` and would be removed as "unknown".
                chat_exempt.add("reasoning")

            def _finalize_chat(body: dict[str, Any], merge_extra: bool = False) -> dict[str, Any]:
                if ctx.role_override:
                    body = apply_role_override(body, ctx.role_override)
                return self._finalize_body(
                    body,
                    request,
                    exempt_keys=chat_exempt,
                    merge_extra=merge_extra,
                    request_type=RequestType.CHAT,
                )

            # Native passthrough forwards the stashed raw body verbatim: it
            # already carries parameter overrides and must not be filtered by
            # the field policy. Wire reuse gets a detached copy of the stash in
            # the seam, then the same field-policy treatment as a rebuilt body.
            plan = plan_conversion(self, request, context=ctx)
            if plan.request_tier == ConversionTier.NATIVE_PASSTHROUGH:
                return OutboundBody(json_body=prepare_native_body(self, request))
            if plan.request_tier == ConversionTier.WIRE_REUSE:
                return OutboundBody(
                    json_body=_finalize_chat(
                        sanitize_wire_body(
                            prepare_wire_reuse_body(request, ctx),
                            wire=WireDialect.OPENAI_CHAT,
                            admission=self.target_admission(WireDialect.OPENAI_CHAT, request),
                        )
                    )
                )
            admitted = _admitted_request(self, request)
            body = self._build_chat_raw(admitted, ctx)
            # The builder stamps the tier on the request it was handed; the
            # attempt's observability reads the caller's own request.
            request.conversion_tier = admitted.conversion_tier
            return OutboundBody(json_body=_finalize_chat(body))

        if rt == RequestType.EMBEDDING:
            return OutboundBody(json_body=_finalize(self._build_embedding_raw(request)))
        if rt == RequestType.RERANK:
            return OutboundBody(json_body=_finalize(self._build_rerank_raw(request)))
        if rt == RequestType.SYSTEMONE:
            return OutboundBody(json_body=_finalize(self._build_systemone_raw(request)))
        if rt == RequestType.DECISIONS:
            return OutboundBody(json_body=_finalize(self._build_decisions_raw(request)))
        if rt == RequestType.SPEECH:
            return OutboundBody(json_body=_finalize(self._build_speech_raw(request)))
        if rt == RequestType.IMAGE_GENERATION:
            return OutboundBody(json_body=_finalize(self._build_image_raw(request)))
        if rt == RequestType.IMAGE_EDIT:
            body, files = self._build_image_edit_raw(request)
            finalized = _finalize(body)
            if files:
                return OutboundBody(form_data=finalized, files=files)
            return OutboundBody(json_body=finalized)
        if rt == RequestType.TRANSCRIPTION:
            data, files = self._build_transcription_raw(request, stream=stream)
            return OutboundBody(form_data=_finalize(data), files=files)
        if rt == RequestType.TRANSLATION:
            data, files = self._build_translation_raw(request)
            return OutboundBody(form_data=_finalize(data), files=files)

        raise ValueError(f"Unsupported request_type for outbound body: {request_type}")

    def _build_passthrough_response(
        self,
        body: Any,
        request: InternalRequest,
        *,
        tier: ConversionTier = ConversionTier.NATIVE_PASSTHROUGH,
    ) -> InternalResponse:
        """Build a minimal InternalResponse carrying the raw upstream body.

        The body is stashed in ``provider_info["_raw_response_body"]`` so the
        protocol formatter emits it verbatim; only usage is extracted, content
        blocks are never parsed. The body's ``model`` is rewritten to
        ``user_facing_model`` so the passthrough echoes the same alias as the
        parsed and streaming paths, even when the upstream omits the field.
        """
        usage = None
        extras: dict[str, Any] = {}
        response_id = ""
        request.response_tier = tier
        if isinstance(body, dict):
            response_id = body.get("id", "")
            usage, extras = self._parse_passthrough_usage(body, request)
            if request.user_facing_model:
                body["model"] = request.user_facing_model
        return InternalResponse(
            id=response_id,
            model=request.model,
            output=[],
            usage=usage,
            provider_info={"provider": self.provider_name, "_raw_response_body": body, **extras},
        )

    def _parse_passthrough_usage(
        self, body: dict[str, Any], request: InternalRequest
    ) -> tuple[Usage | None, dict[str, Any]]:
        """Extract usage and billing extras from a raw passthrough body.

        Default: OpenAI-style usage parsing. Anthropic-family providers override
        to add cache-token folding and billing extras.
        """
        return parse_usage_from_response(body), {}

    def reasoning_profile(self, wire: WireDialect) -> AdmissionProfile:
        """Apply the operator's ``reasoning_admission`` override, if any.

        The table keys on the provider type, which is right for the vendor's own
        endpoint. An operator pointing a vendor type at a different implementation
        (an ``anthropic`` provider against a third-party Anthropic-compatible
        endpoint, say) states the stricter or more tolerant rule in provider
        metadata instead of relying on the vendor default.
        """
        profile = profile_for(self.credential_issuer, wire)
        override = self._extra_config.get("reasoning_admission")
        if override == "strict" and profile.thinking is ThinkingAdmission.REQUIRE_TEXT:
            return replace(profile, thinking=ThinkingAdmission.NATIVE_ONLY, accepts_redacted=True)
        if override == "tolerant" and profile.thinking is ThinkingAdmission.NATIVE_ONLY:
            return replace(profile, thinking=ThinkingAdmission.REQUIRE_TEXT, accepts_redacted=False)
        return profile

    def _resolve_field_policy(self, request_type: RequestType | None = None) -> str:
        """Resolve the effective unknown-fields policy for this adapter.

        An explicitly configured ``server_params.unknown_fields_policy`` always
        wins; otherwise chat uses :attr:`DEFAULT_UNKNOWN_FIELDS_POLICY` and
        non-chat union-schema endpoints use
        :attr:`DEFAULT_NONCHAT_UNKNOWN_FIELDS_POLICY`.
        """
        value = self._extra_config.get("unknown_fields_policy")
        if value in ("ignore", "passthrough", "error"):
            return value
        if request_type is not None and request_type != RequestType.CHAT:
            return self.DEFAULT_NONCHAT_UNKNOWN_FIELDS_POLICY
        return self.DEFAULT_UNKNOWN_FIELDS_POLICY

    def _resolve_block_policy(self) -> str:
        value = self._extra_config.get("unsupported_block_policy")
        if value in ("drop", "degrade", "error"):
            return value
        return self.DEFAULT_UNSUPPORTED_BLOCK_POLICY

    def _merge_extra(self, body: dict[str, Any], extra: dict[str, Any] | None) -> dict[str, Any]:
        if not extra:
            return body
        for k, v in extra.items():
            if v is not None:
                body[k] = v
        return body

    def _apply_field_policy(
        self,
        body: dict[str, Any],
        extra: dict[str, Any] | None,
        exempt_keys: set[str] | None = None,
        *,
        request_type: RequestType | None = None,
    ) -> dict[str, Any]:
        if not extra:
            return body
        policy = self._resolve_field_policy(request_type)
        relevant = {k: v for k, v in extra.items() if k not in (exempt_keys or set())}
        if not relevant:
            return body
        match policy:
            case "passthrough":
                return body
            case "ignore":
                return {k: v for k, v in body.items() if k not in relevant}
            case "error":
                raise ProviderError(
                    message=(
                        f"Provider '{self.provider_name}' received unknown request "
                        f"fields that are not supported: "
                        f"{', '.join(sorted(relevant.keys()))}. "
                        "Remove these fields or set unknown_fields_policy to "
                        "'ignore' or 'passthrough'."
                    ),
                    error_type="invalid_request_error",
                    provider_name=self.provider_name,
                )
            case _:
                logger.warning(
                    f"Unrecognized unknown_fields_policy '{policy}' for provider "
                    f"'{self.provider_name}'; defaulting to passthrough. Valid values: "
                    f"ignore, passthrough, error."
                )
                return body

    def _exempt_keys_for(
        self, request_type: RequestType, extra_keys: set[str] | None = None
    ) -> set[str]:
        """Return the keys exempt from the unknown-fields policy for *request_type*.

        The outbound chokepoint applies this automatically; adapters that build
        their own body and call ``_finalize_body`` directly must go through the
        same lookup or their endpoint exemptions silently stop applying.
        """
        return set(extra_keys or ()) | set(self.EXEMPT_EXTRA_KEYS.get(request_type, ()))

    def _finalize_body(
        self,
        body: dict[str, Any],
        request: Any,
        *,
        exempt_keys: set[str] | None = None,
        merge_extra: bool = True,
        request_type: RequestType | None = None,
    ) -> dict[str, Any]:
        extra = getattr(request, "extra", None) or {}
        internal_keys = INTERNAL_EXTRA_KEYS.intersection(extra)
        if internal_keys:
            # Proxy-internal translation markers (see INTERNAL_EXTRA_KEYS) ride
            # ``request.extra`` to the serializer that consumes them; they are
            # never provider fields, so drop them from the body and from the
            # policy's view of extra. "passthrough" would forward the marker
            # verbatim and "error" would reject a field the client never sent.
            body = {k: v for k, v in body.items() if k not in internal_keys}
            extra = {k: v for k, v in extra.items() if k not in internal_keys}
        if merge_extra:
            body = self._merge_extra(body, extra)
        # Exempt keys injected by parameter overrides so they are not silently
        # stripped (or rejected) by unknown_fields_policy. getattr is deliberate:
        # request is Any-typed here and non-chat models do not declare the field.
        override_keys = getattr(request, "_override_injected_keys", None)
        if override_keys:
            exempt_keys = (exempt_keys or set()) | override_keys
        return self._apply_field_policy(
            body, extra, exempt_keys=exempt_keys, request_type=request_type
        )

    def _parse_error_response(self, status_code: int, error_body: dict[str, Any]) -> ProviderError:
        """Parse provider error response body. Override for provider-specific formats."""
        return self._error_translator.parse_error_response(status_code, error_body)

    async def _check_response_status(self, response) -> None:
        await self._transport.check_response_status(
            response, self.provider_name, self._parse_error_response
        )

    @asynccontextmanager
    async def _streaming_post(
        self,
        client: AsyncSession,
        url: str,
        *,
        headers: dict[str, str],
        json: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        files: Any = None,
        timeout: tuple[float, float],
    ) -> AsyncGenerator[Any]:
        async with self._transport.streaming_post(
            client,
            url,
            headers=headers,
            json=json,
            data=data,
            files=files,
            timeout=timeout,
        ) as response:
            yield response

    def _get_stream_timeout(self) -> tuple[float, float]:
        return (self._connect_timeout, STREAM_READ_TIMEOUT)

    _models_endpoint: str = "/models"
    _models_data_key: str = "data"
    # Page size for providers whose list endpoint is paginated (e.g. Gemini's
    # ListModels caps a page at 50 by default); None sends no pageSize param.
    _models_page_size: int | None = None

    def _models_url(self) -> str:
        return f"{self._base_url}{self._models_endpoint}"

    def _models_headers(self) -> dict[str, str]:
        return self._build_headers()

    def _models_params(self) -> dict[str, Any]:
        """Extra query parameters for the model-list request.

        Empty where ``/models`` returns the whole catalog; overridden where the
        upstream filters by default (OpenRouter's ``output_modalities``).
        """
        return {}

    def _parse_model(self, raw: dict[str, Any]) -> ProviderModelInfo:
        from llm_proxy.models.provider import ProviderModelArchitecture, ProviderModelInfo

        model_id = raw.get("id", "")
        architecture = raw.get("architecture")
        return ProviderModelInfo(
            id=model_id,
            # Providers that do not name their models (vLLM, SGLang) fall back
            # to the ID; those that do (OpenRouter) get a readable label.
            name=raw.get("name") or model_id,
            description=raw.get("description"),
            owned_by=raw.get("owned_by"),
            context_length=optional_int(raw.get("context_length")),
            architecture=(
                ProviderModelArchitecture(
                    input_modalities=_as_str_list(architecture.get("input_modalities")),
                    output_modalities=_as_str_list(architecture.get("output_modalities")),
                )
                if isinstance(architecture, dict)
                else None
            ),
            supported_parameters=_as_str_list(raw.get("supported_parameters")),
            pricing=_parse_model_pricing(raw.get("pricing")),
        )

    async def list_models(self, client: AsyncSession | None = None) -> list[ProviderModelInfo]:
        from llm_proxy.http.client import fetch_json

        http_client = client or await self._get_client()
        url = self._models_url()
        headers = self._models_headers()

        models: list[dict[str, Any]] = []
        page_token: str | None = None
        while True:
            params: dict[str, Any] = self._models_params()
            if self._models_page_size is not None:
                params["pageSize"] = self._models_page_size
            if page_token:
                params["pageToken"] = page_token
            data = await fetch_json(http_client, url, headers=headers, params=params)
            models.extend(data.get(self._models_data_key, []))
            page_token = data.get("nextPageToken")
            if not page_token:
                break

        return sorted(
            [self._parse_model(m) for m in models],
            key=lambda m: m.id,
        )

    CHAT_ENDPOINT: str = ""

    def _endpoint_base(self, endpoint_type: str) -> str | None:
        """The base URL an endpoint's ``default_path`` is appended to.

        Every endpoint hangs off the configured base URL unless an adapter
        says otherwise: the OpenCode v2 lanes serve Chat Completions from a
        dialect segment (``/openai/v1``) rather than from the lane root.
        """
        return self._base_url

    def _resolve_endpoint_url(
        self, endpoint_type: str, default_path: str, model: str | None = None
    ) -> str:
        """Resolve a provider endpoint URL, preferring an explicit override.

        ``default_path`` is appended to :meth:`_endpoint_base`. An
        ``endpoint_base_urls`` override wins and is used as-is, which is how an
        endpoint on another host or outside the base URL's versioned prefix is
        configured.
        """
        if self._endpoint_base_urls and endpoint_type in self._endpoint_base_urls:
            url = self._endpoint_base_urls[endpoint_type].rstrip("/")
        else:
            url = f"{self._endpoint_base(endpoint_type)}{default_path}"
        if model and "{model}" in url:
            url = url.replace("{model}", model)
        return url


def _as_str_list(value: Any) -> list[str]:
    """Coerce an upstream string-array field, dropping anything else."""
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


def _parse_model_pricing(raw: Any) -> ProviderModelPricing | None:
    """Build a ``ProviderModelPricing`` from an upstream pricing block.

    Upstream sends USD amounts as strings (``"0.000003"``). A non-numeric value
    is left null; sentinels such as ``"-1"`` (dynamic pricing) pass through,
    since only the catalog knows how to read them.
    """
    from llm_proxy.models.provider import ProviderModelPricing

    if not isinstance(raw, dict):
        return None

    def _amount(key: str) -> float | None:
        try:
            return float(raw[key])
        except KeyError, TypeError, ValueError:
            return None

    return ProviderModelPricing(
        prompt=_amount("prompt"),
        completion=_amount("completion"),
        request=_amount("request"),
    )


__all__ = [
    "BaseHttpProvider",
    "STREAM_READ_TIMEOUT",
]
