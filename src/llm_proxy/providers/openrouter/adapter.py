"""OpenRouter provider adapter.

OpenRouter's OpenAI-compatible API routes to 100+ models: ids are
``provider/model``, thinking models use a ``reasoning`` field in both directions
(not ``reasoning_content``), app attribution rides ``HTTP-Referer``/
``X-OpenRouter-Title``, and SSE comments (``: OPENROUTER PROCESSING``) appear
during streaming.
"""

import base64
from collections.abc import AsyncIterator
from typing import Any

from llm_proxy.core.adapter import register_adapter
from llm_proxy.core.exceptions import ProviderError, ValidationError
from llm_proxy.core.request_type import RequestType
from llm_proxy.models import InternalRequest, InternalResponse, InternalSystemOneRequest
from llm_proxy.observability.logger import get_logger
from llm_proxy.providers.anthropic.client_headers import (
    get_client_headers as get_anthropic_client_headers,
)
from llm_proxy.providers.base import extract_rate_limit_headers
from llm_proxy.providers.capabilities import (
    DecisionsOverSystemOneMixin,
    SystemOneCapabilityMixin,
)
from llm_proxy.providers.capabilities.host import SystemOneSelf
from llm_proxy.providers.headers import merge_passthrough_headers
from llm_proxy.providers.openai.client_headers import get_openrouter_client_headers
from llm_proxy.providers.openai_compatible._native import NativePassthroughChatBase
from llm_proxy.providers.openrouter.batch import OpenRouterBatchMixin
from llm_proxy.serialization.providers.field_utils import reported_echo_cost
from llm_proxy.streaming.sse_parse import iter_sse_data_events, parse_sse_data_line

logger = get_logger(__name__)

#: Default app-attribution values, applied when the operator configured none. Requests
#: through the proxy are then credited to the LLM Proxy project; the
#: ``app_attribution`` config field or ``HTTP-Referer``/``X-OpenRouter-Title`` in
#: ``custom_headers`` override them.
DEFAULT_ATTRIBUTION_URL = "https://github.com/zwldarren/llm-proxy"
DEFAULT_ATTRIBUTION_TITLE = "LLM Proxy"


@register_adapter("openrouter")
class OpenRouterAdapter(
    OpenRouterBatchMixin,
    DecisionsOverSystemOneMixin,
    SystemOneCapabilityMixin,
    NativePassthroughChatBase,
):
    """OpenRouter adapter: native Responses/Messages passthrough plus the unified
    ``reasoning`` request object, per-request control-header forwarding and app
    attribution.
    """

    _DEFAULT_PROVIDER_NAME = "openrouter"

    #: Branding for the admin provider catalog (GET /api/config/provider-types).
    DISPLAY_NAME_EN = "OpenRouter"
    DISPLAY_NAME_ZH = "OpenRouter"
    LOBE_ICON_ID = "openrouter"
    LOBE_ICON_VARIANT = "mono"

    DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
    _REASONING_FIELD = "reasoning"
    # OpenRouter's dedicated Image API is at /images (not /images/generations).
    IMAGES_ENDPOINT = "/images"
    RERANK_ENDPOINT = "/rerank"
    #: OpenRouter carries images in the System One envelope as ``image_url`` parts
    #: inside ``state``, the same shape its Chat Completions route uses. Its
    #: remote-image rule applies: a URL must be a base64 data URL, since OpenRouter
    #: does not fetch hosted ones, which is why the bridge inlines them first.
    SYSTEMONE_IMAGE_CHANNEL = "state_parts"
    # OpenRouter's adapters read image parts only in the top-level state array,
    # except TypeSafe and Microsoft-Decision-1.1; sharing a question's own image
    # keeps bridged requests valid across every capable endpoint.
    SYSTEMONE_QUESTION_IMAGES_SHARED = True

    #: OpenRouter exposes native Responses and Anthropic Messages endpoints, so those
    # clients are forwarded verbatim and keep reasoning mode/context, provider
    # routing, plugins, transforms and usage accounting that the Chat Completions
    # translation drops (ADR-0002); Anthropic clients would otherwise pay a double
    # translation on every request.
    native_protocols = frozenset({"anthropic", "openresponses"})
    RESPONSES_PATH = "/responses"
    ANTHROPIC_MESSAGES_PATH = "/messages"

    # The Chat Completions wire accepts the unified ``reasoning`` object (``effort``
    # plus the Responses-only ``mode``/``context``/``summary``) instead of a bare
    # ``reasoning_effort``.
    REASONING_OBJECT = True

    # A router fans out to many upstreams, so the client's Codex/Claude Code
    # fingerprint headers describe its original target, not the routed upstream.
    FORWARD_CLIENT_HEADERS = False

    #: ``X-OpenRouter-Title`` is current; ``X-Title`` is kept for compatibility.
    _ATTRIBUTION_TITLE_HEADERS = ("X-OpenRouter-Title", "X-Title")

    #: Attribution headers a client must never control: they come from the operator's
    #: ``app_attribution``/``custom_headers`` only, so a client cannot spoof the app
    #: credited on OpenRouter.
    _ATTRIBUTION_CONTROL_HEADERS = frozenset(
        {
            "x-openrouter-title",
            "x-title",
            "x-openrouter-categories",
            "x-openrouter-app-visibility",
        }
    )

    #: Protocol-level Anthropic headers forwarded from an Anthropic-protocol client:
    #: both describe the request, unlike the app fingerprints captured alongside
    #: them, which describe the client's original target and stay behind for a router.
    _ANTHROPIC_PROTOCOL_HEADERS = frozenset({"anthropic-version", "anthropic-beta"})

    #: OpenRouter request fields documented on each endpoint but absent from the OpenAI
    #: schema. Declaring them keeps a client's routing, fallback, plugin, caching and
    #: accounting options intact under ``unknown_fields_policy: ignore``/``error``.
    EXEMPT_EXTRA_KEYS = {
        RequestType.CHAT: frozenset(
            {
                # Provider routing and model fallbacks; ``route`` is deprecated upstream
                # in favour of providers.sort.partition.
                "provider",
                "models",
                "route",
                # Request/response extensions. ``transforms`` (middle-out), ``usage``
                # (include) and ``include_reasoning`` are legacy, replaced by the
                # context-compression plugin, stream_options.include_usage and
                # reasoning.exclude; kept so clients still sending them are not stripped.
                "plugins",
                "transforms",
                "usage",
                "session_id",
                "trace",
                "preset",
                "include_reasoning",
                "structured_outputs",
                # Prompt caching: a top-level breakpoint covers the last cacheable
                # block. Per-block markers ride inside message content, which the
                # wire-reuse tier forwards verbatim; only a rebuilt body drops them.
                "cache_control",
                # Sampling parameters OpenRouter documents but OpenAI's schema lacks.
                "min_p",
                "top_k",
                "top_a",
                "repetition_penalty",
            }
        ),
        # /api/v1/embeddings documents input_type, session_id, trace, provider and user.
        RequestType.EMBEDDING: frozenset({"input_type", "session_id", "trace", "provider", "user"}),
        # /api/v1/rerank documents the routing block plus session/trace/user.
        RequestType.RERANK: frozenset({"provider", "session_id", "trace", "user"}),
        # /api/v1/images documents the normalized resolution/aspect_ratio knobs, seed,
        # reference images and the routing block.
        RequestType.IMAGE_GENERATION: frozenset(
            {"resolution", "aspect_ratio", "seed", "input_references", "provider"}
        ),
        # /api/v1/audio/speech takes voice-cloning references and provider options.
        RequestType.SPEECH: frozenset({"input_references", "provider"}),
        # /api/v1/audio/transcriptions takes provider options; routing preferences
        # (order/only/ignore) are explicitly not applied upstream.
        RequestType.TRANSCRIPTION: frozenset({"provider"}),
        # /api/v1/decisions documents the routing block plus session/trace/user; its
        # envelope is the same state/questions map as /systemone.
        RequestType.SYSTEMONE: frozenset({"provider", "session_id", "trace", "user", "assets"}),
    }

    def _models_params(self) -> dict[str, Any]:
        """List every modality, not just text.

        ``/api/v1/models`` defaults to ``output_modalities=text``, which hides the
        image, video, audio and embedding models this adapter can also serve.
        """
        return {"output_modalities": "all"}

    def _systemone_decisions_url(self: SystemOneSelf, request: InternalSystemOneRequest) -> str:
        """Serve ``/v1/decisions`` on OpenRouter's graduated Decisions route.

        OpenRouter serves the System One envelope on ``/api/v1/decisions`` (the
        former alpha route remains reachable through the ``decisions`` key of
        ``endpoint_base_urls``, which leaves the ``systemone`` override free).
        """
        return self._resolve_endpoint_url("decisions", "/decisions", model=request.model)

    def _build_headers(
        self,
        auth_header: str | None = None,
        auth_prefix: str | None = None,
    ) -> dict[str, str]:
        """Build upstream headers: provider headers + client opt-ins + attribution.

        Order matters. ``super()`` applies ``EXTRA_HEADERS`` and the operator's
        ``custom_headers`` first, the client's forwarded OpenRouter control headers
        next, the attribution defaults last; both merges are non-destructive, so an
        operator-supplied value always wins. Attribution headers are filtered out of
        the client set, so a client cannot spoof the app identity.
        """
        headers = super()._build_headers(auth_header, auth_prefix)
        client_headers = {
            key: value
            for key, value in get_openrouter_client_headers().items()
            if key.lower() not in self._ATTRIBUTION_CONTROL_HEADERS
        }
        client_headers.update(
            {
                key: value
                for key, value in get_anthropic_client_headers().items()
                if key.lower() in self._ANTHROPIC_PROTOCOL_HEADERS
            }
        )
        merge_passthrough_headers(headers, client_headers)
        self._apply_attribution_headers(headers)
        return headers

    def _apply_attribution_headers(self, headers: dict[str, str]) -> None:
        """Fill in app-attribution headers for any the operator has not set."""
        attribution = self._extra_config.get("app_attribution") or {}
        if not isinstance(attribution, dict):
            attribution = {}

        existing = {key.lower() for key in headers}

        referer = attribution.get("url") or DEFAULT_ATTRIBUTION_URL
        if referer and "http-referer" not in existing:
            headers["HTTP-Referer"] = referer

        title = attribution.get("title") or DEFAULT_ATTRIBUTION_TITLE
        if title and not any(h.lower() in existing for h in self._ATTRIBUTION_TITLE_HEADERS):
            headers["X-OpenRouter-Title"] = title

        categories = attribution.get("categories")
        if categories and "x-openrouter-categories" not in existing:
            if isinstance(categories, list):
                categories = ",".join(str(c) for c in categories)
            headers["X-OpenRouter-Categories"] = str(categories)

        visibility = attribution.get("visibility")
        if visibility == "hidden" and "x-openrouter-app-visibility" not in existing:
            # Only meaningful alongside HTTP-Referer, which is always present by now.
            headers["X-OpenRouter-App-Visibility"] = "hidden"

    async def _native_completion(self, request: InternalRequest) -> InternalResponse:
        """Native Responses completion with OpenRouter cost extraction.

        The base carries the upstream body verbatim and parses only usage; OpenRouter
        also reports the billed cost in ``usage.cost``, which billing reads from
        ``provider_info["openrouter_cost"]``. Reusing the chat path's post-processing
        keeps the two tiers' metadata identical.
        """
        result = await super()._native_completion(request)
        body = result.provider_info.get("_raw_response_body")
        if isinstance(body, dict):
            result = self._post_process_chat_response(body, result)
        return result

    def _check_upstream_body_error(self, body: dict[str, Any]) -> None:
        """Promote an in-body error to ``ProviderError`` even on HTTP 200.

        OpenRouter reports mid-generation failures in the top-level ``error`` or
        on a ``choices[i].error`` entry; without this check the full-conversion
        path parses the body into an empty successful response.
        """
        if not isinstance(body, dict):
            return
        error = body.get("error")
        if error is None:
            choices = body.get("choices")
            if isinstance(choices, list):
                for choice in choices:
                    if isinstance(choice, dict) and choice.get("error") is not None:
                        error = choice["error"]
                        break
        if error is None:
            return
        if isinstance(error, dict):
            metadata = error.get("metadata")
            error_type = error.get("type")
            if isinstance(metadata, dict) and metadata.get("error_type"):
                error_type = metadata["error_type"]
            raw_code = error.get("code")
            status_code = raw_code if isinstance(raw_code, int) else None
            raise ProviderError(
                message=str(error.get("message") or "Upstream provider error"),
                error_type=str(error_type) if error_type is not None else None,
                code=str(raw_code) if raw_code is not None else None,
                status_code=status_code,
                provider_name=self.provider_name,
                original_error=error,
                metadata=dict(metadata) if isinstance(metadata, dict) else None,
            )
        raise ProviderError(
            message=str(error),
            provider_name=self.provider_name,
            original_error={"error": error},
        )

    def _parse_error_response(self, status_code: int, error_body: dict[str, Any]) -> ProviderError:
        """Map OpenRouter's stable ``metadata.error_type`` and ``provider_code``.

        OpenRouter puts the canonical error class in ``error.metadata.error_type``
        (``payment_required``, ``rate_limit_exceeded``, ``provider_unavailable``),
        independent of the HTTP status, so the generic status mapping would lose it.
        """
        error = error_body.get("error") if isinstance(error_body, dict) else None
        if not isinstance(error, dict):
            return super()._parse_error_response(status_code, error_body)
        metadata = error.get("metadata")
        metadata_dict = dict(metadata) if isinstance(metadata, dict) else None
        error_type = None
        if metadata_dict and metadata_dict.get("error_type"):
            error_type = str(metadata_dict["error_type"])
        if error_type is None and error.get("type"):
            error_type = str(error["type"])
        if error_type is None:
            from llm_proxy.core.errors.utils import get_error_type_for_status

            error_type = get_error_type_for_status(status_code)
        raw_code = error.get("code")
        param = error.get("param")
        return ProviderError(
            message=str(error.get("message") or error_body),
            error_type=error_type,
            code=str(raw_code) if raw_code is not None else None,
            param=param if isinstance(param, str) else None,
            status_code=status_code,
            provider_name=self.provider_name,
            original_error=error_body,
            metadata=metadata_dict,
        )

    def _stream_filter_line(self, line_str: str) -> str | None:
        if line_str.startswith(":"):
            return None
        return parse_sse_data_line(line_str)

    async def stream_chat_completion_native(
        self,
        request: InternalRequest,
        cancel_token=None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Check native Chat Completions frames for OpenRouter's in-band errors."""
        frames = await super().stream_chat_completion_native(
            request, cancel_token=cancel_token, **kwargs
        )
        if request.protocol_name != "openai":
            return frames

        async def _checked_frames() -> AsyncIterator[str]:
            async for frame in frames:
                if isinstance(frame, str) and '"error"' in frame:
                    for _event_type, payload in iter_sse_data_events(frame):
                        if isinstance(payload, dict):
                            self._check_upstream_body_error(payload)
                yield frame

        return _checked_frames()

    def _post_process_chat_response(
        self, response: dict[str, Any], result: InternalResponse
    ) -> InternalResponse:
        if "choices" in response:
            # The chat serializer's unknown-field dump only makes sense for a Chat
            # Completions body; a Responses or Messages body would spill its whole
            # envelope (``output``, ``content``, ``stop_reason``, ...) into provider_info.
            unknown_fields = self._get_serializer().extract_unknown_response_fields(response)
            if unknown_fields:
                result.provider_info.update(unknown_fields)

        return self._apply_openrouter_usage_metadata(response, result)

    def _apply_openrouter_usage_metadata(self, response: dict[str, Any], result: Any) -> Any:
        # OpenRouter reports cost in usage.cost, on every endpoint here.
        usage = response.get("usage", {})
        if isinstance(usage, dict):
            cost = reported_echo_cost(usage)
            if cost is not None:
                result.provider_info["openrouter_cost"] = cost

            cost_details = usage.get("cost_details")
            if isinstance(cost_details, dict):
                result.provider_info["openrouter_cost_details"] = cost_details

            is_byok = usage.get("is_byok")
            if isinstance(is_byok, bool):
                result.provider_info["openrouter_is_byok"] = is_byok

        return result

    def _post_process_embedding_response(self, response: dict[str, Any], result: Any) -> Any:
        return self._apply_openrouter_usage_metadata(response, result)

    def _build_image_raw(self, request: Any) -> dict[str, Any]:
        """Build the Image API body: ``output_format``, not ``response_format``.

        ``/api/v1/images`` documents ``output_format`` (png/jpeg/webp/svg) and always
        answers with base64, so the OpenAI-shaped ``response_format`` and ``style`` are
        dropped rather than forwarded as unknown fields. It also documents
        ``background`` and ``output_compression`` for every model, which the shared
        builder only emits for ``gpt-image-*`` slugs, never for an OpenRouter slug,
        which is namespaced (``openai/gpt-image-1``).
        """
        body = super()._build_image_raw(request)
        body.pop("response_format", None)
        body.pop("style", None)
        for key in ("output_format", "background", "output_compression"):
            value = getattr(request, key, None)
            if value is not None:
                body[key] = value
        return body

    def _build_speech_raw(self, request: Any) -> dict[str, Any]:
        """Build the TTS body after checking the format OpenRouter accepts."""
        _require_response_format(request.response_format, SPEECH_RESPONSE_FORMATS, "audio/speech")
        return super()._build_speech_raw(request)

    async def image_generation(self, request: Any, **kwargs: Any) -> Any:
        """Generate images via OpenRouter's dedicated Image API.

        The endpoint is ``/api/v1/images`` (not ``/images/generations``), and the
        actual cost arrives in ``usage.cost``, stored in
        ``provider_info["openrouter_cost"]`` for the billing pipeline.
        """
        url = self._image_generation_url(model=request.model)
        headers = self._build_headers()
        outbound = self._build_outbound_body(request, request_type="image_generation")
        if outbound.json_body is None:
            raise ValueError("Expected JSON body for image generation request")

        response = await self._post_json_with_retry(url, headers, outbound.json_body)

        openrouter_cost = reported_echo_cost(response.get("usage"))

        result = self.from_image_provider_format(response)
        if openrouter_cost is not None:
            result.provider_info["openrouter_cost"] = openrouter_cost

        return result

    async def transcription(self, request: Any, **kwargs: Any) -> Any:
        """Transcribe audio through OpenRouter's JSON STT API, which takes
        ``input_audio`` (base64 + format) rather than OpenAI's multipart upload.
        """
        if not request.file:
            raise ValueError("Audio file data is required for transcription")

        url, headers, body = self._build_transcription_request(request)
        body = self._finalize_body(
            body,
            request,
            exempt_keys=self._exempt_keys_for(RequestType.TRANSCRIPTION),
            merge_extra=True,
            request_type=RequestType.TRANSCRIPTION,
        )

        async def _make_request():
            client = await self._get_client()
            response = await client.post(url, headers=headers, json=body)
            await self._check_response_status(response)
            return response

        response = await self._with_retry(_make_request)
        content_type = response.headers.get("content-type", "")

        if "application/json" in content_type:
            response_data = response.json()
        else:
            response_data = {"text": response.text}

        result = self._parse_transcription_response(response_data, request.response_format)
        # STT is billed per second upstream; ``usage.cost`` is authoritative and wins
        # over the local audio-duration estimate.
        openrouter_cost = reported_echo_cost(response_data.get("usage"))
        if openrouter_cost is not None:
            result.provider_info["openrouter_cost"] = openrouter_cost
        # Parity with AudioCapabilityMixin.transcription: carries Retry-After /
        # X-Generation-Id to the client.
        result.provider_info["_rate_limit_headers"] = extract_rate_limit_headers(
            getattr(response, "headers", None)
        )
        return result

    async def stream_transcription(self, request: Any, **kwargs: Any) -> Any:
        """Stream transcription using OpenRouter's JSON-based STT API."""
        if not request.file:
            raise ValueError("Audio file data is required for transcription")

        url, headers, body = self._build_transcription_request(request, stream=True)
        body = self._finalize_body(
            body,
            request,
            exempt_keys=self._exempt_keys_for(RequestType.TRANSCRIPTION),
            merge_extra=True,
            request_type=RequestType.TRANSCRIPTION,
        )

        stream_timeout = self._get_stream_timeout()

        async def _generator():
            client = await self._get_client()
            async with self._streaming_post(
                client,
                url,
                headers=headers,
                json=body,
                timeout=stream_timeout,
            ) as response:
                await self._raise_for_stream_status(response)
                async for line in response.iter_lines():
                    line_str = line.decode("utf-8") if isinstance(line, bytes) else line
                    # Keep blank lines: they are the SSE event delimiter.
                    yield f"{line_str}\n"

        return self._with_retry_generator(_generator)

    async def translation(self, request: Any, **_kwargs: Any) -> Any:
        """Reject audio translation: OpenRouter has no such endpoint.

        The inherited mixin posts multipart to ``/audio/translations``, which here can
        only come back as an opaque upstream 404; failing here names the limitation.
        """
        raise ValidationError(
            message=(
                "OpenRouter does not provide an audio translation endpoint; "
                "use /v1/audio/transcriptions with a translation prompt"
            ),
            code="invalid_request_error",
            status_code=400,
        )

    def _build_transcription_request(
        self, request: Any, *, stream: bool = False
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        """Build URL, headers and body for an OpenRouter transcription request,
        shared by ``transcription()`` and ``stream_transcription()``.
        """
        url = self._transcription_url(request)
        headers = self._build_headers()
        headers["Content-Type"] = "application/json"

        _require_response_format(
            request.response_format, TRANSCRIPTION_RESPONSE_FORMATS, "audio/transcriptions"
        )

        audio_format = _infer_audio_format(request.filename)
        base64_data = base64.b64encode(request.file).decode("utf-8")

        body: dict[str, Any] = {
            "model": request.model,
            "input_audio": {
                "data": base64_data,
                "format": audio_format,
            },
        }
        if stream:
            body["stream"] = True
        if request.language is not None:
            body["language"] = request.language
        if request.prompt is not None:
            body["prompt"] = request.prompt
        if request.temperature != 0.0:
            body["temperature"] = request.temperature
        if request.response_format != "json":
            body["response_format"] = request.response_format
        if request.timestamp_granularities:
            body["timestamp_granularities"] = list(request.timestamp_granularities)

        return url, headers, body


#: ``response_format`` values OpenRouter's audio endpoints accept. TTS takes
#: ``mp3``/``pcm``: the TTS guide's prose mentions ``wav``, but the OpenAPI schema
#: only enums the two, so validation follows the schema. STT takes ``json`` or
#: ``verbose_json``; ``text``, ``srt`` and ``vtt`` are rejected upstream with a 400.
SPEECH_RESPONSE_FORMATS = frozenset({"mp3", "pcm"})
TRANSCRIPTION_RESPONSE_FORMATS = frozenset({"json", "verbose_json"})


def _require_response_format(value: str | None, supported: frozenset[str], endpoint: str) -> None:
    """Reject an audio ``response_format`` OpenRouter does not accept.

    Validating at the proxy boundary turns an opaque upstream 400 into a request error
    naming the endpoint and the accepted values.
    """
    if value is None or value in supported:
        return
    raise ValidationError(
        message=(
            f"OpenRouter /{endpoint} does not support response_format "
            f"'{value}'; supported: {', '.join(sorted(supported))}"
        ),
        code="invalid_request_error",
        status_code=400,
    )


def _infer_audio_format(filename: str) -> str:
    """Infer audio format from filename extension."""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    format_map = {
        "wav": "wav",
        "mp3": "mp3",
        "flac": "flac",
        "m4a": "m4a",
        "ogg": "ogg",
        "webm": "webm",
        "aac": "aac",
        "aiff": "aiff",
        "pcm": "pcm16",
    }
    if ext not in format_map:
        raise ValueError(
            f"Unsupported audio format extension: '{ext}'. "
            f"Supported: {', '.join(sorted(format_map.keys()))}"
        )
    return format_map[ext]


__all__ = ["OpenRouterAdapter"]
