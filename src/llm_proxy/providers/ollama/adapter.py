from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any, cast

import orjson

from llm_proxy.core.adapter import register_adapter
from llm_proxy.core.exceptions import ProviderError
from llm_proxy.core.request_type import RequestType
from llm_proxy.http.client import AsyncSession
from llm_proxy.models import (
    InternalEmbeddingRequest,
    InternalRequest,
    InternalResponse,
    InternalSpeechRequest,
)
from llm_proxy.models.content_blocks import ImageBlock
from llm_proxy.observability.logger import get_logger
from llm_proxy.providers.base import BaseHttpProvider
from llm_proxy.providers.capabilities import (
    AudioCapabilityMixin,
    ChatCapabilityMixin,
    DecisionsOverSystemOneMixin,
    EmbeddingCapabilityMixin,
    SystemOneCapabilityMixin,
)
from llm_proxy.serialization.context import BuildContext
from llm_proxy.serialization.ollama.request_builder import (
    OLLAMA_NATIVE_OPTIONS,
    OLLAMA_NATIVE_TOP_LEVEL_KEYS,
    OLLAMA_RESPONSES_ONLY_KEYS,
    OLLAMA_STALE_OPTION_KEYS,
)
from llm_proxy.serialization.providers import get_provider_serializer

if TYPE_CHECKING:
    from llm_proxy.models.provider import ProviderModelInfo

logger = get_logger(__name__)

_serializer = get_provider_serializer("ollama")


@register_adapter("ollama")
class OllamaAdapter(
    ChatCapabilityMixin,
    EmbeddingCapabilityMixin,
    AudioCapabilityMixin,
    DecisionsOverSystemOneMixin,
    SystemOneCapabilityMixin,
    BaseHttpProvider,
):
    """Adapter for Ollama's native API.

    Chat and embeddings speak the native ``/api/*`` surface. Speech (v0.40.8+) and
    System One (v0.35+) sit under the OpenAI-compatibility prefix instead
    (``/v1/audio/speech``, ``/v1/systemone``); System One shares TypeSafe's wire
    format, so it reuses that capability mixin's body builder and parser.
    ``/v1/decisions`` bridges onto the same endpoint
    (``DecisionsOverSystemOneMixin``): a request's inline images become the local
    ``images`` field, and upstreams with no image channel drop them.
    """

    #: Branding for the admin provider catalog (GET /api/config/provider-types).
    DISPLAY_NAME_EN = "Ollama"
    DISPLAY_NAME_ZH = "Ollama"
    LOBE_ICON_ID = "ollama"
    LOBE_ICON_VARIANT = "mono"

    DEFAULT_BASE_URL = "http://localhost:11434"
    #: Fallback identity for direct construction; the factory path passes
    #: provider_name explicitly.
    _DEFAULT_PROVIDER_NAME = "ollama"
    CHAT_ENDPOINT = "/api/chat"
    EMBEDDINGS_ENDPOINT = "/api/embed"
    #: System One sits under the OpenAI-compatibility prefix, not the native
    #: ``/api`` one: ``DEFAULT_BASE_URL`` is the server root.
    SYSTEMONE_ENDPOINT = "/v1/systemone"
    #: Speech is also served under the OpenAI-compatibility prefix (v0.40.8+).
    SPEECH_ENDPOINT = "/v1/audio/speech"

    #: Ollama's speech endpoint rejects every other ``response_format`` with a 400.
    _OLLAMA_SPEECH_FORMATS: frozenset[str] = frozenset({"wav", "pcm"})

    #: Ollama takes images as one raw-base64 array shared by every question and
    #: rejects data URLs, so the bridge collects payloads into ``images``.
    SYSTEMONE_IMAGE_CHANNEL = "images"

    #: Extra keys the upstream documents as supported, per request type; exempt
    #: from the unknown-fields policy so they survive the merge into the body.
    EXEMPT_EXTRA_KEYS = {
        RequestType.EMBEDDING: frozenset({"keep_alive", "truncate", "options"}),
        RequestType.SYSTEMONE: frozenset({"images", "keep_alive"}),
    }

    async def _download_images_in_conversation(
        self,
        request: InternalRequest,
        client: AsyncSession,
    ) -> None:
        """Inline URL images as base64; the native API has no URL channel."""
        import dataclasses

        from llm_proxy.http.media import RequestDownloads
        from llm_proxy.models.types import ImageSource

        download_tasks: list[tuple[int, int, str]] = []

        for msg_idx, msg in enumerate(request.conversation.messages):
            for block_idx, block in enumerate(msg.content):
                if isinstance(block, ImageBlock) and block.source.type == "url":
                    url = block.source.data
                    if url and (url.startswith("http://") or url.startswith("https://")):
                        download_tasks.append((msg_idx, block_idx, url))

        if not download_tasks:
            return

        outcomes = await RequestDownloads().gather(client, [url for _, _, url in download_tasks])
        url_to_result: dict[str, tuple[str, str]] = {}
        for url, outcome in outcomes.items():
            if isinstance(outcome, BaseException) or outcome is None:
                logger.debug(f"Failed to download image URL for Ollama: {outcome}")
                continue
            data_url, media_type = outcome
            # ``data_url`` is ``data:media_type;base64,DATA``; the upstream takes
            # the payload alone.
            url_to_result[url] = (
                data_url.split(",", 1)[1] if "," in data_url else data_url,
                media_type or "image/png",
            )

        for msg_idx, block_idx, url in download_tasks:
            if url in url_to_result:
                base64_data, media_type = url_to_result[url]
                old_block = request.conversation.messages[msg_idx].content[block_idx]
                new_source = ImageSource(
                    type="base64",
                    data=base64_data,
                    media_type=media_type,
                )
                request.conversation.messages[msg_idx].content[block_idx] = dataclasses.replace(
                    old_block, source=new_source
                )

    #: Extra keys the request builder deliberately handles (native options, native
    #: top-level params, and responses-only keys it drops); exempt from the
    #: unknown-fields policy so ``unknown_fields_policy: error`` does not reject them.
    _OLLAMA_HANDLED_EXTRA_KEYS: set[str] = (
        set(OLLAMA_NATIVE_OPTIONS)
        | set(OLLAMA_NATIVE_TOP_LEVEL_KEYS)
        | set(OLLAMA_RESPONSES_ONLY_KEYS)
        | set(OLLAMA_STALE_OPTION_KEYS)
    )

    def _build_chat_raw(self, request: InternalRequest, context: BuildContext) -> dict[str, Any]:
        return _serializer.build_provider_request(request, context)

    def _build_request_body(self, request: InternalRequest) -> dict[str, Any]:
        outbound = self._build_outbound_body(
            request, request_type="chat", exempt_keys=self._OLLAMA_HANDLED_EXTRA_KEYS
        )
        if outbound.json_body is None:
            raise ValueError("_build_outbound_body returned no json_body for Ollama request")
        return outbound.json_body

    def _build_speech_raw(self, request: InternalSpeechRequest) -> dict[str, Any]:
        """Ollama accepts only ``wav`` and ``pcm``; any other codec is served as
        WAV, which the upstream labels truthfully in ``Content-Type``.
        """
        body = super()._build_speech_raw(request)
        requested = str(body.get("response_format") or "").lower()
        if requested in self._OLLAMA_SPEECH_FORMATS:
            body["response_format"] = requested
        else:
            logger.info(
                "Ollama speech supports WAV/PCM only; returning WAV instead of "
                f"requested response_format={requested!r}."
            )
            body["response_format"] = "wav"
        return body

    def speech_stream_media_type(self, request: InternalSpeechRequest) -> str | None:
        """Media type Ollama streams for the effective speech format."""
        requested = (request.response_format or "").lower()
        return "audio/pcm" if requested == "pcm" else "audio/wav"

    def _extract_error_from_body(self, error_body: dict, fallback: str) -> tuple[str, str]:
        error_value = error_body.get("error", "")
        if isinstance(error_value, dict):
            msg = error_value.get("message", str(error_value))
            return msg, error_value.get("type", "api_error")
        return str(error_value) if error_value else fallback, "api_error"

    async def chat_completion(self, request: InternalRequest, **_kwargs: Any) -> InternalResponse:
        client = await self._get_client()
        url = self._resolve_endpoint_url("chat_completion", self.CHAT_ENDPOINT)
        headers = self._build_headers()

        await self._download_images_in_conversation(request, client)
        body = self._build_request_body(request)

        async def _make_request():
            new_client = await self._get_client()
            response = await new_client.post(url, headers=headers, json=body)
            await self._check_response_status(response)
            return response.json()

        response_data = await self._with_retry(_make_request)
        result = self._parse_response(
            _serializer,
            response_data,
            model=request.model,
            request_id=request.request_id,
            request=request,
            logprobs=bool(request.params.openai and request.params.openai.logprobs),
        )
        from llm_proxy.core.reasoning_cache import try_cache_reasoning_from_response

        try_cache_reasoning_from_response(result)
        return result

    async def stream_chat_completion(
        self,
        request: InternalRequest,
        cancel_token=None,
        context: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[str | dict[str, Any]]:
        """Ollama chunk converter: native JSON lines in, OpenAI chunks out."""
        client = await self._get_client()
        url = self._resolve_endpoint_url("chat_completion", self.CHAT_ENDPOINT)
        headers = self._build_headers()

        await self._download_images_in_conversation(request, client)
        request.stream = True
        body = self._build_request_body(request)

        stream_timeout = self._get_stream_timeout()

        async def _stream_generator():
            # Per attempt, so a retry starts from a fresh converter, which tracks
            # tool-call indices per stream.
            converter = _serializer.get_chunk_converter(
                model=request.model, request_id=request.request_id or ""
            )
            new_client = await self._get_client()
            done_sent = False

            try:
                async with self._streaming_post(
                    new_client,
                    url,
                    headers=headers,
                    json=body,
                    timeout=stream_timeout,
                ) as response:
                    assert response.status_code is not None
                    self._stash_stream_response_headers(response)
                    if response.status_code >= 400:
                        try:
                            await response.aread()
                            error_body = response.json()
                            error_message, error_type = self._extract_error_from_body(
                                error_body, f"HTTP {response.status_code}"
                            )
                        except Exception:
                            logger.debug(
                                "Failed to parse error response body as JSON", exc_info=True
                            )
                            error_text = response.text
                            error_message = error_text or f"HTTP {response.status_code}"
                            error_type = "api_error"
                        raise ProviderError(
                            message=error_message,
                            error_type=error_type,
                            status_code=response.status_code,
                            provider_name=self._provider_name,
                        )

                    async for line in cast(
                        AsyncIterator[bytes],
                        response.iter_lines(),
                    ):
                        if cancel_token and cancel_token.is_set():
                            break

                        if not line:
                            continue

                        line_str = line.decode("utf-8") if isinstance(line, bytes) else line

                        try:
                            chunk_data = orjson.loads(line_str)

                            # Ollama reports mid-stream failures as an
                            # {"error": ...} JSON line inside an HTTP 200 stream; its
                            # server can only set the status for errors preceding any
                            # streamed content. Without this the client would see an
                            # empty or truncated response ending in a normal [DONE].
                            if "error" in chunk_data:
                                error_message, error_type = self._extract_error_from_body(
                                    chunk_data, "Ollama stream error"
                                )
                                # Stream error lines may carry the original HTTP
                                # status (api.StatusError); fall back to 500 when absent.
                                status = chunk_data.get("status")
                                raise ProviderError(
                                    message=error_message,
                                    error_type=error_type,
                                    status_code=status if isinstance(status, int) else 500,
                                    provider_name=self._provider_name,
                                )

                            openai_chunk = converter.convert_chunk(chunk_data)

                            if chunk_data.get("done"):
                                yield openai_chunk
                                yield "[DONE]"
                                done_sent = True
                                break

                            yield openai_chunk

                        except orjson.JSONDecodeError:
                            continue

                if not done_sent:
                    yield "[DONE]"

            except ProviderError:
                raise
            except Exception as e:
                error = await self._handle_http_error(e)
                raise error from e

        return self._with_retry_generator(_stream_generator, cancel_token=cancel_token)

    def _embeddings_url(self, request: InternalEmbeddingRequest) -> str:
        return self._resolve_endpoint_url("embeddings", self.EMBEDDINGS_ENDPOINT)

    _models_endpoint = "/api/tags"
    _models_data_key = "models"

    def _models_url(self) -> str:
        return f"{self._base_url}{self._models_endpoint}"

    def _parse_model(self, raw: dict[str, Any]) -> ProviderModelInfo:
        from llm_proxy.models.provider import ProviderModelInfo

        size = raw.get("size") or 0
        return ProviderModelInfo(
            id=raw.get("name", ""),
            name=raw.get("name", ""),
            description=f"Size: {size:,} bytes",
            owned_by=None,
        )


__all__ = ["OllamaAdapter"]
