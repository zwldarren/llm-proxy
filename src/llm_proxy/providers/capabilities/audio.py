"""Audio capability mixin — speech, transcription, and translation.

Owns the OpenAI-shaped wire format of the audio endpoints: raw body builders, the
multipart data builders, endpoint URL resolution, and the HTTP execution methods
(``speech`` / ``stream_speech`` / ``transcription`` / ``stream_transcription`` /
``translation``). Adapters include it when they speak the OpenAI audio format
(OpenAI, Gemini, the openai-compatible family); other dialects override the
builders and execution methods.
"""

from collections.abc import AsyncIterator
from typing import Any

import orjson

from llm_proxy.core.exceptions import ValidationError
from llm_proxy.models import (
    InternalSpeechRequest,
    InternalSpeechResponse,
    InternalTranscriptionRequest,
    InternalTranscriptionResponse,
    InternalTranslationRequest,
    InternalTranslationResponse,
)
from llm_proxy.providers.base import extract_rate_limit_headers
from llm_proxy.providers.capabilities.host import AudioSelf
from llm_proxy.serialization.usage import parse_usage as parse_wire_usage

#: Proxy route each audio capability is served at, keyed by capability name.
_AUDIO_ROUTES: frozendict[str, str] = frozendict(
    {
        "speech": "/v1/audio/speech",
        "transcription": "/v1/audio/transcriptions",
        "translation": "/v1/audio/translations",
    }
)


class AudioCapabilityMixin:
    """Mixin for provider adapters that support speech, transcription, and translation."""

    SPEECH_ENDPOINT: str = ""
    TRANSCRIPTION_ENDPOINT: str = ""
    TRANSLATION_ENDPOINT: str = ""

    #: Provider-specific advice appended to the 400 for an audio capability this
    #: adapter has no endpoint for, keyed by capability name. Which endpoint exists
    #: instead is a property of the upstream, so each adapter states it.
    AUDIO_ENDPOINT_HINTS: frozendict[str, str] = frozendict({})

    def _audio_endpoint_unsupported(self: AudioSelf, capability: str) -> ValidationError:
        """400 for an audio endpoint this provider does not serve.

        A bare ``NotImplementedError`` would reach the client as an opaque 500; the
        refusal names the capability and points at what the upstream serves instead
        (endpoint existence, not capability gating - ADR-0071).
        """
        hint = self.AUDIO_ENDPOINT_HINTS.get(capability, "")
        message = f"{self.provider_name} does not serve {_AUDIO_ROUTES[capability]}."
        if hint:
            message = f"{message} {hint}"
        return ValidationError(message=message, code="invalid_request_error", status_code=400)

    def _build_speech_raw(self: AudioSelf, request: InternalSpeechRequest) -> dict[str, Any]:
        """Build the speech body; _finalize_body merges extra and applies field policy."""
        body: dict[str, Any] = {
            "model": request.model,
            "input": request.input,
            "voice": request.voice,
            "response_format": request.response_format,
            "speed": request.speed,
        }
        if request.instructions is not None:
            body["instructions"] = request.instructions
        if request.stream_format is not None:
            body["stream_format"] = request.stream_format
        if request.stream:
            body["stream"] = request.stream
        return body

    def _build_transcription_raw(
        self: AudioSelf, request: Any, stream: bool = False
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        return self._build_transcription_data(request, stream=stream)

    def _build_translation_raw(
        self: AudioSelf, request: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        return self._build_translation_data(request)

    def _speech_url(self: AudioSelf, request: InternalSpeechRequest | None = None) -> str:
        if self.SPEECH_ENDPOINT:
            model = request.model if request else None
            return self._resolve_endpoint_url("speech", self.SPEECH_ENDPOINT, model=model)
        raise self._audio_endpoint_unsupported("speech")

    def _transcription_url(
        self: AudioSelf, request: InternalTranscriptionRequest | None = None
    ) -> str:
        if self.TRANSCRIPTION_ENDPOINT:
            model = request.model if request else None
            return self._resolve_endpoint_url(
                "transcription", self.TRANSCRIPTION_ENDPOINT, model=model
            )
        raise self._audio_endpoint_unsupported("transcription")

    def _translation_url(self: AudioSelf, request: InternalTranslationRequest | None = None) -> str:
        if self.TRANSLATION_ENDPOINT:
            model = request.model if request else None
            return self._resolve_endpoint_url("translation", self.TRANSLATION_ENDPOINT, model=model)
        raise self._audio_endpoint_unsupported("translation")

    def _build_transcription_data(
        self: AudioSelf, request: InternalTranscriptionRequest, stream: bool = False
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        data: dict[str, Any] = {
            "model": request.model,
            "response_format": request.response_format,
        }
        if request.language is not None:
            data["language"] = request.language
        if request.prompt is not None:
            data["prompt"] = request.prompt
        if request.temperature != 0.0:
            data["temperature"] = str(request.temperature)
        if request.chunking_strategy is not None:
            strategy = request.chunking_strategy
            if isinstance(strategy, str):
                data["chunking_strategy"] = strategy
            else:
                data["chunking_strategy"] = orjson.dumps(strategy).decode("utf-8")
        repeated = (
            ("timestamp_granularities", "timestamp_granularities[]"),
            ("include", "include[]"),
            ("languages", "languages[]"),
            ("keywords", "keywords[]"),
            ("known_speaker_names", "known_speaker_names[]"),
            ("known_speaker_references", "known_speaker_references[]"),
        )
        for attr, form_key in repeated:
            values = getattr(request, attr, None)
            if values is None:
                continue
            for value in values:
                data.setdefault(form_key, []).append(value)
        if stream:
            data["stream"] = "true"
        files = {"file": (request.filename, request.file)}
        return data, files

    def _build_translation_data(
        self: AudioSelf, request: InternalTranslationRequest
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        data: dict[str, Any] = {
            "model": request.model,
            "response_format": request.response_format,
        }
        if request.prompt is not None:
            data["prompt"] = request.prompt
        if request.temperature != 0.0:
            data["temperature"] = str(request.temperature)
        files = {"file": (request.filename, request.file)}
        return data, files

    def _parse_transcription_response(
        self: AudioSelf, data: dict[str, Any], format_type: str
    ) -> InternalTranscriptionResponse:
        response = InternalTranscriptionResponse(
            text=data.get("text", ""),
            task=data.get("task"),
            language=data.get("language"),
            duration=data.get("duration"),
            segments=data.get("segments"),
            words=data.get("words"),
            logprobs=data.get("logprobs"),
            languages=data.get("languages"),
            # The audio dialect's usage block through the same seam every other tier
            # reads (ADR-0025): token-based and duration-based shapes, and the
            # audio/text input split, are the adapter's business.
            usage=parse_wire_usage("audio", data),
        )
        response._response_format = format_type
        return response

    def _parse_translation_response(
        self: AudioSelf, data: dict[str, Any], format_type: str
    ) -> InternalTranslationResponse:
        response = InternalTranslationResponse(
            text=data.get("text", ""),
            language=data.get("language", "english"),
            duration=data.get("duration"),
            segments=data.get("segments"),
            usage=parse_wire_usage("audio", data),
        )
        response._response_format = format_type
        return response

    async def speech(
        self: AudioSelf, request: InternalSpeechRequest, **_kwargs: Any
    ) -> InternalSpeechResponse:
        url = self._speech_url(request)
        headers = self._build_headers()
        outbound = self._build_outbound_body(request, request_type="speech")
        if outbound.json_body is None:
            raise ValueError("Expected json_body for speech request, got None")
        body = outbound.json_body

        async def _make_request():
            client = await self._get_client()
            response = await client.post(url, headers=headers, json=body)
            await self._check_response_status(response)
            return response

        response = await self._with_retry(_make_request)
        return InternalSpeechResponse(
            content=response.content,
            content_type=response.headers.get("content-type", f"audio/{request.response_format}"),
            request_id=request.request_id,
            provider_info={
                "_rate_limit_headers": extract_rate_limit_headers(
                    getattr(response, "headers", None)
                )
            },
        )

    async def stream_speech(
        self: AudioSelf, request: InternalSpeechRequest, **_kwargs: Any
    ) -> AsyncIterator[bytes]:
        url = self._speech_url(request)
        headers = self._build_headers()
        outbound = self._build_outbound_body(request, request_type="speech")
        if outbound.json_body is None:
            raise ValueError("Expected json_body for speech request, got None")
        body = outbound.json_body
        if request.stream_format != "sse":
            body["stream"] = True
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
                async for chunk in response.aiter_bytes():
                    yield chunk

        return self._with_retry_generator(_generator)

    async def _post_audio_form(
        self: AudioSelf,
        url: str,
        request: Any,
        *,
        request_type: str,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """Shared multipart POST for transcription/translation.

        Returns the decoded body (parsed JSON, or ``{"text": ...}`` for plain-text
        responses) plus the extracted rate-limit headers.
        """
        headers = self._build_headers()
        headers.pop("Content-Type", None)

        outbound = self._build_outbound_body(request, request_type=request_type)
        data, files = outbound.form_data, outbound.files

        async def _make_request():
            client = await self._get_client()
            response = await client.post(url, headers=headers, data=data, files=files)
            await self._check_response_status(response)
            return response

        response = await self._with_retry(_make_request)
        if "application/json" in response.headers.get("content-type", ""):
            response_data = response.json()
        else:
            response_data = {"text": response.text}
        return response_data, extract_rate_limit_headers(getattr(response, "headers", None))

    async def transcription(
        self: AudioSelf, request: InternalTranscriptionRequest, **_kwargs: Any
    ) -> InternalTranscriptionResponse:
        response_data, rate_limit_headers = await self._post_audio_form(
            self._transcription_url(request), request, request_type="transcription"
        )
        result = self._parse_transcription_response(response_data, request.response_format)
        result.provider_info["_rate_limit_headers"] = rate_limit_headers
        return result

    async def stream_transcription(
        self: AudioSelf, request: InternalTranscriptionRequest, **_kwargs: Any
    ) -> AsyncIterator[str]:
        url = self._transcription_url(request)
        headers = self._build_headers()
        headers.pop("Content-Type", None)

        outbound = self._build_outbound_body(request, request_type="transcription", stream=True)
        if outbound.form_data is None:
            raise ValueError("Expected form_data for transcription request, got None")
        data, files = outbound.form_data, outbound.files
        stream_timeout = self._get_stream_timeout()

        async def _generator():
            client = await self._get_client()
            async with self._streaming_post(
                client,
                url,
                headers=headers,
                data=data,
                files=files,
                timeout=stream_timeout,
            ) as response:
                await self._raise_for_stream_status(response)
                async for line in response.iter_lines():
                    line_str = line.decode("utf-8") if isinstance(line, bytes) else line
                    # Keep blank lines: they are the SSE event delimiter.
                    yield f"{line_str}\n"

        return self._with_retry_generator(_generator)

    async def translation(
        self: AudioSelf, request: InternalTranslationRequest, **_kwargs: Any
    ) -> InternalTranslationResponse:
        response_data, rate_limit_headers = await self._post_audio_form(
            self._translation_url(request), request, request_type="translation"
        )
        result = self._parse_translation_response(response_data, request.response_format)
        result.provider_info["_rate_limit_headers"] = rate_limit_headers
        return result


__all__ = ["AudioCapabilityMixin"]
