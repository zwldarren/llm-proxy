"""OpenAI Audio wire format ↔ InternalSpeech/Transcription/Translation models."""

from typing import Any, cast

from llm_proxy.core.exceptions import ValidationError
from llm_proxy.models import (
    InternalSpeechRequest,
    InternalSpeechResponse,
    InternalTranscriptionRequest,
    InternalTranscriptionResponse,
    InternalTranslationRequest,
    InternalTranslationResponse,
)
from llm_proxy.protocols.registry import register_protocol_serializer
from llm_proxy.protocols.serializer_base import ProtocolSerializer


class BaseOpenAIAudioSerializer(ProtocolSerializer):
    """Shared dispatch for the speech, transcription and translation serializers."""

    @property
    def protocol_name(self) -> str:
        return "audio"

    def parse_request(self, data: dict[str, Any]) -> Any:
        """Dispatch on the explicit endpoint kind (speech vs transcription vs translation)."""
        kind = data.get("_audio_request_kind")
        if kind == "speech" or (kind is None and "input" in data and "voice" in data):
            return self.parse_speech_request(data)

        # File bytes only arrive here from the fallback reparse, which passes
        # the wrapper's model_dump.
        file = data.get("file")
        filename = data.get("filename", "audio.mp3")
        if file is not None and isinstance(file, (bytes, bytearray)):
            payload = {k: v for k, v in data.items() if k != "_audio_request_kind"}
            if kind == "translation":
                return self.parse_translation_request(payload, file, filename)
            if kind == "transcription":
                return self.parse_transcription_request(payload, file, filename)
            # No endpoint marker: the minimal request shape is a valid
            # transcription, so default to it rather than guessing translation.
            return self.parse_transcription_request(payload, file, filename)

        msg = (
            "parse_request requires file bytes for transcription/translation. "
            "Use parse_transcription_request(data, file, filename) instead."
        )
        raise NotImplementedError(msg)

    def format_response(self, response: object, context=None) -> dict[str, Any]:
        """Dispatch on response type; text-shaped transcription output becomes ``{"text": ...}``."""
        from llm_proxy.models import (
            InternalSpeechResponse,
            InternalTranscriptionResponse,
            InternalTranslationResponse,
        )

        if isinstance(response, InternalSpeechResponse):
            return self.format_speech_response(response)
        if isinstance(response, InternalTranscriptionResponse):
            format_type = getattr(response, "_response_format", "json")
            result = self.format_transcription_response(response, format_type)
            if isinstance(result, str):
                return {"text": result}
            return result
        if isinstance(response, InternalTranslationResponse):
            format_type = getattr(response, "_response_format", "json")
            result = self.format_translation_response(response, format_type)
            if isinstance(result, str):
                return {"text": result}
            return result
        if isinstance(response, dict):
            return cast(dict[str, Any], response)
        return {"error": "Invalid response type"}

    def parse_speech_request(self, data: dict[str, Any]) -> InternalSpeechRequest:
        stream_format = data.get("stream_format")
        if stream_format is not None and stream_format not in ("audio", "sse"):
            raise ValidationError(
                message=f"Invalid stream_format '{stream_format}'. Expected one of: audio, sse",
                code="invalid_request_error",
                status_code=400,
            )
        return InternalSpeechRequest(
            model=data["model"],
            input=data["input"],
            voice=data["voice"],
            instructions=data.get("instructions"),
            response_format=data.get("response_format", "mp3"),
            speed=data.get("speed", 1.0),
            stream_format=data.get("stream_format"),
            stream=data.get("stream", False),
            extra={
                k: v
                for k, v in data.items()
                if k
                not in {
                    "model",
                    "input",
                    "voice",
                    "instructions",
                    "response_format",
                    "speed",
                    "stream_format",
                    "stream",
                }
            },
        )

    def format_speech_response(self, response: InternalSpeechResponse) -> dict[str, Any]:
        return {
            "content": response.content,
            "content_type": response.content_type,
        }

    @staticmethod
    def _build_audio_usage(usage) -> dict[str, Any]:
        """Build the OpenAI Audio usage dict (token or duration variant)."""
        if usage.audio_duration_seconds is not None:
            return {"type": "duration", "seconds": usage.audio_duration_seconds}

        result: dict[str, Any] = {
            "type": "tokens",
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "total_tokens": usage.total_tokens,
        }
        ptd = usage.prompt_tokens_details
        if ptd is not None:
            details: dict[str, Any] = {}
            for key in ("audio_tokens", "text_tokens"):
                value = getattr(ptd, key, None)
                if value is not None:
                    details[key] = value
            if details:
                result["input_token_details"] = details
        return result

    def parse_transcription_request(
        self,
        data: dict[str, Any],
        file: bytes,
        filename: str,
    ) -> InternalTranscriptionRequest:
        return InternalTranscriptionRequest(
            model=data["model"],
            file=file,
            filename=filename,
            language=data.get("language"),
            prompt=data.get("prompt"),
            response_format=data.get("response_format", "json"),
            temperature=data.get("temperature", 0.0),
            timestamp_granularities=data.get("timestamp_granularities"),
            include=data.get("include"),
            chunking_strategy=data.get("chunking_strategy"),
            languages=data.get("languages"),
            keywords=data.get("keywords"),
            known_speaker_names=data.get("known_speaker_names"),
            known_speaker_references=data.get("known_speaker_references"),
            stream=data.get("stream", False),
            extra={
                k: v
                for k, v in data.items()
                if k
                not in {
                    "model",
                    "file",
                    "language",
                    "prompt",
                    "response_format",
                    "temperature",
                    "timestamp_granularities",
                    "include",
                    "chunking_strategy",
                    "languages",
                    "keywords",
                    "known_speaker_names",
                    "known_speaker_references",
                    "stream",
                }
            },
        )

    def format_transcription_response(
        self,
        response: InternalTranscriptionResponse,
        format_type: str = "json",
    ) -> dict[str, Any] | str:
        """Format for json, verbose_json, text, srt, vtt or diarized_json output."""
        if format_type == "text":
            return response.text

        result: dict[str, Any] = {"text": response.text}

        if format_type == "verbose_json":
            if response.task is not None:
                result["task"] = response.task
            if response.language is not None:
                result["language"] = response.language
            if response.duration is not None:
                result["duration"] = response.duration
            if response.segments is not None:
                result["segments"] = response.segments
            if response.words is not None:
                result["words"] = response.words

        if format_type == "diarized_json":
            if response.duration is not None:
                result["duration"] = response.duration
            if response.segments is not None:
                result["segments"] = response.segments
            result["task"] = response.task or "transcribe"

        if response.logprobs is not None:
            result["logprobs"] = response.logprobs

        if response.languages is not None:
            result["languages"] = response.languages

        if response.usage is not None:
            result["usage"] = self._build_audio_usage(response.usage)

        return result

    def parse_translation_request(
        self,
        data: dict[str, Any],
        file: bytes,
        filename: str,
    ) -> InternalTranslationRequest:
        return InternalTranslationRequest(
            model=data["model"],
            file=file,
            filename=filename,
            prompt=data.get("prompt"),
            response_format=data.get("response_format", "json"),
            temperature=data.get("temperature", 0.0),
            extra={
                k: v
                for k, v in data.items()
                if k not in {"model", "file", "prompt", "response_format", "temperature"}
            },
        )

    def format_translation_response(
        self,
        response: InternalTranslationResponse,
        format_type: str = "json",
    ) -> dict[str, Any] | str:
        """Format for json, verbose_json, text, srt or vtt output."""
        if format_type == "text":
            return response.text

        if format_type in ("srt", "vtt"):
            return response.text

        result: dict[str, Any] = {"text": response.text}

        if format_type == "verbose_json":
            result["language"] = response.language
            if response.duration is not None:
                result["duration"] = response.duration
            if response.segments is not None:
                result["segments"] = response.segments

        if response.usage is not None:
            result["usage"] = self._build_audio_usage(response.usage)

        return result


@register_protocol_serializer("speech")
@register_protocol_serializer("transcription")
@register_protocol_serializer("translation")
class OpenAIAudioSerializer(BaseOpenAIAudioSerializer):
    """Registered for the speech, transcription and translation endpoints."""


__all__ = ["OpenAIAudioSerializer"]
