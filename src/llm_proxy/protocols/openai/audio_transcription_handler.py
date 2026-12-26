"""OpenAI audio transcription protocol endpoint."""

from typing import Any

import orjson
from fastapi import Request

from llm_proxy.core.exceptions import ValidationError
from llm_proxy.protocols.base import ProtocolEndpoint
from llm_proxy.protocols.openai.audio_form import (
    AudioRequestWrapper,
    form_str,
    parse_temperature,
    read_audio_form,
    require_model_and_file,
)
from llm_proxy.protocols.openai.audio_serializer import (  # noqa: F401
    OpenAIAudioSerializer,
)


class _TranscriptionRequestWrapper(AudioRequestWrapper):
    audio_kind = "transcription"


async def parse_transcription_request(fastapi_request: Request) -> Any:
    form, file_bytes, filename = await read_audio_form(fastapi_request)
    model = require_model_and_file(form, file_bytes)
    temperature = parse_temperature(form)

    stream_raw = form.get("stream", None)
    stream = False
    if isinstance(stream_raw, str) and stream_raw != "":
        lowered = stream_raw.lower()
        if lowered == "true":
            stream = True
        elif lowered != "false":
            raise ValidationError(
                message="Invalid stream value. Must be 'true' or 'false'.",
                code="invalid_request_error",
                status_code=400,
            )

    data: dict[str, Any] = {
        "model": model,
        "language": form_str(form, "language") or None,
        "prompt": form_str(form, "prompt") or None,
        "response_format": form_str(form, "response_format", "json"),
        "temperature": temperature,
        "stream": stream,
    }

    chunking_raw = form.get("chunking_strategy", None)
    if isinstance(chunking_raw, str) and chunking_raw != "":
        try:
            parsed_chunking: Any = orjson.loads(chunking_raw)
        except orjson.JSONDecodeError:
            parsed_chunking = chunking_raw
        data["chunking_strategy"] = parsed_chunking

    repeated_fields = {
        "timestamp_granularities[]": "timestamp_granularities",
        "include[]": "include",
        "languages[]": "languages",
        "keywords[]": "keywords",
        "known_speaker_names[]": "known_speaker_names",
        "known_speaker_references[]": "known_speaker_references",
    }
    collected: dict[str, list[str]] = {}
    for key, val in form.multi_items():
        field_name = repeated_fields.get(key)
        if field_name is not None and isinstance(val, str):
            collected.setdefault(field_name, []).append(val)
    for field_name, values in collected.items():
        data[field_name] = values

    # Unknown form fields stay flat so the serializer can lift them into
    # ``InternalTranscriptionRequest.extra``.
    known_fields = {
        "model",
        "file",
        "language",
        "prompt",
        "response_format",
        "temperature",
        "stream",
        "chunking_strategy",
        *repeated_fields,
    }
    for key, val in form.multi_items():
        if key not in known_fields and key not in data and isinstance(val, str):
            data[key] = val

    return _TranscriptionRequestWrapper(
        data={k: v for k, v in data.items() if v is not None},
        file=file_bytes,
        filename=filename,
    )


transcription_protocol = ProtocolEndpoint(
    name="transcription",
    paths=["/v1/audio/transcriptions"],
    request_model=None,
    parse_http_request=parse_transcription_request,
    tags=["audio"],
)


__all__ = ["transcription_protocol"]
