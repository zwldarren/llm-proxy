"""OpenAI audio transcription protocol endpoint."""

from typing import Any

import orjson
from fastapi import Request
from starlette.datastructures import UploadFile

from llm_proxy.core.exceptions import ValidationError
from llm_proxy.protocols.base import ProtocolEndpoint
from llm_proxy.protocols.openai.audio_serializer import (  # noqa: F401
    OpenAIAudioSerializer,
)


class _TranscriptionRequestWrapper:
    """Quacks like a Pydantic BaseModel so UnifiedProcessor can handle it.

    Retains the file bytes so fallback reparse can reconstruct the request.
    """

    def __init__(self, data: dict[str, Any], file: bytes, filename: str) -> None:
        self._data = data
        self.file = file
        self.filename = filename
        self.model = data.get("model", "")

    def model_dump(self, exclude_none: bool = False) -> dict[str, Any]:  # noqa
        # Include file/filename in raw_request_data so fallback reparse works
        return {
            **self._data,
            "file": self.file,
            "filename": self.filename,
            "_audio_request_kind": "transcription",
        }


async def parse_transcription_request(fastapi_request: Request) -> Any:
    form = await fastapi_request.form()
    file_field = form.get("file")
    if isinstance(file_field, UploadFile):
        file_bytes = await file_field.read()
        filename = file_field.filename or "audio.mp3"
    else:
        file_bytes = b""
        filename = "audio.mp3"

    def _get_str(name: str, default: str = "") -> str:
        val = form.get(name, default)
        return val if isinstance(val, str) else default

    model = _get_str("model")
    if not model:
        raise ValidationError(message="Missing required field 'model'")

    if not file_bytes:
        raise ValidationError(message="Missing required field 'file'")

    temperature = 0.0
    try:
        temperature = float(_get_str("temperature", "0.0"))
    except ValueError:
        raise ValidationError(message="Invalid temperature value. Must be a number.") from None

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
        "language": _get_str("language") or None,
        "prompt": _get_str("prompt") or None,
        "response_format": _get_str("response_format", "json"),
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
