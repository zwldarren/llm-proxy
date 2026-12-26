"""Shared form parsing for the OpenAI audio transcription/translation endpoints."""

from typing import Any, ClassVar

from fastapi import Request
from starlette.datastructures import FormData, UploadFile

from llm_proxy.core.exceptions import ValidationError


class AudioRequestWrapper:
    """Quacks like a Pydantic BaseModel so UnifiedProcessor can handle it.

    Retains the file bytes so fallback reparse can reconstruct the request.
    """

    audio_kind: ClassVar[str]

    def __init__(self, data: dict[str, Any], file: bytes, filename: str) -> None:
        self._data = data
        self.file = file
        self.filename = filename
        self.model = data.get("model", "")

    def model_dump(self, exclude_none: bool = False) -> dict[str, Any]:
        # Include file/filename in raw_request_data so fallback reparse works
        return {
            **self._data,
            "file": self.file,
            "filename": self.filename,
            "_audio_request_kind": self.audio_kind,
        }


async def read_audio_form(request: Request) -> tuple[FormData, bytes, str]:
    """Read the upload and its form fields, defaulting a missing file to empty."""
    form = await request.form()
    file_field = form.get("file")
    if isinstance(file_field, UploadFile):
        file_bytes = await file_field.read()
        filename = file_field.filename or "audio.mp3"
    else:
        file_bytes = b""
        filename = "audio.mp3"
    return form, file_bytes, filename


def form_str(form: FormData, name: str, default: str = "") -> str:
    """Read a string field, falling back when the form carries another type."""
    value = form.get(name, default)
    return value if isinstance(value, str) else default


def require_model_and_file(form: FormData, file_bytes: bytes) -> str:
    """Return the requested model, or reject a form missing its required fields."""
    model = form_str(form, "model")
    if not model:
        raise ValidationError(message="Missing required field 'model'")
    if not file_bytes:
        raise ValidationError(message="Missing required field 'file'")
    return model


def parse_temperature(form: FormData) -> float:
    """Parse the optional temperature field, rejecting a non-numeric value."""
    try:
        return float(form_str(form, "temperature", "0.0"))
    except ValueError:
        raise ValidationError(message="Invalid temperature value. Must be a number.") from None
