"""OpenAI audio translation protocol endpoint."""

from typing import Any

from fastapi import Request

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


class _TranslationRequestWrapper(AudioRequestWrapper):
    audio_kind = "translation"


async def parse_translation_request(fastapi_request: Request) -> Any:
    form, file_bytes, filename = await read_audio_form(fastapi_request)
    model = require_model_and_file(form, file_bytes)
    temperature = parse_temperature(form)

    data: dict[str, Any] = {
        "model": model,
        "prompt": form_str(form, "prompt") or None,
        "response_format": form_str(form, "response_format", "json"),
        "temperature": temperature,
    }

    # Unknown form fields stay flat so the serializer can lift them into
    # ``InternalTranslationRequest.extra``.
    known_fields = {"model", "file", "prompt", "response_format", "temperature"}
    for key, val in form.multi_items():
        if key not in known_fields and isinstance(val, str):
            data[key] = val

    return _TranslationRequestWrapper(
        data={k: v for k, v in data.items() if v is not None},
        file=file_bytes,
        filename=filename,
    )


translation_protocol = ProtocolEndpoint(
    name="translation",
    paths=["/v1/audio/translations"],
    request_model=None,
    parse_http_request=parse_translation_request,
    tags=["audio"],
)


__all__ = ["translation_protocol"]
