"""Request type constants for type-safe request routing."""

from enum import StrEnum


class RequestType(StrEnum):
    CHAT = "chat"
    EMBEDDING = "embedding"
    RERANK = "rerank"
    IMAGE_GENERATION = "image_generation"
    IMAGE_EDIT = "image_edit"
    SPEECH = "speech"
    TRANSCRIPTION = "transcription"
    TRANSLATION = "translation"
    SYSTEMONE = "systemone"
    DECISIONS = "decisions"


def coerce_request_type(value: object) -> RequestType | None:
    """Normalize a request-type value to :class:`RequestType`, or ``None``.

    Accepts an enum member, the wire string the internal models carry
    (``"embedding"``), or ``None``; anything else is not a request type.
    """
    try:
        return RequestType(value)
    except (ValueError, TypeError) as _:
        return None
