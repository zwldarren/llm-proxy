"""Content parts on the Responses wire, built from unified media blocks.

The Open Responses protocol serializer (rebuilding stored input for the client)
and the OpenAI Responses provider serializer (building the upstream body) emit
the same ``input_audio`` and ``input_video_reference`` shapes, so the builders
here are their single definition. Protocol code may import this module: it is a
dialect helper, not a provider adapter (ADR-0009).
"""

from typing import Any

from llm_proxy.models import AudioBlock, VideoBlock


def audio_input_part(block: AudioBlock, *, keep_remote_url: bool = False) -> dict[str, Any] | None:
    """``input_audio`` part for an audio block, or None when the wire cannot carry it.

    ``keep_remote_url`` restores the URL the client itself sent: the protocol's
    own rebuild must echo it, while the OpenAI upstream rejects a non-``data:``
    ``audio_url``.
    """
    source = block.source
    part: dict[str, Any] = {"type": "input_audio"}
    if source.type == "file_id":
        part["file_id"] = source.data
    elif source.type == "base64":
        part["audio_url"] = f"data:{source.media_type or 'audio/wav'};base64,{source.data}"
    elif source.type == "url":
        if not keep_remote_url:
            return None
        part["audio_url"] = source.data
    else:
        return None
    # ``sample_rate`` has no AudioSource field, so raw PCM's format object rides
    # the block extra and is replayed verbatim.
    format_descriptor = block.extra.get("format")
    if format_descriptor is not None:
        part["format"] = format_descriptor
    return part


def video_reference_part(block: VideoBlock) -> dict[str, Any] | None:
    """``input_video_reference`` part for a reference source, else None.

    The source type names the wire field: ``file_id`` for an uploaded video,
    ``video_id`` for a handle the caller owns and answers ``video_read_call`` for.
    """
    source = block.source
    if source.type not in ("file_id", "video_id"):
        return None
    part: dict[str, Any] = {"type": "input_video_reference", source.type: source.data}
    if block.extra.get("execution") is not None:
        part["execution"] = block.extra["execution"]
    return part
