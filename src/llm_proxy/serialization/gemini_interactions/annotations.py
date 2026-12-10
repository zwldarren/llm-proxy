"""Shared inline-annotation conversion for the Gemini Interactions API.

Converts content ``annotations`` (referenced from ``model_output`` items and
``text_annotation_delta`` stream events) into OpenAI-style dicts, used by both
the response parser and the streaming converter. ``url_citation``,
``file_citation`` and ``place_citation`` convert; ``word_info`` (ASR timing) and
image annotations have no client-side citation shape and are skipped.

Offsets are bytes like generateContent's citations while OpenAI wants characters,
so they are converted through the UTF-8 decoding of the annotated text.
"""

from typing import Any

from llm_proxy.models.types import UrlCitation


def _byte_offset_to_char(text: str, byte_offset: int) -> int:
    """Convert a UTF-8 byte offset into a character offset within *text*."""
    if byte_offset <= 0:
        return 0
    encoded = text.encode("utf-8")
    return len(encoded[:byte_offset].decode("utf-8", errors="ignore"))


def _offset(annotation: dict[str, Any], key: str, text: str, default: int) -> int:
    value = annotation.get(key)
    if value is None:
        return default
    try:
        return _byte_offset_to_char(text, int(value))
    except TypeError, ValueError:
        return default


def content_annotations_to_openai(annotations: list[Any], text: str) -> list[dict[str, Any]] | None:
    """Convert Interactions annotations to OpenAI-style dicts, or ``None`` when
    none of them convert.
    """
    converted: list[dict[str, Any]] = []
    end_index = len(text)
    for anno in annotations:
        if not isinstance(anno, dict):
            continue
        anno_type = anno.get("type")
        start_index = _offset(anno, "start_index", text, 0)
        anno_end = _offset(anno, "end_index", text, end_index)
        if anno_type == "url_citation":
            # The migration guide emits "uri" while the API reference says
            # "url"; accept both (mirrors the legacy annotation extractor).
            url = anno.get("url") or anno.get("uri")
            if not url:
                continue
            citation = UrlCitation(
                url=url,
                title=anno.get("title", ""),
                start_index=start_index,
                end_index=anno_end,
            )
            converted.append({"type": "url_citation", "url_citation": citation.__dict__})
        elif anno_type == "file_citation":
            file_citation: dict[str, Any] = {
                "file_id": anno.get("media_id") or anno.get("document_uri") or anno.get("source"),
                "filename": anno.get("file_name"),
                "document_uri": anno.get("document_uri"),
                "page_number": anno.get("page_number"),
                "start_index": start_index,
                "end_index": anno_end,
            }
            converted.append(
                {
                    "type": "file_citation",
                    **{k: v for k, v in file_citation.items() if v is not None},
                }
            )
        elif anno_type == "place_citation":
            place_citation: dict[str, Any] = {
                "place_id": anno.get("place_id"),
                "name": anno.get("name"),
                "url": anno.get("url"),
                "start_index": start_index,
                "end_index": anno_end,
            }
            converted.append(
                {
                    "type": "place_citation",
                    **{k: v for k, v in place_citation.items() if v is not None},
                }
            )
    return converted or None
