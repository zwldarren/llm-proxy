"""Shared Gemini annotation extraction: ``citationMetadata``/``groundingMetadata``
to OpenAI ``url_citation`` annotations, used by the response parser and streaming
transformer alike.

Gemini reports citation offsets in bytes while OpenAI uses characters, so offsets
are converted via UTF-8 decoding to keep multi-byte text (e.g. Chinese) aligned.
Grounding citations prefer ``groundingSupports`` (per-segment byte ranges mapping
to ``groundingChunks`` indices); chunks without supports fall back to whole-text
citations as before.
"""

from typing import Any

from llm_proxy.models.types import UrlCitation


def _byte_offset_to_char(text: str, byte_offset: int) -> int:
    """Convert a UTF-8 byte offset into a character offset in *text*; truncated
    multi-byte sequences at the boundary are dropped, matching the API's own
    segment truncation.
    """
    if byte_offset <= 0:
        return 0
    encoded = text.encode("utf-8")
    return len(encoded[:byte_offset].decode("utf-8", errors="ignore"))


def _citation(url: str, title: str, start_index: int, end_index: int) -> dict[str, Any]:
    citation = UrlCitation(
        url=url,
        title=title,
        start_index=start_index,
        end_index=end_index,
    )
    return {"type": "url_citation", "url_citation": citation.__dict__}


def _chunk_source(chunk: Any) -> tuple[str, str] | None:
    """Return ``(url, title)`` for a grounding chunk, or ``None`` when it has none."""
    if not isinstance(chunk, dict):
        return None
    # GroundingChunk variants per schema: web, retrievedContext, maps, image
    # (where sourceUri is the attribution page).
    source = (
        chunk.get("web") or chunk.get("retrievedContext") or chunk.get("maps") or chunk.get("image")
    )
    if not isinstance(source, dict):
        return None
    url = (
        source.get("uri") or source.get("url") or source.get("sourceUri") or source.get("imageUri")
    )
    if not url:
        return None
    return str(url), str(source.get("title", ""))


def citation_metadata_annotations(
    candidate: dict[str, Any], text: str = ""
) -> list[dict[str, Any]]:
    """Convert ``citationMetadata.citationSources`` to OpenAI-style annotations."""
    annotations: list[dict[str, Any]] = []
    end_index = len(text)
    citation_metadata = candidate.get("citationMetadata")
    if not isinstance(citation_metadata, dict):
        return annotations
    for source in citation_metadata.get("citationSources", []) or []:
        if not isinstance(source, dict):
            continue
        url = source.get("uri") or source.get("url")
        if not url:
            continue
        start = _byte_offset_to_char(text, int(source.get("startIndex", 0) or 0))
        end_value = source.get("endIndex")
        end = _byte_offset_to_char(text, int(end_value)) if end_value is not None else end_index
        annotations.append(_citation(str(url), str(source.get("title", "")), start, end))
    return annotations


def _support_annotations(
    chunks: list[Any],
    supports: list[Any],
    text: str,
) -> list[dict[str, Any]]:
    annotations: list[dict[str, Any]] = []
    end_index = len(text)
    for support in supports:
        if not isinstance(support, dict):
            continue
        segment = support.get("segment") if isinstance(support.get("segment"), dict) else {}
        start_raw = segment.get("startIndex", segment.get("start_index"))
        end_raw = segment.get("endIndex", segment.get("end_index"))
        start = _byte_offset_to_char(text, int(start_raw)) if start_raw is not None else 0
        end = _byte_offset_to_char(text, int(end_raw)) if end_raw is not None else end_index
        indices = (
            support.get("groundingChunkIndices") or support.get("grounding_chunk_indices") or []
        )
        if not isinstance(indices, list):
            continue
        seen: set[int] = set()
        for index in indices:
            if not isinstance(index, int) or isinstance(index, bool) or index in seen:
                continue
            seen.add(index)
            if not 0 <= index < len(chunks):
                continue
            source = _chunk_source(chunks[index])
            if source is None:
                continue
            url, title = source
            annotations.append(_citation(url, title, start, end))
    return annotations


def grounding_annotations(
    chunks: Any,
    supports: Any = None,
    text: str = "",
) -> list[dict[str, Any]]:
    """Convert grounding chunks/supports to OpenAI-style annotations.

    With non-empty ``supports`` each support's segment range becomes the citation
    range and its ``groundingChunkIndices`` pick the chunks it supports. Without
    supports every chunk becomes a whole-text citation (the legacy fallback).
    """
    chunk_list = list(chunks) if isinstance(chunks, list) else []
    support_list = list(supports) if isinstance(supports, list) else []
    if support_list:
        return _support_annotations(chunk_list, support_list, text)
    annotations: list[dict[str, Any]] = []
    end_index = len(text)
    for chunk in chunk_list:
        source = _chunk_source(chunk)
        if source is None:
            continue
        url, title = source
        annotations.append(_citation(url, title, 0, end_index))
    return annotations


def _grounding_supports(candidate: dict[str, Any], grounding_metadata: dict[str, Any]) -> Any:
    supports = grounding_metadata.get("groundingSupports")
    if isinstance(supports, list) and supports:
        return supports
    # Some responses place the list on the candidate itself; keep reading both.
    return candidate.get("groundingSupports")


def extract_gemini_annotations(candidate: dict[str, Any], text: str = "") -> list[dict[str, Any]]:
    """Convert Gemini citationMetadata/groundingMetadata to OpenAI-style annotations."""
    annotations = citation_metadata_annotations(candidate, text)
    grounding_metadata = candidate.get("groundingMetadata")
    if isinstance(grounding_metadata, dict):
        annotations.extend(
            grounding_annotations(
                grounding_metadata.get("groundingChunks") or [],
                _grounding_supports(candidate, grounding_metadata),
                text,
            )
        )
    return annotations


__all__ = [
    "citation_metadata_annotations",
    "extract_gemini_annotations",
    "grounding_annotations",
]
