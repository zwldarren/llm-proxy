"""Project OpenAI-style ``url_citation`` annotations onto Anthropic citations.

Other providers' search grounding emits open-ended ``url_citation`` annotations
(nested ``url_citation`` object or flat URL fields), which are not members of
Anthropic's typed response citation union. They are translated to a
``char_location`` citation with the cited text slice so schema-validating
Anthropic clients can consume them. Citations already in an Anthropic shape pass
through untouched.
"""

from typing import Any

ANTHROPIC_CITATION_TYPES: frozenset[str] = frozenset(
    {
        "char_location",
        "page_location",
        "content_block_location",
        "web_search_result_location",
        "search_result_location",
    }
)


def _as_int(value: Any, default: int) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    try:
        return int(value)
    except TypeError, ValueError:
        return default


def to_anthropic_citation(citation: Any, text: str = "") -> dict[str, Any] | None:
    """Translate one citation/annotation dict into an Anthropic citation shape.

    Returns ``None`` for an unusable ``url_citation`` (no URL); unknown dicts
    without an Anthropic type are returned unchanged so nothing is dropped.
    """
    if not isinstance(citation, dict):
        return None
    citation_type = citation.get("type")
    if citation_type in ANTHROPIC_CITATION_TYPES:
        return citation
    if citation_type != "url_citation":
        return citation
    inner = citation.get("url_citation")
    source = inner if isinstance(inner, dict) else citation
    url = source.get("url") or source.get("uri")
    if not isinstance(url, str) or not url:
        return None
    title = source.get("title") or url
    start = _as_int(source.get("start_index", source.get("startIndex")), 0)
    end_value = source.get("end_index", source.get("endIndex"))
    end = _as_int(end_value, len(text)) if end_value is not None else len(text)
    start = max(0, min(start, len(text)))
    end = max(start, min(end, len(text)))
    return {
        "type": "char_location",
        "cited_text": text[start:end] if text else "",
        "document_index": 0,
        "document_title": str(title),
        "file_id": url,
        "start_char_index": start,
        "end_char_index": end,
    }


__all__ = ["ANTHROPIC_CITATION_TYPES", "to_anthropic_citation"]
