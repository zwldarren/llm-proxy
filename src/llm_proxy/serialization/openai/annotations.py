"""Chat Completions annotation normalization.

Responses and OpenAI-compatible providers emit flat URL annotations while the
Chat wire nests the required range/title fields under ``url_citation``.
"""

from typing import Any


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def normalize_chat_annotation(citation: Any, *, offset: int = 0) -> dict[str, Any] | None:
    """Return a schema-valid Chat annotation, or None when no range is known.

    Non-URL citations are extension objects and pass through unchanged. A URL
    citation without a trustworthy character range cannot be represented on the
    Chat wire without fabricating coordinates, so callers render its visible
    link text instead.
    """
    if not isinstance(citation, dict):
        return None
    if citation.get("type") != "url_citation":
        return citation
    inner = citation.get("url_citation")
    source = inner if isinstance(inner, dict) else citation
    url = source.get("url") or source.get("uri") or citation.get("url")
    if not isinstance(url, str) or not url:
        return None
    title = source.get("title")
    if not isinstance(title, str):
        title = ""
    start = _as_int(source.get("start_index"))
    end = _as_int(source.get("end_index"))
    if start is None or end is None:
        return None
    adjusted_start = start + offset
    adjusted_end = max(start, end) + offset
    return {
        "type": "url_citation",
        "url_citation": {
            "start_index": adjusted_start,
            "end_index": adjusted_end,
            "url": url,
            "title": title,
        },
    }


def annotation_visible_link(citation: Any) -> str | None:
    """Markdown source link for a URL annotation without usable range fields."""
    if not isinstance(citation, dict) or citation.get("type") != "url_citation":
        return None
    inner = citation.get("url_citation")
    source = inner if isinstance(inner, dict) else citation
    url = source.get("url") or source.get("uri") or citation.get("url")
    if not isinstance(url, str) or not url:
        return None
    title = source.get("title")
    label = title if isinstance(title, str) and title else url
    return f"[{label}]({url})"


__all__ = ["annotation_visible_link", "normalize_chat_annotation"]
