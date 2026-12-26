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


def url_citation_visible_text(citation: Any) -> str | None:
    """A markdown link carrying a provider URL annotation's URL and title.

    Anthropic citations must point at a real input document or server-tool
    search result; a bare OpenAI ``url_citation`` cannot prove either, so the
    URL is kept visible in the answer text instead of fabricating a location.
    """
    if not isinstance(citation, dict) or citation.get("type") != "url_citation":
        return None
    inner = citation.get("url_citation")
    source = inner if isinstance(inner, dict) else citation
    url = source.get("url") or source.get("uri")
    if not isinstance(url, str) or not url:
        return None
    title = source.get("title") or url
    return f"[{title}]({url})"


def to_anthropic_citation(citation: Any, text: str = "") -> dict[str, Any] | None:
    """Translate one citation/annotation dict into an Anthropic citation shape.

    Anthropic citation types pass through untouched. A ``url_citation`` has no
    trustworthy document index or encrypted index here, so it returns ``None``
    (the caller renders :func:`url_citation_visible_text` instead); unknown
    dicts are returned unchanged so nothing is dropped.
    """
    if not isinstance(citation, dict):
        return None
    citation_type = citation.get("type")
    if citation_type in ANTHROPIC_CITATION_TYPES:
        return citation
    if citation_type == "url_citation":
        return None
    return citation


__all__ = ["ANTHROPIC_CITATION_TYPES", "to_anthropic_citation", "url_citation_visible_text"]
