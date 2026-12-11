"""Gemini ``contents`` media inlining: client-supplied URLs to ``inline_data``.

Gemini fetches video URLs server-side but expects image and audio bytes inline, so
every part carrying a ``file_data`` URI is rewritten here before the request leaves
the proxy. The download budget is the shared per-request one
(:class:`~llm_proxy.http.media.RequestDownloads`); this module owns only the Gemini
wire walk over ``parts``, including the parts nested under
``functionResponse.parts``.
"""

from collections.abc import Iterator
from typing import Any

from llm_proxy.core.utils import as_http_url, parse_data_uri
from llm_proxy.http.client import AsyncSession
from llm_proxy.http.media import RequestDownloads


def _iter_gemini_media_parts(
    contents: list[dict[str, Any]],
) -> Iterator[tuple[list[dict[str, Any]], int, dict[str, Any]]]:
    """Yield ``(containing_list, index, part)`` for every part that can carry ``file_data``.

    Covers both a turn's own parts and the parts nested under
    ``functionResponse.parts`` (Gemini 3 multimodal tool output), which the
    ``contents`` walk alone would miss.
    """
    for msg in contents:
        parts = msg.get("parts") if isinstance(msg, dict) else None
        if isinstance(parts, list):
            yield from _iter_part_lists(parts)


def _iter_part_lists(
    parts: list[dict[str, Any]],
) -> Iterator[tuple[list[dict[str, Any]], int, dict[str, Any]]]:
    for idx, part in enumerate(parts):
        if not isinstance(part, dict):
            continue
        yield parts, idx, part
        function_response = part.get("functionResponse")
        if isinstance(function_response, dict):
            nested = function_response.get("parts")
            if isinstance(nested, list):
                yield from _iter_part_lists(nested)


async def inline_gemini_contents_media(
    contents: list[dict[str, Any]], client: AsyncSession
) -> list[dict[str, Any]]:
    """Download HTTP(S) image/audio URLs in Gemini ``contents`` into ``inline_data``.

    Video URLs pass through untouched (Gemini fetches them server-side). Failed
    downloads drop the individual part rather than forwarding an unfetchable URL.
    """
    download_tasks: list[str] = []
    for _, _, part in _iter_gemini_media_parts(contents):
        file_data = part.get("file_data")
        if not isinstance(file_data, dict):
            continue
        file_uri = as_http_url(file_data.get("file_uri"))
        if file_uri is None:
            continue
        mime_type = file_data.get("mime_type")
        if isinstance(mime_type, str) and mime_type.startswith("video/"):
            # Gemini fetches video URLs server-side.
            continue
        download_tasks.append(file_uri)

    if not download_tasks:
        return contents

    outcomes = await RequestDownloads().gather(client, download_tasks)
    url_to_data: dict[str, str | None] = {
        url: (outcome[0] if isinstance(outcome, tuple) else None)
        for url, outcome in outcomes.items()
    }

    drop_indexes: dict[int, tuple[list[dict[str, Any]], list[int]]] = {}
    for parts, idx, part in _iter_gemini_media_parts(contents):
        file_data = part.get("file_data")
        if not isinstance(file_data, dict):
            continue
        file_uri = file_data.get("file_uri")
        if not isinstance(file_uri, str) or file_uri not in url_to_data:
            continue
        data_url = url_to_data[file_uri]
        if data_url is None:
            entry = drop_indexes.get(id(parts))
            if entry is None:
                entry = (parts, [])
                drop_indexes[id(parts)] = entry
            entry[1].append(idx)
            continue
        parsed = parse_data_uri(data_url)
        mime_type, data = parsed if parsed else ("image/png", "")
        part.pop("file_data", None)
        part["inline_data"] = {"mime_type": mime_type or "image/png", "data": data}

    for parts, indexes in drop_indexes.values():
        for idx in sorted(indexes, reverse=True):
            parts.pop(idx)

    return contents


__all__ = ["inline_gemini_contents_media"]
