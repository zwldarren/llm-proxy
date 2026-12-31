"""Codex standalone web search (``POST /v1/alpha/search``) engine and wire models.

Codex's ``web.run`` tool posts a :class:`AlphaSearchRequest` to
``{base_url}/alpha/search`` and reads :class:`AlphaSearchResponse.output` as the
model-visible tool result (``results`` is forwarded out-of-band for UI display).
Failures are reported inside ``output`` with HTTP 200 so Codex does not abort
the turn.
"""

import asyncio
import re
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urljoin, urlparse

from pydantic import BaseModel, ConfigDict, Field

from llm_proxy.core.context import RequestUserContext
from llm_proxy.core.exceptions import ValidationError, WebSearchError
from llm_proxy.http.client import AsyncSession, validate_server_url
from llm_proxy.observability.logger import get_logger

from .interceptor import WebSearchInterceptor
from .provider import (
    SearchResult,
    WebSearchToolConfig,
    domain_filters_from_config,
    is_url_allowed,
)

logger = get_logger(__name__)

#: All accepted paths for Codex's ``web.run`` endpoint (canonical plus
#: base_url-tolerant aliases). Shared with auth/ACL middleware so non-``/v1/``
#: aliases get the same gates.
ALPHA_SEARCH_PATHS: frozenset[str] = frozenset(
    {
        "/v1/alpha/search",
        "/alpha/search",
        "/v1/v1/alpha/search",
        "/codex/v1/alpha/search",
    }
)

_MAX_QUERIES_PER_CALL = 6
_MAX_FETCH_BYTES = 1_048_576  # 1 MiB cap per fetched page
_DEFAULT_FETCH_TIMEOUT = 15.0
_DEFAULT_MAX_OUTPUT_CHARS = 16_000
_MIN_OUTPUT_CHARS = 500
_MAX_OUTPUT_CHARS = 64_000
_DEFAULT_OPEN_LINES = 80
_FIND_CONTEXT_LINES = 2
_MAX_FIND_MATCHES = 12
_MAX_LINKS_PER_PAGE = 200

_ALLOWED_CONTENT_TYPES = (
    "text/html",
    "application/xhtml+xml",
    "text/plain",
    "text/markdown",
    "application/json",
    "text/xml",
    "application/xml",
)

_BLOCK_TAGS = frozenset(
    {
        "p",
        "div",
        "section",
        "article",
        "header",
        "footer",
        "main",
        "nav",
        "aside",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "li",
        "tr",
        "br",
        "hr",
        "pre",
        "blockquote",
        "table",
        "dt",
        "dd",
    }
)
_SKIP_TAGS = frozenset({"script", "style", "noscript", "svg", "iframe", "template"})
_CHARSET_RE = re.compile(r"charset=([^\s;\"']+)", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")
_UNSUPPORTED_COMMANDS = ("screenshot", "finance", "weather", "sports", "time")


class SearchQuery(BaseModel):
    model_config = ConfigDict(extra="ignore")

    q: str = ""
    recency: int | None = None
    domains: list[str] | None = None


class OpenOperation(BaseModel):
    model_config = ConfigDict(extra="ignore")

    ref_id: str
    lineno: int | None = None


class ClickOperation(BaseModel):
    model_config = ConfigDict(extra="ignore")

    ref_id: str
    id: int


class FindOperation(BaseModel):
    model_config = ConfigDict(extra="ignore")

    ref_id: str
    pattern: str


class SearchCommands(BaseModel):
    model_config = ConfigDict(extra="ignore")

    search_query: list[SearchQuery] | None = None
    literature_search_query: list[SearchQuery] | None = None
    image_query: list[SearchQuery] | None = None
    open: list[OpenOperation] | None = None
    click: list[ClickOperation] | None = None
    find: list[FindOperation] | None = None
    screenshot: list[dict[str, Any]] | None = None
    finance: list[dict[str, Any]] | None = None
    weather: list[dict[str, Any]] | None = None
    sports: list[dict[str, Any]] | None = None
    time: list[dict[str, Any]] | None = None
    response_length: str | None = None


class SearchFilters(BaseModel):
    model_config = ConfigDict(extra="ignore")

    allowed_domains: list[str] | None = None
    blocked_domains: list[str] | None = None


class SearchSettings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    user_location: dict[str, Any] | None = None
    search_context_size: str | None = None
    filters: SearchFilters | None = None
    image_settings: dict[str, Any] | None = None
    allowed_callers: list[str] | None = None
    external_web_access: bool | str | dict[str, Any] | None = None


class AlphaSearchRequest(BaseModel):
    """Permissive view of Codex's ``SearchRequest``."""

    model_config = ConfigDict(extra="ignore")

    id: str = ""
    model: str = ""
    reasoning: dict[str, Any] | None = None
    input: str | list[Any] | None = None
    commands: SearchCommands | None = None
    settings: SearchSettings | None = None
    max_output_tokens: int | None = None


class AlphaSearchResponse(BaseModel):
    """Codex ``SearchResponse`` wire shape."""

    encrypted_output: str | None = None
    output: str
    results: list[dict[str, Any]] | None = Field(default=None)


@dataclass(slots=True)
class PageSnapshot:
    url: str
    title: str
    lines: list[str]
    links: dict[int, tuple[str, str]]
    fetched_at: float


@dataclass(slots=True)
class _SessionState:
    turn: int = 0
    refs: dict[str, str] = field(default_factory=dict)
    pages: dict[str, PageSnapshot] = field(default_factory=dict)
    cached_queries: dict[str, tuple[list[SearchResult], float]] = field(default_factory=dict)
    updated_at: float = field(default_factory=time.monotonic)


class AlphaSearchSessionCache:
    """Bounded in-memory ref/page cache scoped by ``(owner, session_id)``."""

    def __init__(
        self,
        *,
        max_sessions: int = 256,
        max_pages_per_session: int = 32,
        ttl_seconds: float = 1800.0,
    ) -> None:
        self._max_sessions = max_sessions
        self._max_pages_per_session = max_pages_per_session
        self._ttl_seconds = ttl_seconds
        self._sessions: OrderedDict[tuple[str, str], _SessionState] = OrderedDict()

    def _evict(self, now: float) -> None:
        expired = [
            key
            for key, state in self._sessions.items()
            if now - state.updated_at > self._ttl_seconds
        ]
        for key in expired:
            del self._sessions[key]
        while len(self._sessions) > self._max_sessions:
            self._sessions.popitem(last=False)

    def _get(self, owner: str, session_id: str) -> _SessionState:
        now = time.monotonic()
        self._evict(now)
        key = (owner or "_anon", session_id or "_default")
        state = self._sessions.get(key)
        if state is None:
            state = _SessionState(updated_at=now)
            self._sessions[key] = state
        else:
            state.updated_at = now
            self._sessions.move_to_end(key)
        return state

    def next_turn(self, owner: str, session_id: str) -> int:
        state = self._get(owner, session_id)
        turn = state.turn
        state.turn += 1
        return turn

    def register_ref(self, owner: str, session_id: str, ref_id: str, url: str) -> None:
        state = self._get(owner, session_id)
        state.refs[ref_id] = url
        # Keep the ref map bounded across long sessions.
        while len(state.refs) > 512:
            oldest = next(iter(state.refs))
            del state.refs[oldest]

    def resolve_ref(self, owner: str, session_id: str, ref_id: str) -> str | None:
        state = self._get(owner, session_id)
        if ref_id in state.refs:
            return state.refs[ref_id]
        if ref_id in state.pages:
            return state.pages[ref_id].url
        return None

    def get_page(self, owner: str, session_id: str, key: str) -> PageSnapshot | None:
        state = self._get(owner, session_id)
        url = state.refs.get(key, key)
        page = state.pages.get(url)
        if page is None:
            return None
        if time.monotonic() - page.fetched_at > self._ttl_seconds:
            del state.pages[url]
            return None
        return page

    def store_page(
        self, owner: str, session_id: str, ref_id: str | None, page: PageSnapshot
    ) -> None:
        state = self._get(owner, session_id)
        if ref_id:
            state.refs[ref_id] = page.url
        state.pages[page.url] = page
        while len(state.pages) > self._max_pages_per_session:
            oldest = next(iter(state.pages))
            del state.pages[oldest]

    def get_cached_query(
        self, owner: str, session_id: str, cache_key: str
    ) -> list[SearchResult] | None:
        state = self._get(owner, session_id)
        entry = state.cached_queries.get(cache_key)
        if entry is None:
            return None
        results, stored_at = entry
        if time.monotonic() - stored_at > self._ttl_seconds:
            del state.cached_queries[cache_key]
            return None
        return results

    def store_cached_query(
        self, owner: str, session_id: str, cache_key: str, results: list[SearchResult]
    ) -> None:
        state = self._get(owner, session_id)
        state.cached_queries[cache_key] = (results, time.monotonic())
        while len(state.cached_queries) > 64:
            oldest = next(iter(state.cached_queries))
            del state.cached_queries[oldest]


class _HTMLToTextExtractor(HTMLParser):
    """Minimal stdlib HTML-to-text extractor preserving line breaks and links."""

    def __init__(self, base_url: str) -> None:
        super().__init__(convert_charrefs=True)
        self._base_url = base_url
        self._skip_depth = 0
        self._in_title = False
        self._in_pre = False
        self._title_parts: list[str] = []
        self._lines: list[str] = []
        self._current: list[str] = []
        self._active_link_href: str | None = None
        self._active_link_text: list[str] = []
        self.links: dict[int, tuple[str, str]] = {}
        self._url_to_link_id: dict[str, int] = {}

    def _flush_line(self) -> None:
        raw = "".join(self._current)
        self._current.clear()
        if self._in_pre:
            self._lines.append(raw.rstrip())
            return
        collapsed = _WHITESPACE_RE.sub(" ", raw).strip()
        if collapsed:
            self._lines.append(collapsed)

    def _register_link(self, href: str, label: str) -> int | None:
        absolute = urljoin(self._base_url, href)
        parsed = urlparse(absolute)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return None
        existing = self._url_to_link_id.get(absolute)
        if existing is not None:
            return existing
        if len(self.links) >= _MAX_LINKS_PER_PAGE:
            return None
        link_id = len(self.links) + 1
        clean_label = _WHITESPACE_RE.sub(" ", label).strip() or absolute
        self.links[link_id] = (clean_label[:120], absolute)
        self._url_to_link_id[absolute] = link_id
        return link_id

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if tag == "title":
            self._in_title = True
        elif tag == "pre":
            self._flush_line()
            self._in_pre = True
        elif tag in _BLOCK_TAGS:
            self._flush_line()
            if tag == "li":
                self._current.append("- ")
        elif tag == "a":
            href = dict(attrs).get("href")
            if href:
                self._active_link_href = href
                self._active_link_text = []

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in _SKIP_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return
        if tag == "title":
            self._in_title = False
        elif tag == "pre":
            self._flush_line()
            self._in_pre = False
        elif tag == "a" and self._active_link_href is not None:
            label = "".join(self._active_link_text)
            link_id = self._register_link(self._active_link_href, label)
            if link_id is not None:
                self._current.append(f" [link {link_id}]")
            self._active_link_href = None
            self._active_link_text = []
        elif tag in _BLOCK_TAGS:
            self._flush_line()

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self._title_parts.append(data)
            return
        if self._active_link_href is not None:
            self._active_link_text.append(data)
        self._current.append(data)

    def build(self) -> PageSnapshot:
        self._flush_line()
        title = _WHITESPACE_RE.sub(" ", "".join(self._title_parts)).strip()
        return PageSnapshot(
            url=self._base_url,
            title=title,
            lines=self._lines,
            links=self.links,
            fetched_at=time.monotonic(),
        )


def _decode_body(raw: bytes, content_type: str) -> str:
    match = _CHARSET_RE.search(content_type)
    charset = match.group(1) if match else "utf-8"
    try:
        return raw.decode(charset, errors="replace")
    except LookupError:
        return raw.decode("utf-8", errors="replace")


def _extract_page(url: str, raw: bytes, content_type: str) -> PageSnapshot:
    media = content_type.split(";", 1)[0].strip().lower()
    text = _decode_body(raw, content_type)
    if media in {"text/html", "application/xhtml+xml"}:
        parser = _HTMLToTextExtractor(url)
        parser.feed(text)
        parser.close()
        return parser.build()
    lines = [line.rstrip() for line in text.splitlines()]
    return PageSnapshot(url=url, title="", lines=lines, links={}, fetched_at=time.monotonic())


def _is_literal_url(value: str) -> bool:
    parsed = urlparse(value)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _live_access_allowed(settings: SearchSettings | None) -> bool:
    if settings is None or settings.external_web_access is None:
        return True
    access = settings.external_web_access
    if isinstance(access, bool):
        return access
    if isinstance(access, str):
        return access.lower() != "cached"
    if isinstance(access, dict):
        mode = access.get("mode")
        if isinstance(mode, str):
            return mode.lower() != "cached"
    return True


def _output_char_budget(max_output_tokens: int | None) -> int:
    if max_output_tokens is None or max_output_tokens <= 0:
        return _DEFAULT_MAX_OUTPUT_CHARS
    return max(_MIN_OUTPUT_CHARS, min(max_output_tokens * 4, _MAX_OUTPUT_CHARS))


def _truncate_output(text: str, budget: int) -> str:
    if len(text) <= budget:
        return text
    cutoff = text.rfind("\n", 0, budget)
    if cutoff < budget // 2:
        cutoff = budget
    return f"{text[:cutoff].rstrip()}\n\n[output truncated to fit budget]"


def _merge_allowed_domains(
    query_domains: list[str] | None, settings_domains: list[str] | None
) -> list[str] | None:
    def _norm(value: str) -> str:
        cleaned = value.strip().lower().rstrip(".")
        return cleaned.removeprefix("www.")

    q_list = [d for raw in (query_domains or []) if (d := _norm(raw))]
    s_list = [d for raw in (settings_domains or []) if (d := _norm(raw))]
    if q_list and s_list:
        intersection: list[str] = []
        for qd in q_list:
            if any(qd == sd or qd.endswith(f".{sd}") for sd in s_list):
                intersection.append(qd)
        for sd in s_list:
            if any(sd.endswith(f".{qd}") for qd in q_list) and sd not in intersection:
                intersection.append(sd)
        # Keep the empty intersection explicit with a sentinel so unauthorized
        # domains cannot leak through when both lists are disjoint.
        return intersection or ["__no_matching_domain__"]
    return q_list or s_list or None


def _normalized_user_location(settings: SearchSettings | None) -> dict[str, str] | None:
    if settings is None or not isinstance(settings.user_location, dict):
        return None
    loc = {
        k: str(v)
        for k, v in settings.user_location.items()
        if k in {"country", "region", "city", "timezone"} and v
    }
    return loc or None


async def fetch_page(
    client: AsyncSession, url: str, *, timeout: float = _DEFAULT_FETCH_TIMEOUT
) -> PageSnapshot:
    """Fetch and extract a web page with SSRF validation and bounded streaming read."""
    await asyncio.to_thread(validate_server_url, url, label="web page URL", fail_closed=True)
    response = await client.get(
        url,
        stream=True,
        timeout=timeout,
        headers={
            "Accept": (
                "text/html,application/xhtml+xml,text/plain,text/markdown,"
                "application/json;q=0.8,*/*;q=0.1"
            ),
        },
    )
    async with response:
        response.raise_for_status()
        content_type = response.headers.get("content-type", "text/plain")
        media = content_type.split(";", 1)[0].strip().lower()
        if media and media not in _ALLOWED_CONTENT_TYPES:
            raise ValidationError(message=f"Unsupported content type '{media}' for {url}")
        buf = bytearray()
        async for chunk in response.aiter_bytes():
            remaining = _MAX_FETCH_BYTES - len(buf)
            if remaining <= 0:
                break
            buf.extend(chunk[:remaining])
        return _extract_page(url, bytes(buf), content_type)


PageFetcher = Callable[[str], Awaitable[PageSnapshot]]


def _format_page_window(ref_id: str, page: PageSnapshot, lineno: int | None) -> str:
    header = [f"[{ref_id}] {page.title or page.url}", f"URL: {page.url}"]
    if not page.lines:
        return "\n".join([*header, "(empty page)"])
    total = len(page.lines)
    start = max(1, lineno or 1)
    if start > total:
        start = max(1, total - _DEFAULT_OPEN_LINES + 1)
    end = min(total, start + _DEFAULT_OPEN_LINES - 1)
    body = [f"L{idx}: {page.lines[idx - 1]}" for idx in range(start, end + 1)]
    footer: list[str] = [f"Lines {start}-{end} of {total}"]
    if end < total:
        footer.append(f"Use open with ref_id='{ref_id}' and lineno={end + 1} to read more.")
    return "\n".join([*header, "", *body, "", *footer])


def _format_find_matches(ref_id: str, page: PageSnapshot, pattern: str) -> str:
    needle = pattern.lower()
    if not needle:
        return f"[{ref_id}] Empty search pattern."
    matches: list[int] = [
        idx for idx, line in enumerate(page.lines, start=1) if needle in line.lower()
    ]
    header = [f"[{ref_id}] Find '{pattern}' in {page.title or page.url}", f"URL: {page.url}"]
    if not matches:
        return "\n".join([*header, f"No matches found ({len(page.lines)} lines scanned)."])
    shown: list[str] = []
    seen_lines: set[int] = set()
    for match_line in matches[:_MAX_FIND_MATCHES]:
        lo = max(1, match_line - _FIND_CONTEXT_LINES)
        hi = min(len(page.lines), match_line + _FIND_CONTEXT_LINES)
        if shown:
            shown.append("---")
        for idx in range(lo, hi + 1):
            if idx in seen_lines:
                continue
            seen_lines.add(idx)
            prefix = ">" if idx == match_line else " "
            shown.append(f"{prefix}L{idx}: {page.lines[idx - 1]}")
    summary = f"Found {len(matches)} matching line(s)."
    if len(matches) > _MAX_FIND_MATCHES:
        summary += f" Showing first {_MAX_FIND_MATCHES}."
    return "\n".join([*header, summary, "", *shown])


def _format_search_results(
    query: str,
    results: list[SearchResult],
    turn: int,
    start_idx: int,
    *,
    owner: str,
    session_id: str,
    cache: AlphaSearchSessionCache,
) -> tuple[str, list[dict[str, Any]], int]:
    lines = [f"Search: {query}"]
    structured: list[dict[str, Any]] = []
    idx = start_idx
    if not results:
        lines.append("No results found.")
        return "\n".join(lines), structured, idx

    for item in results:
        ref_id = f"turn{turn}search{idx}"
        idx += 1
        cache.register_ref(owner, session_id, ref_id, item.url)
        title = item.title or item.url
        meta = f" ({item.page_age})" if item.page_age else ""
        lines.append(f"[{ref_id}] {title}{meta} [wordlim 200]")
        lines.append(f"URL: {item.url}")
        if item.snippet:
            lines.append(item.snippet.strip())
        lines.append("")
        entry: dict[str, Any] = {
            "type": "text_result",
            "ref_id": ref_id,
            "url": item.url,
            "title": title,
        }
        if item.snippet:
            entry["snippet"] = item.snippet.strip()
        if item.page_age:
            entry["pub_date"] = item.page_age
        structured.append(entry)
    return "\n".join(lines).rstrip(), structured, idx


async def _resolve_and_load_page(
    ref_or_url: str,
    *,
    owner: str,
    session_id: str,
    settings: SearchSettings | None,
    cache: AlphaSearchSessionCache,
    fetcher: PageFetcher,
) -> tuple[str, PageSnapshot | None, str | None]:
    resolved_url = cache.resolve_ref(owner, session_id, ref_or_url)
    if resolved_url is None and _is_literal_url(ref_or_url):
        resolved_url = ref_or_url
    if resolved_url is None:
        return (
            ref_or_url,
            None,
            (
                f"Unknown ref_id '{ref_or_url}'. Provide a ref_id from search results "
                "or a full http(s) URL."
            ),
        )

    filters = settings.filters if settings else None
    allowed, blocked = domain_filters_from_config(
        WebSearchToolConfig(
            allowed_domains=filters.allowed_domains if filters else None,
            blocked_domains=filters.blocked_domains if filters else None,
        )
    )
    if not is_url_allowed(resolved_url, allowed, blocked):
        return ref_or_url, None, f"Access to '{resolved_url}' is disallowed by domain filters."

    cached = cache.get_page(owner, session_id, resolved_url)
    if cached is not None:
        return ref_or_url, cached, None

    if not _live_access_allowed(settings):
        return (
            ref_or_url,
            None,
            (
                f"'{resolved_url}' is not in the session cache and "
                "external_web_access is set to cached."
            ),
        )

    try:
        page = await fetcher(resolved_url)
    except ValidationError as exc:
        return ref_or_url, None, f"Could not open '{resolved_url}': {exc.message}"
    except Exception as exc:
        logger.warning(f"Alpha search page fetch failed for '{resolved_url}': {exc}")
        return ref_or_url, None, f"Could not open '{resolved_url}': {exc}"

    ref_key = ref_or_url if not _is_literal_url(ref_or_url) else resolved_url
    cache.store_page(owner, session_id, ref_key if not _is_literal_url(ref_or_url) else None, page)
    return ref_key, page, None


async def execute_alpha_search(
    payload: AlphaSearchRequest,
    *,
    interceptor: WebSearchInterceptor | None,
    user: RequestUserContext | None,
    owner: str,
    http_client: AsyncSession | None = None,
    cache: AlphaSearchSessionCache | None = None,
    page_fetcher: PageFetcher | None = None,
) -> AlphaSearchResponse:
    """Execute Codex ``web.run`` commands and return a ``SearchResponse``."""
    commands = payload.commands
    if commands is None:
        return AlphaSearchResponse(
            output="No web.run commands provided. Pass search_query, open, find, or click."
        )

    if interceptor is None:
        return AlphaSearchResponse(
            output=(
                "Web search is not enabled or configured on this gateway. "
                "Enable a web search provider in Settings -> Web Search to use web.run."
            )
        )

    session_cache = cache if cache is not None else AlphaSearchSessionCache()
    session_id = payload.id or "_default"
    settings = payload.settings
    live_allowed = _live_access_allowed(settings)
    sections: list[str] = []
    structured_results: list[dict[str, Any]] = []

    raw_queries: list[SearchQuery] = [
        *(commands.search_query or []),
        *(commands.literature_search_query or []),
        *(commands.image_query or []),
    ]
    queries = [q for q in raw_queries if q.q and q.q.strip()]
    if len(queries) > _MAX_QUERIES_PER_CALL:
        sections.append(
            f"Note: executed the first {_MAX_QUERIES_PER_CALL} of {len(queries)} queries."
        )
        queries = queries[:_MAX_QUERIES_PER_CALL]

    if queries:
        turn = session_cache.next_turn(owner, session_id)
        ref_idx = 0
        seen_urls: set[str] = set()
        filters = settings.filters if settings else None
        user_location = _normalized_user_location(settings)
        context_size = settings.search_context_size if settings else None

        for item in queries:
            q_text = item.q.strip()
            allowed_domains = _merge_allowed_domains(
                item.domains, filters.allowed_domains if filters else None
            )
            blocked_domains = filters.blocked_domains if filters else None
            tool_config = WebSearchToolConfig(
                allowed_domains=allowed_domains,
                blocked_domains=blocked_domains,
                user_location=user_location,
                search_context_size=context_size,
                external_web_access=live_allowed,
                recency=item.recency,
            )
            cache_key = (
                f"{q_text}|{item.recency}|{sorted(allowed_domains or [])}|"
                f"{sorted(blocked_domains or [])}"
            )
            if not live_allowed:
                cached = session_cache.get_cached_query(owner, session_id, cache_key)
                if cached is None:
                    sections.append(
                        f"Search: {q_text}\n"
                        "No cached results available (external_web_access is set to cached)."
                    )
                    continue
                found = cached
            else:
                try:
                    response = await interceptor.run_search(q_text, tool_config, user=user)
                    found = response.results
                except WebSearchError as exc:
                    sections.append(f"Search: {q_text}\nSearch failed: {exc.message}")
                    continue
                except Exception as exc:
                    logger.error(f"Alpha search failed for '{q_text}': {exc}", exc_info=True)
                    sections.append(f"Search: {q_text}\nSearch failed: {exc}")
                    continue
                session_cache.store_cached_query(owner, session_id, cache_key, found)

            allowed_set, blocked_set = domain_filters_from_config(tool_config)
            filtered: list[SearchResult] = []
            for res in found:
                if not res.url or not is_url_allowed(res.url, allowed_set, blocked_set):
                    continue
                if res.url in seen_urls:
                    continue
                seen_urls.add(res.url)
                filtered.append(res)

            text, items, ref_idx = _format_search_results(
                q_text,
                filtered,
                turn,
                ref_idx,
                owner=owner,
                session_id=session_id,
                cache=session_cache,
            )
            sections.append(text)
            structured_results.extend(items)

    async def _default_fetcher(url: str) -> PageSnapshot:
        if http_client is None:
            raise ValidationError(message="HTTP client is unavailable for page fetching.")
        return await fetch_page(http_client, url)

    fetcher = page_fetcher if page_fetcher is not None else _default_fetcher

    for op in commands.open or []:
        ref_key, page, err = await _resolve_and_load_page(
            op.ref_id,
            owner=owner,
            session_id=session_id,
            settings=settings,
            cache=session_cache,
            fetcher=fetcher,
        )
        if err is not None or page is None:
            sections.append(err or f"Could not open '{op.ref_id}'.")
            continue
        sections.append(_format_page_window(ref_key, page, op.lineno))
        structured_results.append(
            {
                "type": "text_result",
                "ref_id": ref_key,
                "url": page.url,
                "title": page.title or page.url,
            }
        )

    for op in commands.find or []:
        ref_key, page, err = await _resolve_and_load_page(
            op.ref_id,
            owner=owner,
            session_id=session_id,
            settings=settings,
            cache=session_cache,
            fetcher=fetcher,
        )
        if err is not None or page is None:
            sections.append(err or f"Could not search inside '{op.ref_id}'.")
            continue
        sections.append(_format_find_matches(ref_key, page, op.pattern))

    for op in commands.click or []:
        parent = session_cache.get_page(owner, session_id, op.ref_id)
        if parent is None:
            sections.append(
                f"Cannot click link {op.id} on '{op.ref_id}': open the page first in this session."
            )
            continue
        link = parent.links.get(op.id)
        if link is None:
            sections.append(
                f"Link id {op.id} not found on '{op.ref_id}' "
                f"({len(parent.links)} link(s) available)."
            )
            continue
        label, target_url = link
        ref_key, page, err = await _resolve_and_load_page(
            target_url,
            owner=owner,
            session_id=session_id,
            settings=settings,
            cache=session_cache,
            fetcher=fetcher,
        )
        if err is not None or page is None:
            sections.append(err or f"Could not open link '{label}' ({target_url}).")
            continue
        sections.append(_format_page_window(ref_key, page, 1))
        structured_results.append(
            {
                "type": "text_result",
                "ref_id": ref_key,
                "url": page.url,
                "title": page.title or page.url,
            }
        )

    unsupported = [name for name in _UNSUPPORTED_COMMANDS if getattr(commands, name, None)]
    if unsupported:
        sections.append(
            f"Unsupported web.run command(s) on this gateway: {', '.join(unsupported)}."
        )

    if not sections:
        return AlphaSearchResponse(
            output=(
                "No actionable web.run command provided. Pass search_query, open, find, or click."
            )
        )

    budget = _output_char_budget(payload.max_output_tokens)
    output = _truncate_output("\n\n".join(sections), budget)
    return AlphaSearchResponse(
        output=output,
        results=structured_results or None,
    )


__all__ = [
    "ALPHA_SEARCH_PATHS",
    "AlphaSearchRequest",
    "AlphaSearchResponse",
    "AlphaSearchSessionCache",
    "PageSnapshot",
    "execute_alpha_search",
    "fetch_page",
]
