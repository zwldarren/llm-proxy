"""Bounded downloads of client-supplied media, one budget per request.

Every path that turns a client-supplied URL into forwarded bytes draws its
budget here: a chat message's ``image_url``, a document ``file_url``, a Decisions
``input_image``, a remote Gemini content part (in
:mod:`llm_proxy.providers.gemini.media`). Each needs the protections only a
shared object can give (a ceiling on concurrent fetches and on the media one
request may retain) on top of the per-URL SSRF validation and size cap in
:func:`~llm_proxy.http.client.download_image_as_base64`. A caller decides what a
missing image means: the Decisions bridge fails the request, chat media degrades
that one part.
"""

import asyncio
from collections.abc import Iterable

from llm_proxy.config.settings import get_settings
from llm_proxy.core.exceptions import ValidationError
from llm_proxy.http.client import (
    DEFAULT_IMAGE_DOWNLOAD_TIMEOUT,
    AsyncSession,
    download_image_as_base64,
)

#: Fetches one request may have in flight, so a request naming many URLs cannot
#: take the whole pooled connection budget.
DEFAULT_DOWNLOAD_CONCURRENCY = 4

#: One download's outcome: the data URL and media type, nothing (an empty body),
#: or the error that stopped it.
DownloadOutcome = tuple[str, str] | None | BaseException


class RequestDownloads:
    """The media downloads one request may run, and the bytes it may retain.

    ``per_download_bytes`` caps a single URL; ``total_bytes`` caps what the
    request keeps inlined. Memory per request is therefore bounded by
    ``total_bytes`` plus the in-flight downloads, at most
    ``concurrency × per_download_bytes``.
    """

    def __init__(
        self,
        *,
        total_bytes: int | None = None,
        per_download_bytes: int | None = None,
        concurrency: int = DEFAULT_DOWNLOAD_CONCURRENCY,
        timeout: float = DEFAULT_IMAGE_DOWNLOAD_TIMEOUT,
    ) -> None:
        http = get_settings().http
        self.total_bytes = http.max_request_download_bytes if total_bytes is None else total_bytes
        self.per_download_bytes = (
            http.max_download_bytes if per_download_bytes is None else per_download_bytes
        )
        self._timeout = timeout
        self._slots = asyncio.Semaphore(max(1, concurrency))
        self._lock = asyncio.Lock()
        self._used = 0

    @property
    def used_bytes(self) -> int:
        """Inlined payload bytes downloaded so far."""
        return self._used

    async def fetch(self, client: AsyncSession, url: str) -> tuple[str, str] | None:
        """Download one URL, charging its payload to the request's budget.

        Raises ``ValidationError`` when inlining it would pass ``total_bytes``.
        """
        async with self._slots:
            downloaded = await download_image_as_base64(
                client, url, timeout=self._timeout, max_bytes=self.per_download_bytes
            )
            if downloaded is None:
                return None
            async with self._lock:
                if self._used + len(downloaded[0]) > self.total_bytes:
                    raise ValidationError(
                        message=(
                            f"The media in this request totals more than the "
                            f"{self.total_bytes}-byte limit "
                            f"(HTTP_MAX_REQUEST_DOWNLOAD_BYTES); '{url}' is over it"
                        )
                    )
                self._used += len(downloaded[0])
            return downloaded

    def retain(self, payload_bytes: int, *, url: str) -> None:
        """Charge copies of a payload the request keeps beyond the download.

        ``fetch`` charges one download per distinct URL, but a URL repeated once
        per part is materialised once per part, so the caller charges the extra
        copies here. Raises ``ValidationError`` past ``total_bytes``.
        """
        if payload_bytes <= 0:
            return
        self._used += payload_bytes
        if self._used > self.total_bytes:
            raise ValidationError(
                message=(
                    f"The media in this request totals more than the "
                    f"{self.total_bytes}-byte limit "
                    f"(HTTP_MAX_REQUEST_DOWNLOAD_BYTES); '{url}' is repeated"
                )
            )

    async def gather(self, client: AsyncSession, urls: Iterable[str]) -> dict[str, DownloadOutcome]:
        """Download each distinct URL once, returning one outcome per URL.

        Errors are outcomes, not exceptions, so every caller applies its own
        rule (fail the request, or drop that part) without unwinding downloads
        that already succeeded.
        """
        unique = list(dict.fromkeys(urls))
        outcomes = await asyncio.gather(
            *(self.fetch(client, url) for url in unique), return_exceptions=True
        )
        return dict(zip(unique, outcomes, strict=True))


__all__ = [
    "DEFAULT_DOWNLOAD_CONCURRENCY",
    "DownloadOutcome",
    "RequestDownloads",
]
