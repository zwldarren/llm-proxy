"""Errors the outbound HTTP layer raises on its own.

Kept apart from :mod:`llm_proxy.http.client` so the aiohttp backend can raise
them without importing the httpx2 session module. Both derive from
``httpx2.RequestError`` so existing handlers treat them as client-side request
failures: the same bytes would come back on a retry.
"""

import httpx2


class UpstreamResponseTooLarge(httpx2.RequestError):
    """An upstream body — or one line of a stream — exceeded the configured cap.

    The proxy stops reading here rather than buffering whatever a broken or
    hostile endpoint sent, so one request cannot exhaust a worker's memory.
    """
