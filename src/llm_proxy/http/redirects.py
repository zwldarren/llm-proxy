"""Credential policy for redirect hops, shared by the two outbound backends.

httpx2 follows redirects itself and strips ``Authorization`` on a cross-origin
hop; aiohttp is driven hop by hop by :mod:`llm_proxy.http.aiohttp_backend`. The
provider adapters authenticate with more than ``Authorization`` (Anthropic's
``x-api-key``, Gemini's ``x-goog-api-key``), so the rule lives here and both
backends apply the same one instead of inheriting httpx2's narrower default.
"""

from typing import Any, Final
from urllib.parse import urlsplit

#: Request headers that carry credentials and must not follow a redirect to
#: another origin. Provider adapters and operator ``custom_headers`` may use any
#: of these spellings.
SENSITIVE_REDIRECT_HEADERS: Final = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "x-api-key",
        "api-key",
        "x-goog-api-key",
        "cookie",
    }
)


def redirect_request_headers(headers: Any, source: str, target: str) -> Any:
    """Return the request headers a redirect hop may carry.

    Credentials are kept for a same-origin hop and for an ``http`` -> ``https``
    upgrade of the same host, mirroring httpx2's redirect rule; any other hop
    drops the headers in :data:`SENSITIVE_REDIRECT_HEADERS`.
    """
    if not headers:
        return headers
    source_url, target_url = urlsplit(source), urlsplit(target)
    source_port = source_url.port or (443 if source_url.scheme == "https" else 80)
    target_port = target_url.port or (443 if target_url.scheme == "https" else 80)
    same_origin = (
        source_url.scheme == target_url.scheme
        and source_url.hostname == target_url.hostname
        and source_port == target_port
    )
    upgrade = (
        source_url.scheme == "http"
        and source_port == 80
        and target_url.scheme == "https"
        and target_port == 443
        and source_url.hostname == target_url.hostname
    )
    if same_origin or upgrade:
        return headers
    return {
        name: value
        for name, value in headers.items()
        if name.lower() not in SENSITIVE_REDIRECT_HEADERS
    }


__all__ = ["SENSITIVE_REDIRECT_HEADERS", "redirect_request_headers"]
