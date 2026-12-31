"""Credential policy for redirect hops, shared by the two outbound backends.

httpx2 strips ``Authorization`` on a cross-origin hop; aiohttp is driven hop by
hop. Provider adapters authenticate with more than ``Authorization``
(Anthropic's ``x-api-key``, Gemini's ``x-goog-api-key``), so both backends apply
this rule instead of inheriting httpx2's narrower default.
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


def is_same_origin_or_upgrade(source: str, target: str) -> bool:
    """True for a same-origin hop or an ``http:80`` -> ``https:443`` upgrade."""
    source_url, target_url = urlsplit(source), urlsplit(target)
    source_host = (source_url.hostname or "").lower().rstrip(".")
    target_host = (target_url.hostname or "").lower().rstrip(".")
    if not source_host or source_host != target_host:
        return False
    source_port = source_url.port or (443 if source_url.scheme == "https" else 80)
    target_port = target_url.port or (443 if target_url.scheme == "https" else 80)
    if source_url.scheme == target_url.scheme and source_port == target_port:
        return True
    return (
        source_url.scheme == "http"
        and source_port == 80
        and target_url.scheme == "https"
        and target_port == 443
    )


def redirect_request_headers(headers: Any, source: str, target: str) -> Any:
    """Return the request headers a redirect hop may carry.

    Credentials survive a same-origin hop and an ``http`` -> ``https`` upgrade
    of the same host; any other hop drops :data:`SENSITIVE_REDIRECT_HEADERS`.
    """
    if not headers:
        return headers
    if is_same_origin_or_upgrade(source, target):
        return headers
    return {
        name: value
        for name, value in headers.items()
        if name.lower() not in SENSITIVE_REDIRECT_HEADERS
    }


__all__ = ["SENSITIVE_REDIRECT_HEADERS", "is_same_origin_or_upgrade", "redirect_request_headers"]
