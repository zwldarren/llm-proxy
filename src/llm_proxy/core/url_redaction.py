"""URL rendering for log lines and operator-visible messages.

A URL the operator configured can carry a credential: userinfo, or an API key in
its query string. Every rendering keeps only scheme, host, port and path.
"""

from urllib.parse import urlsplit, urlunsplit


def redact_url(url: str, *, empty_host: str = "<url>") -> str:
    """Render ``url`` without userinfo, query or fragment.

    ``empty_host`` is returned when the value has no hostname (a relative path,
    or not a URL), and for anything ``urlsplit`` cannot parse or whose port is
    not a number: never raises.
    """
    try:
        parsed = urlsplit(url)
        if not parsed.hostname:
            return empty_host
        netloc = parsed.hostname
        if ":" in netloc:
            netloc = f"[{netloc}]"
        if parsed.port:
            netloc = f"{netloc}:{parsed.port}"
        return urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))
    except ValueError:
        return empty_host


__all__ = ["redact_url"]
