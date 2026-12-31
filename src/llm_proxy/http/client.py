"""Outbound HTTP client with connection pool management.

The provider-facing :class:`AsyncSession` dispatches to one of two backends:
httpx2 (default) or aiohttp, selected by ``HTTP_CLIENT_BACKEND``. See
:mod:`llm_proxy.http.aiohttp_backend`.
"""

import asyncio
import base64
import contextlib
import ipaddress
import time
from importlib.metadata import version as _distribution_version
from types import MappingProxyType
from typing import Any, Final
from urllib.parse import urljoin, urlparse

import httpx2
import orjson

from llm_proxy.config.settings import get_settings
from llm_proxy.core.exceptions import ValidationError
from llm_proxy.core.utils import quiet_aclose
from llm_proxy.http.errors import UpstreamResponseTooLarge
from llm_proxy.http.limits import (
    check_line_length,
    decoded_body_headers,
    flush_lines,
    max_response_bytes,
    read_capped,
    split_lines,
)
from llm_proxy.http.redirects import is_same_origin_or_upgrade, redirect_request_headers
from llm_proxy.http.upstream_timing import current_upstream_timer
from llm_proxy.observability.logger import get_logger

logger = get_logger(__name__)

# Identify ourselves to upstreams instead of leaking the httpx default UA.
# Request-level headers (e.g. a client fingerprint UA) override this per httpx
# semantics.
try:
    _LLM_PROXY_VERSION = _distribution_version("llm-proxy")
except Exception:
    _LLM_PROXY_VERSION = "dev"

DEFAULT_USER_AGENT: Final[str] = f"llm-proxy/{_LLM_PROXY_VERSION}"


# RFC 1918 + loopback + link-local + multicast + reserved blocks
_BANNED_NETWORKS: Final[tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]] = (
    ipaddress.ip_network("0.0.0.0/8"),  # "this host"; 0.0.0.0 routes to loopback
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("100.64.0.0/10"),  # CGNAT / shared address space
    ipaddress.ip_network("192.0.0.0/24"),
    ipaddress.ip_network("192.0.2.0/24"),  # TEST-NET-1
    ipaddress.ip_network("198.18.0.0/15"),  # benchmark/testing
    ipaddress.ip_network("198.51.100.0/24"),  # TEST-NET-2
    ipaddress.ip_network("203.0.113.0/24"),  # TEST-NET-3
    ipaddress.ip_network("224.0.0.0/4"),  # multicast
    ipaddress.ip_network("240.0.0.0/4"),  # reserved
    ipaddress.ip_network("::/128"),  # unspecified; connects to loopback on Linux
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),  # unique local
    ipaddress.ip_network("fe80::/10"),  # link-local
    ipaddress.ip_network("::ffff:0.0.0.0/104"),  # IPv4-mapped unspecified
    ipaddress.ip_network("::ffff:127.0.0.0/104"),  # IPv4-mapped loopback
    ipaddress.ip_network("::ffff:10.0.0.0/104"),  # IPv4-mapped private
    ipaddress.ip_network("::ffff:172.16.0.0/108"),  # IPv4-mapped private
    ipaddress.ip_network("::ffff:192.168.0.0/112"),  # IPv4-mapped private
    ipaddress.ip_network("::ffff:169.254.0.0/112"),  # IPv4-mapped link-local
    ipaddress.ip_network("::ffff:100.64.0.0/106"),  # IPv4-mapped CGNAT
    ipaddress.ip_network("::ffff:192.0.0.0/120"),  # IPv4-mapped IETF
    ipaddress.ip_network("::ffff:192.0.2.0/120"),  # IPv4-mapped TEST-NET-1
    ipaddress.ip_network("::ffff:198.18.0.0/111"),  # IPv4-mapped benchmark
    ipaddress.ip_network("::ffff:198.51.100.0/120"),  # IPv4-mapped TEST-NET-2
    ipaddress.ip_network("::ffff:203.0.113.0/120"),  # IPv4-mapped TEST-NET-3
    ipaddress.ip_network("::ffff:224.0.0.0/100"),  # IPv4-mapped multicast
    ipaddress.ip_network("::ffff:240.0.0.0/100"),  # IPv4-mapped reserved
)

# Cloud instance metadata / link-local endpoints that even admin-configured
# outbound URLs should never target unless explicitly exempted.
_METADATA_HOSTS: Final[frozenset[str]] = frozenset(
    {
        "metadata.google.internal",
        "metadata.platform.internal",
        "metadata.internal",
        "metadata.kubernetes.internal",
        "169.254.169.254",
    }
)

_METADATA_NETWORKS: Final[tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]] = (
    ipaddress.ip_network("169.254.0.0/16"),  # link-local / cloud metadata
    ipaddress.ip_network("::ffff:169.254.0.0/112"),  # IPv4-mapped link-local
)

# Hosts that should never be fetched by the server on untrusted paths.
_BANNED_HOSTS: Final[frozenset[str]] = _METADATA_HOSTS | frozenset(
    {
        "localhost",
        "host.docker.internal",
    }
)


def _is_metadata_host(host: str) -> bool:
    """Return True for link-local or cloud metadata hosts/IPs."""
    if not host:
        return True
    host_lower = host.lower().rstrip(".")
    if host_lower in _METADATA_HOSTS:
        return True
    try:
        addr = ipaddress.ip_address(host_lower)
        return any(addr in network for network in _METADATA_NETWORKS)
    except ValueError:
        return False


def _is_banned_host(host: str) -> bool:
    """Check whether a URL host is banned from server-side fetching.

    Covers loopback/private/link-local IPs, test networks, cloud metadata hosts
    and the literal host ``localhost``.
    """
    if not host:
        return True
    host_lower = host.lower().rstrip(".")
    if host_lower in _BANNED_HOSTS:
        return True
    try:
        addr = ipaddress.ip_address(host_lower)
        for network in _BANNED_NETWORKS:
            if addr in network:
                return True
    except ValueError:
        # Not an IP address; we do not resolve DNS here, so a hostname that maps
        # to a private IP can only be blocked by an allowlist. Public hostnames
        # pass and the egress firewall enforces network-level restrictions.
        pass

    return False


def validate_url_format(url: str, label: str = "URL") -> None:
    """Validate scheme, host and absence of credentials; no SSRF ban.

    Lighter than the full check, for admin-controlled outbound endpoints such as
    tracing provider base URLs, where private or self-hosted hosts are valid.
    """
    if not url or not isinstance(url, str):
        raise ValidationError(message=f"Invalid {label}: empty or non-string value")

    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValidationError(
            message=f"Invalid {label} scheme '{parsed.scheme}': only http/https are allowed"
        )

    if parsed.username is not None:
        raise ValidationError(
            message=f"{label.capitalize()} containing credentials are not allowed"
        )

    if parsed.hostname is None:
        raise ValidationError(message=f"Invalid {label}: missing host")


def _validate_url_common(url: str, label: str = "URL") -> tuple[str, str]:
    """Parse, check scheme/credentials, and reject a literally banned host."""
    validate_url_format(url, label=label)

    parsed = urlparse(url)
    host = parsed.hostname
    if host is None or _is_banned_host(host):
        raise ValidationError(message=f"{label.capitalize()} host is not allowed: {host}")

    return url, host


def _is_banned_resolved_ip(host: str, *, fail_closed: bool = False) -> bool:
    """Resolve a hostname and check whether any resolved IP is banned.

    Synchronous DNS, so for configuration-time validation only. Resolution
    failure stays fail-open for admin config (DNS can be transiently down) but
    fails closed for user-supplied download URLs, whose fetch would fail anyway.
    """
    import socket

    try:
        addrinfo = socket.getaddrinfo(host, None)
    except OSError as e:
        logger.warning(
            f"Could not resolve host '{host}' for SSRF validation; "
            f"{'rejecting' if fail_closed else 'allowing'} URL: {e}"
        )
        return fail_closed

    seen_ips: set[str] = set()
    for _, _, _, _, sockaddr in addrinfo:
        ip = str(sockaddr[0])
        if ip in seen_ips:
            continue
        seen_ips.add(ip)
        if _is_banned_host(ip):
            return True
    return False


def _allowed_hosts() -> frozenset[str]:
    """Hosts exempt from the SSRF private-address ban (env + UI security policy)."""
    from llm_proxy.api.middleware.security import get_security_params

    raw = get_settings().http.allowed_hosts
    hosts = {h.strip().lower().rstrip(".") for h in raw.split(",") if h.strip()}
    with contextlib.suppress(Exception):
        hosts.update(
            h.strip().lower().rstrip(".") for h in get_security_params().allowed_hosts if h.strip()
        )
    return frozenset(hosts)


def validate_admin_url(url: str, *, label: str = "URL") -> None:
    """Validate an admin-configured outbound URL, allowing self-hosted hosts.

    Permits ``localhost``, loopback, Docker hostnames, and RFC1918 private IPs
    so operators can point self-hosted integrations at local services. Scheme,
    credential, and link-local/cloud metadata checks still apply unless the host
    is explicitly listed in ``HTTP_ALLOWED_HOSTS``.
    """
    validate_url_format(url, label=label)
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower().rstrip(".")
    if host in _allowed_hosts():
        return
    if _is_metadata_host(host):
        raise ValidationError(
            message=f"{label.capitalize()} host is not allowed (link-local/metadata): {host}"
        )


def validate_server_url(
    url: str,
    *,
    label: str = "URL",
    resolve_dns: bool = True,
    fail_closed: bool = False,
) -> None:
    """Validate a server-side outbound URL before storing or fetching.

    Rejects non-http(s) schemes, URLs with credentials, literal banned hosts/IPs
    and, by default, hostnames that resolve to banned networks: the SSRF guard
    for ``base_url`` configuration. Hosts in ``HTTP_ALLOWED_HOSTS`` skip the ban
    checks (scheme and credential rules still apply) so self-hosted providers on
    private networks can be configured explicitly.
    """
    if isinstance(url, str):
        parsed_host = urlparse(url).hostname
        if parsed_host and parsed_host.lower().rstrip(".") in _allowed_hosts():
            validate_url_format(url, label=label)
            return
    _, host = _validate_url_common(url, label=label)
    if resolve_dns and _is_banned_resolved_ip(host, fail_closed=fail_closed):
        raise ValidationError(
            message=f"{label.capitalize()} '{url}' resolves to a private or internal address"
        )


_IMAGE_EXTENSION_TO_MIME: Final[MappingProxyType[str, str]] = MappingProxyType(
    {
        # Image formats
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "png": "image/png",
        "gif": "image/gif",
        "webp": "image/webp",
        "svg": "image/svg+xml",
        "bmp": "image/bmp",
        "tiff": "image/tiff",
        "tif": "image/tiff",
        # Audio formats
        "mp3": "audio/mpeg",
        "wav": "audio/wav",
        "ogg": "audio/ogg",
        "flac": "audio/flac",
        "aac": "audio/aac",
        "m4a": "audio/mp4",
        "opus": "audio/opus",
        "webm": "audio/webm",
        # Document formats
        "pdf": "application/pdf",
        "txt": "text/plain",
        "html": "text/html",
        "csv": "text/csv",
        "json": "application/json",
        "xml": "text/xml",
        "md": "text/markdown",
        # Video formats
        "mp4": "video/mp4",
        "avi": "video/x-msvideo",
        "mov": "video/quicktime",
        "wmv": "video/x-ms-wmv",
        "mkv": "video/x-matroska",
    }
)


class Response:
    def __init__(self, httpx2_response, context_manager=None, url: str = ""):
        self._resp = httpx2_response
        self._ctx = context_manager
        self._url = url
        self._content_read = False
        self._content = b""

    @property
    def status_code(self):
        return self._resp.status_code

    @property
    def headers(self):
        return self._resp.headers

    @property
    def content(self):
        return self._content if self._content_read else self._resp.content

    async def aread(self):
        """Read the whole body, refusing to buffer more than the configured cap."""
        if not self._content_read:
            self._content = await read_capped(self._resp, max_response_bytes(), self._url)
            self._content_read = True
        return self._content

    @property
    def text(self):
        if not self._content_read:
            return self._resp.text
        # httpx2 exposes the resolved encoding as ``encoding``; ``charset`` is
        # aiohttp's attribute on the other backend's response.
        charset = self._resp.encoding or "utf-8"
        try:
            return self._content.decode(charset)
        except LookupError, UnicodeDecodeError:
            return self._content.decode("utf-8", errors="replace")

    def json(self):
        if self._content_read:
            return orjson.loads(self._content)
        if isinstance(self._resp, httpx2.Response):
            return orjson.loads(self._resp.content)
        return self._resp.json()

    def raise_for_status(self):
        self._resp.raise_for_status()

    async def iter_lines(self):
        """Yield response lines as bytes without the line terminator.

        Lines are split on CR, LF and CRLF (the SSE rule) from the byte stream,
        and the pending tail is length-checked so a stream that never sends a
        newline cannot grow it until the worker dies.
        """
        pending = b""
        async for chunk in self.aiter_bytes():
            lines, pending = split_lines(pending + chunk)
            for line in lines:
                check_line_length(line, self._url)
                yield line
            check_line_length(pending, self._url)
        for line in flush_lines(pending):
            check_line_length(line, self._url)
            yield line

    async def aiter_bytes(self):
        """Yield the body in chunks without buffering all of it."""
        chunks = self._resp.aiter_bytes()
        try:
            async for chunk in chunks:
                yield chunk
        finally:
            # Close the inner iterator explicitly instead of abandoning it to
            # asyncio's async-gen GC finalizer (see quiet_aclose).
            await quiet_aclose(chunks)

    async def close(self):
        if self._ctx is not None:
            await self._ctx.__aexit__(None, None, None)
        else:
            await self._resp.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc, value, _tb):
        await self.close()


async def _on_redirect(response: httpx2.Response) -> None:
    """Validate redirect targets to prevent SSRF via Location headers.

    The target's hostname is resolved, not just pattern-matched: a redirect to a
    public name that maps to a private address is the same SSRF, and the OS
    resolver runs again a moment later. ``getaddrinfo`` blocks, so it runs in a
    worker thread.
    """
    if not response.has_redirect_location:
        return
    location = response.headers.get("location")
    if not location:
        return
    source = str(response.request.url)
    target = urljoin(source, location)
    if is_same_origin_or_upgrade(source, target):
        validate_admin_url(target, label="redirect target")
    else:
        await asyncio.to_thread(
            validate_server_url, target, label="redirect target", fail_closed=True
        )
    # The response hook runs before httpx2 builds the next request, so replacing
    # the headers here changes what the redirect hop sends. httpx2 only drops
    # Authorization; the shared policy also strips x-api-key and x-goog-api-key.
    response.request.headers = redirect_request_headers(response.request.headers, source, target)


class _HttpxSession:
    """HTTP client wrapping httpx2.AsyncClient with connection pool management."""

    def __init__(
        self,
        timeout=None,
        disable_http2=True,
        max_connections: int | None = None,
        max_keepalive_connections: int | None = None,
        **kwargs,
    ):
        if isinstance(timeout, tuple):
            connect_timeout, read_timeout = timeout
            timeout = httpx2.Timeout(
                connect=connect_timeout, read=read_timeout, write=60.0, pool=60.0
            )
        http2 = not disable_http2
        limits = httpx2.Limits(
            max_connections=max_connections or get_settings().http.max_connections,
            max_keepalive_connections=(
                max_keepalive_connections or get_settings().http.max_keepalive
            ),
        )

        headers = dict(kwargs.pop("headers", None) or {})
        headers.setdefault("User-Agent", DEFAULT_USER_AGENT)

        self._client = httpx2.AsyncClient(
            timeout=timeout,
            http2=http2,
            limits=limits,
            follow_redirects=True,
            event_hooks={"response": [_on_redirect]},
            headers=headers,
            **kwargs,
        )

    async def request(self, method, url, **kwargs):
        stream = kwargs.pop("stream", False)
        if "allow_redirects" in kwargs:
            kwargs["follow_redirects"] = kwargs.pop("allow_redirects")
        timeout = kwargs.pop("timeout", None)
        if isinstance(timeout, tuple):
            connect, read = timeout
            timeout = httpx2.Timeout(connect=connect, read=read, write=60.0, pool=60.0)

        # Accumulate upstream wait into the current request's timer (if any)
        # so the overhead header can subtract it from total wall time.
        timer = current_upstream_timer()
        started = time.perf_counter() if timer is not None else 0.0
        try:
            if stream:
                ctx = self._client.stream(method, url, timeout=timeout, **kwargs)
                resp = await ctx.__aenter__()
                return Response(resp, context_manager=ctx, url=str(url))
            # A buffered read goes through the streaming API so the body can be
            # measured while it arrives; httpx2's own buffering would hold it all
            # in memory before a cap could apply.
            async with self._client.stream(method, url, timeout=timeout, **kwargs) as response:
                content = await read_capped(response, max_response_bytes(), str(url))
                status_code = response.status_code
                # The body is decoded; rebuilding a Response with the original
                # content-encoding would make httpx2 decode it a second time.
                headers = decoded_body_headers(response.headers)
                request = response.request
            return Response(
                httpx2.Response(
                    status_code,
                    headers=headers,
                    content=content,
                    request=request,
                ),
                url=str(url),
            )
        finally:
            if timer is not None:
                timer.add((time.perf_counter() - started) * 1000.0)

    async def get(self, url, **kwargs):
        return await self.request("GET", url, **kwargs)

    async def post(self, url, **kwargs):
        return await self.request("POST", url, **kwargs)

    async def close(self):
        await self._client.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc, value, _tb):
        await self.close()


class AsyncSession:
    """Outbound HTTP session that dispatches to the configured backend.

    ``HTTP_CLIENT_BACKEND`` selects ``auto`` (default), ``httpx2`` or
    ``aiohttp``; ``auto`` picks aiohttp unless an outbound proxy is configured.
    Both expose the same surface, and the aiohttp backend translates transport
    failures into httpx2 exceptions so retry and error classification are
    unchanged.
    """

    def __init__(
        self,
        timeout=None,
        disable_http2: bool = True,
        max_connections: int | None = None,
        max_keepalive_connections: int | None = None,
        **kwargs,
    ):
        if get_settings().http.effective_client_backend() == "aiohttp":
            from llm_proxy.http.aiohttp_backend import AiohttpSession

            self._impl = AiohttpSession(
                timeout=timeout,
                disable_http2=disable_http2,
                max_connections=max_connections,
                max_keepalive_connections=max_keepalive_connections,
                **kwargs,
            )
        else:
            self._impl = _HttpxSession(
                timeout=timeout,
                disable_http2=disable_http2,
                max_connections=max_connections,
                max_keepalive_connections=max_keepalive_connections,
                **kwargs,
            )

    async def request(self, method, url, **kwargs):
        return await self._impl.request(method, url, **kwargs)

    async def get(self, url, **kwargs):
        return await self._impl.get(url, **kwargs)

    async def post(self, url, **kwargs):
        return await self._impl.post(url, **kwargs)

    async def close(self):
        await self._impl.close()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc, value, _tb):
        await self.close()


class HTTPClient:
    def __init__(
        self,
        max_keepalive_connections: int | None = None,
        max_connections: int | None = None,
        connect_timeout: float = 10.0,
        read_timeout: float = 600.0,
        disable_http2: bool = True,
    ):
        self._connect_timeout = connect_timeout
        self._read_timeout = read_timeout
        self._disable_http2 = disable_http2
        self._max_keepalive = max_keepalive_connections
        self._max_connections = max_connections

        self._client: AsyncSession | None = None
        self._lock = asyncio.Lock()

    def _create_client(self) -> AsyncSession:
        return AsyncSession(
            timeout=(self._connect_timeout, self._read_timeout),
            disable_http2=self._disable_http2,
            max_connections=self._max_connections,
            max_keepalive_connections=self._max_keepalive,
        )

    async def start(self) -> None:
        async with self._lock:
            if self._client is not None:
                return
            self._client = self._create_client()

    async def close(self) -> None:
        async with self._lock:
            if self._client:
                await self._client.close()
                self._client = None

    @property
    def client(self) -> AsyncSession:
        if self._client is None:
            from llm_proxy.core.exceptions import ConfigurationError

            raise ConfigurationError("HTTPClient has not been started. Call start() first.")
        return self._client

    async def __aenter__(self) -> HTTPClient:
        await self.start()
        return self

    async def __aexit__(self, exc_type, _exc_val, _exc_tb) -> None:
        await self.close()


class _ProviderClientSession:
    """Internal wrapper holding one provider's HTTP session."""

    def __init__(
        self,
        provider_name: str,
        session: AsyncSession,
    ):
        self.provider_name = provider_name
        self._session = session

    async def get_session(self) -> AsyncSession:
        assert self._session is not None
        return self._session

    async def close(self) -> None:
        if self._session is not None:
            await self._session.close()
            self._session = None


class ProviderHTTPClientManager:
    """Manages HTTP clients per provider with automatic recovery."""

    def __init__(
        self,
        max_keepalive_connections: int | None = None,
        max_connections: int | None = None,
        connect_timeout: float = 10.0,
        read_timeout: float = 600.0,
        disable_http2: bool = True,
    ):
        self._connect_timeout = connect_timeout
        self._read_timeout = read_timeout
        self._disable_http2 = disable_http2
        self._max_keepalive = max_keepalive_connections
        self._max_connections = max_connections
        self._sessions: dict[str, _ProviderClientSession] = {}
        self._lock = asyncio.Lock()

    def _create_session(self) -> AsyncSession:
        return AsyncSession(
            timeout=(self._connect_timeout, self._read_timeout),
            disable_http2=self._disable_http2,
            max_connections=self._max_connections,
            max_keepalive_connections=self._max_keepalive,
        )

    async def get_client(self, provider_name: str) -> AsyncSession:
        wrapper = self._sessions.get(provider_name)
        if wrapper is not None:
            return await wrapper.get_session()
        async with self._lock:
            wrapper = self._sessions.get(provider_name)
            if wrapper is None:
                session = self._create_session()
                wrapper = _ProviderClientSession(
                    provider_name=provider_name,
                    session=session,
                )
                self._sessions[provider_name] = wrapper
        return await wrapper.get_session()

    async def close(self) -> None:
        for wrapper in list(self._sessions.values()):
            await wrapper.close()
        self._sessions.clear()

    async def __aenter__(self) -> ProviderHTTPClientManager:
        return self

    async def __aexit__(self, exc_type, _exc_val, _exc_tb) -> None:
        await self.close()


async def fetch_json(
    client: AsyncSession,
    url: str,
    method: str = "GET",
    **kwargs: Any,
) -> dict[str, Any]:
    response = await client.request(method, url, **kwargs)
    response.raise_for_status()
    return response.json()


DEFAULT_IMAGE_DOWNLOAD_TIMEOUT = 30.0

#: Redirect hops a user-supplied download may take. Every hop is validated like
#: the original URL, so the budget only bounds latency and redirect loops.
MAX_DOWNLOAD_REDIRECTS = 5

_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})


def max_download_bytes() -> int:
    """Largest body a user-supplied image URL may make the proxy buffer."""
    return get_settings().http.max_download_bytes


async def _read_capped_body(response: Any, url: str, limit: int) -> bytes:
    """Read a response body, refusing to buffer more than ``limit`` bytes.

    A declared ``Content-Length`` over the limit fails before the body travels;
    the streaming check catches a chunked response or a lying length header, so a
    huge file cannot exhaust proxy memory.
    """
    declared = response.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > limit:
        raise ValidationError(
            message=(
                f"File at '{url}' is {int(declared)} bytes, over the {limit}-byte "
                "download limit (HTTP_MAX_DOWNLOAD_BYTES)"
            )
        )
    try:
        return await read_capped(response, limit, url)
    except UpstreamResponseTooLarge as exc:
        raise ValidationError(
            message=(
                f"File at '{url}' exceeds the {limit}-byte download limit (HTTP_MAX_DOWNLOAD_BYTES)"
            )
        ) from exc


async def download_image_as_base64(
    client: AsyncSession,
    url: str,
    timeout: float = DEFAULT_IMAGE_DOWNLOAD_TIMEOUT,
    max_bytes: int | None = None,
) -> tuple[str, str] | None:
    """Download a file from ``url`` and return it as a base64 data URL.

    Every hop is SSRF-validated before it is fetched, the URL itself and each
    redirect target, since a followed redirect is as attacker-controlled as the
    original URL. Redirects are followed here rather than by the HTTP client so a
    redirecting image host (http→https upgrade, CDN signing hop, link shortener)
    is served like any other image. The body is streamed and capped at
    ``max_bytes`` (default ``HTTP_MAX_DOWNLOAD_BYTES``).
    """
    limit = max_download_bytes() if max_bytes is None else max_bytes
    response = None
    current = url
    try:
        for _ in range(MAX_DOWNLOAD_REDIRECTS + 1):
            validate_server_url(current, label="download URL", fail_closed=True)
            response = await client.get(
                current, timeout=timeout, follow_redirects=False, stream=True
            )
            if response.status_code not in _REDIRECT_STATUSES:
                response.raise_for_status()
                break
            location = response.headers.get("location")
            if not location:
                raise ValidationError(
                    message=(
                        f"Download URL '{current}' answered with a redirect and no Location header"
                    )
                )
            current = urljoin(current, location)
            await response.close()
            response = None
        if response is None:
            raise ValidationError(
                message=(
                    f"Download URL '{url}' redirected more than {MAX_DOWNLOAD_REDIRECTS} "
                    "times; point the request at the final image URL instead."
                )
            )
        image_data = await _read_capped_body(response, current, limit)
        content_type = response.headers.get("content-type", "")
    finally:
        if response is not None:
            await response.close()

    if not image_data:
        return None

    # Strip any charset suffix (e.g. "application/pdf; charset=utf-8")
    if ";" in content_type:
        content_type = content_type.split(";")[0].strip()
    if not content_type or "/" not in content_type:
        # A redirected URL may point at a path with no extension, so the URL that
        # was finally fetched is the one whose name is meaningful.
        path = current.split("?")[0].split("#")[0]
        extension = path.rsplit(".", 1)[-1].lower() if "." in path else ""
        content_type = _IMAGE_EXTENSION_TO_MIME.get(extension) or "image/jpeg"

    base64_data = base64.b64encode(image_data).decode("utf-8")
    data_url = f"data:{content_type};base64,{base64_data}"

    return data_url, content_type
