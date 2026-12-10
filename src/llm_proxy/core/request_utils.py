"""Core request utilities that do not depend on the api layer."""

import ipaddress
import logging
from functools import lru_cache

from fastapi import Request

from llm_proxy.config.settings import get_settings

_logger = logging.getLogger(__name__)

# Per-request cache keys (live in the ASGI scope state).
_CLIENT_IP_KEY = "_resolved_client_ip"
_PEER_TRUSTED_KEY = "_peer_is_trusted_proxy"

# Limit the number of X-Forwarded-For hops parsed to avoid O(n*m) DoS.
MAX_XFF_HOPS = 50


def _parse_trusted_networks(
    trusted_proxies: list[str],
) -> list[ipaddress.IPv4Network | ipaddress.IPv6Network]:
    """Parse trusted proxy network strings, memoised on the configured value."""
    return list(_parse_trusted_networks_cached(tuple(trusted_proxies)))


@lru_cache(maxsize=8)
def _parse_trusted_networks_cached(
    trusted_proxies: tuple[str, ...],
) -> tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]:
    networks: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
    for network in trusted_proxies:
        try:
            networks.append(ipaddress.ip_network(network, strict=False))
        except ValueError:
            _logger.warning("Invalid trusted proxy network configured: %s", network)
    return tuple(networks)


def _is_trusted_proxy(
    peer_ip: str,
    trusted_networks: list[ipaddress.IPv4Network | ipaddress.IPv6Network],
) -> bool:
    """Check whether peer_ip belongs to any configured trusted proxy network."""
    if not trusted_networks:
        return False
    try:
        peer_addr = ipaddress.ip_address(peer_ip)
    except ValueError:
        return False
    return any(peer_addr in network for network in trusted_networks)


def _rightmost_untrusted_ip(
    forwarded: str,
    trusted_networks: list[ipaddress.IPv4Network | ipaddress.IPv6Network],
) -> str | None:
    """Walk the X-Forwarded-For chain right to left and return the closest
    untrusted hop (or the leftmost valid IP when every hop is trusted).
    """
    if not forwarded:
        return None
    hops = [h.strip() for h in forwarded.split(",") if h.strip()][:MAX_XFF_HOPS]
    if not hops:
        return None

    last_valid_hop: str | None = None
    for hop in reversed(hops):
        try:
            ipaddress.ip_address(hop)
        except ValueError:
            continue
        last_valid_hop = hop
        if not _is_trusted_proxy(hop, trusted_networks):
            return hop

    # All valid hops are trusted; return the leftmost valid IP (original client).
    return last_valid_hop


def _scope_state(request: Request) -> dict[str, object] | None:
    """Return the per-request ASGI scope state dict, or ``None`` for test doubles.

    Production requests always carry a mutable scope, so resolved values are
    reused within one request.
    """
    scope = getattr(request, "scope", None)
    if not isinstance(scope, dict):
        return None
    return scope.setdefault("state", {})


def peer_is_trusted_proxy(request: Request) -> bool:
    """Whether the immediate TCP peer is in the configured ``TRUSTED_PROXIES``.

    False when there is no client info or the peer is not a trusted proxy. Gates
    whether identity headers forwarded by a proxy may be trusted.
    """
    state = _scope_state(request)
    if state is not None:
        cached = state.get(_PEER_TRUSTED_KEY)
        if isinstance(cached, bool):
            return cached

    if not request.client:
        result = False
    else:
        peer_ip = request.client.host
        trusted_networks = _parse_trusted_networks(get_settings().security.trusted_proxies)
        result = _is_trusted_proxy(peer_ip, trusted_networks)

    if state is not None:
        state[_PEER_TRUSTED_KEY] = result
    return result


def get_client_ip(request: Request) -> str:
    """Get the real client IP, trusting proxy headers only from trusted proxies.

    The peer must be in ``TRUSTED_PROXIES`` for X-Forwarded-For (parsed
    right to left) or X-Real-IP to be honoured. Otherwise the peer IP wins, so
    clients cannot spoof their address for rate limiting, lockout, or audit.
    An empty ``TRUSTED_PROXIES`` trusts nobody.
    """
    # Memoised on the request scope: the value is constant for the request.
    state = _scope_state(request)
    if state is not None:
        cached = state.get(_CLIENT_IP_KEY)
        if isinstance(cached, str):
            return cached

    client_ip = _compute_client_ip(request)

    if state is not None:
        state[_CLIENT_IP_KEY] = client_ip
    return client_ip


def _compute_client_ip(request: Request) -> str:
    if not request.client:
        _logger.warning("Request has no client info; cannot determine peer IP")
        return "unknown"
    peer_ip = request.client.host
    trusted_networks = _parse_trusted_networks(get_settings().security.trusted_proxies)

    if not _is_trusted_proxy(peer_ip, trusted_networks):
        return peer_ip

    forwarded_for = request.headers.get("X-Forwarded-For")
    if forwarded_for:
        extracted = _rightmost_untrusted_ip(forwarded_for, trusted_networks)
        if extracted:
            return extracted

    real_ip = request.headers.get("X-Real-IP")
    if real_ip:
        real_ip = real_ip.strip()
        try:
            ipaddress.ip_address(real_ip)
            return real_ip
        except ValueError:
            _logger.warning("Invalid IP in X-Real-IP header: %s", real_ip)

    return peer_ip


__all__ = ["get_client_ip", "peer_is_trusted_proxy"]
