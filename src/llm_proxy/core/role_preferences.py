"""Learned preference between the ``system`` and ``developer`` message roles.

Mirrors the per-model reasoning-field preference (ADR-0013): an upstream that
rejects one role teaches the proxy which role it accepts, so later requests
skip the failed round-trip. The cache is process-local with a TTL, keyed per
provider type, base URL and model so a gateway cannot bleed one model's role
into another.
"""

import threading
import time
from typing import Any

from llm_proxy.models.conversation import RoleName

_CACHE_TTL_SECONDS = 3600
_CACHE_MAX_SIZE = 200

_roles: dict[tuple[str, str, str], tuple[RoleName, float]] = {}
_lock = threading.Lock()


def _valid_role(role: Any) -> bool:
    return role == "system" or role == "developer"


def _key(provider_type: Any, base_url: Any, model: Any) -> tuple[str, str, str] | None:
    if not isinstance(provider_type, str) or not provider_type:
        return None
    if not isinstance(base_url, str) or not base_url:
        return None
    if not isinstance(model, str) or not model:
        return None
    return provider_type, base_url, model


def get_role_preference(
    provider_type: str | None,
    base_url: str | None,
    model: str | None,
) -> RoleName | None:
    """Return the learned role for this target, or ``None`` when unknown/expired."""
    key = _key(provider_type, base_url, model)
    if key is None:
        return None
    with _lock:
        entry = _roles.get(key)
        if entry is None:
            return None
        role, timestamp = entry
        if time.monotonic() - timestamp > _CACHE_TTL_SECONDS:
            del _roles[key]
            return None
        return role


def set_role_preference(
    provider_type: str | None,
    base_url: str | None,
    model: str | None,
    role: str,
) -> None:
    """Cache the role this target expects for this model."""
    if role == "system":
        role_name: RoleName = "system"
    elif role == "developer":
        role_name = "developer"
    else:
        return
    key = _key(provider_type, base_url, model)
    if key is None:
        return
    with _lock:
        if len(_roles) >= _CACHE_MAX_SIZE and key not in _roles:
            oldest = min(_roles, key=lambda candidate: _roles[candidate][1])
            del _roles[oldest]
        _roles[key] = (role_name, time.monotonic())


def clear_role_preferences(
    provider_type: str | None = None,
    base_url: str | None = None,
) -> None:
    """Drop learned role preferences (tests, or an operator config change)."""
    with _lock:
        if provider_type is None and base_url is None:
            _roles.clear()
            return
        for key in list(_roles):
            if provider_type is not None and key[0] != provider_type:
                continue
            if base_url is not None and key[1] != base_url:
                continue
            del _roles[key]


def resolve_role_override(
    request: Any,
    provider_type: str | None,
    base_url: str | None,
) -> RoleName | None:
    """Return the explicit request override or the learned target preference."""
    role_override = getattr(request, "role_override", None)
    if role_override == "system":
        return "system"
    if role_override == "developer":
        return "developer"
    return get_role_preference(
        provider_type,
        base_url,
        getattr(request, "model", None),
    )


def apply_role_override(body: dict[str, Any], role: str) -> dict[str, Any]:
    """Return ``body`` with system/developer roles on its messages replaced.

    Copies each changed item and the containing list, so a body sharing nested
    lists with the stashed raw request is never mutated in place.
    """
    if not _valid_role(role):
        return body
    for field in ("messages", "input"):
        items = body.get(field)
        if not isinstance(items, list):
            continue
        body[field] = [
            {**item, "role": role}
            if isinstance(item, dict) and _valid_role(item.get("role"))
            else item
            for item in items
        ]
    return body


__all__ = [
    "RoleName",
    "apply_role_override",
    "clear_role_preferences",
    "get_role_preference",
    "resolve_role_override",
    "set_role_preference",
]
