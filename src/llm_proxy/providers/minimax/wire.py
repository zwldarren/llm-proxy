"""MiniMax wire vocabulary — service_tier translation.

MiniMax speaks ``standard``/``priority``, Anthropic ``auto``/``standard_only``,
OpenAI ``auto``/``default``/``flex``/``priority``. Thinking/reasoning parameters
pass through without proxy-side rewriting (ADR-0063).
"""

from typing import Any

#: Service tiers MiniMax accepts and the client spellings that map onto them.
#: ``auto``/``flex``/``scale`` have no MiniMax spelling and are dropped rather
#: than mistranslated (``auto`` just means the provider picks, i.e. ``standard``).
_SERVICE_TIER_TO_MINIMAX: dict[str, str] = {
    "standard": "standard",
    "standard_only": "standard",
    "default": "standard",
    "priority": "priority",
}


def normalize_service_tier(body: dict[str, Any]) -> dict[str, Any]:
    """Map a request body's ``service_tier`` onto MiniMax's enum.

    An unknown tier is dropped: MiniMax's default is already ``standard``. The
    body is mutated in place and returned.
    """
    tier = body.get("service_tier")
    if tier is None:
        return body
    if not isinstance(tier, str):
        body.pop("service_tier", None)
        return body
    mapped = _SERVICE_TIER_TO_MINIMAX.get(tier.lower())
    if mapped is None:
        body.pop("service_tier", None)
    else:
        body["service_tier"] = mapped
    return body


__all__ = ["normalize_service_tier"]
