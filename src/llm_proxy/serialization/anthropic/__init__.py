"""Anthropic provider-dialect knowledge: ``AnthropicContentMixin`` (shared with
``llm_proxy.protocols.anthropic``) and the serializer registered in ``.serializer``.
``normalize_native_anthropic_body``/``parse_usage_and_provider_extras`` are public
because native-passthrough adapters call them on raw upstream bodies.
"""

from typing import Any

# Anthropic-native usage keys safe to pass through verbatim: SDKs ignore unknown
# keys, and ``iterations``/``speed`` (compaction, fast mode) are excluded from the
# top-level token counts, so dropping them would break per-iteration cost
# accounting. Single-sourced across transformer, serializer and stream converter.
#
# Must stay above the submodule imports: they import it back from this package.
ANTHROPIC_USAGE_EXTENSION_KEYS: tuple[str, ...] = (
    "output_tokens_details",
    "service_tier",
    "speed",
    "iterations",
)

#: Official response-side ``Usage.service_tier`` enum.
ANTHROPIC_SERVICE_TIER_RESPONSE_VALUES: frozenset[str] = frozenset(
    {"standard", "priority", "batch"}
)

#: OpenAI ``service_tier`` values with a clear Anthropic equivalent. Unknown values
#: (e.g. "enterprise") are dropped rather than sent to schema-validating clients.
_OPENAI_SERVICE_TIER_RESPONSE_ALIASES: frozendict[str, str] = frozendict(
    {
        "default": "standard",
        "auto": "standard",
        "flex": "standard",
        "scale": "standard",
    }
)


def normalize_service_tier_for_anthropic(value: Any) -> str | None:
    """Map an upstream ``service_tier`` onto the response enum ``standard``/
    ``priority``/``batch``; unknown values return ``None`` so the field is omitted.
    """
    if not isinstance(value, str) or not value:
        return None
    if value in ANTHROPIC_SERVICE_TIER_RESPONSE_VALUES:
        return value
    return _OPENAI_SERVICE_TIER_RESPONSE_ALIASES.get(value)


from llm_proxy.serialization.anthropic.mixin import AnthropicContentMixin  # noqa: E402
from llm_proxy.serialization.anthropic.serializer import (  # noqa: E402
    normalize_anthropic_messages,
    normalize_native_anthropic_body,
    parse_usage_and_provider_extras,
)

__all__ = [
    "ANTHROPIC_USAGE_EXTENSION_KEYS",
    "AnthropicContentMixin",
    "normalize_anthropic_messages",
    "normalize_native_anthropic_body",
    "normalize_service_tier_for_anthropic",
    "parse_usage_and_provider_extras",
]
