"""Google Search grounding-tool parameter normalization for the two Gemini wires.

``generateContent`` takes camelCase ``GoogleSearch`` fields (``searchTypes`` as an
object, ``excludeDomains``, ``timeRangeFilter``, ``blockingConfidence``) while the
Interactions API takes only a flat ``search_types`` enum list. Clients declare
the provider-hosted ``google_search`` tool with either spelling, so both request
builders normalize through here instead of dropping the fields.
"""

import logging
from collections.abc import Mapping
from typing import Any

logger = logging.getLogger(__name__)

#: generateContent ``SearchTypes`` members, snake canonical name -> REST key.
GENERATE_CONTENT_SEARCH_TYPES: frozendict[str, str] = frozendict(
    {
        "web_search": "webSearch",
        "image_search": "imageSearch",
    }
)

#: Interactions ``GoogleSearchSearchType`` enum values.
INTERACTIONS_SEARCH_TYPES: frozenset[str] = frozenset(
    {
        "web_search",
        "image_search",
        "enterprise_web_search",
    }
)

_SEARCH_TYPE_ALIASES: frozendict[str, str] = frozendict(
    {
        "web_search": "web_search",
        "webSearch": "web_search",
        "image_search": "image_search",
        "imageSearch": "image_search",
        "enterprise_web_search": "enterprise_web_search",
        "enterpriseWebSearch": "enterprise_web_search",
    }
)


def normalize_search_types(
    value: Any,
    *,
    allowed: frozenset[str] | frozendict[str, str],
) -> list[str]:
    """Normalize a ``search_types`` / ``searchTypes`` declaration to canonical names.

    Accepts the Interactions list (``["web_search", "image_search"]``) and the
    generateContent object (``{"webSearch": {}, "imageSearch": {}}``), plus the
    camelCase spellings clients copy from either reference. Unknown members and
    members unsupported by the target wire are dropped; order is preserved with
    duplicates collapsed.
    """
    raw_members: list[Any]
    if isinstance(value, Mapping):
        raw_members = [key for key, flag in value.items() if flag is not False and flag is not None]
    elif isinstance(value, (list, tuple)):
        raw_members = list(value)
    elif isinstance(value, str):
        raw_members = [value]
    else:
        raw_members = []

    normalized: list[str] = []
    for raw in raw_members:
        if not isinstance(raw, str):
            continue
        canonical = _SEARCH_TYPE_ALIASES.get(raw)
        if canonical is None:
            logger.debug("Dropping unknown Google Search type %r", raw)
            continue
        if canonical not in allowed:
            logger.debug("Dropping unsupported Google Search type %r for this wire", raw)
            continue
        if canonical not in normalized:
            normalized.append(canonical)
    return normalized


def _normalize_time_range(value: Any) -> dict[str, str] | None:
    if not isinstance(value, Mapping):
        return None
    interval: dict[str, str] = {}
    for snake, camel in (("start_time", "startTime"), ("end_time", "endTime")):
        bound = value.get(snake)
        if bound is None:
            bound = value.get(camel)
        if bound is not None:
            interval[camel] = str(bound)
    return interval or None


def generate_content_google_search_tool(params: Mapping[str, Any] | None) -> dict[str, Any]:
    """Build the ``googleSearch`` object from a hosted ``google_search`` declaration.

    Both the REST camelCase fields and their snake_case aliases are accepted;
    fields with no value are omitted so the default (empty object) stays valid.
    """
    params = params if isinstance(params, Mapping) else {}
    config: dict[str, Any] = {}

    raw_types = params.get("search_types")
    if raw_types is None:
        raw_types = params.get("searchTypes")
    search_types = normalize_search_types(raw_types, allowed=GENERATE_CONTENT_SEARCH_TYPES)
    if search_types:
        config["searchTypes"] = {GENERATE_CONTENT_SEARCH_TYPES[name]: {} for name in search_types}

    raw_exclude = params.get("exclude_domains")
    if raw_exclude is None:
        raw_exclude = params.get("excludeDomains")
    if isinstance(raw_exclude, (list, tuple)):
        domains = [domain for domain in raw_exclude if isinstance(domain, str) and domain]
        if domains:
            config["excludeDomains"] = domains

    raw_range = params.get("time_range_filter")
    if raw_range is None:
        raw_range = params.get("timeRangeFilter")
    time_range = _normalize_time_range(raw_range)
    if time_range is not None:
        config["timeRangeFilter"] = time_range

    blocking = params.get("blocking_confidence")
    if blocking is None:
        blocking = params.get("blockingConfidence")
    if blocking is not None:
        config["blockingConfidence"] = blocking

    return config


def interactions_search_types(params: Mapping[str, Any] | None) -> list[str]:
    """The Interactions ``search_types`` list from a hosted declaration, if any."""
    if not isinstance(params, Mapping):
        return []
    raw = params.get("search_types")
    if raw is None:
        raw = params.get("searchTypes")
    return normalize_search_types(raw, allowed=INTERACTIONS_SEARCH_TYPES)


__all__ = [
    "GENERATE_CONTENT_SEARCH_TYPES",
    "INTERACTIONS_SEARCH_TYPES",
    "generate_content_google_search_tool",
    "interactions_search_types",
    "normalize_search_types",
]
