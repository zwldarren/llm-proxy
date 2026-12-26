"""Capability gates keyed by the Gemini model family's version.

``generateContent`` changed shape between families: 2.5 takes
``thinkingConfig.thinkingBudget``, 3.x takes ``thinkingLevel`` plus JSON-Schema
fields and requires thought signatures, and 3.6+/4.x ignore sampling parameters.

The family comes from the model id the client asked for; an unparseable id
yields ``None``, which defaults thinking to ``thinkingLevel`` (ADR-0063) and the
other gates to the legacy-safe answer. ``model_family_overrides`` pins an id and
wins over the regex.
"""

import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

#: The version segment of a Gemini model id: ``gemini-3.8-flash`` → 3.8,
#: ``gemini-4-argon`` → 4.0, ``gemini-2.5-flash`` → 2.5.
_FAMILY_RE = re.compile(r"gemini-(\d+)(?:\.(\d+))?")
_VERSION_RE = re.compile(r"(\d+)(?:\.(\d+))?")

logger = logging.getLogger(__name__)

#: Model ids whose missing version has already been logged. Process-lifetime and
#: bounded: the fallback is per-model deterministic, so one line per id suffices.
_UNPARSABLE_WARNED: set[str] = set()
_UNPARSABLE_WARNED_LIMIT = 128


def _warn_unparsable_model_once(model: str) -> None:
    """Log the fallback choices for *model* once per process, naming the override
    that pins the id to a family.
    """
    if model in _UNPARSABLE_WARNED or len(_UNPARSABLE_WARNED) >= _UNPARSABLE_WARNED_LIMIT:
        return
    _UNPARSABLE_WARNED.add(model)
    logger.warning(
        "Model id %r carries no gemini-X.Y version; Gemini family gates default "
        "to thinkingLevel for thinking and legacy-safe shapes elsewhere "
        "(sanitized schemas, sampling parameters sent, thought signatures "
        "stripped from foreign history). If this model requires another family "
        "shape, pin it via the provider metadata key model_family_overrides.",
        model,
    )


@dataclass(frozen=True, order=True)
class GeminiFamilyVersion:
    """A family version, ordered as ``(major, minor)``."""

    major: int
    minor: int = 0


def parse_family_version(value: str | None) -> GeminiFamilyVersion | None:
    """Parse an override value like ``"4.0"`` / ``"3"`` into a family version."""
    if not value:
        return None
    match = _VERSION_RE.fullmatch(str(value).strip())
    if match is None:
        return None
    return GeminiFamilyVersion(int(match.group(1)), int(match.group(2) or 0))


def normalize_family_overrides(raw: Any) -> dict[str, str]:
    """Validate a provider's ``model_family_overrides`` metadata value.

    Entries whose value is not a family version are warn-and-dropped: guessing
    a family from a malformed pin would defeat the point of pinning.
    """
    if not raw:
        return {}
    if not isinstance(raw, Mapping):
        logger.warning(
            "Ignoring model_family_overrides: expected a mapping of model id to "
            'version (e.g. {"gemini-flash-latest": "4.0"}), got %s',
            type(raw).__name__,
        )
        return {}
    overrides: dict[str, str] = {}
    for model_id, version in raw.items():
        if parse_family_version(str(version)) is None:
            logger.warning(
                "Dropping model_family_overrides entry %r: %r is not a family "
                'version like "4.0" or "3.8"',
                model_id,
                version,
            )
            continue
        overrides[str(model_id)] = str(version)
    return overrides


def gemini_model_version(
    model: str | None, model_family_overrides: Mapping[str, str] | None = None
) -> GeminiFamilyVersion | None:
    """The family version of *model*, or ``None`` when it cannot be read.

    An exact-id entry in *model_family_overrides* wins over the regex, which is
    how a model the proxy cannot parse gets a family anyway.
    """
    if not model:
        return None
    if model_family_overrides:
        pinned = parse_family_version(model_family_overrides.get(model))
        if pinned is not None:
            return pinned
    match = _FAMILY_RE.search(model.lower())
    if match is None:
        _warn_unparsable_model_once(model)
        return None
    return GeminiFamilyVersion(int(match.group(1)), int(match.group(2) or 0))


def supports_thinking_config(
    model: str | None, model_family_overrides: Mapping[str, str] | None = None
) -> bool:
    """Whether the model accepts ``generationConfig.thinkingConfig`` (2.5+, and
    unparseable aliases; ADR-0063).
    """
    version = gemini_model_version(model, model_family_overrides)
    return version is None or version >= GeminiFamilyVersion(2, 5)


def uses_thinking_level(
    model: str | None, model_family_overrides: Mapping[str, str] | None = None
) -> bool:
    """Whether the model takes ``thinkingLevel`` (3.x+ or unparseable alias)."""
    version = gemini_model_version(model, model_family_overrides)
    return version is None or version >= GeminiFamilyVersion(3, 0)


def uses_thinking_budget(
    model: str | None, model_family_overrides: Mapping[str, str] | None = None
) -> bool:
    """Whether the model takes ``thinkingBudget`` (the 2.5 series only)."""
    version = gemini_model_version(model, model_family_overrides)
    return version is not None and GeminiFamilyVersion(2, 5) <= version < GeminiFamilyVersion(3, 0)


def supports_thought_signatures(
    model: str | None, model_family_overrides: Mapping[str, str] | None = None
) -> bool:
    """Whether the model issues and validates ``thoughtSignature`` (2.5+).

    From Gemini 3 they are required for function calling, so foreign history
    needs the documented dummy signature; 2.0 and earlier reject the field.
    """
    version = gemini_model_version(model, model_family_overrides)
    return version is not None and version >= GeminiFamilyVersion(2, 5)


def supports_json_schema_fields(
    model: str | None, model_family_overrides: Mapping[str, str] | None = None
) -> bool:
    """Whether to use ``responseFormat``/``parametersJsonSchema`` (Gemini 3+),
    which take plain JSON Schema and supersede the OpenAPI-subset pair.
    """
    version = gemini_model_version(model, model_family_overrides)
    return version is not None and version >= GeminiFamilyVersion(3, 0)


def ignores_sampling_params(
    model: str | None, model_family_overrides: Mapping[str, str] | None = None
) -> bool:
    """Whether the model ignores ``temperature``/``top_p``/``top_k``.

    Gemini 4 and 3.6+ ignore the values and warn of future 400s. The deprecation
    starts at 3.6 Flash and 3.5 Flash-Lite, so the Flash-Lite line joins at 3.5
    while 3.5 Flash proper and 3.1 Flash-Lite still accept the parameters.
    """
    version = gemini_model_version(model, model_family_overrides)
    if version is None:
        return False
    if "flash-lite" in (model or "").lower():
        return version >= GeminiFamilyVersion(3, 5)
    return version >= GeminiFamilyVersion(3, 6)


__all__ = [
    "GeminiFamilyVersion",
    "gemini_model_version",
    "ignores_sampling_params",
    "normalize_family_overrides",
    "parse_family_version",
    "supports_json_schema_fields",
    "supports_thought_signatures",
    "supports_thinking_config",
    "uses_thinking_budget",
    "uses_thinking_level",
]
