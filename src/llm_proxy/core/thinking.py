"""Unified thinking/reasoning parameter and content conversion.

Request side: protocol serializers normalize into ``ThinkingConfig``, provider
serializers convert from it to their native format. Content side:
``PROVIDER_REASONING_FORMAT`` names each provider's fixed-format reasoning
fields, with ``ThinkingBlock`` as the universal internal representation.
OpenAI-compatible providers detect ``reasoning_content`` vs ``reasoning`` at
runtime and cache the choice per (base_url, model), defaulting to
``reasoning_content`` until a response teaches the model (ADR-0013).
"""

import logging
import re
from collections.abc import Mapping
from typing import Any

from llm_proxy.models.types import ThinkingConfig

logger = logging.getLogger(__name__)

#: Keys inside ``thinking`` dicts that map onto named ``ThinkingConfig`` fields;
#: remaining non-None keys (e.g. GLM's ``clear_thinking``) ride ``extra``.
_KNOWN_THINKING_KEYS: frozenset[str] = frozenset(
    {
        "type",
        "budget_tokens",
        "token_budget",
        "display",
        "effort",
        "reasoning_effort",
    }
)

_SUPPRESSED_DISPLAY_VALUES: frozenset[str] = frozenset({"none", "off", "hidden", "omitted"})

PROVIDER_REASONING_FORMAT: frozendict[str, frozendict[str, Any]] = frozendict(
    {
        "anthropic": frozendict(
            {
                "message_field": None,
                "stream_delta_field": "thinking",
                "content_block_type": "thinking",
                "redacted_block_type": "redacted_thinking",
                "signature_supported": True,
            }
        ),
        "gemini": frozendict(
            {
                "message_field": None,
                "stream_delta_field": "thought",
                "content_block_type": "thought",
                "signature_supported": True,
            }
        ),
        "ollama": frozendict(
            {
                "message_field": "thinking",
                "stream_delta_field": "thinking",
                "content_block_type": None,
                "signature_supported": False,
            }
        ),
    }
)


def normalize_thinking(data: dict[str, Any]) -> ThinkingConfig | None:
    """Normalize protocol-specific thinking parameters into ``ThinkingConfig``.

    Handles Anthropic/Cohere/GLM ``thinking``, OpenAI ``reasoning_effort``,
    OpenResponses/OpenRouter ``reasoning``, and Anthropic ``output_config.effort``.
    An explicit ``thinking`` wins over a sibling effort key, so a provider-native
    disable switch or extension key is never overwritten (ADR-0063).
    """
    thinking = data.get("thinking")
    if thinking is True:
        return ThinkingConfig(type="enabled")
    if thinking is False:
        return ThinkingConfig(type="disabled")
    if isinstance(thinking, dict):
        raw_type = thinking.get("type")
        thinking_type = str(raw_type) if raw_type is not None else "enabled"

        budget_tokens = thinking.get("budget_tokens")
        if budget_tokens is None:
            budget_tokens = thinking.get("token_budget")

        raw_effort = thinking.get("effort")
        if raw_effort is None:
            raw_effort = thinking.get("reasoning_effort")
        effort = str(raw_effort).lower() if raw_effort is not None else None

        if effort is None and thinking_type != "disabled":
            top_effort = data.get("reasoning_effort")
            if top_effort is not None:
                effort = str(top_effort).lower()
            else:
                oc = data.get("output_config")
                if isinstance(oc, dict):
                    oc_effort = oc.get("effort")
                    if oc_effort is not None:
                        effort = str(oc_effort).lower()

        extra_fields = {
            k: v for k, v in thinking.items() if k not in _KNOWN_THINKING_KEYS and v is not None
        }
        return ThinkingConfig(
            type=thinking_type,
            budget_tokens=budget_tokens,
            display=thinking.get("display"),
            effort=effort,
            extra=extra_fields or None,
        )

    reasoning_effort = data.get("reasoning_effort")
    if reasoning_effort is not None:
        return thinking_config_from_reasoning_effort(str(reasoning_effort))

    reasoning = data.get("reasoning")
    if isinstance(reasoning, dict):
        thinking_type: str | None = None
        effort: str | None = None
        budget_tokens: int | None = None
        display: str | None = None

        raw_enabled = reasoning.get("enabled")
        raw_effort = reasoning.get("effort")
        raw_max_tokens = reasoning.get("max_tokens")
        raw_exclude = reasoning.get("exclude")
        raw_summary = reasoning.get("summary")

        if raw_enabled is False:
            thinking_type = "disabled"
        else:
            if raw_effort is not None:
                effort_lower = str(raw_effort).lower()
                if effort_lower == "none":
                    thinking_type = "disabled"
                else:
                    thinking_type = "adaptive"
                    effort = effort_lower
            if isinstance(raw_max_tokens, int) and not isinstance(raw_max_tokens, bool):
                budget_tokens = raw_max_tokens
                if thinking_type is None:
                    thinking_type = "enabled"
            if raw_enabled is True and thinking_type is None:
                thinking_type = "enabled"

        if raw_exclude is True:
            display = "omitted"
        elif isinstance(raw_summary, str) and raw_summary:
            display = raw_summary

        if any(v is not None for v in (thinking_type, budget_tokens, effort, display)):
            return ThinkingConfig(
                type=thinking_type,
                budget_tokens=budget_tokens,
                effort=effort,
                display=display,
            )

    output_config = data.get("output_config")
    if isinstance(output_config, dict):
        effort = output_config.get("effort")
        if effort is not None:
            # Bare effort leaves ``type=None`` so Anthropic rebuilds do not invent
            # a ``thinking`` key the client omitted (ADR-0063).
            return ThinkingConfig(type=None, effort=str(effort).lower())

    return None


def thinking_config_from_reasoning_effort(effort: str) -> ThinkingConfig:
    """Convert an effort string into ThinkingConfig without fabricating budgets."""
    effort_lower = effort.lower()
    if effort_lower == "none":
        return ThinkingConfig(type="disabled")
    return ThinkingConfig(type="adaptive", effort=effort_lower)


def thinking_config_to_reasoning_effort(config: ThinkingConfig) -> str | None:
    """Convert a ``ThinkingConfig`` to an OpenAI ``reasoning_effort`` string.

    Explicit ``effort``, ``"none"`` for ``disabled``, or a bucketed effort only
    when ``budget_tokens`` is set; bare ``enabled`` returns None rather than
    synthesizing one (ADR-0063).
    """
    if config.effort is not None:
        return config.effort
    if config.type == "disabled":
        return "none"
    if config.budget_tokens is not None:
        if config.budget_tokens < 8000:
            return "low"
        if config.budget_tokens > 24000:
            return "high"
        return "medium"
    return None


def resolve_thinking(request: Any) -> ThinkingConfig | None:
    """The canonical ``ThinkingConfig`` provider builders should use.

    Precedence: ``params.thinking`` (filled by every protocol parser via
    :func:`normalize_thinking`), then ``params.anthropic.output_config.effort``,
    then ``params.openai.reasoning_effort``. The last two are fallbacks for
    synthetically-constructed ``InternalRequest`` objects.
    """
    params = request.params
    if params.thinking is not None:
        return params.thinking
    if params.anthropic is not None and params.anthropic.output_config:
        effort = params.anthropic.output_config.get("effort")
        if effort is not None:
            return ThinkingConfig(type=None, effort=str(effort).lower())
    if params.openai is not None and params.openai.reasoning_effort is not None:
        return thinking_config_from_reasoning_effort(str(params.openai.reasoning_effort))
    return None


def is_thinking_explicitly_disabled(request: Any) -> bool:
    """Whether the request explicitly disables thinking mode.

    Thinking defaults to on for capable models, so only an explicit
    ``thinking.type == "disabled"`` or ``reasoning_effort: none`` counts. Wires
    that validate a replayed reasoning block skip the check when it is off.
    """
    config = resolve_thinking(request)
    if config is None:
        return False
    if config.type == "disabled":
        return True
    return (config.effort or "").lower() == "none"


def convert_to_openai(config: ThinkingConfig | None) -> dict[str, Any] | None:
    """Convert ``ThinkingConfig`` to OpenAI Chat Completions request fields.

    Emits ``{"reasoning_effort": ...}`` when an effort is explicit or derivable,
    carrying ``config.extra`` inside ``thinking`` when both exist, else
    ``{"thinking": {...}}`` for non-adaptive fields only (ADR-0063).
    """
    if config is None:
        return None

    effort = thinking_config_to_reasoning_effort(config)
    if effort:
        result: dict[str, Any] = {"reasoning_effort": effort}
        if config.extra and config.type is not None:
            result["thinking"] = {"type": config.type, **config.extra}
        return result

    if config.type in ("adaptive", "between_tools"):
        return None

    if config.type is not None or config.budget_tokens is not None or config.extra:
        thinking_dict: dict[str, Any] = {}
        if config.type is not None:
            thinking_dict["type"] = config.type
        if config.budget_tokens is not None:
            thinking_dict["budget_tokens"] = config.budget_tokens
        if config.extra:
            thinking_dict.update(config.extra)
        return {"thinking": thinking_dict}

    return None


def convert_to_anthropic(config: ThinkingConfig | None) -> dict[str, Any] | None:
    """Convert ``ThinkingConfig`` to Anthropic Messages request fields.

    Emits ``thinking`` when ``config.type`` is set and ``output_config.effort``
    whenever ``config.effort`` is set, without rewriting or stripping user values.
    """
    if config is None:
        return None

    result: dict[str, Any] = {}
    if config.type is not None:
        thinking_dict: dict[str, Any] = {"type": config.type}
        if config.budget_tokens is not None:
            thinking_dict["budget_tokens"] = config.budget_tokens
        display = _anthropic_display(config.display)
        if display is not None:
            thinking_dict["display"] = display
        if config.extra:
            thinking_dict.update(config.extra)
        result["thinking"] = thinking_dict

    if config.effort is not None:
        effort = _anthropic_effort(config.effort)
        if effort is not None:
            result["output_config"] = {"effort": effort}

    return result or None


#: Anthropic ``thinking.display`` values (``summarized`` is the default).
_ANTHROPIC_DISPLAY_VALUES: frozendict[str, str] = frozendict(
    {
        "summarized": "summarized",
        "omitted": "omitted",
        "none": "omitted",
        "off": "omitted",
        "hidden": "omitted",
    }
)

#: Standard Anthropic ``output_config.effort`` tiers.
_ANTHROPIC_EFFORT_VALUES: frozenset[str] = frozenset({"low", "medium", "high", "xhigh", "max"})


_ANTHROPIC_DISPLAY_ALIASES: frozendict[str, str] = frozendict(
    {
        "detailed": "summarized",
        "concise": "summarized",
    }
)


def _anthropic_display(display: str | None) -> str | None:
    """Map a source-protocol display value onto Anthropic's enum."""
    if display is None:
        return None
    lowered = display.lower()
    if lowered == "auto":
        return None
    if lowered in _ANTHROPIC_DISPLAY_ALIASES:
        lowered = _ANTHROPIC_DISPLAY_ALIASES[lowered]
    mapped = _ANTHROPIC_DISPLAY_VALUES.get(lowered)
    if mapped is None:
        logger.warning("Dropping unsupported Anthropic display value %r", display)
    return mapped


def _anthropic_effort(effort: str) -> str | None:
    """Map a cross-protocol effort onto Anthropic's standard tiers."""
    lowered = effort.lower()
    if lowered == "minimal":
        return "low"
    if lowered in _ANTHROPIC_EFFORT_VALUES:
        return lowered
    logger.warning("Dropping unsupported Anthropic effort value %r", effort)
    return None


def _include_thoughts_from_display(display: str | None) -> bool:
    """Whether to request thought summaries based on ``ThinkingConfig.display``."""
    return (display or "").lower() not in _SUPPRESSED_DISPLAY_VALUES


#: Valid ``ThinkingLevel`` tiers (there is no ``max`` member upstream).
_GEMINI_THINKING_LEVELS: frozenset[str] = frozenset({"minimal", "low", "medium", "high", "xhigh"})

#: Models that accept the ``minimal`` thinking level.
_GEMINI_MINIMAL_THINKING_MODELS: tuple[str, ...] = (
    "gemini-helium",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-nano-banana-3",
    "gemini-nano-banana-2.1",
    "gemini-3-flash-preview",
    "gemini-robotics-er-2-preview",
)

_GEMINI_FAMILY_RE = re.compile(r"gemini-(\d+)(?:\.(\d+))?")
_PINNED_VERSION_RE = re.compile(r"(\d+)(?:\.(\d+))?")


def _gemini_version(
    model: str | None, model_family_overrides: Mapping[str, str] | None
) -> tuple[int, int] | None:
    if not model:
        return None
    if model_family_overrides:
        pinned = model_family_overrides.get(model)
        if pinned is not None:
            match = _PINNED_VERSION_RE.fullmatch(str(pinned).strip())
            if match is not None:
                return (int(match.group(1)), int(match.group(2) or 0))
    match = _GEMINI_FAMILY_RE.search(model.lower())
    if match is not None:
        return (int(match.group(1)), int(match.group(2) or 0))
    return None


def _is_gemini_4_or_helium(
    model: str | None, model_family_overrides: Mapping[str, str] | None
) -> bool:
    version = _gemini_version(model, model_family_overrides)
    if version is not None:
        return version >= (4, 0)
    return bool(model and "helium" in model.lower())


def _supports_minimal_thinking_level(
    model: str | None, model_family_overrides: Mapping[str, str] | None
) -> bool:
    if not model:
        return True
    lowered = model.lower()
    return any(marker in lowered for marker in _GEMINI_MINIMAL_THINKING_MODELS)


def _normalize_gemini_thinking_level(
    level: str,
    model: str | None,
    model_family_overrides: Mapping[str, str] | None,
    *,
    uppercase: bool,
) -> str:
    normalized = level.strip().lower()
    if normalized in ("max", "maximum"):
        normalized = "xhigh" if _is_gemini_4_or_helium(model, model_family_overrides) else "high"
    if (
        normalized == "xhigh"
        and model is not None
        and not _is_gemini_4_or_helium(model, model_family_overrides)
    ):
        normalized = "high"
    if normalized not in _GEMINI_THINKING_LEVELS:
        logger.warning("Thinking level %r is not a Gemini ThinkingLevel; using HIGH", level)
        normalized = "high"
    if (
        normalized == "minimal"
        and model is not None
        and not _supports_minimal_thinking_level(model, model_family_overrides)
    ):
        logger.warning("Model %r does not support thinkingLevel MINIMAL; using LOW", model)
        normalized = "low"
    return normalized.upper() if uppercase else normalized


def _gemini_disabled_level(
    model: str | None,
    model_family_overrides: Mapping[str, str] | None,
    *,
    uppercase: bool,
) -> str:
    level = (
        "minimal"
        if model is None or _supports_minimal_thinking_level(model, model_family_overrides)
        else "low"
    )
    return level.upper() if uppercase else level


def _gemini_level_from_config(
    config: ThinkingConfig,
    model: str | None,
    model_family_overrides: Mapping[str, str] | None,
    *,
    uppercase: bool,
) -> str | None:
    if config.effort is not None and config.effort.strip():
        return _normalize_gemini_thinking_level(
            config.effort, model, model_family_overrides, uppercase=uppercase
        )
    if config.budget_tokens is not None:
        if config.budget_tokens < 8000:
            level = "low"
        elif config.budget_tokens > 24000:
            level = "high"
        else:
            level = "medium"
        return level.upper() if uppercase else level
    return None


def convert_to_gemini(
    config: ThinkingConfig | None,
    model: str | None = None,
    model_family_overrides: Mapping[str, str] | None = None,
) -> dict[str, Any] | None:
    """Convert ``ThinkingConfig`` to Gemini 3+ ``thinkingConfig``.

    Effort levels pass through verbatim in uppercase when valid for the target
    model; bare ``enabled``/``adaptive`` omits ``thinkingLevel`` so the model's
    default applies.
    """
    if config is None:
        return None

    if config.type == "disabled" or (config.effort or "").lower() == "none":
        level = _gemini_disabled_level(model, model_family_overrides, uppercase=True)
        return {"thinkingConfig": {"thinkingLevel": level}}

    if (
        not (config.effort and config.effort.strip())
        and config.budget_tokens is None
        and config.type == "between_tools"
    ):
        return None

    level = _gemini_level_from_config(config, model, model_family_overrides, uppercase=True)
    thinking_cfg: dict[str, Any] = {
        "includeThoughts": _include_thoughts_from_display(config.display)
    }
    if level is not None:
        thinking_cfg["thinkingLevel"] = level
    return {"thinkingConfig": thinking_cfg}


def convert_to_gemini_interactions(
    config: ThinkingConfig | None,
    model: str | None = None,
    model_family_overrides: Mapping[str, str] | None = None,
) -> dict[str, Any] | None:
    """Convert ``ThinkingConfig`` to Gemini Interactions ``generation_config``.

    ``thinking_level`` mirrors effort or budget in lowercase, ``thinking_summaries``
    mirrors ``display``.
    """
    if config is None:
        return None

    if config.type == "disabled" or (config.effort or "").lower() == "none":
        level = _gemini_disabled_level(model, model_family_overrides, uppercase=False)
        return {"thinking_level": level}

    level = _gemini_level_from_config(config, model, model_family_overrides, uppercase=False)
    result: dict[str, Any] = {}
    if level is not None:
        result["thinking_level"] = level
    if config.display is not None:
        display_lower = config.display.lower()
        result["thinking_summaries"] = (
            "none" if display_lower in _SUPPRESSED_DISPLAY_VALUES else "auto"
        )
    return result or None


def convert_to_gemini_legacy(
    config: ThinkingConfig | None,
    model: str | None = None,
    model_family_overrides: Mapping[str, str] | None = None,
) -> dict[str, Any] | None:
    """Convert ``ThinkingConfig`` to Gemini 2.5 ``thinkingBudget``."""
    if config is None:
        return None

    if config.type == "disabled" or (config.effort or "").lower() == "none":
        # 2.5 Pro rejects thinkingBudget=0; 128 is its minimum budget.
        if model is not None and "2.5-pro" in model.lower():
            logger.warning(
                "Model %r does not support disabling thinking; using the minimum budget 128",
                model,
            )
            return {"thinkingConfig": {"thinkingBudget": 128}}
        return {"thinkingConfig": {"thinkingBudget": 0}}

    if config.budget_tokens is not None:
        budget = config.budget_tokens
    elif config.effort is not None:
        effort_lower = config.effort.lower()
        if effort_lower in ("minimal", "low"):
            budget = 1024
        elif effort_lower == "medium":
            budget = 4096
        elif effort_lower in ("high", "xhigh", "max"):
            budget = 8192
        else:
            budget = 4096
    elif config.type == "between_tools":
        budget = 1024
    else:
        budget = -1

    return {
        "thinkingConfig": {
            "thinkingBudget": budget,
            "includeThoughts": _include_thoughts_from_display(config.display),
        }
    }


def convert_to_ollama(config: ThinkingConfig | None) -> bool | str | None:
    """Convert ``ThinkingConfig`` to the Ollama ``think`` parameter."""
    if config is None:
        return None

    if config.type == "disabled":
        return False

    if config.effort is not None:
        effort_lower = config.effort.lower()
        if effort_lower == "none":
            return False
        if effort_lower:
            return effort_lower

    if config.type == "between_tools":
        return "low"

    if config.budget_tokens is not None:
        if config.budget_tokens < 8000:
            return "low"
        if config.budget_tokens > 24000:
            return "high"
        return "medium"

    return True


def extract_reasoning_from_message(
    message: dict[str, Any], provider: str
) -> tuple[str | None, str | None]:
    """Extract reasoning text and signature from a provider response message.

    Providers outside ``PROVIDER_REASONING_FORMAT`` return ``(None, None)``;
    their adapters use the runtime field detection instead.
    """
    fmt = PROVIDER_REASONING_FORMAT.get(provider)
    if fmt is None:
        return None, None

    text: str | None = None

    if fmt["message_field"] is not None:
        text = message.get(fmt["message_field"])
        return (text, None) if isinstance(text, str) and text else (None, None)

    return None, None
