"""Unified thinking/reasoning parameter and content conversion.

Request side: protocol serializers normalize into ``ThinkingConfig``, provider
serializers convert from it to their native format. Content side:
``PROVIDER_REASONING_FORMAT`` names each provider's fixed-format reasoning
fields, with ``ThinkingBlock`` as the universal internal representation.
OpenAI-compatible providers detect ``reasoning_content`` vs ``reasoning`` at
runtime and cache the choice per (base_url, model), defaulting to
``reasoning_content`` until a response teaches the model (ADR-0013).
"""

from typing import Any

from llm_proxy.models.types import ThinkingConfig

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
        if config.display is not None:
            thinking_dict["display"] = config.display
        if config.extra:
            thinking_dict.update(config.extra)
        result["thinking"] = thinking_dict

    if config.effort is not None:
        result["output_config"] = {"effort": config.effort.lower()}

    return result or None


def _include_thoughts_from_display(display: str | None) -> bool:
    """Whether to request thought summaries based on ``ThinkingConfig.display``."""
    return (display or "").lower() not in _SUPPRESSED_DISPLAY_VALUES


def convert_to_gemini(config: ThinkingConfig | None) -> dict[str, Any] | None:
    """Convert ``ThinkingConfig`` to Gemini 3+ ``thinkingConfig``.

    Effort levels pass through verbatim in uppercase; bare
    ``enabled``/``adaptive`` omits ``thinkingLevel`` so the model's default applies.
    """
    if config is None:
        return None

    if config.type == "disabled" or (config.effort or "").lower() == "none":
        return {"thinkingConfig": {"thinkingLevel": "MINIMAL"}}

    level: str | None = None
    if config.effort is not None and config.effort.strip():
        level = config.effort.strip().upper()
    elif config.budget_tokens is not None:
        if config.budget_tokens < 8000:
            level = "LOW"
        elif config.budget_tokens > 24000:
            level = "HIGH"
        else:
            level = "MEDIUM"
    elif config.type == "between_tools":
        return None

    thinking_cfg: dict[str, Any] = {
        "includeThoughts": _include_thoughts_from_display(config.display)
    }
    if level is not None:
        thinking_cfg["thinkingLevel"] = level
    return {"thinkingConfig": thinking_cfg}


def convert_to_gemini_interactions(config: ThinkingConfig | None) -> dict[str, Any] | None:
    """Convert ``ThinkingConfig`` to Gemini Interactions ``generation_config``.

    ``thinking_level`` mirrors effort or budget in lowercase, ``thinking_summaries``
    mirrors ``display``.
    """
    if config is None:
        return None

    if config.type == "disabled" or (config.effort or "").lower() == "none":
        return {"thinking_level": "minimal"}

    level: str | None = None
    if config.effort is not None and config.effort.strip():
        level = config.effort.strip().lower()
    elif config.budget_tokens is not None:
        if config.budget_tokens < 8000:
            level = "low"
        elif config.budget_tokens > 24000:
            level = "high"
        else:
            level = "medium"
    elif config.type == "between_tools":
        level = None

    result: dict[str, Any] = {}
    if level is not None:
        result["thinking_level"] = level
    if config.display is not None:
        display_lower = config.display.lower()
        result["thinking_summaries"] = (
            "none" if display_lower in _SUPPRESSED_DISPLAY_VALUES else "auto"
        )
    return result or None


def convert_to_gemini_legacy(config: ThinkingConfig | None) -> dict[str, Any] | None:
    """Convert ``ThinkingConfig`` to Gemini 2.5 ``thinkingBudget``."""
    if config is None:
        return None

    if config.type == "disabled" or (config.effort or "").lower() == "none":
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
