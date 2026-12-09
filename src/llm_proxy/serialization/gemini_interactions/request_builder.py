"""Request builder for the Gemini Interactions API serializer.

Builds Interactions ``interactions.create`` bodies from InternalRequest:

- ``input`` — stateless Step-array replay of the conversation (see
  ``conversation.py``).
- ``generation_config`` — snake_case config (``max_output_tokens``,
  ``thinking_level``, ``speech_config`` array, ``tool_choice`` …).
- ``response_format`` — top-level polymorphic output format (text/image/audio).
- ``tools`` — typed tool objects (``{"type": "function", …}``,
  ``{"type": "google_search"}`` …).
- ``store`` — defaults to ``false`` (privacy-friendly stateless mode);
  overridable via ``request.extra``. ``background`` and
  ``previous_interaction_id`` force it back to ``true`` because the API
  disables both in stateless mode.
- Extra passthrough is a whitelist (``store``, ``previous_interaction_id``,
  ``background``, ``labels``, ``service_tier``, ``continuation_token``,
  ``webhook_config``) instead of the legacy open merge.

Parameters the Interactions API does not support are warn-and-dropped (the
``_warn_unsupported_*`` pattern): cached_content, top_k,
frequency_penalty, presence_penalty, candidateCount (n>1),
``mediaResolution`` (resolution is a per-content field here, not a
``generation_config`` one).
``safety_settings`` IS supported (``SafetySetting`` with a lowercase
``HarmCategory`` and ``threshold``); the legacy generateContent vocabulary is
mapped onto it, and unsupported categories are dropped with a warning.
"""

import logging
from abc import abstractmethod
from collections.abc import Mapping
from typing import Any

from llm_proxy.core.thinking import convert_to_gemini_interactions, resolve_thinking
from llm_proxy.models import InternalRequest
from llm_proxy.models.tools import (
    CustomTool,
    FunctionTool,
    HostedTool,
    OpenAIToolSearchTool,
    OpenAIWebSearchTool,
    ToolChoice,
    ToolChoiceAllowedTools,
    ToolChoiceCustom,
    ToolChoiceFunction,
    ToolChoiceHosted,
    ToolChoiceNamed,
    ToolDefinition,
    WebSearchTool,
)
from llm_proxy.models.types import unwrap_json_schema_wrapper
from llm_proxy.serialization.context import BuildContext
from llm_proxy.serialization.gemini.request_builder import GeminiRequestBuilderMixin
from llm_proxy.serialization.gemini.speech import is_gemini_tts_model, resolve_voice
from llm_proxy.serialization.hosted_tools import INTERACTIONS_HOSTED_TYPES

logger = logging.getLogger(__name__)

# Extra keys that map onto Interactions top-level fields (whitelist). Anything
# else in request.extra is silently ignored for this variant — Interactions
# rejects unknown top-level fields, unlike generateContent. The adapter's
# generic body-merge path (speech/image) applies the same whitelist through
# ``GeminiInteractionsProviderSerializer.filter_extra_for_body``.
EXTRA_ALLOWED_KEYS = frozenset(
    {
        "store",
        "previous_interaction_id",
        "background",
        "labels",
        "service_tier",
        # Long Decode resumption: pass the token from a ``requires_continuation``
        # interaction back unchanged.
        "continuation_token",
        # Webhook delivery config (``{uris, user_metadata}``).
        "webhook_config",
    }
)

# OpenAI service_tier values -> Interactions service_tier. "auto" means the
# provider default (field omitted); unknown values are warn-and-dropped.
_SERVICE_TIER_MAP: frozendict[str, str | None] = frozendict(
    {
        "auto": None,
        "default": "standard",
        "standard": "standard",
        "flex": "flex",
        "priority": "priority",
    }
)

# generateContent-only parameters the Interactions API does not support.
# Warnings are logged and the values ignored (need them -> stay on the
# default variant).
_UNSUPPORTED_COMMON_PARAMS = ("frequency_penalty", "presence_penalty")
_UNSUPPORTED_GEMINI_PARAMS = ("top_k", "candidate_count")

#: ``generateContent`` ``generationConfig`` keys → the Interactions dialect's
#: snake_case ``generation_config`` keys. Operators write the escape hatch in the
#: dialect they know (usually the native camelCase one), and Interactions rejects
#: unknown fields, so known keys are renamed and unknown ones dropped.
_GENERATION_CONFIG_KEY_MAP: frozendict[str, str] = frozendict(
    {
        "maxOutputTokens": "max_output_tokens",
        "max_output_tokens": "max_output_tokens",
        "temperature": "temperature",
        "topP": "top_p",
        "top_p": "top_p",
        "seed": "seed",
        "stopSequences": "stop_sequences",
        "stop_sequences": "stop_sequences",
        "thinkingLevel": "thinking_level",
        "thinking_level": "thinking_level",
        "thinkingSummaries": "thinking_summaries",
        "thinking_summaries": "thinking_summaries",
        "speechConfig": "speech_config",
        "speech_config": "speech_config",
        # The API reference names the field ``structured_speech_config`` while
        # the speech guide and the SDKs spell it ``speech_config``; accept both
        # so an operator copying either page lands on the same field.
        "structuredSpeechConfig": "speech_config",
        "structured_speech_config": "speech_config",
        # ``mediaResolution`` has no ``generation_config`` counterpart in this
        # dialect (resolution is a per-content ``image/video/document.resolution``
        # field); leaving it out drops it with the unknown-key warning.
        "tool_choice": "tool_choice",
    }
)


def normalize_generation_config(raw: dict[str, Any]) -> dict[str, Any]:
    """Rename an escape-hatch ``generationConfig`` onto the Interactions keys.

    ``includeThoughts`` is folded into ``thinking_summaries`` (``auto`` / ``none``)
    because the Interactions dialect expresses it as a summary mode instead of a
    boolean. Unknown keys are dropped rather than sent (the API would 400).
    """
    normalized: dict[str, Any] = {}
    dropped: list[str] = []
    for key, value in raw.items():
        if key == "includeThoughts" or key == "include_thoughts":
            normalized["thinking_summaries"] = "auto" if value else "none"
            continue
        mapped = _GENERATION_CONFIG_KEY_MAP.get(key)
        if mapped is None:
            dropped.append(key)
            continue
        if mapped == "thinking_level" and isinstance(value, str):
            value = value.lower()
        normalized[mapped] = value
    if dropped:
        logger.warning(
            "Gemini Interactions API generation_config has no field for %s; dropping them",
            ", ".join(sorted(dropped)),
        )
    return normalized


#: generateContent ``HarmCategory`` → Interactions ``HarmCategory``. The
#: legacy vocabulary is upper camel-case; the Interactions one is snake-case.
_SAFETY_CATEGORY_MAP: frozendict[str, str] = frozendict(
    {
        "HARM_CATEGORY_HARASSMENT": "harassment",
        "HARM_CATEGORY_HATE_SPEECH": "hate_speech",
        "HARM_CATEGORY_SEXUALLY_EXPLICIT": "sexually_explicit",
        "HARM_CATEGORY_DANGEROUS_CONTENT": "dangerous_content",
        "HARM_CATEGORY_JAILBREAK": "jailbreak",
    }
)

#: generateContent ``HarmBlockThreshold`` → Interactions threshold.
#: ``BLOCK_NONE`` has no direct equivalent; it becomes ``off`` (allow all),
#: which is what the legacy value meant.
_SAFETY_THRESHOLD_MAP: frozendict[str, str] = frozendict(
    {
        "BLOCK_LOW_AND_ABOVE": "block_low_and_above",
        "BLOCK_MEDIUM_AND_ABOVE": "block_medium_and_above",
        "BLOCK_ONLY_HIGH": "block_only_high",
        "BLOCK_NONE": "off",
        "OFF": "off",
    }
)


def convert_safety_settings(raw: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Map legacy generateContent safety settings onto the Interactions shape.

    Entries whose category or threshold has no Interactions counterpart are
    dropped (with one warning) instead of failing the whole request; entries
    already written in the Interactions vocabulary pass through. Unknown
    categories never reach the wire because the API rejects them.
    """
    converted: list[dict[str, str]] = []
    dropped: list[str] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        raw_category = entry.get("category") or entry.get("type") or ""
        raw_threshold = entry.get("threshold") or ""
        category = _SAFETY_CATEGORY_MAP.get(str(raw_category).upper(), str(raw_category).lower())
        threshold = _SAFETY_THRESHOLD_MAP.get(
            str(raw_threshold).upper(), str(raw_threshold).lower()
        )
        if category not in _SAFETY_CATEGORY_MAP.values() or threshold not in (
            _SAFETY_THRESHOLD_MAP.values()
        ):
            dropped.append(f"{raw_category}/{raw_threshold}")
            continue
        converted.append({"type": category, "threshold": threshold})
    if dropped:
        logger.warning(
            "Gemini Interactions API has no safety setting for %s; dropping those entries",
            ", ".join(sorted(dropped)),
        )
    return converted


#: Built-in tools that participate in Gemini 3+ tool context circulation.
_CIRCULATION_TOOL_TYPES: frozenset[str] = frozenset(
    {
        "code_execution",
        "file_search",
        "google_maps",
        "google_search",
        "mcp_server",
        "url_context",
    }
)


def _uses_tool_circulation(tools: list[dict[str, Any]]) -> bool:
    """Whether the tool set combines a built-in tool with a custom function."""
    has_function = any(tool.get("type") == "function" for tool in tools)
    has_builtin = any(tool.get("type") in _CIRCULATION_TOOL_TYPES for tool in tools)
    return has_function and has_builtin


class GeminiInteractionsRequestBuilderMixin:
    """Build Interactions API request bodies from InternalRequest."""

    def filter_extra_for_body(self, extra: dict[str, Any]) -> dict[str, Any]:
        """Return the subset of ``request.extra`` allowed on an Interactions body.

        The Interactions API rejects unknown top-level fields, so the
        whitelist applies on every body path, including the adapter's
        generic extra merge for speech/image bodies.
        """
        return {k: v for k, v in extra.items() if k in EXTRA_ALLOWED_KEYS}

    @staticmethod
    def _is_gemini_image_model(model: str | None) -> bool:
        """Check if the model name indicates a Gemini image generation model.

        Delegates to the legacy dialect's check (dialect-independent).
        """
        return model is not None and GeminiRequestBuilderMixin._is_gemini_image_model(model)

    @staticmethod
    def _wants_openai_audio(params: Any) -> bool:
        """Whether the request asks for audio output via OpenAI modalities."""
        openai_params = params.openai
        return bool(
            openai_params
            and openai_params.modalities
            and any(m.lower() == "audio" for m in openai_params.modalities)
        )

    def _build_provider_request(
        self, request: InternalRequest, context: BuildContext
    ) -> dict[str, Any]:
        model = context.model or request.model
        body: dict[str, Any] = {"model": model}

        body["input"] = self._convert_conversation_to_input(request.conversation, context)

        system_instruction = self._system_instruction_text(request.conversation)
        if system_instruction:
            body["system_instruction"] = system_instruction

        gen_config = self._build_generation_config(
            request,
            model=model,
            model_family_overrides=context.model_family_overrides,
        )
        if gen_config:
            body["generation_config"] = gen_config

        response_format = self._build_response_format(request, model=model)
        if response_format is not None:
            body["response_format"] = response_format

        if request.tools:
            tools = self._convert_tools_to_interactions(request.tools)
            if tools:
                body["tools"] = tools

        if body.get("tools"):
            tool_choice = self._build_tool_choice(request)
            if _uses_tool_circulation(body["tools"]) and tool_choice in (None, "auto"):
                # Built-in + custom tools combined enable tool context
                # circulation, whose documented default is ``validated``;
                # ``auto`` is not supported in that mode.
                tool_choice = "validated"
            if tool_choice is not None:
                gen_config = dict(body.get("generation_config") or {})
                gen_config["tool_choice"] = tool_choice
                body["generation_config"] = gen_config

        # Stateless by default (privacy-friendly); extra may override. The API
        # disables ``previous_interaction_id`` and ``background`` in stateless
        # mode, so those extras turn storage back on instead of failing.
        store_extras = ("previous_interaction_id", "background")
        requested_store = request.extra.get("store")
        store = bool(requested_store) if requested_store is not None else False
        if any(request.extra.get(key) is not None for key in store_extras):
            if requested_store is None:
                store = True
            elif not store:
                logger.warning(
                    "Gemini Interactions: store=false disables %s; the API will reject "
                    "the request. Set extra.store=true or drop the field.",
                    ", ".join(key for key in store_extras if request.extra.get(key) is not None),
                )
        body["store"] = store

        for key in EXTRA_ALLOWED_KEYS:
            value = request.extra.get(key)
            if value is not None and key != "store":
                body[key] = value

        # safety_settings: supported by the Interactions API with the
        # lowercase ``HarmCategory`` vocabulary; map the legacy shape.
        gemini = request.params.gemini
        if gemini is not None and gemini.safety_settings:
            safety_settings = convert_safety_settings(gemini.safety_settings)
            if safety_settings:
                body["safety_settings"] = safety_settings

        # Warn-and-drop for generateContent-only parameters.
        self._warn_unsupported_params(request)

        # service_tier: OpenAI "auto"|"default" map to standard/omitted.
        openai_params = request.params.openai
        if openai_params is not None and openai_params.service_tier is not None:
            tier = openai_params.service_tier.lower()
            gemini_tier = _SERVICE_TIER_MAP.get(tier)
            if gemini_tier is not None:
                body["service_tier"] = gemini_tier
            elif tier not in _SERVICE_TIER_MAP:
                logger.warning("service_tier=%r not recognized for Gemini; omitting", tier)

        return body

    @abstractmethod
    def _convert_conversation_to_input(
        self, conversation: Any, context: BuildContext | None = None
    ) -> list[dict[str, Any]]: ...

    @abstractmethod
    def _system_instruction_text(self, conversation: Any) -> str | None: ...

    @staticmethod
    def _warn_unsupported_params(request: InternalRequest) -> None:
        """Log warnings for parameters the Interactions API cannot honor."""
        params = request.params
        unsupported = [
            field
            for field in _UNSUPPORTED_COMMON_PARAMS
            if getattr(params, field, None) is not None
        ]
        gemini = params.gemini
        if gemini is not None:
            unsupported.extend(
                field
                for field in _UNSUPPORTED_GEMINI_PARAMS
                if getattr(gemini, field, None) is not None
            )
            if gemini.cached_content:
                unsupported.append("cached_content")
        n = getattr(params, "n", None)
        if n is not None and n > 1:
            unsupported.append(f"n={n} (candidateCount)")
        if unsupported:
            logger.warning(
                "Gemini Interactions API does not support parameter(s): "
                f"{', '.join(unsupported)}; they will be ignored. "
                "Switch the provider's metadata.api_variant back to "
                "'generate_content' if you need them."
            )

    def _build_generation_config(
        self,
        request: InternalRequest,
        model: str | None = None,
        model_family_overrides: Mapping[str, str] | None = None,
    ) -> dict[str, Any] | None:
        """Build the snake_case ``generation_config`` dict."""
        params = request.params
        effective_model = model or request.model
        config: dict[str, Any] = {}

        _SIMPLE_PARAM_MAP: dict[str, str] = {
            "max_tokens": "max_output_tokens",
            "temperature": "temperature",
            "top_p": "top_p",
            "seed": "seed",
        }
        for attr, key in _SIMPLE_PARAM_MAP.items():
            value = getattr(params, attr, None)
            if value is not None:
                config[key] = value

        if params.stop is not None:
            stops = [params.stop] if isinstance(params.stop, str) else params.stop
            config["stop_sequences"] = stops

        thinking = resolve_thinking(request)
        if thinking is not None:
            interactions_thinking = convert_to_gemini_interactions(thinking)
            if interactions_thinking:
                config.update(interactions_thinking)

        if params.gemini is not None and params.gemini.generation_config:
            config.update(normalize_generation_config(params.gemini.generation_config))

        # Speech handling (TTS). The Interactions API takes
        # ``speech_config`` as an ARRAY of {language, speaker, voice}
        # objects (single- or multi-speaker), unlike generateContent's
        # nested voiceConfig form.
        tts_model = is_gemini_tts_model(effective_model)

        if (tts_model or self._wants_openai_audio(params)) and "speech_config" not in config:
            voice = None
            if params.openai and isinstance(params.openai.audio, dict):
                voice = params.openai.audio.get("voice")
            config["speech_config"] = [{"voice": resolve_voice(voice)}]

        return config if config else None

    def _build_response_format(
        self, request: InternalRequest, model: str | None = None
    ) -> dict[str, Any] | list[dict[str, Any]] | None:
        """Build the top-level polymorphic ``response_format``.

        - JSON output → ``{"type": "text", "mime_type": "application/json",
          "schema": …}`` (standard JSON Schema, passed through untouched).
        - TTS / OpenAI audio modalities → ``{"type": "audio"}``.
        - Image models → ``{"type": "image"}``.
        """
        params = request.params
        effective_model = model or request.model

        if params.response_format is not None:
            if params.response_format.type in ("json_object", "json_schema"):
                fmt: dict[str, Any] = {"type": "text", "mime_type": "application/json"}
                schema = None
                if (
                    params.response_format.type == "json_schema"
                    and params.response_format.json_schema
                ):
                    # Protocol serializers store the full OpenAI wrapper
                    # {name, description, schema, strict}; Interactions wants
                    # the plain JSON Schema.
                    schema = unwrap_json_schema_wrapper(params.response_format.json_schema)
                elif params.gemini is not None and params.gemini.response_schema is not None:
                    schema = params.gemini.response_schema
                if schema:
                    fmt["schema"] = schema
                return fmt
            if params.response_format.type == "text":
                return {"type": "text"}

        if is_gemini_tts_model(effective_model) or self._wants_openai_audio(params):
            return {"type": "audio"}

        if GeminiInteractionsRequestBuilderMixin._is_gemini_image_model(effective_model):
            return {"type": "image"}

        # params.gemini.response_modalities (legacy escape hatch): map to the
        # closest response_format when a single modality is requested.
        if params.gemini is not None and params.gemini.response_modalities:
            modalities = params.gemini.response_modalities
            if isinstance(modalities, (list, tuple)) and len(modalities) == 1:
                modality = str(modalities[0]).upper()
                if modality == "AUDIO":
                    return {"type": "audio"}
                if modality == "IMAGE":
                    return {"type": "image"}

        return None

    def _render_hosted_tool_entry(
        self, hosted_type: str, tool: HostedTool
    ) -> dict[str, Any] | None:
        """Render one Interactions built-in tool entry, or None when unusable.

        Most entries are a bare ``{"type": …}``; ``file_search`` is rejected
        without store names (the legacy dialect drops it too), and
        ``computer_use`` takes a lowercase ``environment`` in this dialect.
        """
        params = tool.params if isinstance(tool.params, dict) else {}
        if hosted_type == "file_search":
            stores = (
                params.get("file_search_store_names")
                or params.get("fileSearchStoreNames")
                or params.get("vector_store_ids")
            )
            if not stores:
                logger.warning(
                    "Dropping built-in tool %r for Gemini Interactions provider: it "
                    "requires file_search_store_names and the client declared none",
                    tool.type,
                )
                return None
            entry: dict[str, Any] = {
                "type": "file_search",
                "file_search_store_names": stores,
            }
            top_k = params.get("top_k") or params.get("max_num_results")
            if top_k is not None:
                entry["top_k"] = top_k
            if params.get("metadata_filter"):
                entry["metadata_filter"] = params["metadata_filter"]
            return entry
        entry = {"type": hosted_type}
        if hosted_type == "mcp_server":
            # The native generateContent shape nests the URL in
            # ``streamableHttpTransport``; the Interactions tool is flat.
            params = dict(params)
            transport = params.pop("streamableHttpTransport", None)
            if isinstance(transport, dict):
                params.setdefault("url", transport.get("url"))
                if transport.get("headers"):
                    params.setdefault("headers", transport["headers"])
                params = {key: value for key, value in params.items() if value is not None}
        if hosted_type == "computer_use" and params.get("environment"):
            environment = str(params["environment"]).lower()
            entry["environment"] = environment.removeprefix("environment_")
            params = {k: v for k, v in params.items() if k != "environment"}
        if params:
            entry.update(params)
            entry["type"] = hosted_type
        return entry

    def _convert_tools_to_interactions(
        self, tools: list[ToolDefinition]
    ) -> list[dict[str, Any]] | None:
        """Convert tools into Interactions typed tool objects."""
        result: list[dict[str, Any]] = []
        has_google_search = False
        google_search_types: list[str] | None = None

        for tool in tools:
            if isinstance(tool, FunctionTool):
                result.append(
                    {
                        "type": "function",
                        "name": tool.name,
                        "description": tool.description or "",
                        "parameters": tool.parameters,
                    }
                )
            elif isinstance(tool, OpenAIToolSearchTool):
                result.append(
                    {
                        "type": "function",
                        "name": "tool_search",
                        "description": (
                            "Search for tools available to the assistant. "
                            "Use this when the user asks for a specific tool "
                            "or capability that you don't currently have."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "query": {
                                    "type": "string",
                                    "description": "The search query to find relevant tools",
                                },
                                "limit": {
                                    "type": "integer",
                                    "description": (
                                        "Maximum number of tools to return (default: 10)"
                                    ),
                                    "default": 10,
                                },
                            },
                            "required": ["query"],
                        },
                    }
                )
            elif isinstance(tool, (WebSearchTool, OpenAIWebSearchTool)):
                has_google_search = True
            elif isinstance(tool, HostedTool):
                # The Interactions wire spells every built-in as a typed tool;
                # host-side types without an Interactions equivalent stay out of
                # the body instead of reaching the upstream as unknown fields.
                hosted_type = INTERACTIONS_HOSTED_TYPES.get(tool.type)
                if hosted_type == "google_search":
                    has_google_search = True
                    params = tool.params if isinstance(tool.params, dict) else {}
                    search_types = params.get("search_types") or params.get("searchTypes")
                    if isinstance(search_types, list) and search_types:
                        google_search_types = search_types
                elif hosted_type is not None:
                    entry = self._render_hosted_tool_entry(hosted_type, tool)
                    if entry is not None:
                        result.append(entry)
                else:
                    logger.warning(
                        "Dropping hosted tool %r for Gemini Interactions provider: no equivalent",
                        tool.type,
                    )
            elif isinstance(tool, CustomTool):
                result.append(
                    {
                        "type": "function",
                        "name": tool.name,
                        "description": tool.description or "",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "content": {
                                    "type": "string",
                                    "description": (
                                        "The content of the custom tool call. "
                                        "Provide your response as a plain string."
                                    ),
                                }
                            },
                            "required": ["content"],
                        },
                    }
                )
            else:
                logger.warning(
                    "Dropping unsupported tool type %r for Gemini Interactions provider",
                    type(tool).__name__,
                )

        if has_google_search:
            entry: dict[str, Any] = {"type": "google_search"}
            if google_search_types:
                entry["search_types"] = google_search_types
            result.append(entry)

        return result or None

    def _build_tool_choice(self, request: InternalRequest) -> Any:
        """Build ``generation_config.tool_choice`` from request.tool_choice."""
        tool_choice = request.tool_choice
        if tool_choice is None:
            return None

        mode = "auto"
        allowed_names: list[str] | None = None

        if isinstance(tool_choice, str):
            if tool_choice in ("auto", "none", "required", "any", "validated"):
                mode = "any" if tool_choice in ("required", "any") else tool_choice
            else:
                mode = "any"
                allowed_names = [tool_choice]
        elif isinstance(tool_choice, ToolChoice):
            mode_map = {
                "auto": "auto",
                "none": "none",
                "required": "any",
                "any": "any",
                "validated": "validated",
            }
            mode = mode_map.get(tool_choice.mode, "auto")
            if tool_choice.name:
                allowed_names = [tool_choice.name]
        elif isinstance(tool_choice, (ToolChoiceFunction, ToolChoiceNamed, ToolChoiceCustom)):
            mode = "any"
            if tool_choice.name:
                allowed_names = [tool_choice.name]
        elif isinstance(tool_choice, ToolChoiceAllowedTools):
            mode_map = {"auto": "auto", "required": "any", "none": "none"}
            mode = mode_map.get(tool_choice.allowed_tools.mode, "auto")
            tool_names = [
                t["name"]
                for t in tool_choice.allowed_tools.tools
                if isinstance(t, dict) and "name" in t
            ]
            if tool_names:
                allowed_names = tool_names
        elif isinstance(tool_choice, ToolChoiceHosted):
            # No Gemini equivalent for forcing an OpenAI hosted tool by type.
            mode = "auto"

        if allowed_names and mode != "none":
            return {"allowed_tools": {"mode": mode, "tools": allowed_names}}
        return mode
