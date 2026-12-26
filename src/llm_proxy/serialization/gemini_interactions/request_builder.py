"""Request builder for the Gemini Interactions API serializer.

Builds ``interactions.create`` bodies: a stateless Step-array ``input``,
snake_case ``generation_config``, the top-level polymorphic ``response_format``,
typed ``tools``, and ``store=false`` by default (``previous_interaction_id`` and
``background`` force storage back on). Extra passthrough is a whitelist, not an
open merge. Unsupported parameters are warn-and-dropped; ``safety_settings`` is
supported with the legacy vocabulary mapped onto the snake_case one.
"""

import logging
from abc import abstractmethod
from collections.abc import Mapping
from typing import Any

from llm_proxy.core.exceptions import ProviderError
from llm_proxy.core.thinking import convert_to_gemini_interactions, resolve_thinking
from llm_proxy.models import InternalRequest
from llm_proxy.models.tools import (
    CodeExecutionTool,
    CodeInterpreterTool,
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
    filter_tools_for_allowed_choice,
)
from llm_proxy.models.tools.openai_builtin import with_web_search_options
from llm_proxy.models.types import unwrap_json_schema_wrapper
from llm_proxy.serialization.context import BuildContext
from llm_proxy.serialization.gemini.google_search import interactions_search_types
from llm_proxy.serialization.gemini.model_family import (
    ignores_sampling_params,
    uses_thinking_level,
)
from llm_proxy.serialization.gemini.request_builder import GeminiRequestBuilderMixin
from llm_proxy.serialization.gemini.speech import is_gemini_tts_model, resolve_voice
from llm_proxy.serialization.hosted_tools import INTERACTIONS_HOSTED_TYPES

logger = logging.getLogger(__name__)

# Extra keys that map onto Interactions top-level fields. Anything else is
# silently ignored: Interactions rejects unknown top-level fields, unlike
# generateContent. The adapter's generic body merge applies the same whitelist.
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

#: Common sampling parameters and their Interactions generation_config keys.
_INTERACTIONS_SIMPLE_PARAM_MAP: frozendict[str, str] = frozendict(
    {
        "max_tokens": "max_output_tokens",
        "temperature": "temperature",
        "top_p": "top_p",
        "seed": "seed",
    }
)

# generateContent-only parameters this dialect does not support: warned about
# and ignored (need them -> stay on the default variant).
_UNSUPPORTED_COMMON_PARAMS = ("frequency_penalty", "presence_penalty")
_UNSUPPORTED_GEMINI_PARAMS = ("top_k", "candidate_count")

#: ``generateContent`` ``generationConfig`` keys → the snake_case
#: ``generation_config`` keys. Operators write the escape hatch in whichever
#: dialect they know, and unknown fields are rejected, so keys are renamed and
#: the rest dropped.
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
        # The reference names it ``structured_speech_config`` while the speech
        # guide and SDKs say ``speech_config``; both land on the same field.
        "structuredSpeechConfig": "speech_config",
        "structured_speech_config": "speech_config",
        # ``mediaResolution`` has no ``generation_config`` counterpart here
        # (resolution is per content), so it drops with the unknown-key warning.
        "tool_choice": "tool_choice",
    }
)


def normalize_generation_config(raw: dict[str, Any]) -> dict[str, Any]:
    """Rename an escape-hatch ``generationConfig`` onto the Interactions keys.

    ``includeThoughts`` folds into ``thinking_summaries`` (``auto``/``none``), the
    dialect's summary mode; unknown keys are dropped rather than sent.
    """
    normalized: dict[str, Any] = {}
    dropped: list[str] = []
    for key, value in raw.items():
        if key in {"includeThoughts", "include_thoughts"}:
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

#: generateContent ``HarmBlockThreshold`` → Interactions threshold. ``BLOCK_NONE``
#: becomes ``off`` (allow all), which is what the legacy value meant.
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

    Entries with no counterpart are dropped with one warning instead of failing
    the request; entries already in the Interactions vocabulary pass through.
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
    has_function = any(tool.get("type") == "function" for tool in tools)
    has_builtin = any(tool.get("type") in _CIRCULATION_TOOL_TYPES for tool in tools)
    return has_function and has_builtin


class GeminiInteractionsRequestBuilderMixin:
    def filter_extra_for_body(self, extra: dict[str, Any]) -> dict[str, Any]:
        """The subset of ``request.extra`` allowed on an Interactions body.

        The API rejects unknown top-level fields, so the whitelist applies on
        every body path, including the adapter's speech/image merge.
        """
        return {k: v for k, v in extra.items() if k in EXTRA_ALLOWED_KEYS}

    @staticmethod
    def _is_gemini_image_model(model: str | None) -> bool:
        """Whether *model* is a Gemini image model (dialect-independent check)."""
        return model is not None and GeminiRequestBuilderMixin._is_gemini_image_model(model)

    @staticmethod
    def _wants_openai_audio(params: Any) -> bool:
        openai_params = params.openai
        return bool(
            openai_params
            and openai_params.modalities
            and any(m.lower() == "audio" for m in openai_params.modalities)
        )

    def _build_provider_request(
        self, request: InternalRequest, context: BuildContext
    ) -> dict[str, Any]:
        if request.n is not None and request.n > 1:
            raise ProviderError(
                message=(
                    "Gemini Interactions returns one interaction; n > 1 is not "
                    "supported by this provider."
                ),
                error_type="invalid_request_error",
                status_code=400,
                provider_name="gemini-interactions",
            )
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

        tools_for_body = with_web_search_options(
            request.tools,
            request.chat_web_search_options,
        )
        if isinstance(request.tool_choice, ToolChoiceAllowedTools):
            tools_for_body = filter_tools_for_allowed_choice(tools_for_body, request.tool_choice)
        if tools_for_body:
            tools = self._convert_tools_to_interactions(tools_for_body)
            if tools:
                body["tools"] = tools

        if body.get("tools"):
            tool_choice = self._build_tool_choice(request)
            if _uses_tool_circulation(body["tools"]):
                # Built-in plus custom tools enable tool context circulation,
                # whose documented default is ``validated``; ``auto`` is not
                # supported in that mode.
                if tool_choice in (None, "auto"):
                    tool_choice = "validated"
                elif isinstance(tool_choice, dict):
                    allowed = tool_choice.get("allowed_tools")
                    if isinstance(allowed, dict) and allowed.get("mode") == "auto":
                        tool_choice = {
                            **tool_choice,
                            "allowed_tools": {**allowed, "mode": "validated"},
                        }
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

        # safety_settings uses the lowercase ``HarmCategory`` vocabulary here.
        gemini = request.params.gemini
        if gemini is not None and gemini.safety_settings:
            safety_settings = convert_safety_settings(gemini.safety_settings)
            if safety_settings:
                body["safety_settings"] = safety_settings

        self._warn_unsupported_params(request)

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
        params = request.params
        effective_model = model or request.model
        config: dict[str, Any] = {}

        ignoring_sampling = ignores_sampling_params(effective_model, model_family_overrides)
        for attr, key in _INTERACTIONS_SIMPLE_PARAM_MAP.items():
            value = getattr(params, attr, None)
            if value is None:
                continue
            if ignoring_sampling and attr in ("temperature", "top_p"):
                logger.warning(
                    "Gemini model %r ignores %s; omitting it from the Interactions request",
                    effective_model,
                    attr,
                )
                continue
            config[key] = value

        if params.stop is not None:
            stops = [params.stop] if isinstance(params.stop, str) else params.stop
            config["stop_sequences"] = stops

        thinking = resolve_thinking(request)
        if thinking is not None and uses_thinking_level(effective_model, model_family_overrides):
            interactions_thinking = convert_to_gemini_interactions(
                thinking, effective_model, model_family_overrides
            )
            if interactions_thinking:
                config.update(interactions_thinking)

        if params.gemini is not None and params.gemini.generation_config:
            config.update(normalize_generation_config(params.gemini.generation_config))

        # TTS: this API takes ``speech_config`` as an array of
        # {language, speaker, voice} objects (single- or multi-speaker), unlike
        # generateContent's nested voiceConfig form.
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

        JSON output becomes ``{"type": "text", "mime_type": "application/json"}``
        with the plain schema, TTS and OpenAI audio modalities ``{"type":
        "audio"}``, and image models ``{"type": "image"}``.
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
                    # {name, description, schema, strict}; this wants the plain
                    # JSON Schema.
                    schema = unwrap_json_schema_wrapper(params.response_format.json_schema)
                elif params.gemini is not None and params.gemini.response_schema is not None:
                    schema = params.gemini.response_schema
                if schema:
                    fmt["schema"] = schema
                return fmt
            if params.response_format.type == "text":
                return {"type": "text"}

        if params.gemini is not None:
            gemini_schema = params.gemini.response_schema
            if gemini_schema is not None:
                return {
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": gemini_schema,
                }
            mime_type = (params.gemini.response_mime_type or "").strip().lower()
            if mime_type == "application/json":
                return {"type": "text", "mime_type": "application/json"}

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
        """Render one Interactions built-in tool entry, or ``None`` when unusable.

        Most are a bare ``{"type": …}``; ``file_search`` is rejected without store
        names, and ``computer_use`` takes a lowercase ``environment`` here.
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
        result: list[dict[str, Any]] = []
        has_google_search = False
        google_search_types: list[str] = []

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
            elif isinstance(tool, (CodeExecutionTool, CodeInterpreterTool)):
                if not any(entry.get("type") == "code_execution" for entry in result):
                    result.append({"type": "code_execution"})
            elif isinstance(tool, WebSearchTool | OpenAIWebSearchTool):
                has_google_search = True
            elif isinstance(tool, HostedTool):
                # Every built-in is a typed tool here; types without an equivalent
                # stay out of the body instead of reaching the upstream as unknown
                # fields.
                hosted_type = INTERACTIONS_HOSTED_TYPES.get(tool.type)
                if hosted_type == "google_search":
                    has_google_search = True
                    for search_type in interactions_search_types(tool.params):
                        if search_type not in google_search_types:
                            google_search_types.append(search_type)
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
            mode_map = {
                "auto": "auto",
                "required": "any",
                "none": "none",
                "validated": "validated",
            }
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
