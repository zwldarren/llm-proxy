import logging
from abc import abstractmethod
from collections.abc import Mapping
from typing import Any

from llm_proxy.core.exceptions import ProviderError
from llm_proxy.core.thinking import (
    convert_to_gemini,
    convert_to_gemini_legacy,
    resolve_thinking,
)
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
from llm_proxy.serialization.gemini.google_search import generate_content_google_search_tool
from llm_proxy.serialization.gemini.model_family import (
    ignores_sampling_params,
    supports_json_schema_fields,
    uses_thinking_budget,
    uses_thinking_level,
)
from llm_proxy.serialization.gemini.speech import build_speech_config, is_gemini_tts_model
from llm_proxy.serialization.hosted_tools import GEMINI_HOSTED_TYPES

logger = logging.getLogger(__name__)

_GEMINI_UNSUPPORTED_SCHEMA_KEYS = frozenset(
    {
        "$defs",
        "$id",
        "$ref",
        "$schema",
        "additionalProperties",
        "allOf",
        "const",
        "contains",
        "definitions",
        "dependentRequired",
        "dependentSchemas",
        "else",
        "encrypted",
        "encrypted_content",
        "examples",
        "exclusiveMaximum",
        "exclusiveMinimum",
        "if",
        "maxContains",
        "minContains",
        "multipleOf",
        "not",
        "oneOf",
        "patternProperties",
        "prefixItems",
        "propertyNames",
        "ref",
        "then",
        "unevaluatedProperties",
        "uniqueItems",
    }
)

#: ``generateContent`` built-in tools whose object cannot be empty: key is the
#: Gemini field name, value the field that must carry configuration. A bare
#: ``{"file_search": {}}`` is rejected, so the tool is dropped with a warning.
_HOSTED_TOOL_REQUIRED_FIELDS: frozendict[str, str] = frozendict(
    {"file_search": "fileSearchStoreNames"}
)

#: ``ComputerUse.environment`` is required by the API reference, so the
#: documented browser default is supplied rather than an object the reference
#: calls incomplete. A client-supplied ``environment`` wins.
_COMPUTER_USE_DEFAULT_ENVIRONMENT = "ENVIRONMENT_BROWSER"

#: OpenAI ``service_tier`` → Gemini ``serviceTier``. ``auto`` means "let Google
#: pick", i.e. no field; Gemini spells OpenAI's ``default`` as ``standard``.
_GEMINI_SERVICE_TIERS: frozendict[str, str | None] = frozendict(
    {
        "auto": None,
        "default": "standard",
        "standard": "standard",
        "flex": "flex",
        "priority": "priority",
    }
)

#: Sampling parameters Gemini 4 / 3.6+ ignore (and warn about, with 400s
#: announced for a future release), so the proxy stops sending them.
_IGNORED_SAMPLING_PARAMS: frozenset[str] = frozenset({"temperature", "top_p", "top_k"})


def _resolve_gemini_ref(root: dict[str, Any], ref: str) -> dict[str, Any] | None:
    """Resolve a local JSON pointer ``ref`` against the schema root."""
    if not ref.startswith("#/"):
        return None
    current: Any = root
    for raw_part in ref[2:].split("/"):
        part = raw_part.replace("~1", "/").replace("~0", "~")
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current if isinstance(current, dict) else None


def _infer_json_type(value: Any) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return "string"


def sanitize_gemini_schema(
    schema: dict[str, Any] | None,
    *,
    _root: dict[str, Any] | None = None,
    _ref_path: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Rewrite a JSON Schema into the OpenAPI 3.0 subset Gemini 2.5 takes.

    Only the deprecated ``responseSchema``/``parameters`` pair needs this;
    Gemini 3+ strips nothing. Local ``$ref``s are inlined before unsupported
    keywords are dropped, ``type`` arrays become a single type plus
    ``nullable`` (or ``anyOf``), ``oneOf`` becomes ``anyOf``, and ``const``
    becomes a single-value ``enum``.
    """
    if schema is None:
        return {}
    root = schema if _root is None else _root

    ref = schema.get("$ref") or schema.get("ref")
    if isinstance(ref, str):
        target = _resolve_gemini_ref(root, ref)
        if ref in _ref_path:
            target_type = target.get("type") if isinstance(target, dict) else None
            if isinstance(target_type, str) and target_type != "object":
                return {"type": target_type}
            return {"type": "object", "properties": {"_": {"type": "string"}}}
        if target is not None:
            merged = {**target, **{k: v for k, v in schema.items() if k not in ("$ref", "ref")}}
            return sanitize_gemini_schema(merged, _root=root, _ref_path=(*_ref_path, ref))

    cleaned: dict[str, Any] = {}
    type_nullable = False
    for key, value in schema.items():
        if key in ("$ref", "ref", "const", "oneOf", "anyOf"):
            continue
        if key in _GEMINI_UNSUPPORTED_SCHEMA_KEYS:
            continue
        if key == "type" and isinstance(value, list):
            non_null = [t for t in value if isinstance(t, str) and t != "null"]
            type_nullable = any(t == "null" for t in value)
            if len(non_null) == 1:
                cleaned["type"] = non_null[0]
            elif len(non_null) > 1:
                cleaned["anyOf"] = [{"type": t} for t in non_null]
            continue
        if key == "properties" and isinstance(value, dict):
            cleaned["properties"] = {
                prop: sanitize_gemini_schema(subschema, _root=root, _ref_path=_ref_path)
                if isinstance(subschema, dict)
                else subschema
                for prop, subschema in value.items()
            }
            continue
        if isinstance(value, dict):
            cleaned[key] = sanitize_gemini_schema(value, _root=root, _ref_path=_ref_path)
        elif isinstance(value, list):
            cleaned[key] = [
                sanitize_gemini_schema(item, _root=root, _ref_path=_ref_path)
                if isinstance(item, dict)
                else item
                for item in value
            ]
        else:
            cleaned[key] = value

    # Merge an existing ``anyOf`` with the alternatives produced by a union
    # ``type`` array; handling it after the loop keeps the result independent of
    # the key order in the source schema.
    any_of_alternatives: list[Any] = []
    existing_any_of = schema.get("anyOf")
    if isinstance(existing_any_of, list):
        any_of_alternatives.extend(
            sanitize_gemini_schema(item, _root=root, _ref_path=_ref_path)
            if isinstance(item, dict)
            else item
            for item in existing_any_of
        )
    type_any_of = cleaned.get("anyOf")
    if isinstance(type_any_of, list):
        any_of_alternatives.extend(type_any_of)
    if any_of_alternatives:
        cleaned["anyOf"] = any_of_alternatives
    if type_nullable and ("type" in cleaned or "anyOf" in cleaned):
        cleaned["nullable"] = True

    if "const" in schema:
        const_value = schema["const"]
        if "type" not in cleaned and "anyOf" not in cleaned:
            cleaned["type"] = _infer_json_type(const_value)
        if "enum" not in cleaned:
            cleaned["enum"] = [str(const_value)]

    one_of = schema.get("oneOf")
    if isinstance(one_of, list):
        converted = [
            sanitize_gemini_schema(item, _root=root, _ref_path=_ref_path)
            if isinstance(item, dict)
            else item
            for item in one_of
        ]
        existing_any_of = cleaned.get("anyOf")
        cleaned["anyOf"] = (
            existing_any_of + converted if isinstance(existing_any_of, list) else converted
        )

    # Gemini requires every entry in `required` to have a corresponding definition in `properties`.
    if isinstance(cleaned.get("properties"), dict) and isinstance(cleaned.get("required"), list):
        cleaned["required"] = [r for r in cleaned["required"] if r in cleaned["properties"]]
        if not cleaned["required"]:
            del cleaned["required"]

    # OpenAPI 3.0's Schema requires every node to name a type/union, and an
    # OBJECT node to carry non-empty properties; a cycle-break ref or a schema
    # stripped to nothing gets a safe placeholder instead of an invalid ``{}``.
    if "type" not in cleaned and "anyOf" not in cleaned:
        cleaned["type"] = "string"
    if cleaned.get("type") == "object" and not cleaned.get("properties"):
        cleaned["properties"] = {"_": {"type": "string"}}
    return cleaned


class GeminiRequestBuilderMixin:
    def _build_provider_request(
        self, request: InternalRequest, context: BuildContext
    ) -> dict[str, Any]:
        if request.n is not None and request.n > 1:
            raise ProviderError(
                message=(
                    "Gemini generateContent returns one candidate; n > 1 is not "
                    "supported by this provider."
                ),
                error_type="invalid_request_error",
                status_code=400,
                provider_name="gemini",
            )
        # GenerateContentRequest.model is the resource name: "models/{model}".
        model = context.model or request.model
        body: dict[str, Any] = {"model": f"models/{model}" if model else model}
        contents, system_instruction = self._convert_conversation_to_gemini(
            request.conversation, context
        )
        body["contents"] = contents

        if system_instruction:
            body["system_instruction"] = {"parts": [{"text": system_instruction}]}

        gen_config = self._build_generation_config(
            request, model=model, model_family_overrides=context.model_family_overrides
        )
        if gen_config:
            body["generationConfig"] = gen_config

        # ``web_search_options`` has no Gemini equivalent; the grounding tool it
        # stands for is ``google_search`` (see ``with_web_search_options``).
        tools_for_body = with_web_search_options(
            request.tools,
            request.chat_web_search_options,
        )
        if isinstance(request.tool_choice, ToolChoiceAllowedTools):
            tools_for_body = filter_tools_for_allowed_choice(tools_for_body, request.tool_choice)
        tool_entries = (
            self._convert_tools_to_gemini(
                tools_for_body, model, model_family_overrides=context.model_family_overrides
            )
            if tools_for_body
            else None
        )
        if tool_entries:
            body["tools"] = tool_entries

        tool_config = (
            self._build_tool_config(
                request,
                model=model,
                has_builtin_tools=self._has_builtin_tools(tool_entries),
                model_family_overrides=context.model_family_overrides,
            )
            if tool_entries
            else None
        )
        if tool_config:
            body["toolConfig"] = tool_config

        if request.params.gemini and request.params.gemini.safety_settings:
            body["safetySettings"] = request.params.gemini.safety_settings

        if request.params.gemini and request.params.gemini.cached_content:
            body["cachedContent"] = request.params.gemini.cached_content

        openai_params = request.params.openai
        if openai_params is not None and openai_params.service_tier is not None:
            gemini_tier = _GEMINI_SERVICE_TIERS.get(openai_params.service_tier.lower())
            if gemini_tier is not None:
                body["serviceTier"] = gemini_tier
            else:
                logger.warning(
                    "service_tier=%r not recognized for Gemini; omitting",
                    openai_params.service_tier,
                )

        if request.extra:
            # Not valid Gemini top-level fields: never sent, not even under
            # "passthrough". Reasoning goes through ``thinkingConfig``.
            _GEMINI_INVALID_EXTRA_KEYS = frozenset(
                {
                    "reasoning",
                    "previous_response_id",
                    "background",
                    "background_options",
                    "max_tool_calls",
                    "truncation",
                    "include",
                    "responses_tools",
                    "text",
                    "responses_raw_fields",
                    # Synthesized by the Anthropic protocol parser; generateContent
                    # has no parallel-tool-call control and rejects unknown fields.
                    "parallel_tool_calls",
                }
            )
            # Gemini supports thinking effort only, so richer reasoning fields
            # would otherwise be dropped silently.
            reasoning_extra = request.extra.get("reasoning")
            if isinstance(reasoning_extra, dict):
                for key in ("mode", "context", "summary"):
                    if reasoning_extra.get(key) is not None:
                        logger.warning(
                            "reasoning.%s is not supported by Gemini provider "
                            "and will be ignored. Gemini only supports thinking "
                            "effort via generationConfig.thinkingConfig.",
                            key,
                        )
            if request.extra.get("responses_tools") is not None:
                logger.warning(
                    "responses_tools is not supported by Gemini provider and will be ignored."
                )
            body.update(
                {
                    k: v
                    for k, v in request.extra.items()
                    if v is not None and k not in _GEMINI_INVALID_EXTRA_KEYS
                }
            )

        return body

    @staticmethod
    def _warn_unsupported_params(request: InternalRequest, model: str | None) -> None:
        """Say out loud which requested parameters generateContent drops.

        ``candidateCount`` and logprobs answer with a bare 400 on every model
        reachable today, so those fields are dropped instead of sent.
        ``params.n`` stays authoritative for programmatic callers.
        """
        params = request.params
        dropped: list[str] = []
        n = getattr(request, "n", None)
        if n is not None and n > 1 and params.n is None:
            dropped.append(f"n={n} (candidateCount)")
        openai_params = params.openai
        if openai_params is not None:
            if openai_params.logprobs:
                dropped.append("logprobs")
            if openai_params.top_logprobs is not None:
                dropped.append(f"top_logprobs={openai_params.top_logprobs}")
        if dropped:
            logger.warning(
                "Gemini model %r does not support parameter(s): %s; ignoring them",
                model,
                ", ".join(dropped),
            )

    @staticmethod
    def _is_gemini_image_model(model: str | None) -> bool:
        """Whether *model* is a Gemini image model, covering both spellings Google
        ships: the ``…-image`` family and the ``gemini-nano-banana-*`` ids.
        """
        if model is None:
            return False
        name = model.lower()
        return "-image" in name or "nano-banana" in name

    _SIMPLE_PARAM_MAP: dict[str, str] = {
        "max_tokens": "maxOutputTokens",
        "temperature": "temperature",
        "top_p": "topP",
        "frequency_penalty": "frequencyPenalty",
        "presence_penalty": "presencePenalty",
        "seed": "seed",
        "n": "candidateCount",
    }

    _GEMINI_PARAM_MAP: dict[str, str] = {
        "top_k": "topK",
        "candidate_count": "candidateCount",
        "response_modalities": "responseModalities",
        "response_mime_type": "responseMimeType",
        "speech_config": "speechConfig",
    }

    def _build_generation_config(
        self,
        request: InternalRequest,
        model: str | None = None,
        model_family_overrides: Mapping[str, str] | None = None,
    ) -> dict[str, Any] | None:
        params = request.params
        effective_model = model or request.model
        config: dict[str, Any] = {}

        self._warn_unsupported_params(request, effective_model)

        ignoring_sampling = ignores_sampling_params(effective_model, model_family_overrides)
        for attr, key in self._SIMPLE_PARAM_MAP.items():
            value = getattr(params, attr, None)
            if value is None:
                continue
            if ignoring_sampling and attr in _IGNORED_SAMPLING_PARAMS:
                logger.warning(
                    "Gemini model %r ignores %s (the API returns a deprecation "
                    "warning and will reject it in a future release); omitting it",
                    effective_model,
                    attr,
                )
                continue
            config[key] = value

        if params.stop is not None:
            stops = [params.stop] if isinstance(params.stop, str) else params.stop
            config["stopSequences"] = stops

        self._apply_response_format(
            config, params.response_format, effective_model, model_family_overrides
        )

        thinking = resolve_thinking(request)
        if thinking is not None:
            if uses_thinking_level(effective_model, model_family_overrides):
                gemini_thinking = convert_to_gemini(
                    thinking, effective_model, model_family_overrides
                )
                if gemini_thinking:
                    config.update(gemini_thinking)
            elif uses_thinking_budget(effective_model, model_family_overrides):
                gemini_thinking = convert_to_gemini_legacy(
                    thinking, effective_model, model_family_overrides
                )
                if gemini_thinking:
                    config.update(gemini_thinking)
            else:
                if thinking.type != "disabled":
                    logger.warning(
                        "thinking config is not supported by model %r (requires "
                        "Gemini 2.5+); omitting thinkingConfig",
                        effective_model,
                    )

        if params.gemini:
            for attr, key in self._GEMINI_PARAM_MAP.items():
                if attr == "top_k" and ignoring_sampling:
                    if params.gemini.top_k is not None:
                        logger.warning(
                            "Gemini model %r ignores top_k; omitting it", effective_model
                        )
                    continue
                value = getattr(params.gemini, attr, None)
                if value is not None:
                    config[key] = value
            if params.gemini.response_schema is not None and "responseFormat" not in config:
                # The gemini-native escape hatch: emit the schema on the shape this
                # family understands, plain JSON Schema or the sanitized subset.
                if supports_json_schema_fields(effective_model, model_family_overrides):
                    # The enum slot accepts APPLICATION_JSON only: the API answers
                    # `application/json` with a bare 400, and omitting the member
                    # is rejected as an invalid argument.
                    config["responseFormat"] = {
                        "text": {
                            "mimeType": "APPLICATION_JSON",
                            "schema": params.gemini.response_schema,
                        }
                    }
                else:
                    config["responseSchema"] = sanitize_gemini_schema(params.gemini.response_schema)
            if params.gemini.generation_config:
                config.update(params.gemini.generation_config)

        # Speech handling: explicit speech_config/response_modalities (set above
        # via params.gemini) beats the OpenAI audio-modality translation, which
        # beats TTS model defaults. Gaps are filled, never overwritten.
        openai_params = params.openai
        wants_openai_audio = bool(
            openai_params
            and openai_params.modalities
            and any(m.lower() == "audio" for m in openai_params.modalities)
        )
        tts_model = is_gemini_tts_model(effective_model)

        if "responseModalities" not in config:
            if tts_model:
                # TTS models produce audio output only.
                config["responseModalities"] = ["AUDIO"]
            elif wants_openai_audio:
                config["responseModalities"] = ["TEXT", "AUDIO"]
            elif self._is_gemini_image_model(effective_model):
                # Image models are documented with TEXT + IMAGE: the text carries
                # the commentary that becomes ``revised_prompt``.
                config["responseModalities"] = ["TEXT", "IMAGE"]

        if (tts_model or wants_openai_audio) and "speechConfig" not in config:
            voice = None
            if openai_params and isinstance(openai_params.audio, dict):
                voice = openai_params.audio.get("voice")
            config["speechConfig"] = build_speech_config(voice)

        return config if config else None

    @staticmethod
    def _apply_response_format(
        config: dict[str, Any],
        response_format: Any,
        model: str | None,
        model_family_overrides: Mapping[str, str] | None = None,
    ) -> None:
        """Emit the structured-output request on the shape *model* understands.

        Gemini 3+ takes ``responseFormat.text`` with plain JSON Schema; older
        families keep the ``responseMimeType``/``responseSchema`` pair.
        """
        if response_format is None:
            return
        schema: dict[str, Any] | None = None
        if response_format.type == "json_schema" and response_format.json_schema:
            # Protocol serializers store the full OpenAI wrapper
            # {name, description, schema, strict}; both Gemini shapes want the
            # plain JSON Schema.
            schema = unwrap_json_schema_wrapper(response_format.json_schema)
        elif response_format.type != "json_object":
            return

        if supports_json_schema_fields(model, model_family_overrides):
            # ``TextResponseFormat.mime_type`` is a string enum, not a MIME string:
            # ``application/json`` is a bare 400 and a member-less text object is
            # rejected. The plain string form lives on legacy ``responseMimeType``.
            text_format: dict[str, Any] = {"mimeType": "APPLICATION_JSON"}
            if schema is not None:
                text_format["schema"] = schema
            config["responseFormat"] = {"text": text_format}
        else:
            config["responseMimeType"] = "application/json"
            if schema is not None:
                config["responseSchema"] = sanitize_gemini_schema(schema)

    @staticmethod
    def _has_builtin_tools(tool_entries: list[dict[str, Any]] | None) -> bool:
        if not tool_entries:
            return False
        return any(key != "function_declarations" for entry in tool_entries for key in entry)

    @staticmethod
    def _render_hosted_tool(key: str, tool: HostedTool) -> dict[str, Any] | None:
        """Render one built-in tool entry, or ``None`` when it cannot be built.

        Most are field-less objects; ``file_search``, ``computer_use`` and
        ``mcp_server`` each carry configuration.
        """
        params = tool.params if isinstance(tool.params, dict) else {}
        if key == "mcp_server":
            return GeminiRequestBuilderMixin._render_mcp_server_tool(tool, params)
        if key == "computer_use":
            environment = params.get("environment") or _COMPUTER_USE_DEFAULT_ENVIRONMENT
            return {"computer_use": {"environment": environment}}
        required = _HOSTED_TOOL_REQUIRED_FIELDS.get(key)
        if required is None:
            return {key: {}}
        stores = (
            params.get(required)
            or params.get("file_search_store_names")
            or params.get("vector_store_ids")
        )
        if not stores:
            logger.warning(
                "Dropping built-in tool %r for Gemini provider: it requires %s "
                "and the client declared none",
                tool.type,
                required,
            )
            return None
        return {key: {required: stores}}

    @staticmethod
    def _render_mcp_server_tool(tool: HostedTool, params: dict[str, Any]) -> dict[str, Any] | None:
        """Render ``mcp_server`` as generateContent's ``mcpServers`` array.

        The Interactions spelling is ``{"type", "name", "url"}``; here it becomes
        ``{name, streamableHttpTransport: {url, headers}}``, and a declaration
        already carrying the native transport passes through.
        """
        name = params.get("name") or tool.name or "mcp_server"
        transport = params.get("streamableHttpTransport")
        if isinstance(transport, dict):
            return {"mcpServers": [{"name": name, "streamableHttpTransport": transport}]}
        url = params.get("url") or params.get("endpoint")
        if not url:
            logger.warning(
                "Dropping built-in tool %r for Gemini provider: mcp_server requires a url",
                tool.type,
            )
            return None
        http_transport: dict[str, Any] = {"url": url}
        headers = params.get("headers")
        if isinstance(headers, dict) and headers:
            http_transport["headers"] = headers
        return {"mcpServers": [{"name": name, "streamableHttpTransport": http_transport}]}

    def _convert_tools_to_gemini(
        self,
        tools: list[ToolDefinition],
        model: str | None = None,
        model_family_overrides: Mapping[str, str] | None = None,
    ) -> list[dict[str, Any]] | None:
        """Convert tool definitions to the Gemini ``tools`` array.

        ``tools`` is ``array<Tool>`` (protojson rejects a bare object), with
        declarations and the grounding tool on one entry. *model* selects the
        declaration shape: ``parametersJsonSchema`` on Gemini 3+, the sanitized
        OpenAPI-subset ``parameters`` before that.
        """
        declarations: list[dict[str, Any]] = []
        has_google_search = False
        google_search_tool: dict[str, Any] = {}
        hosted_entries: list[dict[str, Any]] = []
        json_schema_params = supports_json_schema_fields(model, model_family_overrides)

        for tool in tools:
            if isinstance(tool, FunctionTool):
                decl: dict[str, Any] = {"name": tool.name}
                if tool.description:
                    decl["description"] = tool.description
                if json_schema_params:
                    # Mutually exclusive with ``parameters``; the client schema
                    # passes through untouched.
                    decl["parametersJsonSchema"] = tool.parameters or {"type": "object"}
                else:
                    decl["parameters"] = sanitize_gemini_schema(tool.parameters)
                declarations.append(decl)
            elif isinstance(tool, OpenAIToolSearchTool):
                # Responses tool_search as a plain function declaration Gemini
                # can recognize and invoke.
                decl = {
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
                                "description": "Maximum number of tools to return (default: 10)",
                                "default": 10,
                            },
                        },
                        "required": ["query"],
                    },
                }
                declarations.append(decl)
            elif isinstance(tool, (WebSearchTool, OpenAIWebSearchTool)):
                has_google_search = True
            elif isinstance(tool, (CodeExecutionTool, CodeInterpreterTool)):
                # Anthropic ``code_execution_*`` and OpenAI ``code_interpreter``:
                # generateContent runs code itself via field-less ``CodeExecution``.
                hosted_entries.append({"code_execution": {}})
            elif isinstance(tool, HostedTool):
                # Gemini consumes a subset of hosted tools as bare keys
                # (``{"google_search": {}}``); the rest are dropped here rather
                # than reaching the upstream as unknown fields.
                key = GEMINI_HOSTED_TYPES.get(tool.type)
                if key == "google_search":
                    has_google_search = True
                    google_search_tool.update(generate_content_google_search_tool(tool.params))
                elif key is not None:
                    entry = self._render_hosted_tool(key, tool)
                    if entry is not None:
                        hosted_entries.append(entry)
                else:
                    logger.warning(
                        "Dropping hosted tool %r for Gemini provider: no "
                        "generateContent equivalent",
                        tool.type,
                    )
            elif isinstance(tool, CustomTool):
                # Custom tools are not native here, so they become function
                # declarations with a "content" string; the OpenResponses
                # serializer unwraps {"content": ...} on the response side.
                decl: dict[str, Any] = {
                    "name": tool.name,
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
                if tool.description:
                    decl["description"] = tool.description
                declarations.append(decl)
                logger.debug(
                    "Converted CustomTool %r to Gemini function declaration",
                    tool.name,
                )
            else:
                logger.warning(
                    "Dropping unsupported tool type %r for Gemini provider",
                    type(tool).__name__,
                )

        entry: dict[str, Any] = {}
        if declarations:
            entry["function_declarations"] = declarations
        if has_google_search:
            entry["google_search"] = google_search_tool
        for hosted in hosted_entries:
            self._merge_hosted_gemini_tool(entry, hosted)

        return [entry] if entry else None

    @staticmethod
    def _merge_hosted_gemini_tool(entry: dict[str, Any], hosted: dict[str, Any]) -> None:
        """Merge one hosted tool into the shared Tool object without overwriting lists."""
        for key, value in hosted.items():
            if key == "mcpServers" and isinstance(value, list):
                existing = entry.setdefault(key, [])
                if isinstance(existing, list):
                    existing.extend(value)
                else:
                    entry[key] = value
                continue
            if key == "file_search" and isinstance(value, dict):
                existing = entry.get(key)
                if isinstance(existing, dict):
                    merged = dict(existing)
                    stores = list(existing.get("fileSearchStoreNames") or [])
                    for store in value.get("fileSearchStoreNames") or []:
                        if store not in stores:
                            stores.append(store)
                    if stores:
                        merged["fileSearchStoreNames"] = stores
                    for nested_key, nested_value in value.items():
                        if nested_key != "fileSearchStoreNames" and nested_key not in merged:
                            merged[nested_key] = nested_value
                    entry[key] = merged
                else:
                    entry[key] = value
                continue
            entry[key] = value

    def _build_tool_config(
        self,
        request: InternalRequest,
        model: str | None = None,
        has_builtin_tools: bool = False,
        model_family_overrides: Mapping[str, str] | None = None,
    ) -> dict[str, Any] | None:
        """Build ``toolConfig``: the calling mode plus tool-context circulation.

        ``includeServerSideToolInvocations`` makes Gemini 3+ share built-in tool
        calls and results (``toolCall``/``toolResponse`` parts) with the
        conversation. AUTO is not supported alongside it and VALIDATED becomes
        the default, so an AUTO request omits ``functionCallingConfig`` entirely.
        """
        tool_choice = request.tool_choice
        include_server_side = (
            supports_json_schema_fields(model, model_family_overrides) and has_builtin_tools
        )

        config: dict[str, Any] = {}
        if tool_choice is not None:
            mode = "AUTO"
            allowed_names: list[str] | None = None

            if isinstance(tool_choice, str):
                mode_map = {"auto": "AUTO", "none": "NONE", "required": "ANY"}
                mode = mode_map.get(tool_choice, "ANY")
                if tool_choice not in mode_map:
                    allowed_names = [tool_choice]
            elif isinstance(tool_choice, ToolChoice):
                mode_map = {
                    "auto": "AUTO",
                    "none": "NONE",
                    "required": "ANY",
                    "any": "ANY",
                    "validated": "VALIDATED",
                }
                mode = mode_map.get(tool_choice.mode, "AUTO")
                if tool_choice.name:
                    allowed_names = [tool_choice.name]
            elif isinstance(tool_choice, (ToolChoiceFunction, ToolChoiceNamed, ToolChoiceCustom)):
                mode = "ANY"
                if tool_choice.name:
                    allowed_names = [tool_choice.name]
            elif isinstance(tool_choice, ToolChoiceAllowedTools):
                mode_map = {
                    "auto": "AUTO",
                    "required": "ANY",
                    "none": "NONE",
                    "validated": "VALIDATED",
                }
                mode = mode_map.get(tool_choice.allowed_tools.mode, "AUTO")
                tool_names = [
                    t["name"]
                    for t in tool_choice.allowed_tools.tools
                    if isinstance(t, dict) and "name" in t
                ]
                if tool_names:
                    allowed_names = tool_names
            elif isinstance(tool_choice, ToolChoiceHosted):
                # Gemini cannot force an OpenAI hosted tool; let the model choose.
                mode = "AUTO"

            # ``allowedFunctionNames`` only goes with ANY/VALIDATED; AUTO plus a
            # whitelist is a 400, so upgrade to VALIDATED and keep the list.
            if allowed_names and mode == "AUTO":
                mode = "VALIDATED"
            effective_allowed = allowed_names if mode in ("ANY", "VALIDATED") else None
            if not (include_server_side and mode == "AUTO" and not effective_allowed):
                function_calling: dict[str, Any] = {"mode": mode}
                if effective_allowed:
                    function_calling["allowedFunctionNames"] = effective_allowed
                config["functionCallingConfig"] = function_calling

        if include_server_side:
            config["includeServerSideToolInvocations"] = True

        return config or None

    @abstractmethod
    def _convert_conversation_to_gemini(
        self, conversation: Any, context: BuildContext | None = None
    ) -> tuple[list[dict[str, Any]], str | None]: ...
