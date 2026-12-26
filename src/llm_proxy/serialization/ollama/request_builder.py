import functools
import logging
from typing import Any

from llm_proxy.core.exceptions import ProviderError, ValidationError
from llm_proxy.core.thinking import convert_to_ollama, resolve_thinking
from llm_proxy.models import InternalEmbeddingRequest, InternalRequest
from llm_proxy.models.embedding import is_token_id_input
from llm_proxy.models.tools import (
    CustomTool,
    FunctionTool,
    OpenAIToolSearchTool,
    ToolChoice,
    ToolChoiceAllowedTools,
    ToolChoiceCustom,
    ToolChoiceFunction,
    ToolChoiceNamed,
    ToolDefinition,
    custom_tool_bridge_description,
    filter_tools_for_allowed_choice,
)
from llm_proxy.models.types import unwrap_json_schema_wrapper
from llm_proxy.serialization.context import BuildContext

logger = logging.getLogger(__name__)


# ``tool_choice`` is surfaced once per process rather than on every request.
@functools.cache
def _warn_tool_choice_ignored() -> None:
    logger.warning("tool_choice is not supported by the Ollama provider and will be ignored")


OLLAMA_NATIVE_OPTIONS: frozenset[str] = frozenset(
    {
        "seed",
        "top_k",
        "min_p",
        "repeat_penalty",
        "repeat_last_n",
        "typical_p",
        "num_ctx",
        "num_predict",
        "num_keep",
        "num_gpu",
        "num_thread",
        "num_batch",
        "main_gpu",
        "use_mmap",
        "draft_num_predict",
    }
)

#: Ollama native top-level request parameters (not ``options.*``) that clients
#: may pass via extra: exempt from the unknown-fields policy so they reach the
#: body. ``think`` drives reasoning output, ``truncate``/``shift`` context
#: overflow (Ollama >= 0.8), ``keep_alive`` model unload timing.
OLLAMA_NATIVE_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        "keep_alive",
        "think",
        "truncate",
        "shift",
        "format",
        "raw",
    }
)

#: Ollama's documented top-level ``options`` object; merged after the
#: sampling parameters derived from the unified request.
OLLAMA_OPTIONS_EXTRA_KEY = "options"

# Responses-API-only extra keys with no Ollama equivalent: never leaked as
# top-level keys (Ollama ignores them silently, which only confuses).
OLLAMA_RESPONSES_ONLY_KEYS: frozenset[str] = frozenset(
    {
        "previous_response_id",
        "include",
        "reasoning",
        "truncation",
        "background",
        "background_options",
        "max_tool_calls",
        "responses_tools",
        "text",
        "metadata",
        "service_tier",
        "safety_identifier",
        "prompt_cache_key",
        "store",
        "parallel_tool_calls",
        "responses_raw_fields",
    }
)

# Ollama option keys removed from the request API (Modelfile-only since 0.8):
# ignored in ``options.*`` and at top level, so they are dropped outright.
OLLAMA_STALE_OPTION_KEYS: frozenset[str] = frozenset(
    {
        "tfs_z",
        "mirostat",
        "mirostat_eta",
        "mirostat_tau",
        "epsilon_cutoff",
        "eta_cutoff",
    }
)


class OllamaRequestBuilderMixin:
    def _build_provider_request(
        self, request: InternalRequest, context: BuildContext
    ) -> dict[str, Any]:
        messages = self._convert_conversation_to_ollama(request.conversation, context)

        body: dict[str, Any] = {
            "model": context.model or request.model,
            "messages": messages,
        }

        body["stream"] = context.stream

        if request.n is not None and request.n > 1:
            raise ProviderError(
                message="Ollama runs one completion per request; n > 1 is not supported.",
                error_type="invalid_request_error",
                status_code=400,
                provider_name="ollama",
            )

        tool_choice = request.tool_choice
        forced_tool_choice = (
            isinstance(tool_choice, (ToolChoiceFunction, ToolChoiceNamed, ToolChoiceCustom))
            or (isinstance(tool_choice, str) and tool_choice not in ("auto", "none"))
            or (isinstance(tool_choice, ToolChoice) and tool_choice.mode not in ("auto", "none"))
            or (
                isinstance(tool_choice, ToolChoiceAllowedTools)
                and tool_choice.allowed_tools.mode == "required"
            )
        )
        if forced_tool_choice:
            raise ProviderError(
                message=(
                    "Ollama does not support forcing a specific tool or requiring a tool call; "
                    "use tool_choice 'auto' or 'none'."
                ),
                error_type="invalid_request_error",
                status_code=400,
                provider_name="ollama",
            )
        chosen_tools = filter_tools_for_allowed_choice(request.tools or [], tool_choice)
        if (
            tool_choice == "none"
            or (isinstance(tool_choice, ToolChoice) and tool_choice.mode == "none")
            or (
                isinstance(tool_choice, ToolChoiceAllowedTools)
                and tool_choice.allowed_tools.mode == "none"
            )
        ):
            chosen_tools = []
        if chosen_tools:
            tools_list = self._convert_tools_to_ollama(chosen_tools)
            if tools_list:
                body["tools"] = tools_list

        # Ollama has no tool_choice parameter; surface the drop rather than
        # ignoring a client's explicit tool selection.
        if tool_choice is not None:
            _warn_tool_choice_ignored()

        if request.params.response_format:
            rf = request.params.response_format
            if rf.type == "json_object":
                body["format"] = "json"
            elif rf.type == "json_schema":
                schema = unwrap_json_schema_wrapper(rf.json_schema)
                body["format"] = schema if schema else "json"

        options: dict[str, Any] = {}
        if request.params.temperature is not None:
            options["temperature"] = request.params.temperature
        if request.params.max_tokens is not None:
            options["num_predict"] = request.params.max_tokens
        if request.params.top_p is not None:
            options["top_p"] = request.params.top_p
        if request.params.stop is not None:
            options["stop"] = (
                request.params.stop
                if isinstance(request.params.stop, list)
                else [request.params.stop]
            )
        # These sampling params are parsed into params (never into extra), so
        # they must be mapped here or they are silently dropped.
        if request.params.presence_penalty is not None:
            options["presence_penalty"] = request.params.presence_penalty
        if request.params.frequency_penalty is not None:
            options["frequency_penalty"] = request.params.frequency_penalty
        if request.params.seed is not None:
            options["seed"] = request.params.seed
        # Anthropic clients carry top_k in params.anthropic; Ollama has a native
        # options.top_k equivalent.
        if request.params.anthropic is not None and request.params.anthropic.top_k is not None:
            options["top_k"] = request.params.anthropic.top_k

        if options:
            body["options"] = options

        think_value = convert_to_ollama(resolve_thinking(request))
        if think_value is not None:
            body["think"] = think_value

        if request.params.openai and request.params.openai.logprobs:
            body["logprobs"] = True
            if request.params.openai.top_logprobs is not None:
                body["top_logprobs"] = request.params.openai.top_logprobs

        if request.extra:
            # OpenResponses truncation=disabled maps to the native top-level
            # truncate: false, so context overflow errors instead of truncating.
            if request.extra.get("truncation") == "disabled":
                body["truncate"] = False

            native_options = {k: v for k, v in request.extra.items() if k in OLLAMA_NATIVE_OPTIONS}
            if native_options:
                body.setdefault("options", {}).update(native_options)

            extra_options = request.extra.get(OLLAMA_OPTIONS_EXTRA_KEY)
            if isinstance(extra_options, dict):
                filtered_options = {
                    k: v for k, v in extra_options.items() if k not in OLLAMA_STALE_OPTION_KEYS
                }
                if filtered_options:
                    body.setdefault("options", {}).update(filtered_options)

            for key in OLLAMA_NATIVE_TOP_LEVEL_KEYS:
                if key in request.extra:
                    body[key] = request.extra[key]

            for key, value in request.extra.items():
                if (
                    key not in OLLAMA_NATIVE_OPTIONS
                    and key not in OLLAMA_NATIVE_TOP_LEVEL_KEYS
                    and key != OLLAMA_OPTIONS_EXTRA_KEY
                    and key not in OLLAMA_RESPONSES_ONLY_KEYS
                    and key not in OLLAMA_STALE_OPTION_KEYS
                    and key not in body
                    and value is not None
                ):
                    body[key] = value

        return body

    def build_provider_embedding_request(self, request: InternalEmbeddingRequest) -> dict[str, Any]:
        """Build an Ollama ``/api/embed`` body.

        ``options``/``keep_alive``/``truncate`` arrive through the extra merge
        path; OpenAI-only fields such as ``encoding_format`` are not sent.
        """
        if is_token_id_input(request.input):
            raise ValidationError(
                message=(
                    "Ollama embeddings accept text inputs only; token-id arrays cannot "
                    "be mapped onto Ollama's text input."
                ),
                code="invalid_request_error",
                status_code=400,
            )
        body: dict[str, Any] = {
            "model": request.model,
            "input": request.input,
        }
        if request.dimensions is not None:
            body["dimensions"] = request.dimensions
        return body

    def _convert_tools_to_ollama(self, tools: list[ToolDefinition]) -> list[dict[str, Any]]:
        tools_list: list[dict[str, Any]] = []
        for tool in tools:
            if isinstance(tool, OpenAIToolSearchTool):
                # Responses tool_search as a plain function tool Ollama can invoke.
                function_def: dict[str, Any] = {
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
                tools_list.append(
                    {
                        "type": "function",
                        "function": function_def,
                    }
                )
            elif isinstance(tool, (CustomTool, FunctionTool)):
                if isinstance(tool, CustomTool):
                    # Custom tools are not native here, so they become function
                    # tools with a "content" string parameter and the grammar in
                    # the description (see ``custom_tool_bridge_description``); the
                    # OpenResponses serializer unwraps {"content": ...} on the way
                    # back.
                    description = custom_tool_bridge_description(tool)
                    function_def: dict[str, Any] = {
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
                    logger.debug(
                        "Converted CustomTool %r to Ollama function tool",
                        tool.name,
                    )
                else:
                    function_def = {
                        "name": tool.name,
                        "parameters": tool.parameters,
                    }
                    description = tool.description
                if description:
                    function_def["description"] = description
                tools_list.append(
                    {
                        "type": "function",
                        "function": function_def,
                    }
                )
            else:
                logger.warning(
                    "Dropping unsupported tool type %r for Ollama provider",
                    type(tool).__name__,
                )
        return tools_list

    def _convert_conversation_to_ollama(
        self, conversation: Any, context: BuildContext | None = None
    ) -> list[dict[str, Any]]:
        raise NotImplementedError
