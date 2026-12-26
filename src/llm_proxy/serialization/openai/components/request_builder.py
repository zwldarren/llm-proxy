import logging
import re
import threading
import time
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from llm_proxy.models import InternalRequest
from llm_proxy.models.tools import ToolChoiceAllowedTools, filter_tools_for_allowed_choice
from llm_proxy.models.tools.openai_builtin import (
    web_search_options_requested,
    with_web_search_options,
)
from llm_proxy.serialization.hosted_tools import (
    chat_search_dialect,
    chat_search_unsupported_reason,
    render_chat_native_tools,
)
from llm_proxy.serialization.openai.converter import (
    _supports_native_custom_tools,
    format_conversation,
)

if TYPE_CHECKING:
    from llm_proxy.serialization.context import BuildContext

logger = logging.getLogger(__name__)

_DEFAULT_REASONING_FIELD = "reasoning_content"
_O_SERIES_MODEL_RE = re.compile(r"^(?:[^/]+/)?o\d+(?:$|[-.])")
# Dialects whose chat schema only declares ``max_tokens``; the OpenAI alias is
# either rejected or ignored by them.
_MAX_TOKENS_ONLY_PROVIDERS = frozenset(
    {"deepseek", "mistral", "moonshot", "kimi-code", "qwen", "qwen-intl"}
)
_CACHE_MAX_SIZE = 100
_CACHE_TTL_SECONDS = 3600


# OpenAI Responses API fields with no Chat Completions equivalent; stripped
# when a /v1/responses request is proxied through an openai-compatible
# Chat Completions provider.
_RESPONSES_ONLY_EXTRA_KEYS = frozenset(
    {
        "previous_response_id",
        "background",
        "background_options",
        "context_management",
        "conversation",
        "prompt",
        "max_tool_calls",
        "truncation",
        "include",
        "reasoning",
        "responses_tools",
        "text",
        # Carrier for raw /v1/responses fields the schema does not model
        # (context_management, prompt_cache_options, ...); merged back into
        # the body only by the native Responses provider serializer.
        "responses_raw_fields",
        # Forwarded by ``_build_openai_cache_options`` instead, which gates it on
        # the same upstream allow-list as ``prompt_cache_key``: the generic extra
        # merge below would send it to strict gateways that reject the key.
        "prompt_cache_options",
    }
)


class OpenAIRequestBuilder:
    """Builds OpenAI Chat Completions request bodies, including tools conversion
    and provider-specific reasoning field detection (TTL-cached)."""

    def __init__(self) -> None:
        # (base_url, model) -> (field_name, timestamp). The field convention
        # belongs to the *model* (one gateway can serve models with different
        # conventions), so entries key per model with a TTL; the model-less
        # (base_url, None) entry remains the fallback.
        self._reasoning_field_cache: dict[tuple[str | None, str | None], tuple[str, float]] = {}
        self._reasoning_cache_lock = threading.Lock()

    def build(self, request: InternalRequest, context: BuildContext) -> dict[str, Any]:
        messages = format_conversation(request.conversation, context)

        body: dict[str, Any] = {
            "model": context.model or request.model,
            "messages": messages,
            "stream": context.stream,
        }

        body = self._build_stream_options(body, request)
        body = self._build_params(body, request, context)
        body = self._build_response_format(body, request)

        # ``web_search_options`` is the OpenAI chat field for "please search".
        # A provider whose chat wire has its own search shape speaks that shape
        # instead (``serialization.hosted_tools``), so the option becomes the
        # hosted tool here and the OpenAI-only field is dropped below — sending
        # both would declare the search twice.
        tools = request.tools
        options = request.chat_web_search_options
        native_search = bool(
            web_search_options_requested(options)
            and context.target_endpoint == "chat_completions"
            and chat_search_dialect(context.provider_type) is not None
        )
        if native_search:
            tools = with_web_search_options(tools, options)

        body = self._build_tools(body, request, context, tools=tools)
        body = self._build_thinking(body, request, context)
        body = self._build_openai_params(body, request, context, dialect_owns_search=native_search)
        body = self._build_extra(body, request, context)
        body = self.normalize_reasoning_for_request(body, context.base_url, model=body.get("model"))

        return body

    @staticmethod
    def _build_stream_options(body: dict[str, Any], request: InternalRequest) -> dict[str, Any]:
        if request.stream_options is not None:
            # ADR-0008: ``include_usage`` is no longer client-controllable on
            # streaming; a client ``false`` would silently disable the proxy's
            # cost accounting (the terminal usage chunk never arrives). Forced
            # on upstream; rebuilt streams are re-serialized for the client.
            opts: dict[str, Any] = {
                "include_usage": True,
            }
            if request.stream_options.include_obfuscation is not None:
                opts["include_obfuscation"] = request.stream_options.include_obfuscation
            body["stream_options"] = opts
        elif body.get("stream"):
            # Converted bodies (this builder only runs on FULL_CONVERSION):
            # without ``stream_options`` most upstreams omit the terminal usage
            # chunk, so billing silently degrades to zeros (mirrors cc-switch's
            # ``inject_openai_stream_include_usage``). Only the upstream stream
            # gains the chunk; the client-facing stream is re-serialized.
            body["stream_options"] = {"include_usage": True}
        return body

    @staticmethod
    def _build_params(
        body: dict[str, Any], request: InternalRequest, context: BuildContext | None = None
    ) -> dict[str, Any]:
        # ``max_completion_tokens`` is OpenAI's non-deprecated, o-series-compatible
        # replacement for ``max_tokens``; the protocol parser mirrors an isolated
        # ``max_completion_tokens`` into ``max_tokens`` so non-OpenAI providers
        # still get the limit. Legacy dialects only declare ``max_tokens``, so the
        # field name follows the provider capability. When both are sent with
        # different values the explicit ``max_tokens`` wins.
        max_completion_tokens = (
            request.params.openai.max_completion_tokens
            if request.params.openai is not None
            else None
        )
        max_tokens = request.params.max_tokens
        model = body.get("model") or request.model or ""
        supports_completion_field = not OpenAIRequestBuilder._max_tokens_only(context)
        if (
            max_tokens is not None
            and max_completion_tokens is not None
            and max_tokens != max_completion_tokens
        ):
            body["max_tokens"] = max_tokens
        elif max_completion_tokens is not None:
            if supports_completion_field:
                body["max_completion_tokens"] = max_completion_tokens
            else:
                body["max_tokens"] = max_completion_tokens
        elif max_tokens is not None:
            if supports_completion_field and _O_SERIES_MODEL_RE.prefixmatch(str(model).lower()):
                body["max_completion_tokens"] = max_tokens
            else:
                body["max_tokens"] = max_tokens
        for attr in (
            "temperature",
            "top_p",
            "stop",
            "presence_penalty",
            "frequency_penalty",
            "seed",
        ):
            val = getattr(request.params, attr, None)
            if val is not None:
                body[attr] = val
        return body

    @staticmethod
    def _max_tokens_only(context: BuildContext | None) -> bool:
        if context is None:
            return False
        provider_type = (context.provider_type or context.provider_name or "").lower()
        return provider_type in _MAX_TOKENS_ONLY_PROVIDERS

    @staticmethod
    def normalize_max_tokens_for_provider(
        body: dict[str, Any], provider_type: str | None
    ) -> dict[str, Any]:
        """Rename/drop ``max_completion_tokens`` for max_tokens-only dialects.

        Runs on every request tier (including raw-reused bodies) so a client's
        OpenAI alias never reaches DeepSeek/Mistral/Qwen/Moonshot verbatim.
        """
        if (provider_type or "").lower() not in _MAX_TOKENS_ONLY_PROVIDERS:
            return body
        if "max_completion_tokens" not in body:
            return body
        value = body.pop("max_completion_tokens")
        if body.get("max_tokens") is None:
            body["max_tokens"] = value
        return body

    @staticmethod
    def _build_response_format(body: dict[str, Any], request: InternalRequest) -> dict[str, Any]:
        if request.params.response_format is not None:
            rf = request.params.response_format
            rf_dict: dict[str, Any] = {"type": rf.type}
            if rf.type == "json_schema" and rf.json_schema is not None:
                rf_dict["json_schema"] = rf.json_schema
            body["response_format"] = rf_dict
        return body

    def _build_tools(
        self,
        body: dict[str, Any],
        request: InternalRequest,
        context: BuildContext,
        tools: list[Any] | None = None,
    ) -> dict[str, Any]:
        legacy_functions = request.extra.get("_legacy_functions")
        if legacy_functions and context.target_endpoint == "chat_completions":
            body["functions"] = legacy_functions
            if "_legacy_function_call" in request.extra:
                body["function_call"] = request.extra["_legacy_function_call"]
            return body

        tool_list = request.tools if tools is None else tools
        if not tool_list and not request.tool_choice:
            return body

        from llm_proxy.serialization.openai.components.tools_handler import (
            OpenAIToolsHandler,
        )

        handler = OpenAIToolsHandler()
        native_custom = _supports_native_custom_tools(context)
        if tool_list:
            tool_list = list(tool_list)
            # Enforce the allowed_tools hard constraint (Chat Completions has no
            # allowed_tools concept): filter the set and use the mode as tool_choice.
            if isinstance(request.tool_choice, ToolChoiceAllowedTools):
                tool_list = filter_tools_for_allowed_choice(tool_list, request.tool_choice)
            # Hosted tools run on the upstream, so they render in that provider's
            # dialect instead of going to the handler (functions / custom tools only).
            native_entries: list[dict[str, Any]] = []
            if context.target_endpoint == "chat_completions":
                tool_list, native_entries, search_body = render_chat_native_tools(
                    tool_list, context.provider_type
                )
                body.update(search_body)
            built = handler.build_tools(
                tool_list,
                target_endpoint=context.target_endpoint,
                native_custom=native_custom,
            )
            built = [*(built or []), *native_entries]
            if built:
                body["tools"] = built
        # Chat Completions rejects ``tool_choice`` when ``tools`` is absent
        # (e.g. every declared tool was a Responses-only hosted tool).
        if request.tool_choice and body.get("tools"):
            body["tool_choice"] = handler.build_tool_choice(
                request.tool_choice,
                target_endpoint=context.target_endpoint,
                native_custom=native_custom,
            )
        return body

    @staticmethod
    def _build_thinking(
        body: dict[str, Any], request: InternalRequest, context: BuildContext
    ) -> dict[str, Any]:
        from llm_proxy.core.thinking import convert_to_openai, resolve_thinking

        if context.reasoning_object:
            # Upstreams accepting the unified ``reasoning`` object get effort
            # folded in by ``_build_reasoning_object``; sending a bare
            # ``reasoning_effort`` alongside could disagree with it.
            return body

        thinking = resolve_thinking(request)
        if thinking is not None:
            thinking_params = convert_to_openai(thinking)
            if thinking_params:
                body.update(thinking_params)
        return body

    @staticmethod
    def _should_send_prompt_cache_key(base_url: str | None) -> bool:
        """Whether ``prompt_cache_key`` may reach this Chat Completions upstream.

        A Responses-API-originated field strict gateways reject with HTTP 400;
        only api.openai.com and api.kimi.com under ``/coding`` accept it.
        """
        if not base_url:
            return False
        try:
            parsed = urlparse(base_url)
            host = (parsed.hostname or "").lower()
        except ValueError:
            return False
        if host == "api.openai.com":
            return True
        if host == "api.kimi.com":
            path = (parsed.path or "").rstrip("/")
            return path == "/coding" or path.startswith("/coding/")
        return False

    @staticmethod
    def _build_openai_cache_options(
        body: dict[str, Any], request: InternalRequest, context: BuildContext
    ) -> dict[str, Any]:
        """Carry the client's ``prompt_cache_options`` to upstreams that accept it.

        The field lives in ``extra`` (the internal model does not hold it), so
        ungated it would reach strict gateways that 400 on the unknown key; the
        ``prompt_cache_key`` allow-list applies. Dropped rather than downgraded:
        a silent rewrite to a shorter lifetime would bill the client for a cache
        it did not get.
        """
        options = request.extra.get("prompt_cache_options")
        if not isinstance(options, dict) or not options:
            return body
        if not OpenAIRequestBuilder._should_send_prompt_cache_key(context.base_url):
            logger.debug(
                "Dropping prompt_cache_options %r: this Chat Completions upstream is not "
                "known to accept the field",
                sorted(options),
            )
            return body
        body["prompt_cache_options"] = options
        return body

    @staticmethod
    def _build_openai_params(
        body: dict[str, Any],
        request: InternalRequest,
        context: BuildContext,
        dialect_owns_search: bool = False,
    ) -> dict[str, Any]:
        """Copy the OpenAI-specific params onto the body.

        ``dialect_owns_search`` marks the provider's chat dialect as rendering
        the search itself; then (or when a body-level ``web_search`` object is
        present) ``web_search_options`` is skipped, since a second declaration
        would make the upstream arbitrate between competing search requests.
        """
        op = request.params.openai
        if op is not None:
            unsupported_reason = chat_search_unsupported_reason(context.provider_type)
            search_rendered = (
                dialect_owns_search or "web_search" in body or unsupported_reason is not None
            )
            if unsupported_reason is not None and web_search_options_requested(
                op.web_search_options
            ):
                logger.warning(
                    "Dropping web_search_options for provider "
                    f"{context.provider_type or 'unknown'!r}: {unsupported_reason}"
                )
            for attr in (
                "service_tier",
                "verbosity",
                "store",
                "metadata",
                "prompt_cache_retention",
                "safety_identifier",
                "logprobs",
                "top_logprobs",
                "audio",
                "modalities",
                "prediction",
                "web_search_options",
                "parallel_tool_calls",
                "logit_bias",
            ):
                if attr == "web_search_options" and search_rendered:
                    continue
                val = getattr(op, attr, None)
                if val is not None:
                    body[attr] = val
        # prompt_cache_key: the client's explicit value wins; otherwise a
        # session id derived from Anthropic client metadata (Claude Code sends
        # ``metadata.user_id = user_..._session_<id>``) keeps conversation-level
        # KV caches warm. Gated to the same base-url allow-list (strict
        # gateways 400 on unknown fields). Mirrors cc-switch's session derivation.
        from llm_proxy.core.conversation_key import prompt_cache_key_from_request

        cache_key = prompt_cache_key_from_request(request)
        if cache_key is not None and OpenAIRequestBuilder._should_send_prompt_cache_key(
            context.base_url
        ):
            body["prompt_cache_key"] = cache_key
        return OpenAIRequestBuilder._build_openai_cache_options(body, request, context)

    def _build_extra(
        self, body: dict[str, Any], request: InternalRequest, context: BuildContext
    ) -> dict[str, Any]:
        if request.n is not None:
            body["n"] = request.n
        if request.user is not None:
            body["user"] = request.user
        if request.extra:
            # Responses-API-only keys have no Chat Completions equivalent and
            # must not leak upstream; proxy-internal translation markers drop at
            # the outbound chokepoint instead (see INTERNAL_EXTRA_KEYS).
            dropped = [
                k
                for k in request.extra
                if k in _RESPONSES_ONLY_EXTRA_KEYS and request.extra[k] is not None
            ]
            if dropped:
                # Expected on every Responses -> Chat Completions translation;
                # not actionable, so kept out of the default log level.
                logger.debug(
                    "Dropping Responses-API-only extra keys %r from Chat Completions request body",
                    dropped,
                )
            preserved_tools = request.extra.get("responses_tools")
            if preserved_tools:
                # The one dropped key an operator can act on: client-declared
                # tools (mcp, computer use, image generation, ...) this upstream
                # will never see; names the loss unlike the debug line above.
                logger.warning(
                    "Dropping Responses-API-only tools %r preserved from the "
                    "/v1/responses request; the Chat Completions wire has no "
                    "equivalent for them",
                    [t.get("type") for t in preserved_tools if isinstance(t, dict)],
                )
            reasoning_object = context.reasoning_object
            body.update(
                {
                    k: v
                    for k, v in request.extra.items()
                    if v is not None
                    and k not in _RESPONSES_ONLY_EXTRA_KEYS
                    # ``reasoning`` is rebuilt by ``_build_reasoning_object`` so
                    # the derived effort and client fields merge into one object.
                    and not (k == "reasoning" and reasoning_object)
                    and k not in ("_legacy_functions", "_legacy_function_call", "_system_blocks")
                }
            )
        if context.reasoning_object:
            reasoning = self._build_reasoning_object(request)
            if reasoning:
                body["reasoning"] = reasoning
        return body

    @staticmethod
    def _build_reasoning_object(request: InternalRequest) -> dict[str, Any] | None:
        """Build the unified ``reasoning`` object for Chat Completions upstreams.

        Merges the client's ``reasoning`` extra with the unified thinking config,
        preserving explicit effort/max_tokens/enabled and display suppression.
        """
        from llm_proxy.core.thinking import resolve_thinking

        reasoning: dict[str, Any] = {}
        extra_reasoning = request.extra.get("reasoning")
        if isinstance(extra_reasoning, dict):
            for key, val in extra_reasoning.items():
                if val is not None:
                    reasoning[key] = val

        thinking = resolve_thinking(request)
        if thinking is not None:
            if not any(k in reasoning for k in ("effort", "max_tokens", "enabled")):
                if thinking.effort is not None:
                    reasoning["effort"] = thinking.effort
                elif thinking.type == "disabled":
                    reasoning["effort"] = "none"
                elif thinking.budget_tokens is not None:
                    reasoning["max_tokens"] = thinking.budget_tokens
                elif thinking.type == "enabled":
                    reasoning["enabled"] = True

            if "exclude" not in reasoning and (thinking.display or "").lower() in (
                "omitted",
                "none",
                "off",
                "hidden",
            ):
                reasoning["exclude"] = True

        return reasoning or None

    def get_reasoning_field_preference(self, base_url: str | None, model: str | None = None) -> str:
        """Cached reasoning field preference, exact ``(base_url, model)`` first,
        falling back to the model-less ``(base_url, None)`` entry."""
        if base_url is None:
            return _DEFAULT_REASONING_FIELD
        with self._reasoning_cache_lock:
            for key in ((base_url, model), (base_url, None)):
                entry = self._reasoning_field_cache.get(key)
                if entry is None:
                    continue
                field, timestamp = entry
                if time.time() - timestamp > _CACHE_TTL_SECONDS:
                    del self._reasoning_field_cache[key]
                    continue
                return field
            return _DEFAULT_REASONING_FIELD

    def set_reasoning_field_preference(
        self,
        base_url: str | None,
        field: str,
        model: str | None = None,
    ) -> None:
        """Cache reasoning field preference, under the exact ``(base_url, model)`` key only.

        One model's convention never bleeds into another's (a gateway can mix
        ``reasoning`` and ``reasoning_content`` models on one base URL).
        """
        if base_url is None or field not in ("reasoning", "reasoning_content"):
            return
        key = (base_url, model)
        with self._reasoning_cache_lock:
            if (
                len(self._reasoning_field_cache) >= _CACHE_MAX_SIZE
                and key not in self._reasoning_field_cache
            ):
                oldest_key = min(
                    self._reasoning_field_cache, key=lambda k: self._reasoning_field_cache[k][1]
                )
                del self._reasoning_field_cache[oldest_key]
            self._reasoning_field_cache[key] = (field, time.time())

    def record_reasoning_field_preference(
        self,
        base_url: str | None,
        detected: str,
        *,
        model: str | None = None,
        response_model: Any = None,
    ) -> None:
        """Cache a detected reasoning field under the routed model and its alias.

        Shared write pattern for every response-side detection site; when the
        upstream reported a different id, that ``response_model`` is cached too
        (model aliasing).
        """
        self.set_reasoning_field_preference(base_url, detected, model=model)
        if response_model and response_model != model:
            self.set_reasoning_field_preference(base_url, detected, model=response_model)

    def clear_reasoning_field_preference(self, base_url: str | None) -> None:
        """Drop every cached reasoning field entry for a base URL.

        Used by tests to reset learned state; the TTL would self-heal in production.
        """
        if base_url is None:
            return
        with self._reasoning_cache_lock:
            for key in list(self._reasoning_field_cache):
                if key[0] == base_url:
                    del self._reasoning_field_cache[key]

    def normalize_reasoning_for_request(
        self,
        body: dict[str, Any],
        base_url: str | None,
        preferred: str | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        """Normalize assistant-message reasoning field names for a provider.

        Uses the cached per-model preference; the rename is bidirectional (an
        OpenRouter-style ``reasoning`` history routed to a ``reasoning_content``
        provider is converted too). Defaults to ``reasoning_content`` when no
        preference has been detected. Public entry point used by
        OpenAICompatibleBase adapters.
        """
        if base_url is None and preferred is None:
            return body
        field = preferred or self.get_reasoning_field_preference(base_url, model)
        source_field = "reasoning" if field == "reasoning_content" else "reasoning_content"
        target_field = field
        messages = body.get("messages", [])
        for msg in messages:
            if msg.get("role") != "assistant":
                continue
            if source_field in msg and target_field not in msg:
                msg[target_field] = msg.pop(source_field)
        return body


__all__ = ["OpenAIRequestBuilder"]
