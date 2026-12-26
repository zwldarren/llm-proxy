"""Cohere v2 provider serializer.

Cohere's native API is not OpenAI-shaped, so this serializer owns both directions
for every endpoint the proxy serves from it: chat at ``POST /v2/chat``
(``messages``/``tools``/``thinking``/``documents``/``citation_options``, answering
``text``/``thinking`` items plus ``tool_calls``), embed at ``POST /v2/embed``
(``texts`` plus a required ``input_type``, answering vectors grouped by embedding
type), and rerank at ``POST /v2/rerank`` (plain-string documents, answering
``results[].relevance_score`` with no echoed document).

Nothing here is wire-compatible with a client protocol, so ``compatible_protocols``
stays empty: every Cohere turn is a full conversion.
"""

from typing import Any

from llm_proxy.core.exceptions import ProviderError, ValidationError
from llm_proxy.core.thinking import resolve_thinking
from llm_proxy.models import (
    CustomTool,
    FunctionTool,
    InternalEmbeddingRequest,
    InternalEmbeddingResponse,
    InternalRequest,
    InternalRerankRequest,
    InternalRerankResponse,
    ToolChoice,
    ToolChoiceAllowedTools,
    ToolChoiceCustom,
    ToolChoiceFunction,
    ToolChoiceHosted,
    ToolChoiceNamed,
    filter_tools_for_allowed_choice,
)
from llm_proxy.models.embedding import EmbeddingData, is_token_id_input
from llm_proxy.models.tools import custom_tool_bridge_description
from llm_proxy.models.types import unwrap_json_schema_wrapper
from llm_proxy.observability.logger import get_logger
from llm_proxy.providers.cohere.conversation import CohereConversationMixin
from llm_proxy.providers.cohere.response_parser import CohereResponseParserMixin
from llm_proxy.serialization.context import BuildContext
from llm_proxy.serialization.providers.base import ProviderSerializer
from llm_proxy.serialization.providers.field_utils import as_count, reported_echo_cost
from llm_proxy.serialization.providers.registry import register_provider_serializer
from llm_proxy.serialization.usage import parse_usage as parse_wire_usage

logger = get_logger(__name__)

#: Cohere-only chat body fields a client may pass through ``extra``. They are
#: exempt from the unknown-fields policy and are the only merged keys.
COHERE_CHAT_EXTRA_KEYS: frozenset[str] = frozenset(
    {
        "documents",  # strings or {id, data} objects for RAG and citations
        "citation_options",  # {"mode": "ENABLED"|"DISABLED"|"FAST"|"ACCURATE"|"OFF"}
        "safety_mode",  # CONTEXTUAL | STRICT | OFF
        "strict_tools",  # force tool calls to follow their schema
        "priority",  # admission priority, lower is earlier
        "k",  # top-k sampling
        "logprobs",  # per-token log probabilities
    }
)

#: Cohere's ``input_type`` enum. Required from Embed v3 on, and the OpenAI
#: embeddings wire has no such field, so the proxy states a default unless the
#: caller names one.
COHERE_INPUT_TYPES: frozenset[str] = frozenset(
    {"search_document", "search_query", "classification", "clustering", "image"}
)

#: Cohere accepts at most 96 inputs per embed call; a larger batch is rejected
#: rather than split, because a split batch is billed and rate-limited as several.
COHERE_MAX_EMBED_INPUTS = 96

#: Cohere accepts at most five stop sequences.
COHERE_MAX_STOP_SEQUENCES = 5


@register_provider_serializer("cohere")
class CohereProviderSerializer(
    CohereConversationMixin,
    CohereResponseParserMixin,
    ProviderSerializer,
):
    _DEFAULT_PROVIDER_NAME = "cohere"

    @property
    def compatible_protocols(self) -> frozenset[str]:
        """Cohere v2 has no compatible client wire format: every turn translates."""
        return frozenset()

    def filter_extra_for_body(self, extra: dict[str, Any]) -> dict[str, Any]:
        return {key: value for key, value in extra.items() if key in COHERE_CHAT_EXTRA_KEYS}

    def _build_provider_request(
        self,
        request: InternalRequest,
        context: BuildContext,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": context.model or request.model,
            "messages": self._build_cohere_messages(request, context),
            # v2 documents the field as required with a false default; state it so a
            # streaming turn is never ambiguous.
            "stream": bool(context.stream),
        }
        self._apply_sampling(body, request)
        self._apply_thinking(body, request)
        self._apply_response_format(body, request)
        self._apply_tools(body, request)
        # ``_finalize_body`` merges extras only for the non-chat endpoints, so chat
        # merges its own through the same whitelist the field policy sees.
        body.update(self.filter_extra_for_body(request.extra or {}))
        return body

    @staticmethod
    def _apply_sampling(body: dict[str, Any], request: InternalRequest) -> None:
        """Map the unified sampling parameters onto Cohere's spellings."""
        params = request.params
        common = params.common
        if common.temperature is not None:
            body["temperature"] = common.temperature
        if common.top_p is not None:
            # Cohere names nucleus sampling ``p``; the value is the same 0.01–0.99.
            body["p"] = common.top_p
        max_tokens = common.max_tokens
        if max_tokens is None and params.openai is not None:
            max_tokens = params.openai.max_completion_tokens
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if common.stop:
            # More than five is an upstream 400 on every request, so the cap is
            # applied at the proxy edge.
            if len(common.stop) > COHERE_MAX_STOP_SEQUENCES:
                logger.warning(
                    f"Cohere accepts at most {COHERE_MAX_STOP_SEQUENCES} stop "
                    "sequences; dropping the rest"
                )
            body["stop_sequences"] = list(common.stop[:COHERE_MAX_STOP_SEQUENCES])
        if common.frequency_penalty is not None:
            body["frequency_penalty"] = common.frequency_penalty
        if common.presence_penalty is not None:
            body["presence_penalty"] = common.presence_penalty
        if common.seed is not None:
            body["seed"] = common.seed
        if params.openai is not None and params.openai.logprobs is not None:
            body["logprobs"] = bool(params.openai.logprobs)
        if params.anthropic is not None and params.anthropic.top_k is not None:
            body["k"] = params.anthropic.top_k
        elif params.gemini is not None and params.gemini.top_k is not None:
            body["k"] = params.gemini.top_k
        effective_n = common.n if common.n is not None else getattr(request, "n", None)
        if effective_n is not None and effective_n > 1:
            # v2 has no ``n``: one request is one completion, and fanning out would
            # multiply the billed request count.
            raise ProviderError(
                message=(
                    "Cohere v2 chat returns a single completion; "
                    "n > 1 is not supported by this provider."
                ),
                error_type="invalid_request_error",
                provider_name="cohere",
            )

    @staticmethod
    def _apply_thinking(body: dict[str, Any], request: InternalRequest) -> None:
        """Map the unified thinking config onto v2's ``thinking`` object.

        v2 spells it ``{"type": "enabled"|"disabled", "token_budget": N}`` and has
        reasoning on by default, so only an explicit "off" or budget travels.
        """
        thinking = resolve_thinking(request)
        if thinking is None:
            return
        effort = (thinking.effort or "").lower()
        if thinking.type == "disabled" or effort == "none":
            body["thinking"] = {"type": "disabled"}
            return
        config: dict[str, Any] = {"type": "enabled"}
        if thinking.budget_tokens is not None and thinking.budget_tokens > 0:
            config["token_budget"] = thinking.budget_tokens
        body["thinking"] = config

    @staticmethod
    def _apply_response_format(body: dict[str, Any], request: InternalRequest) -> None:
        """Map the unified response format onto v2's ``text``/``json_object`` pair."""
        response_format = request.params.common.response_format
        if response_format is None or response_format.type == "text":
            # Text is v2's default; stating it adds nothing.
            return
        if response_format.type == "json_object":
            body["response_format"] = {"type": "json_object"}
            return
        if response_format.type == "json_schema":
            # v2 takes the plain JSON Schema, not OpenAI's ``{name, description,
            # schema, strict}`` wrapper, and has no strict-mode flag.
            schema = unwrap_json_schema_wrapper(response_format.json_schema)
            payload: dict[str, Any] = {"type": "json_object"}
            if isinstance(schema, dict) and schema:
                payload["json_schema"] = schema
            body["response_format"] = payload

    def _apply_tools(self, body: dict[str, Any], request: InternalRequest) -> None:
        """Render function tools and the tool-choice mode Cohere understands."""
        source_tools = filter_tools_for_allowed_choice(request.tools or [], request.tool_choice)
        tools = self._cohere_tools(source_tools)
        if tools:
            body["tools"] = tools
            if source_tools and all(
                isinstance(tool, FunctionTool) and tool.strict for tool in source_tools
            ):
                body["strict_tools"] = True
            tool_choice = self._cohere_tool_choice(request.tool_choice)
            if tool_choice is not None:
                body["tool_choice"] = tool_choice

    @staticmethod
    def _cohere_tools(tools: list[Any]) -> list[dict[str, Any]]:
        """Render the request's tools as v2 ``function`` entries.

        v2 declares ``parameters`` as required, so a schema-less tool gets the empty
        object schema. A freeform (custom) tool bridges to a single-string function,
        because v2 has no grammar tool type. A hosted tool has no slot on this wire
        and is dropped with the reason.
        """
        rendered: list[dict[str, Any]] = []
        for tool in tools:
            if isinstance(tool, FunctionTool):
                function: dict[str, Any] = {
                    "name": tool.name,
                    "parameters": tool.parameters or {"type": "object", "properties": {}},
                }
                if tool.description:
                    function["description"] = tool.description
                rendered.append({"type": "function", "function": function})
            elif isinstance(tool, CustomTool):
                rendered.append(
                    {
                        "type": "function",
                        "function": {
                            "name": tool.name,
                            "description": custom_tool_bridge_description(tool),
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "content": {
                                        "type": "string",
                                        "description": "The raw tool input.",
                                    }
                                },
                                "required": ["content"],
                            },
                        },
                    }
                )
            else:
                logger.warning(
                    f"Cohere has no wire support for hosted tool {tool.name!r}; dropping it"
                )
        return rendered

    @staticmethod
    def _cohere_tool_choice(tool_choice: Any) -> str | None:
        """Map the unified tool choice onto v2's ``REQUIRED`` / ``NONE`` pair.

        v2 has no "call *this* tool" mode and no "auto" spelling (omitting the field
        is auto), so a named choice collapses onto ``REQUIRED``.
        """
        if tool_choice is None:
            return None
        if isinstance(tool_choice, str):
            mode = tool_choice
        elif isinstance(tool_choice, ToolChoice):
            mode = tool_choice.mode
        elif isinstance(tool_choice, ToolChoiceAllowedTools):
            mode = tool_choice.allowed_tools.mode
        elif isinstance(tool_choice, ToolChoiceFunction | ToolChoiceNamed | ToolChoiceCustom):
            logger.debug("Cohere v2 cannot force a specific tool; asking for any tool instead")
            return "REQUIRED"
        elif isinstance(tool_choice, ToolChoiceHosted):
            # Cohere cannot force an OpenAI hosted tool; degrade to auto by omitting
            # ``tool_choice``.
            return None
        else:
            return None
        match mode.lower() if isinstance(mode, str) else "":
            case "required" | "any":
                return "REQUIRED"
            case "none":
                return "NONE"
            case _:
                # "auto" is expressed by leaving the field out.
                return None

    def get_chunk_converter(self, model: str = "", request_id: str = "", issuer: str = ""):
        """Return the Cohere stream-event converter for this turn."""
        from llm_proxy.providers.cohere.streaming import CohereChunkConverter

        return CohereChunkConverter(model=model, request_id=request_id)

    def build_provider_embedding_request(self, request: InternalEmbeddingRequest) -> dict[str, Any]:
        """Build a v2 embed body.

        v2 requires ``input_type`` and answers in the embedding type asked for, so
        ``input`` -> ``texts``, ``dimensions`` -> ``output_dimension`` and
        ``encoding_format: "base64"`` -> ``embedding_types: ["base64"]``.
        """
        if is_token_id_input(request.input):
            raise ValidationError(
                message=(
                    "Cohere embeddings accept text inputs only; token-id arrays cannot "
                    "be mapped onto Cohere's texts field."
                ),
                code="invalid_request_error",
                status_code=400,
            )
        inputs = request.input if isinstance(request.input, list) else [request.input]
        if len(inputs) > COHERE_MAX_EMBED_INPUTS:
            raise ProviderError(
                message=(
                    f"Cohere embeds at most {COHERE_MAX_EMBED_INPUTS} inputs per "
                    f"request; got {len(inputs)}."
                ),
                error_type="invalid_request_error",
                provider_name="cohere",
            )

        requested_type = (request.extra or {}).get("input_type")
        if requested_type is not None and requested_type not in COHERE_INPUT_TYPES:
            logger.warning(
                f"Unsupported Cohere input_type {requested_type!r}; using search_document"
            )
            requested_type = None

        body: dict[str, Any] = {
            "model": request.model,
            "input_type": requested_type or "search_document",
            "texts": list(inputs),
            "embedding_types": ["base64" if request.encoding_format == "base64" else "float"],
        }
        if request.dimensions is not None:
            body["output_dimension"] = request.dimensions
        return body

    def parse_provider_embedding_response(
        self, response: dict[str, Any], model: str = ""
    ) -> InternalEmbeddingResponse:
        """Parse a v2 embed response, whose vectors are grouped by embedding type."""
        embeddings = response.get("embeddings") or {}
        vectors = embeddings.get("float")
        if vectors is None:
            vectors = embeddings.get("base64")
        data = [
            EmbeddingData(embedding=vector, index=index)
            for index, vector in enumerate(vectors if isinstance(vectors, list) else [])
        ]
        provider_info: dict[str, Any] = {}
        meta = response.get("meta")
        if meta:
            provider_info["cohere_meta"] = meta
        return InternalEmbeddingResponse(
            model=response.get("model") or model,
            data=data,
            usage=parse_wire_usage("cohere", response),
            provider_info=provider_info,
        )

    def build_provider_rerank_request(self, request: InternalRerankRequest) -> dict[str, Any]:
        """Build a v2 rerank body.

        v2 takes plain-string documents and a string query only, so a structured
        document/query or v1-only ranking control (``rank_fields``,
        ``max_chunks_per_doc``) is refused instead of silently downgraded.
        """
        for key in ("rank_fields", "max_chunks_per_doc"):
            if request.extra.get(key) is not None:
                raise ValidationError(
                    message=(
                        f"Cohere v2 rerank does not support '{key}'; it is a Cohere v1 "
                        "feature and cannot be expressed on /v2/rerank."
                    ),
                    code="invalid_request_error",
                    status_code=400,
                )
        if not isinstance(request.query, str):
            raise ValidationError(
                message=(
                    "Cohere v2 rerank accepts a string query only; structured or image "
                    "queries have no representation on this endpoint."
                ),
                code="invalid_request_error",
                status_code=400,
            )
        documents: list[str] = []
        for document in request.documents:
            if isinstance(document, str):
                documents.append(document)
                continue
            if document.text is None:
                raise ProviderError(
                    message=(
                        "Cohere v2 rerank accepts text documents only; an image "
                        "document has no representation on this endpoint."
                    ),
                    error_type="invalid_request_error",
                    code="invalid_request_error",
                    status_code=400,
                    provider_name="cohere",
                )
            if document.image is not None or document.extra:
                raise ValidationError(
                    message=(
                        "Cohere v2 rerank accepts plain-string documents only; a "
                        "structured document with extra ranking fields cannot be "
                        "expressed on /v2/rerank."
                    ),
                    code="invalid_request_error",
                    status_code=400,
                )
            documents.append(document.text)

        body: dict[str, Any] = {
            "model": request.model,
            "query": request.query,
            "documents": documents,
        }
        if request.top_n is not None:
            body["top_n"] = request.top_n
        return body

    def parse_provider_rerank_response(
        self, response: dict[str, Any], model: str = ""
    ) -> InternalRerankResponse:
        """Parse a v2 rerank response.

        v2 answers ``results[].{index, relevance_score, relevant_spans}`` with no
        echoed document; the adapter re-attaches the request's own document.
        """
        meta = response.get("meta")
        provider_info = self._rerank_provider_info(
            _cohere_usage_echo(meta) if isinstance(meta, dict) else {}
        )
        if isinstance(meta, dict):
            provider_info["cohere_meta"] = meta
        return InternalRerankResponse(
            model=model,
            results=self._rerank_results(response),
            id=response.get("id"),
            usage=parse_wire_usage("cohere", response),
            provider_info=provider_info,
        )


def _cohere_usage_echo(meta: dict[str, Any]) -> dict[str, Any]:
    """Project Cohere's ``ApiMeta`` onto the shared rerank usage echo.

    The client-facing rerank response reports ``total_tokens``, ``search_units`` and
    the billed ``cost``, so ``tokens``/``billed_units``/``cost`` are re-shaped into
    that vocabulary instead of shipping the vendor envelope. A meta block with none
    of them yields nothing and the formatter falls back to canonical usage.
    """
    echo: dict[str, Any] = {}
    raw_billed = meta.get("billed_units")
    billed: dict[str, Any] = raw_billed if isinstance(raw_billed, dict) else {}
    input_tokens = as_count(billed.get("input_tokens"))
    output_tokens = as_count(billed.get("output_tokens"))
    if input_tokens is None and output_tokens is None:
        tokens = meta.get("tokens")
        if isinstance(tokens, dict):
            # Cohere declares both counters as *doubles*, so a body may carry ``192.0``;
            # ``as_count`` reads a whole float as the same count.
            input_tokens = as_count(tokens.get("input_tokens"))
            output_tokens = as_count(tokens.get("output_tokens"))
    if input_tokens is not None or output_tokens is not None:
        echo["total_tokens"] = (input_tokens or 0) + (output_tokens or 0)
    search_units = as_count(billed.get("search_units")) if billed else None
    if search_units is not None:
        echo["search_units"] = search_units
    cost = reported_echo_cost(meta)
    if cost is not None:
        echo["cost"] = cost
    return echo


__all__ = [
    "COHERE_CHAT_EXTRA_KEYS",
    "COHERE_INPUT_TYPES",
    "COHERE_MAX_EMBED_INPUTS",
    "COHERE_MAX_STOP_SEQUENCES",
    "CohereProviderSerializer",
]
