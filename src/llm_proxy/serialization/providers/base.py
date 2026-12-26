"""ProviderSerializer base class: converts between Internal* models and a
provider's API format in both directions."""

from abc import ABC, abstractmethod
from typing import Any

from llm_proxy.models import ContentBlock, ConversionTier, InternalRequest, InternalResponse
from llm_proxy.models.decisions import (
    InternalDecisionRequest,
    InternalDecisionResponse,
)
from llm_proxy.models.embedding import (
    EmbeddingData,
    InternalEmbeddingRequest,
    InternalEmbeddingResponse,
)
from llm_proxy.models.rerank import (
    InternalRerankRequest,
    InternalRerankResponse,
    RerankDocument,
    RerankResult,
)
from llm_proxy.models.systemone import (
    InternalSystemOneRequest,
    InternalSystemOneResponse,
)
from llm_proxy.models.types import Usage
from llm_proxy.serialization.context import BuildContext
from llm_proxy.serialization.openai.components.request_builder import OpenAIRequestBuilder
from llm_proxy.serialization.providers.field_utils import as_count, reported_echo_cost
from llm_proxy.serialization.providers.field_utils import (
    extract_unknown_response_fields as _extract_unknown_fields,
)
from llm_proxy.serialization.usage import parse_usage as parse_wire_usage
from llm_proxy.streaming.transformer import StreamingTransformer


class IdentityChunkConverter(StreamingTransformer):
    """No-op chunk converter for providers that already emit OpenAI-format chunks.

    Exists to satisfy ``ProviderSerializer.get_chunk_converter()``'s return type;
    accumulation, usage tracking and SSE formatting are unused, and adapters
    using it handle ``[DONE]`` themselves. Despite the old name, this is NOT the
    native passthrough seam (``llm_proxy.core.conversion``): chunks still
    round-trip through dict form and the protocol-side transformer.
    """

    def convert_chunk(self, chunk: dict[str, Any]) -> dict[str, Any] | None:
        """Return the chunk unchanged (identity; None when empty)."""
        if not chunk:
            return None
        return chunk

    def finalize_chunks(self) -> list[dict[str, Any]]:
        """No pending chunks ever: identity converters keep no accumulated state."""
        return []

    def transform(self, chunk: str | dict[str, Any]) -> str | None:
        """Protocol-side transform — unused for provider-side identity."""
        return None

    def finalize(self) -> str:
        """Stream end marker — unused; adapters emit ``[DONE]`` directly."""
        return "[DONE]"


__all__ = ["ProviderSerializer", "IdentityChunkConverter"]


class ProviderSerializer(ABC):
    """Convert between Internal* models and one provider's API format.

    Subclasses list wire-compatible protocols via ``compatible_protocols``.
    """

    _DEFAULT_PROVIDER_NAME: str = ""

    def __init__(self) -> None:
        super().__init__()
        self._registered_provider_name: str = ""
        self._request_builder: OpenAIRequestBuilder | None = None

    @property
    def provider_name(self) -> str:
        """Provider name as registered, falling back to the class default."""
        return self._registered_provider_name or self._DEFAULT_PROVIDER_NAME

    @property
    def request_builder(self) -> OpenAIRequestBuilder:
        """The OpenAI request builder this serializer composes.

        Adapters speaking the Chat Completions shape read it here rather than
        keeping their own copy: this instance carries the per-model
        reasoning-field preference cache (ADR-0013), so a second copy would
        never learn the upstream's convention.
        """
        if self._request_builder is None:
            self._request_builder = OpenAIRequestBuilder()
        return self._request_builder

    # Subclasses override with the block types they natively serialize; used by
    # ``should_degrade_block`` for capability-based degradation.
    supported_content_blocks: frozenset[type[ContentBlock]] = frozenset()

    @property
    def compatible_protocols(self) -> frozenset[str]:
        """Protocol names whose wire format this provider can reuse directly.

        Pure capability data read by ``llm_proxy.core.conversion.plan_conversion``
        via ``BuildContext.compatible_protocols``: when the provider natively
        speaks the client protocol's wire, the seam may build the outbound body
        from the stashed raw body (WIRE_REUSE) instead of calling
        ``build_provider_request``.
        """
        return frozenset()

    def filter_extra_for_body(self, extra: dict[str, Any]) -> dict[str, Any]:
        """Subset of ``request.extra`` this provider accepts on the body.

        The default accepts every key (the legacy open merge); dialects that
        reject unknown top-level fields override with a whitelist so the
        adapter's generic ``_merge_extra`` applies the same policy the request
        builder does.
        """
        return extra

    def build_provider_request(
        self,
        request: InternalRequest,
        context: BuildContext | None = None,
    ) -> dict[str, Any]:
        """Build a provider request body; always a full rebuild from the parsed
        request. Tier decisions and raw-reuse preparation live in the conversion
        seam (``llm_proxy.core.conversion.plan_conversion`` /
        ``prepare_wire_reuse_body``), which runs before this method."""
        if context is None:
            context = BuildContext.from_request(
                request,
                provider_name=self.provider_name,
                provider_type=self.provider_name,
                supported_content_blocks=self.supported_content_blocks,
            )

        body = self._build_provider_request(request, context)
        request.conversion_tier = ConversionTier.FULL_CONVERSION
        return body

    @abstractmethod
    def _build_provider_request(
        self,
        request: InternalRequest,
        context: BuildContext,
    ) -> dict[str, Any]: ...

    @abstractmethod
    def parse_provider_response(
        self, response: dict[str, Any], model: str | None = None, **kwargs: Any
    ) -> InternalResponse: ...

    @abstractmethod
    def get_chunk_converter(
        self,
        model: str = "",
        request_id: str = "",
        issuer: str = "",
    ) -> StreamingTransformer:
        """Get the provider-side chunk converter for streaming responses.

        The streaming equivalent of ``parse_provider_response()``: provider-native
        chunk dicts in, canonical OpenAI ``chat.completion.chunk`` dicts out.
        ``issuer`` is the provider type that mints this response's reasoning
        credentials; a converter that surfaces one stamps it as
        ``signature_origin`` so a later request can gate it (ADR-0072).
        """
        ...

    @staticmethod
    def _known_response_fields() -> set[str]:
        """Response fields this serializer handles explicitly.

        Fields outside the set are candidates for provider_info passthrough.
        """
        return set()

    def extract_unknown_response_fields(self, response: dict[str, Any]) -> dict[str, Any]:
        """Fields outside ``_known_response_fields()``, stored in provider_info.

        Override to capture provider-specific metadata (OpenRouter's id_provider,
        cost fields).
        """
        return _extract_unknown_fields(response, self._known_response_fields())

    def build_provider_embedding_request(self, request: InternalEmbeddingRequest) -> dict[str, Any]:
        """Build an embedding request body; defaults to OpenAI-compatible format."""
        body: dict[str, Any] = {
            "model": request.model,
            "input": request.input,
        }
        if request.dimensions is not None:
            body["dimensions"] = request.dimensions
        if request.encoding_format is not None:
            body["encoding_format"] = request.encoding_format
        return body

    def parse_provider_embedding_response(
        self, response: dict[str, Any], model: str = ""
    ) -> InternalEmbeddingResponse:
        """Parse an embedding response; defaults to OpenAI-compatible format."""
        data_list: list[EmbeddingData] = []
        for item in response.get("data", []):
            if isinstance(item, dict):
                data_list.append(
                    EmbeddingData(
                        embedding=item.get("embedding", []),
                        index=item.get("index", 0),
                    )
                )

        usage = None
        if "usage" in response:
            usage_data = response["usage"]
            usage = Usage(
                input_tokens=usage_data.get("prompt_tokens", 0),
                total_tokens=usage_data.get("total_tokens", 0),
            )

        return InternalEmbeddingResponse(
            model=response.get("model") or model,
            data=data_list,
            usage=usage,
        )

    def build_provider_rerank_request(self, request: InternalRerankRequest) -> dict[str, Any]:
        """Build a rerank request body in the shared ``/v1/rerank`` format
        (Cohere's, also served by OpenRouter, Jina and the vLLM/SGLang route).

        ``return_documents`` is a proxy-side response projection, never
        forwarded; ``user`` and OpenRouter's ``session_id``/``trace`` ride
        ``request.extra`` and merge at the outbound chokepoint.
        """
        documents: list[str | dict[str, Any]] = [
            document if isinstance(document, str) else document.to_wire()
            for document in request.documents
        ]
        query = request.query if isinstance(request.query, str) else request.query.to_wire()
        body: dict[str, Any] = {
            "model": request.model,
            "query": query,
            "documents": documents,
        }
        if request.top_n is not None:
            body["top_n"] = request.top_n
        return body

    def parse_provider_rerank_response(
        self, response: dict[str, Any], model: str = ""
    ) -> InternalRerankResponse:
        """Parse a rerank response into InternalRerankResponse.

        ``usage`` carries ``total_tokens`` plus, on OpenRouter/Cohere,
        ``search_units`` and the billed ``cost``; the dialect is
        :func:`parse_usage`'s ``"rerank"`` and the raw object is re-shaped, not
        echoed verbatim, so a provider's private usage fields stay upstream.
        """
        raw_usage = response.get("usage")
        usage_echo = _rerank_usage_echo(raw_usage) if isinstance(raw_usage, dict) else {}

        return InternalRerankResponse(
            model=response.get("model") or model,
            results=self._rerank_results(response),
            id=response.get("id"),
            provider=response.get("provider"),
            usage=parse_wire_usage("rerank", response),
            provider_info=self._rerank_provider_info(usage_echo),
        )

    @staticmethod
    def _rerank_results(response: dict[str, Any]) -> list[RerankResult]:
        """The ranked documents of a rerank response.

        A missing or non-numeric ``relevance_score`` reads as ``0.0`` rather than
        failing the whole response. ``relevant_spans`` (Cohere Rerank 5+, via
        ``extra``) passes through verbatim: dropping it would make the request
        field a no-op.
        """
        results: list[RerankResult] = []
        for item in response.get("results") or []:
            if not isinstance(item, dict):
                continue
            score = item.get("relevance_score", 0.0)
            embedding = item.get("embedding")
            results.append(
                RerankResult(
                    index=item.get("index", 0),
                    relevance_score=float(score) if isinstance(score, int | float) else 0.0,
                    document=RerankDocument.from_wire(item.get("document")),
                    relevant_spans=_reported_spans(item.get("relevant_spans")),
                    embedding=embedding if isinstance(embedding, list | str) else None,
                )
            )
        return results

    @staticmethod
    def _rerank_provider_info(usage_echo: dict[str, Any]) -> dict[str, Any]:
        """Provider-info extra carried by a rerank response.

        ``rerank_usage`` echoes the upstream usage block; the billed cost is
        mirrored onto ``openrouter_cost``, which the billing pipeline reads in
        preference to a local estimate.
        """
        provider_info: dict[str, Any] = {}
        if usage_echo:
            provider_info["rerank_usage"] = usage_echo
        cost = usage_echo.get("cost")
        if cost is not None:
            provider_info["openrouter_cost"] = cost
        return provider_info

    def build_provider_systemone_request(self, request: InternalSystemOneRequest) -> dict[str, Any]:
        """Build a System One request body; every upstream shares the wire format.

        Optional non-shared fields (OpenRouter's ``provider``/``session_id``/
        ``trace``/``user``; Ollama's ``images``/``keep_alive``) ride
        ``request.extra`` and merge at the adapter's field-policy chokepoint.
        """
        return {
            "model": request.model,
            "state": request.state,
            "questions": request.questions,
        }

    def parse_provider_systemone_response(
        self, response: dict[str, Any], model: str = ""
    ) -> InternalSystemOneResponse:
        """Parse a System One response; the shape is shared by every provider.

        OpenRouter additionally reports ``usage.cost``; the upstream ``usage``
        object is kept verbatim in provider_info so the protocol formatter can
        echo it losslessly.
        """
        raw_usage = response.get("usage")
        usage = None
        provider_info: dict[str, Any] = {}
        if isinstance(raw_usage, dict):
            input_details = raw_usage.get("input_tokens_details")
            output_details = raw_usage.get("output_tokens_details")
            cache_read = (
                as_count(input_details.get("cached_tokens"))
                if isinstance(input_details, dict)
                else None
            )
            cache_write = (
                as_count(input_details.get("cache_write_tokens"))
                if isinstance(input_details, dict)
                else None
            )
            reasoning = (
                as_count(output_details.get("reasoning_tokens"))
                if isinstance(output_details, dict)
                else None
            )
            usage = Usage(
                input_tokens=raw_usage.get("input_tokens", 0) or 0,
                output_tokens=raw_usage.get("output_tokens", 0) or 0,
                cache_read_input_tokens=cache_read or None,
                cache_creation_input_tokens=cache_write or None,
                reasoning_tokens=reasoning or None,
            )
            provider_info["systemone_usage"] = raw_usage
            cost = reported_echo_cost(raw_usage)
            if cost is not None:
                # Provider-reported billed cost; the billing pipeline reads it
                # in preference to a local estimate (same key as chat/media).
                provider_info["openrouter_cost"] = cost
        if "annotations" in response:
            provider_info["systemone_annotations"] = response["annotations"]

        return InternalSystemOneResponse(
            model=response.get("model") or model,
            answers=response.get("answers", {}) or {},
            usage=usage,
            id=response.get("id"),
            provider=response.get("provider"),
            provider_info=provider_info,
        )

    def build_provider_decisions_request(self, request: InternalDecisionRequest) -> dict[str, Any]:
        """Build a Decisions request body; every native upstream shares the format.

        Non-shared fields (``safety_identifier``) ride ``request.extra``; a
        provider speaking the System One envelope instead is bridged in
        :mod:`llm_proxy.models.decisions_bridge`, not here.
        """
        return {
            "model": request.model,
            "input": request.input,
            "questions": request.questions,
        }

    def parse_provider_decisions_response(
        self, response: dict[str, Any], model: str = ""
    ) -> InternalDecisionResponse:
        """Parse a Decisions response; the upstream shape is
        ``{answers, model, usage}`` with nested cache/reasoning token details
        mapped onto the flat canonical fields. The ``usage`` object is kept
        verbatim in provider_info for lossless echo."""
        raw_usage = response.get("usage")
        # Decisions' usage object is the Responses dialect's (cache and thinking
        # counts nested under ``*_tokens_details``); declaring that dialect beats
        # growing a second adapter for one shape (ADR-0025).
        usage = parse_wire_usage("responses", response)
        provider_info: dict[str, Any] = {}
        if isinstance(raw_usage, dict):
            provider_info["decisions_usage"] = raw_usage
            cost = reported_echo_cost(raw_usage)
            if cost is not None:
                # Provider-reported billed cost; the billing pipeline reads it in
                # preference to a local estimate.
                provider_info["openrouter_cost"] = cost

        answers = response.get("answers")
        return InternalDecisionResponse(
            model=response.get("model") or model,
            answers=answers if isinstance(answers, list) else [],
            usage=usage,
            id=response.get("id"),
            provider=response.get("provider"),
            provider_info=provider_info,
        )


def _reported_spans(value: Any) -> list[dict[str, Any]] | None:
    """The span objects the upstream reported, when it reported any.

    Passed through verbatim (Cohere's ``{start, end, score}`` objects); this
    proxy has no opinion on their contents. A payload that is not a list of
    objects reads as "not reported".
    """
    if not isinstance(value, list):
        return None
    spans = [span for span in value if isinstance(span, dict)]
    return spans or None


def _rerank_usage_echo(raw_usage: dict[str, Any]) -> dict[str, Any]:
    """Project a shared ``/rerank`` usage block onto the client-facing keys.

    The wire reports ``total_tokens``, ``search_units`` and the billed ``cost``
    (Cohere's ``ApiMeta`` is re-shaped onto them by its own serializer);
    anything else is provider-private and never reaches the client, so the echo
    is built field by field.
    """
    echo: dict[str, Any] = {}
    total_tokens = as_count(raw_usage.get("total_tokens"))
    if total_tokens is not None:
        echo["total_tokens"] = total_tokens
    search_units = as_count(raw_usage.get("search_units"))
    if search_units is not None:
        echo["search_units"] = search_units
    cost = reported_echo_cost(raw_usage)
    if cost is not None:
        echo["cost"] = cost
    return echo


__all__ = ["ProviderSerializer"]
