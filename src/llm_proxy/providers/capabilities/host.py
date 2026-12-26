"""Structural host contract for the capability mixins.

The mixins call back into the hosting adapter for HTTP transport, retries, endpoint
resolution and body finalization. ``CapabilityHost`` declares that contract so they
type-check without importing :class:`BaseHttpProvider` concretely (circular:
``providers/base.py``'s ``__init_subclass__`` inspects this package by module name).
Each mixin annotates ``self`` with a ``*Self`` protocol: the host contract plus its own
hook surface. ``BaseHttpProvider`` satisfies ``CapabilityHost`` structurally; see the
conformance check at the end.
"""

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, TypeVar

if TYPE_CHECKING:
    from llm_proxy.batch.types import (
        BatchRequestItem,
        BatchResultItem,
        BatchSnapshot,
        BatchSubmission,
    )
    from llm_proxy.core.exceptions import ProviderError, ValidationError
    from llm_proxy.core.reasoning_admission import (
        AdmissionProfile,
        TargetAdmission,
        WireDialect,
    )
    from llm_proxy.http.client import AsyncSession
    from llm_proxy.models import (
        InternalDecisionRequest,
        InternalEmbeddingRequest,
        InternalEmbeddingResponse,
        InternalRequest,
        InternalRerankRequest,
        InternalSpeechRequest,
        InternalSystemOneRequest,
        InternalSystemOneResponse,
        InternalTranscriptionRequest,
        InternalTranscriptionResponse,
        InternalTranslationRequest,
        InternalTranslationResponse,
        SystemOneImageChannel,
    )
    from llm_proxy.providers.base import BaseHttpProvider, OutboundBody
    from llm_proxy.serialization.providers.base import ProviderSerializer

T = TypeVar("T")


class CapabilityHost(Protocol):
    """Members a capability mixin expects its hosting adapter to provide."""

    @property
    def provider_name(self) -> str: ...

    def _get_serializer(self) -> ProviderSerializer: ...

    def _resolve_endpoint_url(
        self, endpoint_type: str, default_path: str, model: str | None = None
    ) -> str: ...

    def _build_headers(
        self, auth_header: str | None = None, auth_prefix: str | None = None
    ) -> dict[str, str]: ...

    def _get_stream_timeout(self) -> tuple[float, float]: ...

    async def _get_client(self) -> AsyncSession: ...

    def _streaming_post(
        self,
        client: AsyncSession,
        url: str,
        *,
        headers: dict[str, str],
        json: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        files: Any = None,
        timeout: tuple[float, float],
    ) -> AbstractAsyncContextManager[Any]: ...

    async def _raise_for_stream_status(self, response: Any) -> None: ...

    async def _check_response_status(self, response: Any) -> None: ...

    def _iter_stream_lines(self, response: Any, cancel_token: Any = None) -> AsyncIterator[str]: ...

    async def _handle_http_error(self, error: Exception) -> ProviderError: ...

    async def _with_retry(
        self,
        operation: Callable[[], Awaitable[T]],
        retryable_errors: set[str] | None = None,
    ) -> T: ...

    def _with_retry_generator(
        self,
        generator_factory: Callable[[], AsyncIterator[T]],
        retryable_errors: set[str] | None = None,
        cancel_token: Any = None,
    ) -> AsyncIterator[T]: ...

    async def _post_json_response_with_retry(
        self, url: str, headers: dict[str, str], body: dict[str, Any]
    ) -> Any: ...

    async def _post_response_with_retry(
        self,
        url: str,
        headers: dict[str, str],
        *,
        json_body: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        files: Any = None,
    ) -> Any: ...

    def _build_outbound_body(
        self,
        request: Any,
        *,
        request_type: str,
        exempt_keys: set[str] | None = None,
        stream: bool = False,
    ) -> OutboundBody: ...

    @property
    def credential_issuer(self) -> str: ...

    def reasoning_profile(self, wire: WireDialect) -> AdmissionProfile: ...

    def resolve_reasoning_wire(self, request: InternalRequest) -> WireDialect | None: ...

    def target_admission(
        self, wire: WireDialect, request: InternalRequest | None = None
    ) -> TargetAdmission: ...


class ChatSelf(CapabilityHost, Protocol):
    """Self-type for ``ChatCapabilityMixin``: host contract + chat hooks."""

    CHAT_ENDPOINT: str

    def _stream_url(self, request: InternalRequest) -> str: ...

    def _stream_headers(self) -> dict[str, str]: ...

    def _stream_body(self, request: InternalRequest) -> dict[str, Any]: ...

    def _stream_filter_line(self, line_str: str) -> str | None: ...

    def _stream_transform_chunk(
        self, chunk: dict[str, Any], context: dict[str, Any]
    ) -> dict[str, Any] | str | None: ...

    def _stream_finalize(self, context: dict[str, Any]) -> dict[str, Any] | str | None: ...


class EmbeddingSelf(CapabilityHost, Protocol):
    """Self-type for ``EmbeddingCapabilityMixin``."""

    EMBEDDINGS_ENDPOINT: str

    def _embeddings_url(self, request: InternalEmbeddingRequest) -> str: ...

    def _embeddings_headers(self) -> dict[str, str]: ...

    def _post_process_embedding_response(
        self, response: dict[str, Any], result: InternalEmbeddingResponse
    ) -> InternalEmbeddingResponse: ...

    def _normalize_embedding_encoding(
        self, response: InternalEmbeddingResponse, encoding_format: str | None
    ) -> InternalEmbeddingResponse: ...


class RerankSelf(CapabilityHost, Protocol):
    """Self-type for ``RerankCapabilityMixin``."""

    RERANK_ENDPOINT: str

    def _rerank_url(self, request: InternalRerankRequest) -> str: ...

    def _rerank_headers(self) -> dict[str, str]: ...


class BatchSelf(CapabilityHost, Protocol):
    """Self-type for ``BatchCapabilityMixin``.

    Host contract plus the mixin's declaration of which side of the translation
    seam the adapter sits on, and the shared HTTP helpers it calls through ``self``.
    """

    BATCH_FORWARDS_CHAT_BODY: ClassVar[bool]
    FILES_ENDPOINT: ClassVar[str]
    BATCHES_ENDPOINT: ClassVar[str]
    BATCH_CREATE_ENDPOINT: ClassVar[str]

    async def submit_batch(
        self,
        *,
        model: str,
        requests: list[BatchRequestItem],
        display_name: str,
        completion_window: str = ...,
    ) -> BatchSubmission: ...

    async def fetch_batch(self, upstream_id: str) -> BatchSnapshot: ...

    async def fetch_batch_results(
        self, snapshot: BatchSnapshot
    ) -> list[BatchResultItem] | None: ...

    async def cancel_batch(self, upstream_id: str) -> BatchSnapshot | None: ...

    def build_batch_request(self, request: Any) -> dict[str, Any]: ...

    def parse_batch_result(self, payload: dict[str, Any], model: str) -> Any: ...

    def _files_url(self, suffix: str = "") -> str: ...

    def _batches_url(self, suffix: str = "") -> str: ...

    def _batch_create_url(self, model: str) -> str: ...

    def _upload_headers(self) -> dict[str, str]: ...

    async def _batch_request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
        files: Any = None,
        data: dict[str, Any] | None = None,
    ) -> Any: ...

    async def _batch_json(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
        files: Any = None,
        data: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...

    async def _batch_bytes(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
    ) -> bytes: ...


class SystemOneSelf(CapabilityHost, Protocol):
    """Self-type for ``SystemOneCapabilityMixin``.

    ``DecisionsOverSystemOneMixin`` also annotates its ``self`` with this: it asks
    the System One transport for its route and image channel, and posts through it.
    """

    SYSTEMONE_ENDPOINT: str
    SYSTEMONE_IMAGE_CHANNEL: SystemOneImageChannel | None
    SYSTEMONE_QUESTION_IMAGES_SHARED: bool

    def _systemone_url(self, request: InternalSystemOneRequest) -> str: ...

    def _systemone_decisions_url(self, request: InternalSystemOneRequest) -> str: ...

    def _systemone_headers(self, request: InternalSystemOneRequest) -> dict[str, str]: ...

    async def _post_systemone(
        self, url: str, request: InternalSystemOneRequest, **kwargs: Any
    ) -> InternalSystemOneResponse: ...

    async def systemone(self, request: InternalSystemOneRequest, **kwargs: Any) -> Any: ...


class DecisionsSelf(CapabilityHost, Protocol):
    """Self-type for ``DecisionsCapabilityMixin``.

    ``SystemOneOverDecisionsMixin`` also annotates its ``self`` with this: the
    ``systemone`` direction borrows the decisions endpoint and headers.
    """

    DECISIONS_ENDPOINT: str

    def _decisions_url(self, request: InternalDecisionRequest) -> str: ...

    def _decisions_headers(self) -> dict[str, str]: ...

    async def decisions(self, request: InternalDecisionRequest, **kwargs: Any) -> Any: ...


class ImageSelf(CapabilityHost, Protocol):
    """Self-type for ``ImageCapabilityMixin``."""

    IMAGES_ENDPOINT: str
    IMAGES_EDITS_ENDPOINT: str

    def _image_generation_url(self, model: str | None = None) -> str: ...

    def _image_edit_url(self, model: str | None = None) -> str: ...

    def _build_image_request_body(self, request: Any) -> dict[str, Any]: ...

    def _stash_stream_response_headers(self, response: Any) -> None: ...

    def _stream_image_request(
        self,
        request: Any,
        *,
        url: str,
        request_type: str,
    ) -> AsyncIterator[str]: ...


class AudioSelf(CapabilityHost, Protocol):
    """Self-type for ``AudioCapabilityMixin``."""

    SPEECH_ENDPOINT: str
    TRANSCRIPTION_ENDPOINT: str
    TRANSLATION_ENDPOINT: str
    AUDIO_ENDPOINT_HINTS: frozendict[str, str]

    def _audio_endpoint_unsupported(self, capability: str) -> ValidationError: ...

    def _speech_url(self, request: InternalSpeechRequest | None = None) -> str: ...

    def _transcription_url(self, request: InternalTranscriptionRequest | None = None) -> str: ...

    def _translation_url(self, request: InternalTranslationRequest | None = None) -> str: ...

    def _build_transcription_data(
        self, request: InternalTranscriptionRequest, stream: bool = False
    ) -> tuple[dict[str, Any], dict[str, Any]]: ...

    def _build_translation_data(
        self, request: InternalTranslationRequest
    ) -> tuple[dict[str, Any], dict[str, Any]]: ...

    def _parse_transcription_response(
        self, data: dict[str, Any], format_type: str
    ) -> InternalTranscriptionResponse: ...

    def _parse_translation_response(
        self, data: dict[str, Any], format_type: str
    ) -> InternalTranslationResponse: ...

    async def _post_audio_form(
        self,
        url: str,
        request: Any,
        *,
        request_type: str,
    ) -> tuple[dict[str, Any], dict[str, str]]: ...


if TYPE_CHECKING:

    def _check_base_http_provider_satisfies_host(
        provider: BaseHttpProvider,
    ) -> CapabilityHost:
        """Static conformance check — never called at runtime.

        The annotated return type forces the type checker to verify that
        ``BaseHttpProvider`` structurally satisfies ``CapabilityHost``; a missing
        or mistyped member fails ``ty check`` here.
        """
        return provider


__all__ = [
    "AudioSelf",
    "BatchSelf",
    "CapabilityHost",
    "ChatSelf",
    "DecisionsSelf",
    "EmbeddingSelf",
    "ImageSelf",
    "RerankSelf",
    "SystemOneSelf",
]
