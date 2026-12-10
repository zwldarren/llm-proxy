"""Adapter registry and factory system."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, ClassVar, TypeVar

from llm_proxy.core.exceptions import AdapterNotFoundError, ValidationError
from llm_proxy.core.registry_base import ThreadSafeRegistry
from llm_proxy.models import (
    InternalDecisionRequest,
    InternalDecisionResponse,
    InternalEmbeddingRequest,
    InternalEmbeddingResponse,
    InternalImageRequest,
    InternalImageResponse,
    InternalRequest,
    InternalRerankRequest,
    InternalRerankResponse,
    InternalResponse,
    InternalSpeechRequest,
    InternalSpeechResponse,
    InternalSystemOneRequest,
    InternalSystemOneResponse,
    InternalTranscriptionRequest,
    InternalTranscriptionResponse,
    InternalTranslationRequest,
    InternalTranslationResponse,
)
from llm_proxy.models.image import InternalImageEditRequest
from llm_proxy.observability.logger import get_logger

logger = get_logger(__name__)


class BaseAdapter(ABC):
    """Adapter interface for provider implementations."""

    _provider_name: str | None = None

    #: Protocols whose wire format this provider speaks natively. A client
    #: protocol in this set may be forwarded verbatim, which bypasses every
    #: transformation on the canonical path: reasoning-echo repairs, role
    #: normalization, block validation, and unknown-field filtering. Keep it
    #: disjoint from the serializer's ``compatible_protocols`` (wire reuse);
    #: tests/core/test_conversion_tiers.py enforces the tier invariants.
    #: Fields the proxy forces on the outbound body (``stream_options.include_usage``)
    #: are tier-independent and belong where every tier converges, not here;
    #: ADR-0017 records the single-tier bug, ``TestTierFieldParity`` enforces parity.
    native_protocols: ClassVar[frozenset[str]] = frozenset()

    #: Whether the upstream accepts the unified ``reasoning`` object on its
    #: Chat Completions wire (read into ``BuildContext.reasoning_object``).
    REASONING_OBJECT: ClassVar[bool] = False

    def __init__(self, **kwargs: Any) -> None:
        super().__init__()

    async def close(self) -> None:  # noqa: B027
        """Release adapter resources. Default: no-op."""

    def set_retry_recorder(self, recorder: Any) -> None:  # noqa: B027
        """Attach a same-provider retry-attempt recorder. Default: no-op."""

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, _exc_val, _exc_tb):
        await self.close()
        return False

    def __init_subclass__(cls, *, provider_name: str | None = None, **kwargs: Any):
        super().__init_subclass__(**kwargs)
        if provider_name is not None:
            cls._provider_name = provider_name

    @property
    def provider_name(self) -> str:
        if self._provider_name:
            return self._provider_name
        msg = "provider_name must be implemented by subclass or via provider_name kwarg"
        raise NotImplementedError(msg)

    @abstractmethod
    async def chat_completion(
        self,
        request: InternalRequest,
        **kwargs: Any,
    ) -> InternalResponse:
        """Process a chat completion request."""

    @abstractmethod
    async def stream_chat_completion(
        self,
        request: InternalRequest,
        cancel_token=None,
        **kwargs: Any,
    ) -> AsyncIterator[str | dict[str, Any]]:
        """Yield raw chunks (dict, or a marker such as ``[DONE]``) for the request."""

    def supports_native_request(
        self, protocol_name: str | None, request: InternalRequest | None = None
    ) -> bool:
        """Whether a request can be forwarded verbatim to the upstream API.

        Data-driven: the protocol must be in ``native_protocols`` and the
        request-scoped veto must not fire. See ``core.conversion``.
        """
        if protocol_name is None or protocol_name not in self.native_protocols:
            return False
        return request is None or self.allows_native_request(request)

    def allows_native_request(self, request: InternalRequest) -> bool:
        """Request-scoped veto for native passthrough. Default: allow.

        Proxy-local ``previous_response_id`` ids force a rebuilt body.
        """
        return not request.previous_response_materialized

    def native_body_hook(self, body: dict[str, Any]) -> dict[str, Any]:
        """Family-specific repairs on the native passthrough body copy.

        Called after the shared preparation. Nested structures are still shared
        with the stash: deep-copy before mutating them. Default: no repairs.
        """
        return body

    def record_reasoning_field_preference(
        self,
        detected: str | None,
        *,
        model: str | None = None,
        response_model: Any = None,
    ) -> None:
        """Learn the upstream's assistant reasoning field from a response.

        Called before the ``reasoning`` -> ``reasoning_content`` rename, so the
        next request can echo the client's reasoning back in the provider's
        spelling. Default: no recording.
        """
        return

    def pop_stream_response_headers(self) -> dict[str, str]:
        """Take the upstream headers captured when the last stream started.

        Draining, not reading: the headers belong to one response, so a later
        request that stashes nothing must not inherit them. Default: none.
        """
        return {}

    def supports_native_streaming(self, protocol_name: str) -> bool:
        """Whether the adapter can yield protocol-native SSE directly."""
        return protocol_name in self.native_protocols

    async def resolve_provider_wire(self, request: InternalRequest) -> None:
        """Resolve the provider-wire facts the conversion plan reads later.

        Called once per attempt before any tier decision. Adapters whose model
        has several wire dialects settle it here and record
        ``InternalRequest.provider_dialect``. Default: nothing to resolve.
        """
        return

    def native_streaming_veto(self, request: InternalRequest) -> bool:
        """Request-scoped veto for the native streaming tier. Default: none.

        Lets an adapter keep specific requests on the converted path, e.g. when
        the transformer's accumulation feeds the reasoning cache.
        """
        return False

    async def stream_chat_completion_native(
        self,
        request: InternalRequest,
        cancel_token=None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Stream protocol-native SSE lines (only on the native tier)."""
        raise NotImplementedError(f"{self.provider_name} does not support native streaming")

    async def embeddings(
        self,
        request: InternalEmbeddingRequest,
        **kwargs: Any,
    ) -> InternalEmbeddingResponse:
        """Generate embeddings for the input text."""
        raise NotImplementedError(f"{self.provider_name} does not support embeddings.")

    async def rerank(
        self,
        request: InternalRerankRequest,
        **kwargs: Any,
    ) -> InternalRerankResponse:
        """Rank the request's documents against its query."""
        raise NotImplementedError(f"{self.provider_name} does not support rerank requests.")

    async def systemone(
        self,
        request: InternalSystemOneRequest,
        **kwargs: Any,
    ) -> InternalSystemOneResponse:
        """Evaluate a state against typed questions (TypeSafe System One)."""
        raise NotImplementedError(f"{self.provider_name} does not support System One requests.")

    async def decisions(
        self,
        request: InternalDecisionRequest,
        **kwargs: Any,
    ) -> InternalDecisionResponse:
        """Answer typed questions about shared evidence (OpenAI Decisions)."""
        raise NotImplementedError(f"{self.provider_name} does not support Decisions requests.")

    def from_image_provider_format(self, response: dict[str, Any]) -> InternalImageResponse:
        """Convert an OpenAI-compatible image response to the internal shape."""
        from llm_proxy.models.image import ImageData
        from llm_proxy.models.types import Usage

        data_list: list[ImageData] = []
        for item in response.get("data", []):
            if isinstance(item, dict):
                data_list.append(
                    ImageData(
                        url=item.get("url"),
                        b64_json=item.get("b64_json"),
                        revised_prompt=item.get("revised_prompt"),
                    )
                )

        created = response.get("created")
        if not isinstance(created, int) or isinstance(created, bool):
            raise ValidationError(
                message="Image provider response is missing required integer field 'created'",
                code="api_error",
                status_code=502,
            )

        # Parse usage if present (GPT image models)
        usage = None
        raw_usage = response.get("usage")
        if raw_usage and isinstance(raw_usage, dict):
            # gpt-image: input_tokens_details.{text_tokens,image_tokens}
            prompt_details = None
            input_details = raw_usage.get("input_tokens_details")
            if isinstance(input_details, dict):
                from llm_proxy.models.types import PromptTokensDetails

                prompt_details = PromptTokensDetails(
                    text_tokens=input_details.get("text_tokens"),
                    image_tokens=input_details.get("image_tokens"),
                )
            usage = Usage(
                input_tokens=raw_usage.get("input_tokens", 0),
                output_tokens=raw_usage.get("output_tokens", 0),
                total_tokens=raw_usage.get("total_tokens"),
                prompt_tokens_details=prompt_details,
            )

        return InternalImageResponse(
            created=created,
            data=data_list,
            background=response.get("background"),
            output_format=response.get("output_format"),
            quality=response.get("quality"),
            size=response.get("size"),
            usage=usage,
        )

    def from_image_edit_provider_format(self, response: dict[str, Any]) -> InternalImageResponse:
        """Convert an image edit response; shares the generation format."""
        return self.from_image_provider_format(response)

    async def image_generation(
        self,
        request: InternalImageRequest,
        **kwargs: Any,
    ) -> InternalImageResponse:
        """Generate images from a text prompt."""
        raise NotImplementedError(f"{self.provider_name} does not support image generation.")

    async def stream_image_generation(
        self,
        request: InternalImageRequest,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Stream image generation events as SSE strings."""
        raise NotImplementedError(
            f"{self.provider_name} does not support streaming image generation."
        )

    async def stream_image_edit(
        self,
        request: InternalImageEditRequest,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Stream image edit events as SSE strings."""
        raise NotImplementedError(f"{self.provider_name} does not support streaming image editing.")

    async def image_edit(
        self,
        request: InternalImageEditRequest,
        **kwargs: Any,
    ) -> InternalImageResponse:
        """Edit an existing image based on a prompt."""
        raise NotImplementedError(
            f"{self.provider_name} does not support image editing. "
            "Configure a separate image editing provider."
        )

    async def speech(
        self,
        request: InternalSpeechRequest,
        **kwargs: Any,
    ) -> InternalSpeechResponse:
        """Generate audio from text."""
        raise NotImplementedError(f"{self.provider_name} does not support speech generation.")

    async def stream_speech(
        self,
        request: InternalSpeechRequest,
        **kwargs: Any,
    ) -> AsyncIterator[bytes]:
        """Stream audio generation from text."""
        raise NotImplementedError(
            f"{self.provider_name} does not support streaming speech generation."
        )

    def speech_stream_media_type(self, request: InternalSpeechRequest) -> str | None:
        """Media type of the bytes produced by :meth:`stream_speech`.

        Override when the output format differs from ``response_format`` (e.g.
        Gemini TTS always emits PCM wrapped as WAV). ``None`` derives it from
        the request.
        """
        return None

    async def transcription(
        self,
        request: InternalTranscriptionRequest,
        **kwargs: Any,
    ) -> InternalTranscriptionResponse:
        """Transcribe audio to text."""
        raise NotImplementedError(f"{self.provider_name} does not support transcription.")

    async def stream_transcription(
        self,
        request: InternalTranscriptionRequest,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Stream audio transcription."""
        raise NotImplementedError(f"{self.provider_name} does not support streaming transcription.")

    async def translation(
        self,
        request: InternalTranslationRequest,
        **kwargs: Any,
    ) -> InternalTranslationResponse:
        """Translate audio to English text."""
        raise NotImplementedError(f"{self.provider_name} does not support translation.")


T = TypeVar("T", bound=BaseAdapter)

# Thread-safe registry for adapter classes
_ADAPTER_REGISTRY = ThreadSafeRegistry[type[BaseAdapter]]()


@dataclass
class AdapterConfig:
    """Configuration for creating an adapter instance."""

    provider_name: str | None = None
    api_key: str | None = None
    base_url: str | None = None
    connect_timeout: float = 10.0
    read_timeout: float = 600.0
    max_retries: int = 3
    custom_headers: dict[str, str] | None = None
    http_client: Any | None = None
    http_client_manager: Any | None = None
    disable_http2: bool = True
    max_connections: int = 200
    max_keepalive: int = 200
    # Unknown keyword arguments land here.
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_kwargs(cls, **kwargs: Any) -> AdapterConfig:
        """Split keyword arguments into known fields and ``extra``."""
        known_params = {
            "provider_name",
            "api_key",
            "base_url",
            "connect_timeout",
            "read_timeout",
            "max_retries",
            "custom_headers",
            "http_client",
            "http_client_manager",
            "disable_http2",
            "max_connections",
            "max_keepalive",
        }

        config_kwargs = {}
        extra = {}

        for key, value in kwargs.items():
            if key in known_params:
                config_kwargs[key] = value
            else:
                extra[key] = value

        return cls(**config_kwargs, extra=extra)


def register_adapter(
    provider_name: str,
):
    """Decorator to register an adapter class for a provider."""

    def decorator(cls: type[BaseAdapter]):
        cls._provider_name = provider_name
        _ADAPTER_REGISTRY.register(provider_name, cls)
        return cls

    return decorator


def get_adapter(provider: str, **kwargs: Any) -> BaseAdapter:
    """Create an adapter for a provider from the registry.

    Raises ``ValidationError`` for an empty name and ``AdapterNotFoundError``
    when no adapter is registered.
    """
    if not provider or not provider.strip():
        raise ValidationError(
            message="Provider name cannot be None or empty. "
            "Please ensure provider_config.type is configured correctly."
        )

    normalized_provider = provider.strip()

    # Build AdapterConfig from kwargs, injecting provider_name if not present
    if "provider_name" not in kwargs:
        kwargs["provider_name"] = normalized_provider
    config = AdapterConfig.from_kwargs(**kwargs)

    adapter_class = _ADAPTER_REGISTRY.get(provider)
    if adapter_class is not None:
        return adapter_class(config=config)

    provider_lower = provider.lower()
    adapter_class_lower = _ADAPTER_REGISTRY.get(provider_lower)
    if adapter_class_lower is not None:
        return adapter_class_lower(config=config)

    raise AdapterNotFoundError(
        f"No adapter registered for provider '{provider}'. "
        f"Registered providers: {list_providers()}. "
        "Ensure providers are imported before calling get_adapter()."
    )


@dataclass
class ProviderTypeInfo:
    """Branding metadata for a provider type, rendered by the admin UI.

    Adapters declare it as classvars; unannotated ones fall back to the type
    name and no icon.
    """

    type: str
    name_en: str
    name_zh: str
    icon_id: str | None = None
    icon_variant: str = "color"


def list_providers() -> list[str]:
    """List all registered providers."""
    return _ADAPTER_REGISTRY.list_all()


def list_provider_types() -> list[ProviderTypeInfo]:
    """Return registered provider types with branding metadata, sorted for the UI."""
    types: list[ProviderTypeInfo] = []
    for name, cls in _ADAPTER_REGISTRY.get_all().items():
        icon_id = getattr(cls, "LOBE_ICON_ID", None) or None
        types.append(
            ProviderTypeInfo(
                type=name,
                name_en=getattr(cls, "DISPLAY_NAME_EN", "") or name,
                name_zh=getattr(cls, "DISPLAY_NAME_ZH", "") or name,
                icon_id=icon_id,
                # Variant only matters with an icon; inherited icons without one
                # fall back to the default.
                icon_variant=(getattr(cls, "LOBE_ICON_VARIANT", "") or "color")
                if icon_id
                else "color",
            )
        )
    return sorted(types, key=lambda info: (info.name_en.casefold(), info.type))


__all__ = [
    "BaseAdapter",
    "AdapterConfig",
    "ProviderTypeInfo",
    "register_adapter",
    "get_adapter",
    "list_providers",
    "list_provider_types",
]
