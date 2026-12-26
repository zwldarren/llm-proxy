"""Universal ContentBlock types understood by all providers."""

from dataclasses import dataclass, field
from typing import Any

from llm_proxy.models.types import AudioSource, DocumentSource, ImageSource, VideoSource

#: Issuer of a block's opaque reasoning credential (thinking ``signature``,
#: Responses ``encrypted_content``, redacted ``data``, a ``thoughtSignature``).
#: The value is the provider type that minted it, so the outbound seam can ask
#: "may this provider replay this credential?" without guessing. ``None`` means
#: the value came from a client and carries no provenance; the admission table
#: reads that as native to the wire it rides (see ``core.reasoning_admission``).
SignatureOrigin = str


@dataclass
class ContentBlock:
    """Base class for all content blocks."""


class ThoughtSignatureMixin:
    """Gemini ``thoughtSignature`` accessor shared by tool-call block types."""

    extra: dict[str, Any]

    @property
    def thought_signature(self) -> str | None:
        value = self.extra.get("thought_signature")
        return value if isinstance(value, str) and value else None


@dataclass
class TextBlock(ContentBlock):
    """Text content block with optional raw citation dicts.

    ``signature`` is a provider signature on a text part; ``signature_origin``
    records the issuer so only valid signatures are replayed.
    """

    text: str
    citations: list[dict[str, Any]] | None = None
    #: Responses assistant message ``phase`` (``commentary``/``final_answer``), if known.
    phase: str | None = None
    cache_control: Any | None = None
    signature: str | None = None
    signature_origin: SignatureOrigin | None = None
    # OpenAI explicit prompt-cache boundary (``{"mode": "explicit"}``), kept
    # verbatim and separately from ``cache_control`` so a native OpenAI upstream
    # receives the client's exact breakpoint.
    prompt_cache_breakpoint: dict[str, Any] | None = None


@dataclass
class ImageBlock(ContentBlock):
    source: ImageSource
    detail: str | None = None
    cache_control: Any | None = None
    # Anthropic image transformations config (e.g. oversized_image: error).
    transformations: dict[str, Any] | None = None
    prompt_cache_breakpoint: dict[str, Any] | None = None


@dataclass
class AudioBlock(ContentBlock):
    """Audio input, inline or by reference.

    ``extra`` carries wire-level knobs this model has no field for (the Responses
    ``input_audio.format`` object, whose raw PCM form needs ``sample_rate``).
    """

    source: AudioSource
    cache_control: Any | None = None
    prompt_cache_breakpoint: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class VideoBlock(ContentBlock):
    """Video content block with source.

    ``extra`` carries source-level knobs a wire dialect declares but this model
    has no field for (MiniMax's ``fps``, ``max_long_side_pixel``).
    """

    source: VideoSource
    cache_control: Any | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class DocumentBlock(ContentBlock):
    source: DocumentSource
    title: str | None = None
    context: str | None = None
    citations: dict[str, Any] | None = None
    cache_control: Any | None = None


@dataclass
class ToolUseBlock(ContentBlock, ThoughtSignatureMixin):
    id: str
    name: str
    input: dict[str, Any]
    cache_control: Any | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    #: Issuer of the Gemini ``thoughtSignature`` riding ``extra`` (see
    #: ``core.reasoning_credentials``). The signature itself stays in ``extra`` so
    #: every wire path keeps round-tripping it unchanged.
    thought_signature_origin: SignatureOrigin | None = None
    #: Responses namespace grouping this call belongs to (short ``name`` + namespace).
    namespace: str | None = None


@dataclass
class ToolResultBlock(ContentBlock):
    tool_use_id: str
    content: str | list[ContentBlock]
    is_error: bool = False
    #: Translation/provenance flags (for example a legacy ``function`` result).
    extra: dict[str, Any] = field(default_factory=dict)
    # Async tool results carry an explicit status (``running``), which is
    # mutually exclusive with ``is_error`` on the Anthropic wire.
    status: str | None = None
    name: str | None = None
    toolset_name: str | None = None
    cache_control: Any | None = None
    # Raw tool definitions carried by an OpenResponses ``tool_search_output``
    # item, kept structured so ``conversation_to_input_items`` need not re-parse
    # the text rendering in ``content``. None for every other tool result.
    discovered_tools: list[dict[str, Any]] | None = None
    #: Responses namespace grouping carried by the matching call/output item.
    namespace: str | None = None
