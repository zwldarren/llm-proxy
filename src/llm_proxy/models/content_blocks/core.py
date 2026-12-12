"""Universal ContentBlock types understood by all providers."""

from dataclasses import dataclass, field
from typing import Any, Literal

from llm_proxy.models.types import AudioSource, DocumentSource, ImageSource, VideoSource

#: Providers whose thought signatures may be replayed to the same provider.
#: ``openai`` marks a genuine Responses ``encrypted_content`` blob, which is not
#: an Anthropic verification payload and must not be replayed as one.
SignatureOrigin = Literal["gemini", "openai"]


@dataclass
class ContentBlock:
    """Base class for all content blocks."""


@dataclass
class TextBlock(ContentBlock):
    """Text content block with optional raw citation dicts.

    ``signature`` is a provider signature on a text part; ``signature_origin``
    records the issuer so only valid signatures are replayed.
    """

    text: str
    citations: list[dict[str, Any]] | None = None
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
class ToolUseBlock(ContentBlock):
    id: str
    name: str
    input: dict[str, Any]
    cache_control: Any | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolResultBlock(ContentBlock):
    tool_use_id: str
    content: str | list[ContentBlock]
    is_error: bool = False
    name: str | None = None
    toolset_name: str | None = None
    cache_control: Any | None = None
    # Raw tool definitions carried by an OpenResponses ``tool_search_output``
    # item, kept structured so ``conversation_to_input_items`` need not re-parse
    # the text rendering in ``content``. None for every other tool result.
    discovered_tools: list[dict[str, Any]] | None = None
