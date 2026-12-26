"""Extended ContentBlock types supported by multiple providers but not universal."""

from dataclasses import dataclass, field
from typing import Any

from llm_proxy.models.content_blocks.core import ContentBlock, SignatureOrigin

__all__ = [
    "CustomToolUseBlock",
    "FileBlock",
    "RawBlock",
    "RedactedThinkingBlock",
    "RefusalBlock",
    "ServerToolUseBlock",
    "SignatureOrigin",
    "ThinkingBlock",
]


@dataclass
class ThinkingBlock(ContentBlock):
    """Thinking / reasoning content (Anthropic, OpenAI o-series).

    ``signature_origin`` records which provider issued the block's opaque
    credential (``signature`` or ``encrypted_content``), so only a value its
    issuer minted is replayed; ``None`` means unknown. ``extra`` carries opaque
    provider payloads that must round-trip unchanged, such as OpenRouter's
    ``reasoning_details``.
    """

    thinking: str
    signature: str | None = None
    signature_origin: SignatureOrigin | None = None
    encrypted_content: str | None = None
    #: Responses ``summary_text`` when it differs from the raw reasoning content.
    summary_text: str | None = None
    #: True when a Responses item had only ``summary`` (no ``content`` array text).
    summary_only: bool = False
    cache_control: Any | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class RedactedThinkingBlock(ContentBlock):
    """Redacted thinking content block; ``extra`` mirrors ``ThinkingBlock.extra``.

    ``signature_origin`` names the provider that minted ``data`` (see
    ``ThinkingBlock``); only that provider accepts the block back.
    """

    data: str
    cache_control: Any | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    signature_origin: SignatureOrigin | None = None


@dataclass
class RefusalBlock(ContentBlock):
    refusal: str
    #: Responses assistant message ``phase`` (``commentary``/``final_answer``), if known.
    phase: str | None = None
    cache_control: Any | None = None


@dataclass
class FileBlock(ContentBlock):
    """File content block: inline data, a URL, or a Files-API id.

    OpenAI's Responses ``input_file`` distinguishes all three; ``detail``
    (``auto``/``low``/``high``) controls rendering.
    """

    file_data: str | None = None
    file_id: str | None = None
    file_url: str | None = None
    filename: str | None = None
    detail: str | None = None
    cache_control: Any | None = None
    prompt_cache_breakpoint: dict[str, Any] | None = None


@dataclass
class RawBlock(ContentBlock):
    """Opaque passthrough for any provider-specific block.

    The escape hatch: a new provider feature reaches the serializer as
    ``provider_type`` plus its data, without changes to the unified model.
    Example types: ``anthropic:container_upload``, ``gemini:function_call``.
    """

    provider_type: str
    data: dict[str, Any]
    cache_control: Any | None = None


@dataclass
class CustomToolUseBlock(ContentBlock):
    id: str
    name: str
    input: str
    cache_control: Any | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ServerToolUseBlock(ContentBlock):
    id: str
    name: str
    input: dict[str, Any]
    type: str = "server_tool_use"
    cache_control: Any | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    #: Issuer of the ``thought_signature`` riding ``extra`` (mirrors
    #: ``ToolUseBlock.thought_signature_origin``).
    thought_signature_origin: SignatureOrigin | None = None

    @property
    def thought_signature(self) -> str | None:
        """The Gemini ``thoughtSignature`` riding this call, if any."""
        value = self.extra.get("thought_signature")
        return value if isinstance(value, str) and value else None
