"""Anthropic-specific ContentBlock types.

Used internally by the Anthropic serializer; not exported from the default
namespace.
"""

from dataclasses import dataclass
from typing import Any, Literal

from llm_proxy.models.content_blocks.core import ContentBlock, ToolResultBlock


@dataclass
class CacheControl:
    type: Literal["ephemeral"] = "ephemeral"
    ttl: Literal["5m", "1h"] | None = None


@dataclass
class Caller:
    type: Literal["direct", "code_execution_20250825", "code_execution_20260120"]
    tool_id: str | None = None


@dataclass
class Citation:
    cited_text: str
    document_index: int | None = None
    document_title: str | None = None


@dataclass
class CitationCharLocation(Citation):
    type: Literal["char_location"] = "char_location"
    start_char_index: int = 0
    end_char_index: int = 0


@dataclass
class CitationPageLocation(Citation):
    type: Literal["page_location"] = "page_location"
    start_page_number: int = 0
    end_page_number: int = 0


@dataclass
class CitationContentBlockLocation(Citation):
    type: Literal["content_block_location"] = "content_block_location"
    start_block_index: int = 0
    end_block_index: int = 0


@dataclass
class CitationWebSearchResultLocation:
    cited_text: str
    encrypted_index: str
    title: str
    url: str
    type: Literal["web_search_result_location"] = "web_search_result_location"


@dataclass
class CitationSearchResultLocation:
    cited_text: str
    search_result_index: int
    source: str
    start_block_index: int
    end_block_index: int
    title: str
    type: Literal["search_result_location"] = "search_result_location"


@dataclass
class ContainerUploadBlock(ContentBlock):
    file_id: str | None = None
    filename: str | None = None
    content: str | None = None
    media_type: str | None = None
    cache_control: Any | None = None


@dataclass
class MidConversationSystemBlock(ContentBlock):
    """System instructions that appear mid-conversation (Anthropic ``mid_conv_system``)."""

    content: list[ContentBlock]
    cache_control: Any | None = None


@dataclass
class SearchResultBlock(ContentBlock):
    """Anthropic ``search_result`` block; content stays parsed to keep citations."""

    source: str | None = None
    file_id: str | None = None
    title: str | None = None
    content: list[ContentBlock] | None = None
    metadata: dict[str, Any] | None = None
    citations: Any | None = None
    cache_control: Any | None = None


@dataclass
class ToolReferenceBlock(ContentBlock):
    tool_id: str
    tool_name: str | None = None
    tool_type: str | None = None
    cache_control: Any | None = None


@dataclass
class WebSearchToolResultBlock(ContentBlock):
    tool_use_id: str
    # Error object, list of ``web_search_result`` blocks, or a plain string. The
    # dict/list forms are kept verbatim so the official ``encrypted_content``
    # payload survives and can be echoed back on later turns.
    content: str | dict[str, Any] | list[ContentBlock] | list[dict[str, Any]]
    is_error: bool = False
    caller: Caller | None = None
    cache_control: Any | None = None


@dataclass
class WebFetchToolResultBlock(ContentBlock):
    """Result from web_fetch built-in tool; ``content`` is kept verbatim."""

    tool_use_id: str
    content: str | dict[str, Any] | list[ContentBlock]
    is_error: bool = False
    caller: Caller | None = None
    cache_control: Any | None = None


@dataclass
class WebSearchResultContentBlock(ContentBlock):
    """Individual web search result item, used within WebSearchToolResultBlock."""

    url: str
    title: str
    # Official Anthropic field name. ``encoded_content`` is accepted on parse for
    # back-compat, but only ``encrypted_content`` is emitted on the wire.
    encrypted_content: str
    page_age: str | None = None
    type: str = "web_search_result"


@dataclass
class CodeExecutionToolResultBlock(ToolResultBlock):
    caller: Caller | None = None


@dataclass
class BashCodeExecutionToolResultBlock(ToolResultBlock):
    caller: Caller | None = None


@dataclass
class TextEditorCodeExecutionToolResultBlock(ToolResultBlock):
    caller: Caller | None = None


@dataclass
class ToolSearchToolResultBlock(ToolResultBlock):
    caller: Caller | None = None
