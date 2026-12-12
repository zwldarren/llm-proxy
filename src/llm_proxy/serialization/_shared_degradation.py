from collections.abc import Callable
from typing import Any

from llm_proxy.core.exceptions import ProviderError
from llm_proxy.models import (
    AudioBlock,
    ContentBlock,
    CustomToolUseBlock,
    DocumentBlock,
    FileBlock,
    ImageBlock,
    RedactedThinkingBlock,
    RefusalBlock,
    ServerToolUseBlock,
    VideoBlock,
)
from llm_proxy.models.content_blocks.anthropic_builtin import (
    BashCodeExecutionToolResultBlock,
    CodeExecutionToolResultBlock,
    ContainerUploadBlock,
    SearchResultBlock,
    TextEditorCodeExecutionToolResultBlock,
    ToolReferenceBlock,
    ToolSearchToolResultBlock,
    WebFetchToolResultBlock,
    WebSearchResultContentBlock,
    WebSearchToolResultBlock,
)

_BLOCK_DEGRADERS: dict[type[ContentBlock], Callable[[Any], str | None]] = {}


def register_block_degrader[T: ContentBlock](
    block_type: type[T],
) -> Callable[[Callable[[T], str | None]], Callable[[T], str | None]]:
    """Register a text degradation function for a content block type.

    The decorated function maps a block instance to human-readable text;
    returning None or empty does NOT drop the block (see
    ``degrade_block_to_text``'s generic placeholder).
    """

    def decorator(
        func: Callable[[T], str | None],
    ) -> Callable[[T], str | None]:
        _BLOCK_DEGRADERS[block_type] = func  # type: ignore[arg-type]
        return func

    return decorator


def degrade_block_to_text(block: ContentBlock) -> str:
    """Convert an unsupported block to a text placeholder via the registry.

    Always non-empty: a block type with no registered degrader, or one whose
    degrader yields nothing, falls back to a generic ``[<TypeName> block]``
    marker, since the ``degrade`` policy never loses content silently.
    """
    func = _BLOCK_DEGRADERS.get(type(block))
    if func is not None:
        degraded = func(block)
        if degraded:
            return degraded
    return f"[{type(block).__name__} block]"


def should_degrade_block(
    policy: str,
    block: ContentBlock,
    provider_name: str,
    *,
    supported_blocks: frozenset[type[ContentBlock]] = frozenset(),
) -> bool:
    """Decide whether an unsupported content block should be degraded to text.

    Capability-based: block types in ``supported_blocks`` count as supported;
    everything else follows ``policy`` ('drop', 'degrade', or 'error').
    """
    if type(block) in supported_blocks:
        return False
    match policy:
        case "drop":
            return False
        case "degrade":
            return True
        case "error":
            block_type = type(block).__name__
            raise ProviderError(
                message=(
                    f"Provider '{provider_name}' does not support content block type "
                    f"'{block_type}'. Remove or replace these blocks, or set "
                    "unsupported_block_policy to 'drop' or 'degrade'."
                ),
                error_type="invalid_request_error",
                # The block the client sent is the fault, so the refusal is a 400;
                # ``ProviderError`` defaults to 500, which would hide the cause.
                status_code=400,
                provider_name=provider_name,
            )
        case _:
            return False


@register_block_degrader(ServerToolUseBlock)
def _degrade_server_tool_use(block: ServerToolUseBlock) -> str | None:
    return f"[Server tool use: {block.name}({block.input})]"


@register_block_degrader(RedactedThinkingBlock)
def _degrade_redacted_thinking(block: RedactedThinkingBlock) -> str | None:
    return "[Redacted thinking]"


@register_block_degrader(RefusalBlock)
def _degrade_refusal(block: RefusalBlock) -> str | None:
    return f"[Refusal: {block.refusal}]"


@register_block_degrader(CustomToolUseBlock)
def _degrade_custom_tool_use(block: CustomToolUseBlock) -> str | None:
    return f"[Custom tool use: {block.name}]"


@register_block_degrader(WebSearchToolResultBlock)
def _degrade_web_search_tool_result(
    block: WebSearchToolResultBlock,
) -> str | None:
    if isinstance(block.content, str):
        return f"[Web search: {block.content[:200]}]"
    return "[Web search result]"


@register_block_degrader(WebFetchToolResultBlock)
def _degrade_web_fetch_tool_result(
    block: WebFetchToolResultBlock,
) -> str | None:
    if isinstance(block.content, str):
        return f"[Web fetch: {block.content[:200]}]"
    return "[Web fetch result]"


@register_block_degrader(WebSearchResultContentBlock)
def _degrade_web_search_result_content(
    block: WebSearchResultContentBlock,
) -> str | None:
    title = block.title or ""
    return f"[Web search: {title}]" if title else "[Web search result]"


@register_block_degrader(CodeExecutionToolResultBlock)
def _degrade_code_execution_tool_result(
    block: CodeExecutionToolResultBlock,
) -> str | None:
    if isinstance(block.content, str):
        return f"[Code execution: {block.content[:200]}]"
    return "[Code execution result]"


@register_block_degrader(BashCodeExecutionToolResultBlock)
def _degrade_bash_code_execution_tool_result(
    block: BashCodeExecutionToolResultBlock,
) -> str | None:
    return "[Bash code execution result]"


@register_block_degrader(TextEditorCodeExecutionToolResultBlock)
def _degrade_text_editor_code_execution_tool_result(
    block: TextEditorCodeExecutionToolResultBlock,
) -> str | None:
    return "[Text editor code execution result]"


@register_block_degrader(ToolSearchToolResultBlock)
def _degrade_tool_search_tool_result(
    block: ToolSearchToolResultBlock,
) -> str | None:
    return "[Tool search result]"


@register_block_degrader(ToolReferenceBlock)
def _degrade_tool_reference(block: ToolReferenceBlock) -> str | None:
    name = block.tool_name or block.tool_id
    return f"[Tool reference: {name}]"


@register_block_degrader(ContainerUploadBlock)
def _degrade_container_upload(block: ContainerUploadBlock) -> str | None:
    name = block.filename or ""
    return f"[Container upload: {name}]" if name else "[Container upload]"


@register_block_degrader(SearchResultBlock)
def _degrade_search_result(block: SearchResultBlock) -> str | None:
    title = block.title or ""
    return f"[Search result: {title}]" if title else "[Search result]"


# Multimedia blocks get a text fallback so they are not silently dropped.
@register_block_degrader(ImageBlock)
def _degrade_image(block: ImageBlock) -> str | None:
    return f"[Image: {block.source.media_type or 'image'}]"


@register_block_degrader(AudioBlock)
def _degrade_audio(block: AudioBlock) -> str | None:
    return f"[Audio: {block.source.media_type or 'audio'}]"


@register_block_degrader(DocumentBlock)
def _degrade_document(block: DocumentBlock) -> str | None:
    title = block.title or ""
    return f"[Document: {title}]" if title else "[Document]"


@register_block_degrader(FileBlock)
def _degrade_file(block: FileBlock) -> str | None:
    filename = block.filename or block.file_url or block.file_id or ""
    return f"[File: {filename}]" if filename else "[File]"


@register_block_degrader(VideoBlock)
def _degrade_video(block: VideoBlock) -> str | None:
    return f"[Video: {block.source.media_type or 'video'}]"


_MEDIA_OUTPUT_LABELS: frozendict[type[ContentBlock], str] = frozendict(
    {ImageBlock: "Image", AudioBlock: "Audio", VideoBlock: "Video"}
)


def media_type_placeholder(label: str, media_type: str | None) -> str:
    """Text stand-in naming only the media type: ``[Audio: audio/wav]``."""
    return f"[{label}: {media_type or label.lower()}]"


def media_url_placeholder(label: str, url: str) -> str:
    """Text stand-in for one media URL; a data URI reports its media type instead."""
    if url[:5].lower() == "data:":
        return media_type_placeholder(label, url[5:].split(";", 1)[0])
    return f"[{label}: {url}]"


def image_url_from_part(part: dict[str, Any]) -> str | None:
    """The URL an ``image_url`` content part carries, or None when it carries none.

    Chat Completions nests it under ``{"url": ...}``; a streamed delta may flatten it
    to the bare string, so both spellings are accepted.
    """
    payload = part.get("image_url")
    url = payload.get("url") if isinstance(payload, dict) else payload
    return url if isinstance(url, str) and url else None


def media_output_placeholder(block: ImageBlock | AudioBlock | VideoBlock) -> str:
    """Client-facing stand-in for a media block the client wire cannot carry.

    Unlike the request-side degrader this keeps the URL or the reference, which the
    client can still resolve; the media type stands in when neither exists.
    """
    label = _MEDIA_OUTPUT_LABELS[type(block)]
    source = block.source
    if source.type == "url" and source.data:
        return media_url_placeholder(label, source.data)
    if source.type in ("file_id", "video_id") and source.data:
        return f"[{label}: {source.type}={source.data}]"
    return media_type_placeholder(label, source.media_type)


def document_output_placeholder(block: DocumentBlock) -> str:
    """Client-facing text stand-in for a document block: title, then media type."""
    title = f" '{block.title}'" if block.title else ""
    return f"[Document{title}: {block.source.media_type or 'unknown'}]"


def file_output_placeholder(block: FileBlock) -> str:
    """Client-facing text stand-in for a file block."""
    return f"[File: {block.filename or block.file_id or 'unknown'}]"


def media_payload_placeholder(
    block: ContentBlock,
    *,
    provider_name: str,
    policy: str | None,
    reason: str,
) -> str:
    """Placeholder text for a media payload the target wire cannot address.

    Raises a 400 ``ProviderError`` under ``error``; ``drop`` and ``degrade`` both keep
    the placeholder.
    """
    if policy == "error":
        raise ProviderError(
            message=(
                f"Provider '{provider_name}' cannot represent this "
                f"{type(block).__name__} payload on its wire ({reason}). "
                "Remove or replace the block, or set unsupported_block_policy to "
                "'drop' or 'degrade'."
            ),
            error_type="invalid_request_error",
            # ``ProviderError`` defaults to 500; a payload the wire cannot address is
            # the request's fault, so it must reach the client as a 400 (ADR-0071).
            status_code=400,
            provider_name=provider_name,
        )
    return degrade_block_to_text(block)
