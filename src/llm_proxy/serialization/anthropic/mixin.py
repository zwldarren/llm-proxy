"""Shared content parsing and formatting for the Anthropic wire format, used by
both ``AnthropicProtocolSerializer`` and ``AnthropicProviderSerializer``.
"""

import base64
import copy
from typing import TYPE_CHECKING, Any, ClassVar

import orjson

from llm_proxy.core.reasoning_credentials import tag_credential, untag_block_credential
from llm_proxy.core.utils import (
    as_http_url,
    image_media_type_from_name,
    normalize_media_type,
    parse_data_uri,
)
from llm_proxy.models import (
    AudioBlock,
    AudioSource,
    ContentBlock,
    CustomToolUseBlock,
    DocumentBlock,
    DocumentSource,
    FileBlock,
    ImageBlock,
    ImageSource,
    RawBlock,
    RedactedThinkingBlock,
    RefusalBlock,
    ServerToolUseBlock,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    VideoBlock,
)
from llm_proxy.models.content_blocks.anthropic_builtin import (
    BashCodeExecutionToolResultBlock,
    CacheControl,
    Caller,
    CodeExecutionToolResultBlock,
    ContainerUploadBlock,
    MidConversationSystemBlock,
    SearchResultBlock,
    TextEditorCodeExecutionToolResultBlock,
    ToolReferenceBlock,
    ToolSearchToolResultBlock,
    WebFetchToolResultBlock,
    WebSearchResultContentBlock,
    WebSearchToolResultBlock,
)
from llm_proxy.models.content_blocks.core import SignatureOrigin
from llm_proxy.models.finish_reasons import to_anthropic_stop_reason
from llm_proxy.serialization._shared_degradation import (
    degrade_block_to_text,
    media_payload_placeholder,
    should_degrade_block,
)
from llm_proxy.serialization.anthropic.citations import (
    to_anthropic_citation,
    url_citation_visible_text,
)
from llm_proxy.serialization.content_parsers import (
    parse_audio_block_anthropic,
    parse_audio_block_openai,
    parse_file_block_anthropic,
    parse_image_block_anthropic,
    parse_video_block_anthropic,
    parse_video_block_openai,
)
from llm_proxy.serialization.responses_toolkit.namespace import (
    flatten_history_tool_name,
)
from llm_proxy.serialization.tool_arguments import tool_arguments_object

if TYPE_CHECKING:
    from llm_proxy.serialization.context import BuildContext

#: Issuer name of a value this wire's vendor minted. A ``thinking.signature``
#: Anthropic issued needs no tag: untagged already reads as native here.
_ANTHROPIC_ISSUER = "anthropic"


# Server-side tool result blocks sharing the {tool_use_id, content} shape (plus
# ``caller`` on the web_search/web_fetch pair), kept lossless on parse so such
# histories survive the round-trip.
_SERVER_TOOL_RESULT_BLOCK_TYPES: frozendict[str, type] = frozendict(
    {
        "web_search_tool_result": WebSearchToolResultBlock,
        "web_fetch_tool_result": WebFetchToolResultBlock,
        "code_execution_tool_result": CodeExecutionToolResultBlock,
        "bash_code_execution_tool_result": BashCodeExecutionToolResultBlock,
        "text_editor_code_execution_tool_result": TextEditorCodeExecutionToolResultBlock,
        "tool_search_tool_result": ToolSearchToolResultBlock,
    }
)

#: Media types Anthropic accepts in an ``image`` block. Anything else (e.g. SVG)
#: has to degrade rather than be forwarded.
_ANTHROPIC_IMAGE_MEDIA_TYPES: frozenset[str] = frozenset(
    {"image/jpeg", "image/png", "image/gif", "image/webp"}
)

#: Non-canonical spellings clients emit (``image/jpg``, the old ``image/pjpeg``);
#: resolving them here keeps an otherwise-valid image from being rejected.
_ANTHROPIC_IMAGE_MEDIA_TYPE_ALIASES: frozendict[str, str] = frozendict(
    {
        "image/jpg": "image/jpeg",
        "image/pjpeg": "image/jpeg",
        "image/x-png": "image/png",
    }
)


def _normalize_image_media_type(media_type: str | None) -> str | None:
    """Lowercase/strip media-type parameters and resolve known aliases."""
    if not media_type:
        return None
    normalized = normalize_media_type(media_type)
    return _ANTHROPIC_IMAGE_MEDIA_TYPE_ALIASES.get(normalized, normalized)


#: Filename extension -> media type. Messages has no ``file`` block, so an
#: ``input_file`` carrying only a URL/file_id + filename is classified here to
#: pick ``image`` vs ``document`` and base64-PDF vs plain text.
_FILE_EXTENSION_MEDIA_TYPES: frozendict[str, str] = frozendict(
    {
        ".pdf": "application/pdf",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".gif": "image/gif",
        ".webp": "image/webp",
        # Plain-text documents (Anthropic documents ``.txt``/``.csv``/``.md`` as
        # ``text/plain``; other text formats are decoded the same way).
        ".txt": "text/plain",
        ".text": "text/plain",
        ".md": "text/plain",
        ".markdown": "text/plain",
        ".csv": "text/plain",
        ".tsv": "text/plain",
        ".json": "text/plain",
        ".jsonl": "text/plain",
        ".log": "text/plain",
        ".yaml": "text/plain",
        ".yml": "text/plain",
        ".xml": "text/plain",
        ".toml": "text/plain",
        ".ini": "text/plain",
        ".cfg": "text/plain",
        ".rst": "text/plain",
        ".tex": "text/plain",
    }
)


class AnthropicContentMixin:
    provider_name: str = "anthropic"

    #: Tag credentials with their issuer on format. True for the client-facing
    #: protocol serializer, whose values round-trip through the client; the
    #: provider serializer sets False because its body goes straight to the
    #: vendor, which verifies the exact bytes it minted (
    #: ``core.reasoning_admission`` already decided what may be replayed).
    tag_credentials_on_format: ClassVar[bool] = True

    def _bridged_signature(self, origin: SignatureOrigin | None, payload: str) -> str:
        """``payload`` tagged with ``origin`` unless this wire's vendor minted it.

        ADR-0072 has the proxy tag what it *bridges*. A value Anthropic issued
        needs no tag: untagged already reads as native to this wire, and tagging
        every signature would re-encode it on every thinking block the client
        stores for nothing. A value from another vendor must be tagged, or the
        next request cannot tell it from an Anthropic signature.
        """
        if not self.tag_credentials_on_format or origin in (None, _ANTHROPIC_ISSUER):
            return payload
        return tag_credential(origin, payload) or payload

    @staticmethod
    def _parse_cache_control(part: dict[str, Any]) -> CacheControl | None:
        """Extract CacheControl from a content part dict, if present."""
        raw = part.get("cache_control")
        if not raw:
            return None
        return CacheControl(
            type=raw.get("type", "ephemeral"),
            ttl=raw.get("ttl"),
        )

    @staticmethod
    def _validated_tool_input(part: dict[str, Any]) -> dict[str, Any]:
        """Anthropic requires ``tool_use.input`` to be a JSON object."""
        value = part.get("input", {})
        if value is None:
            return {}
        if not isinstance(value, dict):
            from llm_proxy.core.exceptions import ProviderError

            raise ProviderError(
                message=(
                    f"Anthropic tool_use '{part.get('name', '')}' has a non-object input "
                    f"({type(value).__name__}); expected a JSON object."
                ),
                error_type="api_error",
                status_code=502,
                provider_name="anthropic",
                original_error=part if isinstance(part, dict) else None,
            )
        return value

    def parse_content_blocks(self, content: Any) -> list[ContentBlock]:
        from llm_proxy.models import (
            DocumentBlock,
            DocumentSource,
            ServerToolUseBlock,
        )
        from llm_proxy.models.content_blocks.anthropic_builtin import (
            WebSearchResultContentBlock,
        )

        if content is None:
            return []

        if isinstance(content, str):
            return [TextBlock(text=content)]

        if isinstance(content, list):
            blocks: list[ContentBlock] = []
            for part in content:
                if isinstance(part, str):
                    blocks.append(TextBlock(text=part))
                elif isinstance(part, dict):
                    part_type = part.get("type", "text")

                    if part_type == "text":
                        text = part.get("text", "")
                        citations = part.get("citations")
                        cache_control = self._parse_cache_control(part)
                        blocks.append(
                            TextBlock(
                                text=text,
                                citations=citations,
                                cache_control=cache_control,
                            )
                        )
                        continue

                    block = parse_image_block_anthropic(part)
                    if block:
                        block.cache_control = self._parse_cache_control(part)
                        if (
                            isinstance(block, ImageBlock)
                            and part.get("transformations") is not None
                        ):
                            block.transformations = part["transformations"]
                        blocks.append(block)
                        continue

                    block = parse_audio_block_anthropic(part)
                    if block:
                        block.cache_control = self._parse_cache_control(part)
                        blocks.append(block)
                        continue

                    # ``video`` is not an Anthropic block (MiniMax's compatible
                    # endpoint declares one); parsing it keeps the video alive when
                    # the request is translated to a chat wire.
                    block = parse_video_block_anthropic(part)
                    if block:
                        block.cache_control = self._parse_cache_control(part)
                        blocks.append(block)
                        continue

                    # OpenAI-wire media blocks reach this endpoint when a client
                    # points another SDK at `/v1/messages`; parse them into the
                    # shared blocks instead of parking the part in a RawBlock (which
                    # is only replayable verbatim to an Anthropic upstream).
                    block = parse_video_block_openai(part)
                    if block:
                        block.cache_control = self._parse_cache_control(part)
                        blocks.append(block)
                        continue

                    block = parse_audio_block_openai(part)
                    if block:
                        block.cache_control = self._parse_cache_control(part)
                        blocks.append(block)
                        continue

                    block = parse_file_block_anthropic(part)
                    if block:
                        block.cache_control = self._parse_cache_control(part)
                        blocks.append(block)
                        continue

                    if part_type == "document":
                        source = part.get("source", {})
                        source_type = source.get("type", "base64")
                        doc_data = source.get("data", source.get("url", source.get("file_id", "")))
                        if source_type == "content":
                            doc_data = source.get("content", "")
                        elif source_type in ("file_id", "file"):
                            source_type = "file_id"
                            doc_data = source.get("file_id", "")
                        cache_control = self._parse_cache_control(part)
                        blocks.append(
                            DocumentBlock(
                                source=DocumentSource(
                                    type=source_type,
                                    data=doc_data,
                                    media_type=source.get("media_type"),
                                ),
                                title=part.get("title"),
                                citations=part.get("citations"),
                                context=part.get("context"),
                                cache_control=cache_control,
                            )
                        )
                        continue

                    if part_type == "tool_use":
                        cache_control = self._parse_cache_control(part)
                        extra: dict[str, Any] = {}
                        if part.get("caller") is not None:
                            extra["caller"] = part["caller"]
                        if part.get("toolset_name"):
                            extra["toolset_name"] = part["toolset_name"]
                        blocks.append(
                            ToolUseBlock(
                                id=part.get("id", ""),
                                name=part.get("name", ""),
                                input=self._validated_tool_input(part),
                                cache_control=cache_control,
                                extra=extra,
                            )
                        )
                        continue

                    if part_type == "server_tool_use":
                        cache_control = self._parse_cache_control(part)
                        server_extra: dict[str, Any] = {}
                        if part.get("caller") is not None:
                            server_extra["caller"] = part["caller"]
                        blocks.append(
                            ServerToolUseBlock(
                                id=part.get("id", ""),
                                name=part.get("name", ""),
                                input=self._validated_tool_input(part),
                                cache_control=cache_control,
                                extra=server_extra,
                            )
                        )
                        continue

                    if part_type == "tool_result":
                        result_content = part.get("content", "")
                        if isinstance(result_content, list):
                            result_content = self.parse_content_blocks(result_content)
                        cache_control = self._parse_cache_control(part)
                        blocks.append(
                            ToolResultBlock(
                                tool_use_id=part.get("tool_use_id", ""),
                                content=result_content,
                                is_error=part.get("is_error", False),
                                status=part.get("status"),
                                toolset_name=part.get("toolset_name"),
                                cache_control=cache_control,
                            )
                        )
                        continue

                    if part_type in _SERVER_TOOL_RESULT_BLOCK_TYPES:
                        blocks.append(self._parse_server_tool_result_block(part, part_type))
                        continue

                    if part_type == "thinking":
                        cache_control = self._parse_cache_control(part)
                        thinking_block = ThinkingBlock(
                            thinking=part.get("thinking", ""),
                            signature=part.get("signature"),
                            cache_control=cache_control,
                        )
                        untag_block_credential(thinking_block)
                        blocks.append(thinking_block)
                        continue

                    if part_type == "redacted_thinking":
                        cache_control = self._parse_cache_control(part)
                        redacted_block = RedactedThinkingBlock(
                            data=part.get("data", ""),
                            cache_control=cache_control,
                        )
                        untag_block_credential(redacted_block)
                        blocks.append(redacted_block)
                        continue

                    if part_type == "search_result":
                        from llm_proxy.models.content_blocks.anthropic_builtin import (
                            SearchResultBlock,
                        )

                        cache_control = self._parse_cache_control(part)
                        content_blocks = self.parse_content_blocks(part.get("content", []))
                        blocks.append(
                            SearchResultBlock(
                                source=part.get("source", ""),
                                title=part.get("title", ""),
                                content=content_blocks,
                                metadata=part.get("metadata"),
                                citations=part.get("citations"),
                                cache_control=cache_control,
                            )
                        )
                        continue

                    if part_type == "container_upload":
                        from llm_proxy.models.content_blocks.anthropic_builtin import (
                            ContainerUploadBlock,
                        )

                        blocks.append(
                            ContainerUploadBlock(
                                file_id=part.get("file_id"),
                                filename=part.get("filename"),
                                content=part.get("content"),
                                media_type=part.get("media_type"),
                                cache_control=self._parse_cache_control(part),
                            )
                        )
                        continue

                    if part_type == "tool_reference":
                        from llm_proxy.models.content_blocks.anthropic_builtin import (
                            ToolReferenceBlock,
                        )

                        blocks.append(
                            ToolReferenceBlock(
                                tool_id=part.get("tool_id", ""),
                                tool_name=part.get("tool_name"),
                                tool_type=part.get("tool_type"),
                                cache_control=self._parse_cache_control(part),
                            )
                        )
                        continue

                    if part_type == "web_search_result":
                        # The official field is ``encrypted_content``;
                        # ``encoded_content`` is the legacy internal spelling.
                        blocks.append(
                            WebSearchResultContentBlock(
                                url=part.get("url", ""),
                                title=part.get("title", ""),
                                encrypted_content=part.get(
                                    "encrypted_content", part.get("encoded_content", "")
                                ),
                                page_age=part.get("page_age"),
                            )
                        )
                        continue

                    if part_type == "mid_conv_system":
                        content_blocks = self.parse_content_blocks(part.get("content", []))
                        cache_control = self._parse_cache_control(part)
                        blocks.append(
                            MidConversationSystemBlock(
                                content=content_blocks,
                                cache_control=cache_control,
                            )
                        )
                        continue

                    # Unknown blocks pass through raw so future server-side blocks
                    # survive the round-trip: Anthropic replays them verbatim, other
                    # providers degrade them via the unsupported-block policy.
                    blocks.append(RawBlock(provider_type=f"anthropic:{part_type}", data=part))
            return blocks

        return [TextBlock(text=str(content))]

    def _parse_server_tool_result_block(self, part: dict[str, Any], part_type: str):
        """Parse a server-side tool result block (web_search, web_fetch, code exec...).

        ``is_error`` is internal only and never re-emitted; ``caller`` exists on
        web_search/web_fetch results alone.
        """
        result_content = part.get("content", "")
        if isinstance(result_content, list):
            result_content = self.parse_content_blocks(result_content)
        cls = _SERVER_TOOL_RESULT_BLOCK_TYPES[part_type]
        kwargs: dict[str, Any] = {
            "tool_use_id": part.get("tool_use_id", ""),
            "content": result_content,
            "is_error": part.get("is_error", False),
            "cache_control": self._parse_cache_control(part),
        }
        if part_type in ("web_search_tool_result", "web_fetch_tool_result"):
            caller = None
            if part.get("caller"):
                c = part["caller"]
                caller = Caller(type=c.get("type", "direct"), tool_id=c.get("tool_id"))
            kwargs["caller"] = caller
        return cls(**kwargs)

    def format_content_blocks(
        self,
        blocks: list[ContentBlock],
        context: BuildContext | None = None,
    ) -> Any:
        result: list[dict[str, Any]] = []
        for block in blocks:
            formatted = self._format_content_block(block, context=context)
            if formatted is not None:
                result.append(formatted)
        return self._finalize_content_blocks(result)

    def _format_content_block(
        self, block: ContentBlock, context: BuildContext | None
    ) -> dict[str, Any] | None:
        if isinstance(block, TextBlock):
            return self._format_text_block(block)
        if isinstance(block, ToolUseBlock):
            return self._format_tool_use_block(block, context=context)
        if isinstance(block, ServerToolUseBlock):
            return self._format_server_tool_use_block(block, context=context)
        if isinstance(block, CustomToolUseBlock):
            return self._format_custom_tool_use_block(block, context=context)
        if isinstance(block, ThinkingBlock):
            return self._format_thinking_block(block)
        if isinstance(block, RedactedThinkingBlock):
            return self._format_redacted_thinking_block(block)
        if isinstance(block, RefusalBlock):
            # No ``refusal`` content block exists here (refusal is a
            # ``stop_reason``/``stop_details``), so the text rides a text block.
            return self._format_refusal_block(block)
        if isinstance(block, ImageBlock):
            return self._format_image_block(block, context=context)
        if isinstance(block, DocumentBlock):
            return self._format_document_block(block, context=context)
        if isinstance(block, AudioBlock):
            return self._format_audio_block(block, context=context)
        if isinstance(block, VideoBlock):
            # The ``video`` block exists only on MiniMax's compatible wire: a
            # dialect declaring video support gets it, every other upstream falls
            # back to the unsupported-block policy instead of a 400.
            if self._supports_video_block(context):
                return self._format_video_block(block)
            return self._format_unsupported_block(block, context=context)
        if isinstance(block, FileBlock):
            return self._format_file_block(block, context=context)
        if isinstance(block, SearchResultBlock):
            return self._format_search_result_block(block, context=context)
        if isinstance(block, ContainerUploadBlock):
            return self._format_container_upload_block(block)
        if isinstance(block, ToolReferenceBlock):
            return self._format_tool_reference_block(block)
        if isinstance(block, MidConversationSystemBlock):
            return self._format_mid_conv_system_block(block, context=context)
        if isinstance(block, WebSearchToolResultBlock):
            return self._format_tool_result_block("web_search_tool_result", block, context=context)
        if isinstance(block, WebFetchToolResultBlock):
            return self._format_tool_result_block("web_fetch_tool_result", block, context=context)
        if isinstance(block, WebSearchResultContentBlock):
            return self._format_web_search_result_block(block)
        if isinstance(block, CodeExecutionToolResultBlock):
            return self._format_tool_result_block(
                "code_execution_tool_result", block, context=context
            )
        if isinstance(block, BashCodeExecutionToolResultBlock):
            return self._format_tool_result_block(
                "bash_code_execution_tool_result", block, context=context
            )
        if isinstance(block, TextEditorCodeExecutionToolResultBlock):
            return self._format_tool_result_block(
                "text_editor_code_execution_tool_result", block, context=context
            )
        if isinstance(block, ToolSearchToolResultBlock):
            return self._format_tool_result_block("tool_search_tool_result", block, context=context)
        if isinstance(block, ToolResultBlock):
            return self._format_tool_result(block, context=context)
        if isinstance(block, RawBlock):
            return self._format_raw_block(block)
        return self._format_unsupported_block(block, context=context)

    def _format_text_block(self, block: TextBlock) -> dict[str, Any]:
        text = block.text
        links: list[str] = []
        for citation in block.citations or []:
            link = url_citation_visible_text(citation)
            if link is not None:
                links.append(link)
        if links:
            text = f"{text} {' '.join(links)}".strip()
        text_block: dict[str, Any] = {"type": "text", "text": text}
        if block.citations:
            citations = self._format_citations(block.citations, block.text)
            if citations:
                text_block["citations"] = citations
        if block.cache_control:
            text_block["cache_control"] = self._format_cache_control(block.cache_control)
        return text_block

    def _format_tool_use_block(
        self, block: ToolUseBlock, context: BuildContext | None
    ) -> dict[str, Any]:
        tool_block: dict[str, Any] = {
            "type": "tool_use",
            "id": block.id,
            "name": flatten_history_tool_name(
                context.namespace_map if context else None, block.name
            ),
            "input": tool_arguments_object(block, "anthropic"),
        }
        if block.extra.get("caller") is not None:
            tool_block["caller"] = block.extra["caller"]
        if block.extra.get("toolset_name"):
            tool_block["toolset_name"] = block.extra["toolset_name"]
        if block.cache_control:
            tool_block["cache_control"] = self._format_cache_control(block.cache_control)
        return tool_block

    def _format_server_tool_use_block(
        self, block: ServerToolUseBlock, context: BuildContext | None
    ) -> dict[str, Any]:
        server_tool_block: dict[str, Any] = {
            "type": "server_tool_use",
            "id": block.id,
            "name": block.name,
            "input": tool_arguments_object(block, "anthropic"),
        }
        if block.extra.get("caller") is not None:
            server_tool_block["caller"] = block.extra["caller"]
        if block.cache_control:
            server_tool_block["cache_control"] = self._format_cache_control(block.cache_control)
        return server_tool_block

    def _format_custom_tool_use_block(
        self, block: CustomToolUseBlock, context: BuildContext | None
    ) -> dict[str, Any]:
        # The bridged custom-tool schema declares one required string property
        # ``input``; the raw string always wraps under it regardless of whether
        # it happens to parse as JSON.
        custom_tool_block: dict[str, Any] = {
            "type": "tool_use",
            "id": block.id,
            "name": flatten_history_tool_name(
                context.namespace_map if context else None, block.name
            ),
            "input": {"input": block.input},
        }
        return custom_tool_block

    def _format_thinking_block(self, block: ThinkingBlock) -> dict[str, Any] | None:
        """Format a ThinkingBlock, or ``None`` when it carries nothing at all.

        An empty ``thinking`` with a signature is kept, since the signature is what
        Anthropic verifies on replay. On the client-facing emit
        (``tag_credentials_on_format``) a payload this client's vendor did not
        mint stays on the block tagged with its issuer
        (``core.reasoning_credentials``), so the next request can withhold it
        from an Anthropic target instead of guessing what the blob was.
        """
        signature = block.signature or block.encrypted_content
        # A thinking block without a verifiable credential cannot be replayed by
        # Claude; emitting it with a missing/empty signature produces a shape the
        # Messages API rejects, so omit it instead of impersonating real thought.
        if not signature:
            return None
        thinking_block: dict[str, Any] = {
            "type": "thinking",
            "thinking": block.thinking,
            "signature": self._bridged_signature(block.signature_origin, signature),
        }
        return thinking_block

    def _format_redacted_thinking_block(self, block: RedactedThinkingBlock) -> dict[str, Any]:
        return {
            "type": "redacted_thinking",
            "data": self._bridged_signature(block.signature_origin, block.data),
        }

    def _format_refusal_block(self, block: RefusalBlock) -> dict[str, Any]:
        """Format a RefusalBlock as a text block: Anthropic has no refusal block."""
        return {"type": "text", "text": block.refusal}

    @staticmethod
    def _format_file_source(
        source: ImageSource | AudioSource | DocumentSource,
    ) -> dict[str, Any] | None:
        """Map a base64/url/file_id source to the wire format, or ``None`` for
        source types callers handle specially (document ``text``/``content``).
        """
        if source.type == "base64":
            return {
                "type": "base64",
                "media_type": source.media_type,
                "data": source.data,
            }
        if source.type == "url":
            return {"type": "url", "url": source.data}
        if source.type == "file_id":
            return {"type": "file", "file_id": source.data}
        return None

    def _format_image_block(
        self, block: ImageBlock, context: BuildContext | None = None
    ) -> dict[str, Any]:
        """Format an ImageBlock onto an ``image`` block.

        An unrepresentable payload (unsupported media type, empty URL/file_id,
        unknown source) follows ``unsupported_block_policy``: forwarding it makes
        the upstream reject the whole request.
        """
        source = block.source
        source_dict: dict[str, Any]
        if source.type == "base64":
            media_type = _normalize_image_media_type(source.media_type)
            if media_type not in _ANTHROPIC_IMAGE_MEDIA_TYPES:
                return self._unsupported_media_fallback(
                    block, context, "Messages has no image block for this media type"
                )
            source_dict = {
                "type": "base64",
                "media_type": media_type,
                "data": source.data,
            }
        elif source.type in ("url", "file_id") and source.data:
            formatted_source = self._format_file_source(source)
            if formatted_source is None:
                return self._unsupported_media_fallback(
                    block, context, "the image source type is unrepresentable"
                )
            source_dict = formatted_source
        else:
            return self._unsupported_media_fallback(
                block, context, "the image source type is unrepresentable"
            )
        image_block: dict[str, Any] = {"type": "image", "source": source_dict}
        if block.transformations:
            image_block["transformations"] = block.transformations
        if block.cache_control:
            image_block["cache_control"] = self._format_cache_control(block.cache_control)
        return image_block

    def _unsupported_media_fallback(
        self,
        block: ContentBlock,
        context: BuildContext | None,
        reason: str,
    ) -> dict[str, Any]:
        """Apply ``unsupported_block_policy`` to an unrepresentable payload.

        Unlike ``_format_unsupported_block``, which keys off the block *type*, this
        handles a supported type whose payload cannot be represented (an SVG, an
        empty URL). ``drop`` and ``degrade`` both keep the placeholder (ADR-0071);
        ``error`` fails the request instead of silently rewriting it.
        """
        policy = context.unsupported_block_policy if context else "drop"
        placeholder = media_payload_placeholder(
            block, provider_name=self.provider_name, policy=policy, reason=reason
        )
        return {"type": "text", "text": placeholder}

    def _format_document_block(
        self, block: DocumentBlock, context: BuildContext | None = None
    ) -> dict[str, Any]:
        (
            """Format a DocumentBlock, following ``unsupported_block_policy`` when its
        source type is unrepresentable.

        Always returns a block: ``drop``/``degrade`` keep the placeholder text and
        ``error`` raises.
        """
            ""
        )
        source = block.source
        source_dict = self._format_file_source(source)
        if source_dict is not None:
            doc_block: dict[str, Any] = {"type": "document", "source": source_dict}
        elif source.type == "text":
            doc_block = {
                "type": "document",
                "source": {
                    "type": "text",
                    "media_type": source.media_type or "text/plain",
                    "data": source.data,
                },
            }
        elif source.type == "content":
            doc_block = {
                "type": "document",
                "source": {
                    "type": "content",
                    "content": source.data,
                },
            }
            if source.media_type:
                doc_block["source"]["media_type"] = source.media_type
        else:
            return self._unsupported_media_fallback(
                block, context, "the document source type is unrepresentable"
            )
        if block.title:
            doc_block["title"] = block.title
        if block.citations:
            doc_block["citations"] = block.citations
        if block.context:
            doc_block["context"] = block.context
        if block.cache_control:
            doc_block["cache_control"] = self._format_cache_control(block.cache_control)
        return doc_block

    def _format_audio_block(
        self, block: AudioBlock, context: BuildContext | None = None
    ) -> dict[str, Any]:
        """Degrade an AudioBlock to a text placeholder, or fail under ``error``.

        Messages has no audio block, so ``{"type": "audio"}`` is rejected. The block
        type is supported but the payload is not, so the policy applies here rather
        than in ``_format_unsupported_block``.
        """
        return self._unsupported_media_fallback(
            block, context, "Anthropic Messages has no audio content block"
        )

    def _supports_video_block(self, context: BuildContext | None) -> bool:
        """Whether the target wire carries a ``video`` block, as the dialect
        declares through ``supported_content_blocks`` (MiniMax only).
        """
        if context is None:
            return False
        return VideoBlock in context.supported_content_blocks

    def _format_video_block(self, block: VideoBlock) -> dict[str, Any]:
        """Format a VideoBlock to the ``video`` content block.

        MiniMax's compatible endpoint declares ``{"type": "video", "source":
        {...}}`` with a ``url`` or ``base64`` source, and the source-level knobs
        (``fps``, ``max_long_side_pixel``) replay from ``VideoBlock.extra``. A
        ``file_id`` source resolves nowhere, so it degrades to text.
        """
        source = block.source
        if source.type == "url":
            source_dict: dict[str, Any] = {"type": "url", "url": source.data}
        elif source.type == "base64":
            source_dict = {
                "type": "base64",
                "media_type": source.media_type or "video/mp4",
                "data": source.data,
            }
        else:
            return {"type": "text", "text": degrade_block_to_text(block)}

        source_dict.update(block.extra)
        video_block: dict[str, Any] = {"type": "video", "source": source_dict}
        if block.cache_control:
            video_block["cache_control"] = self._format_cache_control(block.cache_control)
        return video_block

    @staticmethod
    def _media_type_from_filename(filename: str | None) -> str | None:
        """Best-effort media type for a file, inferred from its extension."""
        if not filename or "." not in filename:
            return None
        extension = filename.rsplit(".", 1)[-1].split("?", 1)[0].lower()
        return _FILE_EXTENSION_MEDIA_TYPES.get(f".{extension}")

    @staticmethod
    def _document_title(filename: str | None) -> dict[str, Any]:
        """Carry a filename as the document ``title`` (Anthropic caps it at 500 chars)."""
        if filename and len(filename) <= 500:
            return {"title": filename}
        return {}

    @staticmethod
    def _decode_text_payload(payload: str) -> str | None:
        """Decode a base64 text payload; None when it is not valid base64."""
        try:
            raw = base64.b64decode(payload + "=" * (-len(payload) % 4), validate=True)
        except ValueError:
            return None
        return raw.decode("utf-8", errors="replace")

    def _file_uri_block(self, uri: str, filename: str | None) -> dict[str, Any]:
        """Build a URL-sourced ``image`` or ``document`` block for a file URI."""
        media_type = (
            self._media_type_from_filename(filename)
            or image_media_type_from_name(filename)
            or image_media_type_from_name(uri)
        )
        if media_type in _ANTHROPIC_IMAGE_MEDIA_TYPES:
            return {"type": "image", "source": {"type": "url", "url": uri}}
        return {
            "type": "document",
            "source": {"type": "url", "url": uri},
            **self._document_title(filename),
        }

    def _file_block_to_media_block(self, block: FileBlock) -> dict[str, Any] | None:
        """Map a Responses ``input_file`` onto a valid block.

        Files become ``document`` blocks (base64 PDF, plain text, URL or
        ``file_id``) or ``image`` blocks. ``None`` marks a payload Anthropic
        cannot represent (``.docx``/``.xlsx``), for the caller's policy.
        """
        filename = block.filename
        if block.file_data:
            # Chat Completions callers may carry a URL in ``file_data`` (the
            # field predates ``file_url``); treat it as one.
            if as_http_url(block.file_data):
                return self._file_uri_block(block.file_data, filename)
            parsed = parse_data_uri(block.file_data)
            if parsed is None and block.file_data[:5].lower() == "data:":
                # Malformed data URI (no base64 payload): let the block policy
                # handle it rather than forwarding the URI as base64 bytes.
                return None
            payload = parsed[1] if parsed else block.file_data
            media_type = (parsed[0] if parsed else None) or self._media_type_from_filename(filename)
            media_type = _normalize_image_media_type(media_type)
            if not media_type:
                return None
            if media_type in _ANTHROPIC_IMAGE_MEDIA_TYPES:
                return {
                    "type": "image",
                    "source": {"type": "base64", "media_type": media_type, "data": payload},
                }
            if media_type == "application/pdf":
                return {
                    "type": "document",
                    "source": {
                        "type": "base64",
                        "media_type": "application/pdf",
                        "data": payload,
                    },
                    **self._document_title(filename),
                }
            if media_type.startswith("text/"):
                # Anthropic's ``text`` source carries the raw text, not base64.
                text = self._decode_text_payload(payload)
                if text is None:
                    return None
                return {
                    "type": "document",
                    "source": {"type": "text", "media_type": "text/plain", "data": text},
                    **self._document_title(filename),
                }
            return None
        if block.file_url:
            return self._file_uri_block(block.file_url, filename)
        if block.file_id:
            if self._media_type_from_filename(filename) in _ANTHROPIC_IMAGE_MEDIA_TYPES:
                return {"type": "image", "source": {"type": "file", "file_id": block.file_id}}
            return {
                "type": "document",
                "source": {"type": "file", "file_id": block.file_id},
                **self._document_title(filename),
            }
        return None

    def _format_file_block(
        self, block: FileBlock, context: BuildContext | None = None
    ) -> dict[str, Any] | None:
        """Format a FileBlock onto the ``document``/``image`` block that carries it.

        Messages has no ``file`` block; an unrepresentable file follows
        ``unsupported_block_policy`` (drop/degrade/error).
        """
        formatted = self._file_block_to_media_block(block)
        if formatted is None:
            return self._format_unsupported_block(block, context)
        if block.cache_control:
            formatted["cache_control"] = self._format_cache_control(block.cache_control)
        return formatted

    def _format_search_result_block(
        self, block: SearchResultBlock, context: BuildContext | None
    ) -> dict[str, Any]:
        search_block: dict[str, Any] = {"type": "search_result"}
        if block.source:
            search_block["source"] = block.source
        if block.file_id:
            search_block["file_id"] = block.file_id
        if block.title:
            search_block["title"] = block.title
        if block.citations:
            search_block["citations"] = block.citations
        if block.content:
            search_block["content"] = self.format_content_blocks(block.content, context=context)
        if block.metadata:
            search_block["metadata"] = block.metadata
        if block.cache_control:
            search_block["cache_control"] = self._format_cache_control(block.cache_control)
        return search_block

    def _format_container_upload_block(self, block: ContainerUploadBlock) -> dict[str, Any]:
        container_block: dict[str, Any] = {"type": "container_upload"}
        if block.file_id:
            container_block["file_id"] = block.file_id
        if block.cache_control:
            container_block["cache_control"] = self._format_cache_control(block.cache_control)
        if block.filename:
            container_block["filename"] = block.filename
        if block.content:
            container_block["content"] = block.content
        if block.media_type:
            container_block["media_type"] = block.media_type
        return container_block

    def _format_tool_reference_block(self, block: ToolReferenceBlock) -> dict[str, Any]:
        """Format a ToolReferenceBlock: only ``tool_name`` and ``cache_control``
        are part of the schema, never ``tool_id``/``tool_type``.
        """
        ref_block: dict[str, Any] = {"type": "tool_reference"}
        if block.tool_name:
            ref_block["tool_name"] = block.tool_name
        if block.cache_control:
            ref_block["cache_control"] = self._format_cache_control(block.cache_control)
        return ref_block

    def _format_mid_conv_system_block(
        self, block: MidConversationSystemBlock, context: BuildContext | None
    ) -> dict[str, Any]:
        sys_block: dict[str, Any] = {
            "type": "mid_conv_system",
            "content": self.format_content_blocks(block.content, context=context),
        }
        if block.cache_control:
            sys_block["cache_control"] = self._format_cache_control(block.cache_control)
        return sys_block

    def _format_web_search_result_block(self, block: WebSearchResultContentBlock) -> dict[str, Any]:
        ws_block: dict[str, Any] = {
            "type": "web_search_result",
            "url": block.url,
            "title": block.title,
            "encrypted_content": block.encrypted_content,
        }
        if block.page_age:
            ws_block["page_age"] = block.page_age
        return ws_block

    def _format_tool_result(
        self, block: ToolResultBlock, context: BuildContext | None
    ) -> dict[str, Any]:
        content = block.content
        if isinstance(content, list):
            content = self.format_content_blocks(content, context=context) if content else ""
        tr_block: dict[str, Any] = {
            "type": "tool_result",
            "tool_use_id": block.tool_use_id,
            "content": content,
        }
        if block.status is not None:
            tr_block["status"] = block.status
        elif block.is_error:
            tr_block["is_error"] = True
        if block.toolset_name:
            tr_block["toolset_name"] = block.toolset_name
        if block.cache_control:
            tr_block["cache_control"] = self._format_cache_control(block.cache_control)
        return tr_block

    def _format_raw_block(self, block: RawBlock) -> dict[str, Any]:
        """Pass an Anthropic RawBlock through; anything foreign becomes text."""
        if block.provider_type.startswith("anthropic:"):
            return copy.deepcopy(block.data)
        # Degrade foreign RawBlock to text placeholder
        return {"type": "text", "text": f"[Raw block: {block.provider_type}]"}

    def _format_unsupported_block(
        self, block: ContentBlock, context: BuildContext | None
    ) -> dict[str, Any] | None:
        """Apply the unsupported-block policy, or None to drop the block."""
        policy = context.unsupported_block_policy if context else "drop"
        supported = context.supported_content_blocks if context else frozenset()
        if not should_degrade_block(policy, block, self.provider_name, supported_blocks=supported):
            return None
        degraded = degrade_block_to_text(block)
        if degraded is not None:
            return {"type": "text", "text": degraded}
        return None

    def _finalize_content_blocks(self, result: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Drop invalid empty text blocks without fabricating a placeholder.

        Messages text blocks require length >= 1; pre-warm responses and empty
        server-tool result arrays legitimately carry zero blocks and must stay
        empty rather than gaining an invalid empty text block.
        """
        return [
            r
            for r in result
            if not (isinstance(r, dict) and r.get("type") == "text" and r.get("text") == "")
        ]

    def _format_citations(self, citations: list, text: str = "") -> list[dict[str, Any]]:
        formatted = []
        for c in citations:
            if isinstance(c, dict):
                converted = to_anthropic_citation(c, text)
                if converted is not None:
                    formatted.append(converted)
                continue
            cit: dict[str, Any] = {"type": getattr(c, "type", "char_location")}
            for attr in [
                "cited_text",
                "document_index",
                "document_title",
                "start_char_index",
                "end_char_index",
                "start_page_number",
                "end_page_number",
                "start_block_index",
                "end_block_index",
                "encrypted_index",
                "title",
                "url",
                "search_result_index",
                "source",
            ]:
                if hasattr(c, attr):
                    val = getattr(c, attr)
                    if val is not None:
                        cit[attr] = val
            formatted.append(cit)
        return formatted

    def _format_cache_control(self, cache_control) -> dict[str, Any]:
        cc: dict[str, Any] = {"type": cache_control.type}
        if cache_control.ttl is not None:
            cc["ttl"] = cache_control.ttl
        return cc

    def _format_tool_result_block(
        self, block_type: str, block, context: BuildContext | None = None
    ) -> dict[str, Any]:
        if isinstance(block.content, list):
            if not block.content:
                content = []
            elif isinstance(block.content[0], dict):
                content = copy.deepcopy(block.content)
            else:
                content = self.format_content_blocks(block.content, context=context)
        elif isinstance(block.content, dict):
            # A dict is an official server-tool result object (e.g.
            # ``web_fetch_result`` or ``web_search_tool_result_error``); it is
            # forwarded verbatim rather than stringified into a Python repr.
            content = block.content
        elif isinstance(block.content, str):
            content = block.content
            if block_type == "web_search_tool_result" and block.content.lstrip().startswith("{"):
                try:
                    parsed = orjson.loads(block.content)
                    if (
                        isinstance(parsed, dict)
                        and parsed.get("type") == "web_search_tool_result_error"
                    ):
                        content = parsed
                except orjson.JSONDecodeError:
                    pass
        else:
            content = str(block.content)

        result: dict[str, Any] = {
            "type": block_type,
            "tool_use_id": block.tool_use_id,
            "content": content,
        }
        # ``caller`` is official on web_search/web_fetch results only;
        # ``is_error``/``toolset_name`` are not part of any server tool
        # result block shape and are never emitted.
        if block_type in ("web_search_tool_result", "web_fetch_tool_result") and getattr(
            block, "caller", None
        ):
            caller_dict: dict[str, Any] = {"type": block.caller.type}
            if block.caller.tool_id:
                caller_dict["tool_id"] = block.caller.tool_id
            result["caller"] = caller_dict
        if getattr(block, "cache_control", None):
            result["cache_control"] = self._format_cache_control(block.cache_control)
        return result

    def _map_finish_reason(self, finish_reason: str) -> str:
        """Map an internal finish reason to an official ``stop_reason``.

        Unknown upstream values (OpenRouter ``eos``, ``function_call``, ``error``)
        collapse to ``end_turn`` rather than reach clients as an illegal member.
        """
        return to_anthropic_stop_reason(finish_reason)
