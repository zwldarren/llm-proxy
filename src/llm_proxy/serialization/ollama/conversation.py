from typing import Any

import orjson

from llm_proxy.core.exceptions import ValidationError
from llm_proxy.core.utils import parse_data_uri
from llm_proxy.models import (
    ContentBlock,
    ConversationContext,
    CustomToolUseBlock,
    DocumentBlock,
    FileBlock,
    ImageBlock,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from llm_proxy.models.content_blocks.anthropic_builtin import (
    BashCodeExecutionToolResultBlock,
    CodeExecutionToolResultBlock,
    TextEditorCodeExecutionToolResultBlock,
    ToolSearchToolResultBlock,
    WebFetchToolResultBlock,
    WebSearchToolResultBlock,
)
from llm_proxy.observability.logger import get_logger
from llm_proxy.serialization._shared_conversion import try_convert_block
from llm_proxy.serialization._shared_degradation import (
    degrade_block_to_text,
    should_degrade_block,
)
from llm_proxy.serialization.content_parsers import (
    TOOL_MEDIA_IMAGE_LABEL,
    LiftedMediaPart,
    lift_tool_media,
    tool_message_text,
)
from llm_proxy.serialization.context import BuildContext
from llm_proxy.serialization.responses_toolkit.namespace import (
    flatten_history_tool_name,
)

logger = get_logger(__name__)


class OllamaConversationMixin:
    provider_name: str = "ollama"
    supported_content_blocks: frozenset[type[ContentBlock]] = frozenset(
        {
            TextBlock,
            ImageBlock,
            ToolUseBlock,
            CustomToolUseBlock,
            ToolResultBlock,
            ThinkingBlock,
            WebSearchToolResultBlock,
            WebFetchToolResultBlock,
            CodeExecutionToolResultBlock,
            BashCodeExecutionToolResultBlock,
            TextEditorCodeExecutionToolResultBlock,
            ToolSearchToolResultBlock,
        }
    )

    def _convert_conversation_to_ollama(
        self, conversation: ConversationContext, context: BuildContext | None = None
    ) -> list[dict[str, Any]]:
        prepared: list[dict[str, Any]] = []
        tool_id_to_name: dict[str, str] = {}
        policy = context.unsupported_block_policy if context else "drop"
        namespace_map = context.namespace_map if context else None

        for msg in conversation.messages:
            if msg.role == "assistant":
                for block in msg.content:
                    if (
                        isinstance(block, (ToolUseBlock, CustomToolUseBlock))
                        and block.id
                        and block.name
                    ):
                        # Flatten history call names so they match the flattened
                        # tool definitions sent upstream (models echo that name).
                        tool_id_to_name[block.id] = flatten_history_tool_name(
                            namespace_map, block.name
                        )

        pending_tool_images: list[str] = []

        def _flush_tool_images() -> None:
            if pending_tool_images:
                prepared.append(
                    {
                        "role": "user",
                        "content": TOOL_MEDIA_IMAGE_LABEL,
                        "images": list(pending_tool_images),
                    }
                )
                pending_tool_images.clear()

        for sys_msg in conversation.system_messages:
            text = sys_msg.text_content
            if text:
                role = "system" if sys_msg.role == "developer" else sys_msg.role
                prepared.append({"role": role, "content": text})

        for msg in conversation.messages:
            if msg.role == "system":
                _flush_tool_images()
                sys_text = msg.text_content
                wrapped = (
                    f"<system-prompt>\n{sys_text}\n</system-prompt>"
                    if sys_text
                    else "<system-prompt></system-prompt>"
                )
                prepared.append({"role": "user", "content": wrapped})
                continue
            # Ollama native chat only supports system/user/assistant/tool.
            role = "system" if msg.role == "developer" else msg.role
            if role != "tool":
                _flush_tool_images()
            out: dict[str, Any] = {"role": role}
            texts: list[str] = []
            images: list[str] = []
            tool_calls_out: list[dict[str, Any]] = []
            tool_result_msgs: list[dict[str, Any]] = []
            msg_tool_images: list[str] = []

            for block in msg.content:
                # Try lossless conversion before applying policy.
                converted = try_convert_block(block)
                if converted is not None:
                    block = converted

                if isinstance(block, TextBlock):
                    if block.text:
                        texts.append(block.text)
                elif isinstance(block, ImageBlock):
                    b64, fallback_text = self._extract_ollama_image(block)
                    if b64:
                        images.append(b64)
                    elif fallback_text:
                        texts.append(fallback_text)
                elif isinstance(block, FileBlock):
                    b64 = self._extract_ollama_image_from_file(block)
                    if b64:
                        images.append(b64)
                    else:
                        is_supported = (
                            self.supported_content_blocks
                            and type(block) in self.supported_content_blocks
                        )
                        if is_supported or should_degrade_block(
                            policy,
                            block,
                            self.provider_name,
                            supported_blocks=self.supported_content_blocks,
                        ):
                            degraded = degrade_block_to_text(block)
                            if degraded:
                                texts.append(degraded)
                elif isinstance(block, DocumentBlock):
                    # No document part here: plain-text content is extracted when
                    # available, otherwise the block degrades to a placeholder.
                    doc_text = self._extract_document_text(block)
                    if doc_text:
                        texts.append(doc_text)
                    else:
                        degraded = degrade_block_to_text(block)
                        if degraded:
                            texts.append(degraded)
                elif isinstance(block, ThinkingBlock):
                    if block.thinking:
                        out["thinking"] = block.thinking
                elif isinstance(block, (CustomToolUseBlock, ToolUseBlock)):
                    if isinstance(block, CustomToolUseBlock):
                        arguments = {"content": block.input}
                    else:
                        arguments = self._try_parse_tool_arguments(block.input)
                    tool_calls_out.append(
                        {
                            "function": {
                                "name": flatten_history_tool_name(namespace_map, block.name),
                                "arguments": arguments,
                            },
                        }
                    )
                elif isinstance(
                    block,
                    (
                        ToolResultBlock,
                        WebSearchToolResultBlock,
                        WebFetchToolResultBlock,
                        CodeExecutionToolResultBlock,
                        BashCodeExecutionToolResultBlock,
                        TextEditorCodeExecutionToolResultBlock,
                        ToolSearchToolResultBlock,
                    ),
                ):
                    tool_msg, tr_images = self._tool_result_to_ollama_tool_message(
                        block, tool_id_to_name, policy
                    )
                    tool_result_msgs.append(tool_msg)
                    msg_tool_images.extend(tr_images)
                else:
                    # Shared degradation for unhandled blocks. A block declared as
                    # supported but fallen through is degraded rather than dropped.
                    is_supported = (
                        self.supported_content_blocks
                        and type(block) in self.supported_content_blocks
                    )
                    if not is_supported and not should_degrade_block(
                        policy,
                        block,
                        self.provider_name,
                        supported_blocks=self.supported_content_blocks,
                    ):
                        continue
                    degraded = degrade_block_to_text(block)
                    if degraded:
                        texts.append(degraded)

            if (not texts and not images and not tool_calls_out) and "thinking" not in out:
                prepared.extend(tool_result_msgs)
                pending_tool_images.extend(msg_tool_images)
                continue

            if texts and images:
                out["content"] = " ".join(texts)
                out["images"] = images
            elif texts:
                out["content"] = " ".join(texts)
            elif images:
                out["content"] = ""
                out["images"] = images
            else:
                out["content"] = ""

            if tool_calls_out:
                out["tool_calls"] = tool_calls_out

            prepared.append(out)
            prepared.extend(tool_result_msgs)
            pending_tool_images.extend(msg_tool_images)

        _flush_tool_images()
        return prepared

    def _extract_ollama_image(self, block: ImageBlock) -> tuple[str | None, str | None]:
        """Extract raw base64 for Ollama, or fallback text when unrepresentable."""
        if block.source.type == "base64" and block.source.data:
            return block.source.data, None
        if block.source.type == "url" and block.source.data:
            base64_data = self._extract_base64_from_image_url(block.source.data)
            if base64_data:
                return base64_data, None
            logger.warning(
                "Failed to extract base64 from image URL for Ollama",
                extra={"url": block.source.data[:200]},
            )
            return None, f"[Image URL: {block.source.data}]"
        return None, degrade_block_to_text(block)

    def _extract_ollama_image_from_file(self, block: FileBlock) -> str | None:
        """Extract raw base64 when a FileBlock carries an inline image data URI."""
        if not block.file_data:
            return None
        parsed = parse_data_uri(block.file_data)
        if parsed is None:
            return None
        media_type, data = parsed
        if media_type and media_type.lower().startswith("image/"):
            return data
        return None

    def _tool_result_to_ollama_tool_message(
        self, block: Any, tool_id_to_name: dict[str, str], policy: str
    ) -> tuple[dict[str, Any], list[str]]:
        """Convert a tool result block to Ollama tool message + extracted base64 images."""
        content_raw = getattr(block, "content", "")
        extracted_images: list[str] = []
        if isinstance(content_raw, str):
            content_str = content_raw
        elif isinstance(content_raw, list):
            # Ollama tool messages carry a plain string, so multimodal tool
            # result images are returned separately for a follow-up user turn.
            leftovers, lifted = lift_tool_media(content_raw, self._ollama_tool_media_part)
            extracted_images = [lifted_part.part for lifted_part in lifted]
            content_str = tool_message_text(
                leftovers,
                policy=policy,
                provider_name=self.provider_name,
                supported_blocks=self.supported_content_blocks,
                degrade=self._ollama_tool_block_text,
                separator=" ",
            )
        else:
            content_str = str(content_raw) if content_raw is not None else ""

        tool_use_id = getattr(block, "tool_use_id", "")
        tool_name = getattr(block, "name", None) or tool_id_to_name.get(tool_use_id, "")
        tool_msg: dict[str, Any] = {
            "role": "tool",
            "content": content_str,
        }
        if tool_name:
            tool_msg["tool_name"] = tool_name
        return tool_msg, extracted_images

    def _ollama_tool_media_part(self, block: ContentBlock) -> LiftedMediaPart[str] | None:
        """The raw base64 Ollama's ``images`` array takes, or None when the block is not one."""
        if isinstance(block, ImageBlock):
            b64, _ = self._extract_ollama_image(block)
            return None if b64 is None else LiftedMediaPart(b64, True)
        if isinstance(block, FileBlock):
            b64 = self._extract_ollama_image_from_file(block)
            return None if b64 is None else LiftedMediaPart(b64, True)
        return None

    def _ollama_tool_block_text(self, block: ContentBlock) -> str:
        """Degrade a tool-output block, keeping Ollama's reason for an unusable image."""
        if isinstance(block, ImageBlock):
            _, fallback = self._extract_ollama_image(block)
            if fallback:
                return fallback
        return degrade_block_to_text(block)

    def _extract_document_text(self, block: DocumentBlock) -> str | None:
        """Extract plain-text content from a DocumentBlock.

        ``text``/``content`` sources and base64 ``text/*`` media decode to text;
        binary documents return ``None`` so the caller degrades them instead.
        """
        import base64

        source = block.source
        source_type = source.type
        data = source.data

        if source_type in ("text", "content"):
            if isinstance(data, str):
                return data if data else None
            if isinstance(data, list):
                parts: list[str] = []
                for chunk in data:
                    if isinstance(chunk, dict):
                        if chunk.get("type") == "text":
                            text = chunk.get("text", "")
                            if text:
                                parts.append(text)
                        else:
                            # A placeholder keeps the chunk from being lost.
                            parts.append(f"[{chunk.get('type', 'content')}]")
                    elif isinstance(chunk, str) and chunk:
                        parts.append(chunk)
                return " ".join(parts) if parts else None
            return str(data) if data else None

        if (
            source_type == "base64"
            and isinstance(source.media_type, str)
            and source.media_type.startswith("text/")
        ):
            if not isinstance(data, str) or not data:
                return None
            try:
                decoded = base64.b64decode(data).decode("utf-8", errors="replace")
            except Exception:
                logger.debug("Failed to decode base64 text document", exc_info=True)
                return None
            return decoded or None

        return None

    def _extract_base64_from_image_url(self, url: str) -> str | None:
        if not url:
            return None

        if url[:5].lower() == "data:":
            parsed = parse_data_uri(url)
            if not parsed:
                raise ValidationError("Malformed data URI for image")
            _, b64 = parsed
            import base64

            try:
                base64.b64decode(b64, validate=True)
            except Exception as exc:
                raise ValidationError("Invalid base64 image data in data URI") from exc
            return b64

        # HTTP(S) and file URLs are not inline base64 data.
        if url.startswith(("http://", "https://", "file://")):
            return None

        import base64

        try:
            base64.b64decode(url, validate=True)
            return url
        except Exception as exc:
            raise ValidationError("Invalid base64 image data") from exc

    def _try_parse_tool_arguments(self, raw_args: Any) -> dict[str, Any]:
        if isinstance(raw_args, dict):
            return raw_args

        if raw_args is None:
            return {}

        if isinstance(raw_args, (bytes, bytearray)):
            raw_args = raw_args.decode(errors="ignore")

        if isinstance(raw_args, str):
            if not raw_args.strip():
                return {}

            try:
                parsed = orjson.loads(raw_args)
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass

            import json

            try:
                decoder = json.JSONDecoder()
                obj, _ = decoder.raw_decode(raw_args)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                logger.debug(
                    "Failed to parse tool arguments",
                    exc_info=True,
                )

            return {}

        return {}
