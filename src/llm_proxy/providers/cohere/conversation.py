"""Cohere v2 chat: ``InternalRequest`` conversation -> ``messages`` wire array.

``POST /v2/chat`` takes one chronological ``messages`` list with four roles —
``system``, ``user``, ``assistant`` and ``tool``, replacing v1's ``preamble`` /
``message`` / ``chat_history`` triple. Content is a plain string or a list of
blocks: user and system know ``text`` and ``image_url``, while assistant also
carries ``tool_calls``, ``tool_plan`` and ``citations``. This module renders the
conversation only; which body fields exist is the serializer's business.
"""

import json
from typing import Any

from llm_proxy.core.utils import as_http_url, normalize_media_type, parse_data_uri
from llm_proxy.models import (
    ContentBlock,
    ConversationContext,
    CustomToolUseBlock,
    DocumentBlock,
    FileBlock,
    ImageBlock,
    Message,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from llm_proxy.serialization._shared_conversion import try_convert_block
from llm_proxy.serialization._shared_degradation import (
    degrade_block_to_text,
    should_degrade_block,
)
from llm_proxy.serialization.content_parsers import (
    TOOL_MEDIA_IMAGE_LABEL,
    LiftedMediaPart,
    document_block_text,
    file_block_image_media_type,
    lift_tool_media,
    tool_message_text,
)
from llm_proxy.serialization.context import BuildContext
from llm_proxy.serialization.responses_toolkit.namespace import flatten_history_tool_name
from llm_proxy.serialization.tool_arguments import RAW_ARGUMENTS_KEY

#: Roles that v2 folds into the single leading ``system`` message: the API has
#: one system slot, and OpenAI's ``developer`` spelling has no v2 equivalent.
_SYSTEM_ROLES = frozenset({"system", "developer"})

#: Placeholder for a tool message whose only payload was images lifted to the
#: following user turn; v2 rejects an empty tool content string.
_TOOL_IMAGE_PLACEHOLDER = "[Image returned in follow-up user message]"


def _media_url(source: Any, default_media_type: str = "image/png") -> str:
    """Render a media source as the URL an ``image_url`` block takes.

    Byte sources become a ``data:`` URI (Cohere's documented inline form); remote
    URLs pass through unchanged.
    """
    if source.type == "base64":
        return f"data:{source.media_type or default_media_type};base64,{source.data}"
    return source.data


def _image_source_url(source: Any) -> str | None:
    """The URL an ``image_url`` block can take, or None for a file id.

    Cohere v2 has no Files API image source: forwarding a file id as a URL sends
    a reference the upstream cannot fetch.
    """
    if source.type == "file_id":
        return None
    return _media_url(source)


def _file_block_image_url(block: FileBlock) -> str | None:
    """The URL (data URI or remote) when *block* carries an image, else None.

    Cohere v2 has no ``file`` block, so an uploaded picture is forwarded as the
    ``image_url`` it actually is.
    """
    for raw in (block.file_data, block.file_url):
        if not isinstance(raw, str) or not raw:
            continue
        if raw[:5].lower() == "data:":
            parsed = parse_data_uri(raw)
            media_type = normalize_media_type(parsed[0]) if parsed and parsed[0] else ""
            if media_type.startswith("image/"):
                return raw
            continue
        if as_http_url(raw) and file_block_image_media_type(block) is not None:
            return raw
    return None


def _image_part(block: ImageBlock | FileBlock, url: str) -> dict[str, Any]:
    """One Cohere ``image_url`` content block."""
    image_url: dict[str, Any] = {"url": url}
    # ``detail`` is Cohere's auto/low/high enum; an explicit null is off-schema.
    if block.detail is not None:
        image_url["detail"] = block.detail
    return {"type": "image_url", "image_url": image_url}


class CohereConversationMixin:
    provider_name: str = "cohere"
    supported_content_blocks: frozenset[type[ContentBlock]] = frozenset(
        {
            TextBlock,
            ImageBlock,
            ToolUseBlock,
            CustomToolUseBlock,
            ToolResultBlock,
            ThinkingBlock,
        }
    )

    def _build_cohere_messages(
        self, request: Any, context: BuildContext | None = None
    ) -> list[dict[str, Any]]:
        conversation: ConversationContext = request.conversation
        policy = context.unsupported_block_policy if context else "drop"
        namespace_map = context.namespace_map if context else None

        messages: list[dict[str, Any]] = []
        # Tool results are text-or-document blocks in v2, so images found in a tool
        # output ride a following user turn instead of being flattened to a
        # placeholder (see ``_cohere_tool_message``).
        pending_tool_images: list[dict[str, Any]] = []

        def _flush_tool_images() -> None:
            if pending_tool_images:
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": TOOL_MEDIA_IMAGE_LABEL},
                            *pending_tool_images,
                        ],
                    }
                )
                pending_tool_images.clear()

        system_text = self._cohere_system_text(conversation)
        if system_text:
            # v2 requires the system turn to lead the array.
            messages.append({"role": "system", "content": system_text})

        for message in conversation.messages:
            if message.role in _SYSTEM_ROLES:
                # Already merged into the leading system message: v2 has no
                # mid-conversation system slot.
                continue
            rendered, tool_images = self._cohere_messages_for(message, policy, namespace_map)
            tool_entries = [entry for entry in rendered if entry.get("role") == "tool"]
            other_entries = [entry for entry in rendered if entry.get("role") != "tool"]
            messages.extend(tool_entries)
            pending_tool_images.extend(tool_images)
            if other_entries:
                _flush_tool_images()
                messages.extend(other_entries)
        _flush_tool_images()
        return messages

    def _cohere_system_text(self, conversation: ConversationContext) -> str | None:
        """The single system instruction v2 allows, folded from every system turn.

        Mid-conversation system and developer messages, which v2 cannot place, are
        concatenated in order rather than dropped.
        """
        texts: list[str] = []
        for system_message in conversation.system_messages:
            texts.extend(
                block.text for block in system_message.content if isinstance(block, TextBlock)
            )
        for message in conversation.messages:
            if message.role in _SYSTEM_ROLES:
                texts.extend(
                    block.text for block in message.content if isinstance(block, TextBlock)
                )
        joined = "\n\n".join(text for text in texts if text)
        return joined or None

    def _cohere_messages_for(
        self,
        message: Message,
        policy: str,
        namespace_map: dict[str, list[str]] | None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Render one internal message as v2 messages plus any tool-output images.

        A tool result inside a non-tool turn becomes its own ``role: "tool"`` message,
        because v2 states tool output per ``tool_call_id`` rather than inline. Images
        found in that output come back as ``image_url`` blocks for the caller's
        following user turn: v2 tool content is text-or-document only.
        """
        assistant = message.role == "assistant"
        parts: list[dict[str, Any]] = []
        tool_calls: list[dict[str, Any]] = []
        tool_plan: str | None = None
        tool_messages: list[dict[str, Any]] = []
        tool_images: list[dict[str, Any]] = []

        for block in message.content:
            converted = try_convert_block(block)
            if converted is not None:
                block = converted
            match block:
                case TextBlock():
                    if block.text:
                        parts.append({"type": "text", "text": block.text})
                case ThinkingBlock() if assistant:
                    # v2 replays the model's reasoning as an assistant content block,
                    # which requires a non-empty thinking string.
                    if block.thinking:
                        parts.append({"type": "thinking", "thinking": block.thinking})
                case ImageBlock() if not assistant:
                    image_url = _image_source_url(block.source)
                    if image_url is not None:
                        parts.append(_image_part(block, image_url))
                    elif not self._cohere_dropped(block, policy):
                        degraded = degrade_block_to_text(block)
                        if degraded:
                            parts.append({"type": "text", "text": degraded})
                case FileBlock() if not assistant:
                    # An uploaded picture arrives as a ``file`` part; v2 takes it as
                    # the ``image_url`` block it actually is.
                    file_image_url = _file_block_image_url(block)
                    if file_image_url is not None:
                        parts.append(_image_part(block, file_image_url))
                    elif not self._cohere_dropped(block, policy):
                        degraded = degrade_block_to_text(block)
                        if degraded:
                            parts.append({"type": "text", "text": degraded})
                case ImageBlock() | FileBlock():
                    # Assistant content cannot carry images on v2; follow the
                    # unsupported-block policy instead of emitting an illegal block.
                    if should_degrade_block(
                        policy, block, self.provider_name, supported_blocks=frozenset()
                    ):
                        degraded = degrade_block_to_text(block)
                        if degraded:
                            parts.append({"type": "text", "text": degraded})
                case DocumentBlock():
                    doc_text = document_block_text(block)
                    if doc_text:
                        parts.append({"type": "text", "text": doc_text})
                    elif not self._cohere_dropped(block, policy):
                        degraded = degrade_block_to_text(block)
                        if degraded:
                            parts.append({"type": "text", "text": degraded})
                case ToolUseBlock():
                    raw_args = block.extra.get(RAW_ARGUMENTS_KEY)
                    tool_calls.append(
                        {
                            "id": block.id,
                            "type": "function",
                            "function": {
                                # History calls carry the short name; the upstream
                                # definitions are flattened.
                                "name": flatten_history_tool_name(namespace_map, block.name),
                                "arguments": (
                                    raw_args
                                    if isinstance(raw_args, str)
                                    else json.dumps(block.input or {})
                                ),
                            },
                        }
                    )
                    if tool_plan is None:
                        # The chain-of-thought plan Cohere returns beside a tool call.
                        # There is no internal block for it, so the parser parks it on
                        # the call and this path hands it back where it arrived.
                        stored = block.extra.get("cohere_tool_plan")
                        tool_plan = stored if isinstance(stored, str) else None
                case CustomToolUseBlock():
                    tool_calls.append(
                        {
                            "id": block.id,
                            "type": "function",
                            "function": {
                                "name": flatten_history_tool_name(namespace_map, block.name),
                                "arguments": json.dumps({"content": block.input}),
                            },
                        }
                    )
                case ToolResultBlock():
                    tool_msg, images = self._cohere_tool_message(block, policy)
                    tool_messages.append(tool_msg)
                    tool_images.extend(images)
                case _:
                    if self._cohere_dropped(block, policy):
                        continue
                    degraded = degrade_block_to_text(block)
                    if degraded:
                        parts.append({"type": "text", "text": degraded})

        rendered: list[dict[str, Any]] = []
        if assistant:
            message_body: dict[str, Any] = {"role": "assistant"}
            if parts:
                message_body["content"] = self._cohere_content(parts)
            if tool_calls:
                message_body["tool_calls"] = tool_calls
            if tool_plan:
                message_body["tool_plan"] = tool_plan
            if len(message_body) > 1:
                rendered.append(message_body)
            rendered.extend(tool_messages)
        else:
            rendered.extend(tool_messages)
            if parts:
                rendered.append({"role": "user", "content": self._cohere_content(parts)})
        return rendered, tool_images

    @staticmethod
    def _cohere_content(parts: list[dict[str, Any]]) -> str | list[dict[str, Any]]:
        """v2 accepts a bare string for plain text; blocks otherwise."""
        if len(parts) == 1 and parts[0].get("type") == "text":
            return parts[0]["text"]
        return parts

    def _cohere_dropped(self, block: ContentBlock, policy: str) -> bool:
        """Whether an unsupported block is dropped instead of degraded to text."""
        is_supported = bool(self.supported_content_blocks) and type(block) in (
            self.supported_content_blocks
        )
        if is_supported:
            return False
        return not should_degrade_block(
            policy,
            block,
            self.provider_name,
            supported_blocks=self.supported_content_blocks,
        )

    def _cohere_tool_message(
        self, block: ToolResultBlock, policy: str
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Render one tool result as v2's ``role: "tool"`` message.

        Returns the message and the ``image_url`` blocks of the images that came
        with it: v2 ``ToolContent`` is ``text`` or ``document`` only, so a picture
        in a tool output has to ride a following user turn instead of being
        flattened to a placeholder.
        """
        content_raw = block.content
        images: list[dict[str, Any]] = []
        if isinstance(content_raw, str):
            content = content_raw
        else:
            blocks: list[ContentBlock] = []
            for item in content_raw:
                converted = try_convert_block(item)
                if converted is not None:
                    item = converted
                if isinstance(item, DocumentBlock):
                    doc_text = document_block_text(item)
                    if doc_text:
                        item = TextBlock(text=doc_text)
                blocks.append(item)
            leftovers, lifted = lift_tool_media(blocks, self._cohere_tool_media_part)
            images = [lifted_part.part for lifted_part in lifted]
            content = tool_message_text(
                leftovers,
                policy=policy,
                provider_name=self.provider_name,
                supported_blocks=self.supported_content_blocks,
            )
        if not content and images:
            content = _TOOL_IMAGE_PLACEHOLDER
        return (
            {
                "role": "tool",
                # v2 matches tool output to its call by id; there is no positional pairing.
                "tool_call_id": block.tool_use_id,
                "content": content,
            },
            images,
        )

    def _cohere_tool_media_part(
        self, block: ContentBlock
    ) -> LiftedMediaPart[dict[str, Any]] | None:
        """Render a tool-output picture as the block that rides the following turn."""
        if isinstance(block, ImageBlock):
            image_url = _image_source_url(block.source)
            if image_url is None:
                return None
            return LiftedMediaPart(_image_part(block, image_url), True)
        if isinstance(block, FileBlock):
            file_image_url = _file_block_image_url(block)
            if file_image_url is None:
                return None
            return LiftedMediaPart(_image_part(block, file_image_url), True)
        return None


__all__ = ["CohereConversationMixin"]
