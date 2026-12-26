"""Conversation conversion for the Gemini Interactions API.

The API replaces ``contents[]`` with one ``input`` field taking a string, Content
items or typed Steps. The proxy runs stateless (``store=false``), so history
replays as Steps: user turns → ``user_input``, mid-conversation system messages
→ ``system_input``, assistant turns → ``model_output``, tool calls →
``function_call``, tool results → ``function_result``. Built-in tool steps cached
on a call (``extra.gemini_tool_parts``) are emitted right before its
``function_call`` so tool context circulation survives stateless replay.
"""

import logging
import re
from collections.abc import Mapping
from typing import Any

import orjson

from llm_proxy.core.exceptions import ValidationError
from llm_proxy.core.reasoning_credentials import GEMINI_ISSUER
from llm_proxy.models import (
    AudioBlock,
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
    VideoBlock,
)
from llm_proxy.serialization._shared_conversion import try_convert_block
from llm_proxy.serialization._shared_degradation import (
    degrade_block_to_text,
    should_degrade_block,
)
from llm_proxy.serialization.content_parsers import file_block_image_media_type
from llm_proxy.serialization.context import BuildContext
from llm_proxy.serialization.gemini.conversation import GeminiConversationMixin
from llm_proxy.serialization.gemini.model_family import uses_thinking_level
from llm_proxy.serialization.gemini_interactions.request_builder import (
    GeminiInteractionsRequestBuilderMixin,
)
from llm_proxy.serialization.gemini_interactions.tool_steps import replay_step
from llm_proxy.serialization.responses_toolkit.namespace import (
    flatten_history_tool_name,
)
from llm_proxy.serialization.tool_arguments import tool_arguments_object

logger = logging.getLogger(__name__)


class GeminiInteractionsConversationMixin:
    provider_name: str = "gemini-interactions"
    supported_content_blocks: frozenset[type[ContentBlock]] = frozenset(
        {
            TextBlock,
            ImageBlock,
            AudioBlock,
            VideoBlock,
            DocumentBlock,
            FileBlock,
            ToolUseBlock,
            CustomToolUseBlock,
            ToolResultBlock,
        }
    )

    # Dialect-independent helpers shared with the legacy generateContent dialect
    # (see serialization/gemini/conversation.py).
    _decode_data_uri = staticmethod(GeminiConversationMixin._decode_data_uri)

    # Markdown images as ![alt](data:image/<type>;base64,<data>); HTTP URLs are
    # never treated as images.
    _MARKDOWN_IMAGE_RE: re.Pattern[str] = GeminiConversationMixin._MARKDOWN_IMAGE_RE

    def _parse_gemini_markdown_images(self, text: str) -> list[dict[str, Any]]:
        """Parse ``![alt](data:image/…;base64,…)`` into image content items, as the
        legacy dialect does, so image-generation models keep working here.
        """
        items: list[dict[str, Any]] = []
        last_end = 0

        for m in self._MARKDOWN_IMAGE_RE.finditer(text):
            start, end = m.start(), m.end()
            data_uri = m.group(1)
            if start > last_end:
                items.append({"type": "text", "text": text[last_end:start]})
            try:
                decoded = self._decode_data_uri(data_uri)
            except ValidationError:
                decoded = None
            if decoded is not None:
                mime_type, b64 = decoded
                items.append({"type": "image", "mime_type": mime_type, "data": b64})
            else:
                items.append({"type": "text", "text": m.group(0)})
            last_end = end

        if not items:
            return [{"type": "text", "text": text}]
        if last_end < len(text):
            items.append({"type": "text", "text": text[last_end:]})
        return items

    def _block_to_content_item(
        self,
        block: ContentBlock,
        context: BuildContext | None,
    ) -> list[dict[str, Any]]:
        converted = try_convert_block(block)
        if converted is not None:
            block = converted

        if isinstance(block, TextBlock):
            if not block.text:
                return []
            model = context.model if context else None
            if model and GeminiInteractionsRequestBuilderMixin._is_gemini_image_model(model):
                return self._parse_gemini_markdown_images(block.text)
            return [{"type": "text", "text": block.text}]
        if isinstance(block, ImageBlock):
            if block.source.type == "base64":
                return [
                    {
                        "type": "image",
                        "data": block.source.data,
                        "mime_type": block.source.media_type or "image/png",
                    }
                ]
            if block.source.type in ("url", "file_id") and block.source.data:
                # HTTP(S) URLs are downloaded by the adapter; file_ids (Files API
                # URIs) are passed through as uri.
                return [{"type": "image", "uri": block.source.data}]
            return []
        if isinstance(block, AudioBlock):
            if block.source.type == "base64":
                return [
                    {
                        "type": "audio",
                        "data": block.source.data,
                        "mime_type": block.source.media_type or "audio/mp3",
                    }
                ]
            if block.source.type in ("url", "file_id") and block.source.data:
                return [{"type": "audio", "uri": block.source.data}]
            return []
        if isinstance(block, VideoBlock):
            if block.source.type == "base64":
                return [
                    {
                        "type": "video",
                        "data": block.source.data,
                        "mime_type": block.source.media_type or "video/mp4",
                    }
                ]
            # Video URLs, file ids and caller-owned video ids all travel as a uri.
            if block.source.type in ("url", "file_id", "video_id") and block.source.data:
                return [{"type": "video", "uri": block.source.data}]
            return []
        if isinstance(block, DocumentBlock):
            if block.source.type in ("text", "content") and block.source.data:
                doc_data = block.source.data
                doc_text = doc_data if isinstance(doc_data, str) else str(doc_data)
                return [{"type": "text", "text": doc_text}] if doc_text else []
            if block.source.type == "base64":
                return [
                    {
                        "type": "document",
                        "data": block.source.data,
                        "mime_type": block.source.media_type or "application/pdf",
                    }
                ]
            if block.source.type in ("url", "file_id") and block.source.data:
                return [{"type": "document", "uri": block.source.data}]
            return []
        if isinstance(block, FileBlock):
            if block.file_data:
                decoded = self._decode_data_uri(block.file_data)
                if decoded is not None:
                    mime_type, b64 = decoded
                    return [
                        {
                            # A picture carried in a file part is an image item: the
                            # ``document`` type does not take an image media type.
                            "type": (
                                "image" if mime_type.lower().startswith("image/") else "document"
                            ),
                            "mime_type": mime_type,
                            "data": b64,
                        }
                    ]
                # Not a data URI: an HTTP(S) URL or a Files API URI. The name is
                # the only media-type signal for those, and an image must be an
                # ``image`` item so the adapter downloads it.
                return [self._file_reference_item(block, block.file_data)]
            if block.file_url:
                # Responses ``input_file.file_url``: a remote URL, downloaded by
                # the adapter before the request is sent.
                return [self._file_reference_item(block, block.file_url)]
            if block.file_id:
                return [self._file_reference_item(block, block.file_id)]
            return []
        if isinstance(block, (ToolUseBlock, CustomToolUseBlock)):
            # Tool calls become their own steps; see _conversation_to_steps.
            return []
        if isinstance(block, ToolResultBlock):
            return []
        if isinstance(block, ThinkingBlock):
            # Old thoughts are not replayed here; only the signature cache
            # matters, which lives on ToolUseBlocks.
            return []

        is_supported = (
            self.supported_content_blocks and type(block) in self.supported_content_blocks
        )
        policy = context.unsupported_block_policy if context else "drop"
        if not is_supported and not should_degrade_block(
            policy,
            block,
            self.provider_name,
            supported_blocks=self.supported_content_blocks,
        ):
            return []
        degraded = degrade_block_to_text(block)
        return [{"type": "text", "text": degraded}] if degraded else []

    @staticmethod
    def _file_reference_item(block: FileBlock, uri: str) -> dict[str, Any]:
        """An ``image`` or ``document`` item for a file part's URI reference."""
        is_image = file_block_image_media_type(block) is not None
        return {"type": "image" if is_image else "document", "uri": uri}

    @staticmethod
    def _cached_builtin_steps(block: Any) -> list[dict[str, Any]]:
        """The built-in tool steps cached for this function call, replay-ready.

        The adapter caches the server-side steps that preceded a call, keyed by
        its id. The legacy dialect stores parts under the same key, and
        :func:`replay_step` accepts only Interactions step types, so a shared
        cache entry cannot leak the wrong dialect.
        """
        cached = block.extra.get("gemini_tool_parts") if isinstance(block.extra, dict) else None
        if not isinstance(cached, list):
            return []
        return [step for raw in cached if (step := replay_step(raw)) is not None]

    def _tool_result_content(self, content: Any, context: BuildContext | None = None) -> Any:
        """Normalize ToolResultBlock.content into an Interactions result.

        The wire takes a Content array, an object or a string: JSON objects are
        kept, plain text becomes a Content array, and multimodal blocks are
        preserved rather than flattened away.
        """
        if isinstance(content, str):
            try:
                parsed = orjson.loads(content)
            except orjson.JSONDecodeError, TypeError:
                parsed = None
            if isinstance(parsed, dict):
                return parsed
            return [{"type": "text", "text": content}]
        if isinstance(content, list):
            items: list[dict[str, Any]] = []
            for sub in content:
                if isinstance(sub, TextBlock):
                    if sub.text:
                        items.append({"type": "text", "text": sub.text})
                    continue
                converted = self._block_to_content_item(sub, context)
                if converted:
                    items.extend(converted)
                    continue
                # A block this dialect cannot carry becomes a text placeholder
                # rather than being silently dropped.
                degraded = degrade_block_to_text(sub)
                if degraded:
                    items.append({"type": "text", "text": degraded})
            return items or [{"type": "text", "text": ""}]
        return [{"type": "text", "text": str(content)}]

    def _conversation_to_steps(
        self, conversation: ConversationContext, context: BuildContext | None
    ) -> list[dict[str, Any]]:
        steps: list[dict[str, Any]] = []

        # Map tool call ids to their (flattened) names so function_result steps
        # can name the matching function_call; the call id is not a name.
        call_id_to_name: dict[str, str] = {}
        for msg in conversation.messages:
            if msg.role != "assistant":
                continue
            for block in msg.content:
                if isinstance(block, (ToolUseBlock, CustomToolUseBlock)) and block.id:
                    call_id_to_name[block.id] = flatten_history_tool_name(
                        context.namespace_map if context else None, block.name
                    )

        for msg in conversation.messages:
            if msg.role == "system":
                # ``system_input`` is the dialect's mid-conversation developer
                # step; as a user turn the model would read it as user content.
                sys_text = msg.text_content
                if sys_text:
                    steps.append(
                        {"type": "system_input", "content": [{"type": "text", "text": sys_text}]}
                    )
                continue

            if msg.role == "user":
                content = self._blocks_to_content_items(msg.content, context)
                if content:
                    steps.append({"type": "user_input", "content": content})
                continue

            if msg.role == "assistant":
                # Order matters: thought/model_output/function_call steps keep
                # their chronological order, and consecutive content blocks merge
                # into one model_output step.
                #
                # Stateless replay needs a signed thought step before a
                # model_output step when the turn ends with a tool call. Clients
                # strip thoughts from history, so the thought is reconstructed from
                # the call's cached signature unless a ThinkingBlock exists.
                replay_signature: str | None = None
                if not any(
                    isinstance(b, ThinkingBlock)
                    and b.signature
                    and b.signature_origin == GEMINI_ISSUER
                    for b in msg.content
                ):
                    replay_signature = next(
                        (
                            b.extra.get("thought_signature")
                            for b in msg.content
                            if isinstance(b, (ToolUseBlock, CustomToolUseBlock))
                            and b.extra.get("thought_signature")
                        ),
                        None,
                    )
                thought_emitted = False
                pending_content: list[dict[str, Any]] = []
                call_index = 0

                def _flush_model_output(
                    _replay_signature: str | None = replay_signature,
                ) -> None:
                    nonlocal pending_content, thought_emitted
                    if pending_content:
                        if _replay_signature and not thought_emitted:
                            steps.append({"type": "thought", "signature": _replay_signature})
                            thought_emitted = True
                        steps.append({"type": "model_output", "content": pending_content})
                        pending_content = []

                for block in msg.content:
                    if isinstance(block, (ToolUseBlock, CustomToolUseBlock)):
                        _flush_model_output()
                        # Tool context circulation: cached call/result steps must
                        # precede their function_call, verbatim and signed.
                        steps.extend(self._cached_builtin_steps(block))
                        if isinstance(block, CustomToolUseBlock):
                            arguments: Any = {"content": block.input}
                        else:
                            arguments = tool_arguments_object(block, "gemini")
                        step: dict[str, Any] = {
                            "type": "function_call",
                            "id": block.id or f"{block.name}_call_{call_index}",
                            "name": flatten_history_tool_name(
                                context.namespace_map if context else None, block.name
                            ),
                            "arguments": arguments,
                        }
                        call_index += 1
                        # Stateless replay REQUIRES the thought signature here; the
                        # adapter re-attaches cached ones via block.extra.
                        signature = block.extra.get("thought_signature")
                        if signature:
                            step["signature"] = signature
                        steps.append(step)
                        continue
                    if isinstance(block, ThinkingBlock):
                        _flush_model_output()
                        # Stateless replay REQUIRES thought blocks resent as
                        # received: they carry the signatures reasoning continues
                        # from.
                        block_signature = (
                            block.signature
                            if block.signature and block.signature_origin == GEMINI_ISSUER
                            else None
                        )
                        if block_signature is None and not thought_emitted:
                            block_signature = replay_signature
                        if not block.thinking and not block_signature:
                            continue
                        thought_step: dict[str, Any] = {"type": "thought"}
                        if block_signature:
                            thought_step["signature"] = block_signature
                            thought_emitted = True
                        if block.thinking:
                            thought_step["summary"] = [{"type": "text", "text": block.thinking}]
                        steps.append(thought_step)
                        continue
                    content = self._blocks_to_content_items([block], context)
                    pending_content.extend(content)

                _flush_model_output()
                continue

            if msg.role == "tool":
                for block in msg.content:
                    if not isinstance(block, ToolResultBlock):
                        content = self._blocks_to_content_items([block], context)
                        if content:
                            steps.append({"type": "user_input", "content": content})
                        continue
                    raw_name = (
                        getattr(block, "name", None)
                        or call_id_to_name.get(block.tool_use_id)
                        or block.tool_use_id
                    )
                    result_step: dict[str, Any] = {
                        "type": "function_result",
                        "call_id": block.tool_use_id,
                        "name": flatten_history_tool_name(
                            context.namespace_map if context else None, raw_name
                        ),
                        "result": self._tool_result_content(block.content, context),
                    }
                    if block.is_error:
                        result_step["is_error"] = True
                    steps.append(result_step)

        # Stateless replay: the API validates only the current turn (steps after
        # the last user_input) and requires its first function_call to be signed.
        # Clients that strip thoughts and regenerate call ids miss the adapter's
        # signature cache, so the trailing unsigned tool turn degrades to a
        # user_input step: the model keeps the information but loses the
        # structured calls. Gemini 2.5 treats the signature as optional, so the
        # fallback is gated on the model.
        if steps and steps[-1].get("type") == "function_result":
            turn_start = next(
                (
                    i + 1
                    for i in range(len(steps) - 1, -1, -1)
                    if steps[i].get("type") == "user_input"
                ),
                0,
            )
            first_fc = next(
                (
                    i
                    for i in range(turn_start, len(steps))
                    if steps[i].get("type") == "function_call"
                ),
                None,
            )
            if (
                first_fc is not None
                and "signature" not in steps[first_fc]
                and self._is_gemini_3_series(
                    context.model if context else None,
                    context.model_family_overrides if context else None,
                )
            ):
                # Render the current turn's call/result pairs to text, keeping
                # model_output/thought steps: a turn that no longer ends with a
                # tool call needs no preceding thought.
                fr_by_call_id: dict[str, dict[str, Any]] = {}
                for s in steps[turn_start:]:
                    if s.get("type") == "function_result" and s.get("call_id"):
                        fr_by_call_id.setdefault(s["call_id"], s)
                degraded: list[str] = []
                degraded_media: list[dict[str, Any]] = []
                for s in steps[turn_start:]:
                    if s.get("type") == "function_call" and s.get("id") in fr_by_call_id:
                        text, media = self._tool_turn_to_text(s, fr_by_call_id[s["id"]])
                        degraded.append(text)
                        degraded_media.extend(media)
                if degraded:
                    fc_id = steps[first_fc].get("id")
                    kept = [
                        s
                        for s in steps[turn_start:]
                        if s.get("type") not in ("function_call", "function_result")
                    ]
                    del steps[turn_start:]
                    steps.extend(kept)
                    steps.append(
                        {
                            "type": "user_input",
                            "content": [
                                {"type": "text", "text": "\n\n".join(degraded)},
                                *degraded_media,
                            ],
                        }
                    )
                    logger.warning(
                        "Gemini Interactions: the current turn's first function_call "
                        "%r has no thought signature (client regenerated the call id?); "
                        "degraded the trailing tool turn to a user_input step",
                        fc_id,
                    )

        return steps

    @staticmethod
    def _is_gemini_3_series(
        model: str | None,
        model_family_overrides: Mapping[str, str] | None = None,
    ) -> bool:
        """Whether the target model requires a signature on function_call steps:
        Gemini 3 and later (plus unparseable aliases) do strictly, Gemini 2.5
        treats it as optional.
        """
        return uses_thinking_level(model, model_family_overrides)

    @staticmethod
    def _tool_turn_to_text(
        fc: dict[str, Any], fr: dict[str, Any]
    ) -> tuple[str, list[dict[str, Any]]]:
        """Render a call/result pair as text, plus media the fallback must keep."""
        name = fc.get("name", "")
        arguments = fc.get("arguments")
        if isinstance(arguments, dict):
            arguments = orjson.dumps(arguments).decode()
        result = fr.get("result")
        media: list[dict[str, Any]] = []
        if isinstance(result, str):
            result_text = result
        elif isinstance(result, list):
            texts: list[str] = []
            for item in result:
                if not isinstance(item, dict):
                    continue
                item_type = item.get("type")
                if item_type == "text":
                    if item.get("text"):
                        texts.append(item["text"])
                    continue
                if item_type in ("image", "audio", "video", "document"):
                    media.append(item)
                    continue
                # An item this fallback cannot classify stays visible as JSON.
                texts.append(orjson.dumps(item).decode())
            result_text = "\n".join(texts)
        elif isinstance(result, dict):
            result_text = orjson.dumps(result).decode()
        else:
            result_text = ""
        parts = [f"Tool call {name}:"]
        if arguments:
            parts.append(str(arguments))
        parts.append("Result:")
        if result_text:
            parts.append(result_text)
        elif media:
            parts.append("(see attached media)")
        else:
            parts.append("(no output)")
        return "\n".join(parts), media

    def _blocks_to_content_items(
        self, blocks: list[ContentBlock], context: BuildContext | None
    ) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for block in blocks:
            items.extend(self._block_to_content_item(block, context))
        # Drop empty placeholder text items when there is other content.
        meaningful = [i for i in items if not (i.get("type") == "text" and i.get("text") == "")]
        return meaningful or items

    def _convert_conversation_to_input(
        self,
        conversation: ConversationContext,
        context: BuildContext | None = None,
    ) -> list[dict[str, Any]]:
        """Build the ``input`` field of an Interactions request: a Step array,
        never empty (a blank ``user_input`` stands in for an empty turn).
        """
        steps = self._conversation_to_steps(conversation, context)
        return steps or [{"type": "user_input", "content": [{"type": "text", "text": ""}]}]

    def _system_instruction_text(self, conversation: ConversationContext) -> str | None:
        parts: list[str] = []
        for sys_msg in conversation.system_messages:
            if sys_msg.content:
                parts.append(sys_msg.text_content)
        return "\n".join(parts) if parts else None
