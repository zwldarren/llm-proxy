import base64
import re
from typing import Any

import orjson

from llm_proxy.core.exceptions import ValidationError
from llm_proxy.core.reasoning_credentials import GEMINI_ISSUER
from llm_proxy.core.utils import as_http_url, parse_data_uri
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
from llm_proxy.serialization.gemini.model_family import supports_thought_signatures
from llm_proxy.serialization.gemini.request_builder import GeminiRequestBuilderMixin
from llm_proxy.serialization.responses_toolkit.namespace import (
    flatten_history_tool_name,
)
from llm_proxy.serialization.tool_arguments import tool_arguments_object

# Google's recommended dummy signature for history from models that do not
# produce thought signatures (base64 of "skip_thought_signature_validator");
# it passes Gemini validation while real signatures are preserved verbatim.
_DUMMY_THOUGHT_SIGNATURE = base64.b64encode(b"skip_thought_signature_validator").decode()


class GeminiConversationMixin:
    provider_name: str = "gemini"
    supported_content_blocks: frozenset[type[ContentBlock]] = frozenset(
        {
            TextBlock,
            ImageBlock,
            AudioBlock,
            VideoBlock,
            DocumentBlock,
            ToolUseBlock,
            CustomToolUseBlock,
            ToolResultBlock,
            ThinkingBlock,
        }
    )

    @staticmethod
    def _make_file_part(
        file_data: str | None,
        file_id: str | None,
        file_url: str | None = None,
    ) -> dict[str, Any] | None:
        """Build a Gemini part from a FileBlock: ``data:`` URIs become
        ``inline_data``, while plain URLs, ``file_url`` and ``file_id`` become
        ``file_data`` references. HTTP(S) sources are inlined by the adapter.
        """
        if file_data:
            decoded = GeminiConversationMixin._decode_data_uri(file_data)
            if decoded is not None:
                mime_type, b64 = decoded
                return {"inline_data": {"mime_type": mime_type, "data": b64}}
            return {"file_data": {"file_uri": file_data}}
        if file_url:
            return {"file_data": {"file_uri": file_url}}
        if file_id:
            return {"file_data": {"file_uri": file_id}}
        return None

    @staticmethod
    def _make_media_part(
        source_type: str,
        data: str,
        media_type: str | None,
        default_media_type: str,
        *,
        omit_unknown_mime: bool = False,
    ) -> dict[str, Any] | None:
        """Build a Gemini part from an image/audio/video source.

        ``omit_unknown_mime`` drops the fabricated default on a hosted reference:
        ``file_data.mime_type`` is optional, and labelling an uploaded wav
        ``audio/mp3`` is worse than leaving it out.
        """
        if not data:
            return None
        mime = media_type or default_media_type
        if source_type == "base64":
            return {"inline_data": {"mime_type": mime, "data": data}}
        if source_type in ("file_id", "url", "video_id"):
            reference: dict[str, Any] = {"file_uri": data}
            if media_type or not omit_unknown_mime:
                reference["mime_type"] = mime
            return {"file_data": reference}
        return None

    @staticmethod
    def _tool_result_media_part(block: Any) -> dict[str, Any] | None:
        """Build a Gemini ``FunctionResponsePart`` for one media block.

        Base64 sources become ``inline_data``; HTTP(S) URLs become a ``file_data``
        reference that the adapter downloads and inlines before sending (Gemini only
        fetches Files API URIs and video server-side).
        """
        if isinstance(block, FileBlock):
            if block.file_data:
                decoded = GeminiConversationMixin._decode_data_uri(block.file_data)
                if decoded is not None:
                    mime_type, data = decoded
                    return {"inline_data": {"mime_type": mime_type, "data": data}}
            file_url = as_http_url(block.file_url) or as_http_url(block.file_data)
            file_uri = file_url or block.file_id
            if not file_uri:
                return None
            reference: dict[str, Any] = {"file_uri": file_uri}
            sniffed = file_block_image_media_type(block)
            if sniffed:
                reference["mime_type"] = sniffed
            return {"file_data": reference}

        defaults = {
            ImageBlock: "image/png",
            AudioBlock: "audio/mp3",
            VideoBlock: "video/mp4",
            DocumentBlock: "application/pdf",
        }
        default_mime = next(
            (mime for block_type, mime in defaults.items() if isinstance(block, block_type)), None
        )
        if default_mime is None:
            return None
        source = block.source
        return GeminiConversationMixin._make_media_part(
            source.type,
            source.data,
            source.media_type,
            default_mime,
            omit_unknown_mime=isinstance(block, (AudioBlock, VideoBlock)),
        )

    def _convert_conversation_to_gemini(
        self, conversation: ConversationContext, context: BuildContext | None = None
    ) -> tuple[list[dict[str, Any]], str | None]:
        contents: list[dict[str, Any]] = []
        system_parts: list[str] = []

        # Map tool call ids to their (flattened) names: Gemini requires
        # functionResponse.name to equal functionCall.name, and the call id is
        # not a name. ``ToolResultBlock.name`` is None on the openresponses path
        # (output items carry only call_id), so assistant messages are the source.
        call_id_to_name: dict[str, str] = {}
        for msg in conversation.messages:
            if msg.role != "assistant":
                continue
            for block in msg.content:
                if isinstance(block, (ToolUseBlock, CustomToolUseBlock)) and block.id:
                    call_id_to_name[block.id] = flatten_history_tool_name(
                        context.namespace_map if context else None, block.name
                    )

        for sys_msg in conversation.system_messages:
            if sys_msg.content:
                system_parts.append(sys_msg.text_content)

        for msg in conversation.messages:
            if msg.role == "system":
                sys_text = msg.text_content
                wrapped = (
                    f"<system-prompt>\n{sys_text}\n</system-prompt>"
                    if sys_text
                    else "<system-prompt></system-prompt>"
                )
                gemini_role = "user"
                parts = [{"text": wrapped}]
            else:
                gemini_role = "model" if msg.role == "assistant" else "user"
                parts = self._convert_content_blocks_to_gemini_parts(
                    msg.content, context, call_id_to_name
                )

                # Drop empty placeholder text parts when other content exists.
                meaningful = [
                    p
                    for p in parts
                    if not (isinstance(p, dict) and p.get("text") == "" and len(p) == 1)
                ]
                if meaningful:
                    parts = meaningful
                elif not meaningful:
                    continue

            if parts:
                # Gemini's contents alternate user/model. Clients on the OpenAI
                # and Anthropic wires routinely send two turns in a row (a
                # replayed system message, a tool result plus the next user
                # message, a retry), so same-role neighbours are merged.
                if contents and contents[-1].get("role") == gemini_role:
                    contents[-1].setdefault("parts", []).extend(parts)
                else:
                    contents.append({"role": gemini_role, "parts": parts})

        # Gemini 2.5+ require thoughtSignature on current-turn functionCalls, and
        # Gemini 3/4 fail with 400 without it, but history from other providers
        # lacks it: inject Google's recommended dummy. Older models (2.0/1.5)
        # reject inconsistent signatures, so for those strip when any is missing.
        if supports_thought_signatures(
            context.model if context else None,
            context.model_family_overrides if context else None,
        ):
            contents = self._inject_dummy_thought_signatures(contents)
        else:
            contents = self._strip_thought_signatures(contents)

        system = "\n".join(system_parts) if system_parts else None
        return contents, system

    @staticmethod
    def _model_supports_thought_signatures(model: str | None) -> bool:
        """Whether the target model supports thought signatures (added in 2.5,
        mandatory for function calling from 3 on, absent before).
        """
        return supports_thought_signatures(model)

    @staticmethod
    def _inject_dummy_thought_signatures(
        contents: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Add the dummy thought signature where Gemini requires one.

        Only the first ``functionCall`` of each step gets it: that is the one
        Gemini validates, and real signatures are never overwritten.
        """
        for msg in contents:
            for part in msg.get("parts", []):
                if isinstance(part, dict) and "functionCall" in part:
                    if not part.get("thoughtSignature"):
                        part["thoughtSignature"] = _DUMMY_THOUGHT_SIGNATURE
                    # Signatures are per step, not per call: stop after the first
                    # function call of this content block.
                    break
        return contents

    @staticmethod
    def _strip_thought_signatures(contents: list[dict[str, Any]]) -> list[dict[str, Any]]:
        for msg in contents:
            parts = msg.get("parts", [])
            for part in parts:
                if isinstance(part, dict):
                    part.pop("thoughtSignature", None)
                    part.pop("thought_signature", None)
        return contents

    def _convert_content_blocks_to_gemini_parts(
        self,
        blocks: list[ContentBlock],
        context: BuildContext | None = None,
        call_id_to_name: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        from llm_proxy.models import (
            AudioBlock,
            DocumentBlock,
            FileBlock,
            ImageBlock,
            VideoBlock,
        )

        parts: list[dict[str, Any]] = []
        policy = context.unsupported_block_policy if context else "drop"

        for block in blocks:
            # Lossless conversion first; the policy only governs the rest.
            converted = try_convert_block(block)
            if converted is not None:
                block = converted

            if isinstance(block, TextBlock):
                has_gemini_sig = bool(block.signature and block.signature_origin == GEMINI_ISSUER)
                if not block.text and not has_gemini_sig:
                    continue
                produced: list[dict[str, Any]]
                if block.text:
                    model = context.model if context else None
                    if model and GeminiRequestBuilderMixin._is_gemini_image_model(model):
                        produced = self._parse_gemini_markdown_images(block.text)
                    else:
                        produced = [{"text": block.text}]
                else:
                    produced = [{"text": ""}]
                # Replay Gemini-issued text signatures where they arrived;
                # Gemini 3/4 put one on the last part of a response.
                if has_gemini_sig and produced:
                    produced[-1]["thoughtSignature"] = block.signature
                parts.extend(produced)
            elif isinstance(block, ImageBlock):
                part = self._make_media_part(
                    block.source.type,
                    block.source.data,
                    block.source.media_type,
                    "image/png",
                )
                if part:
                    parts.append(part)
            elif isinstance(block, AudioBlock):
                part = self._make_media_part(
                    block.source.type,
                    block.source.data,
                    block.source.media_type,
                    "audio/mp3",
                    omit_unknown_mime=True,
                )
                if part:
                    parts.append(part)
            elif isinstance(block, VideoBlock):
                part = self._make_media_part(
                    block.source.type,
                    block.source.data,
                    block.source.media_type,
                    "video/mp4",
                    omit_unknown_mime=True,
                )
                if part:
                    parts.append(part)
            elif isinstance(block, DocumentBlock):
                if block.source.type in ("text", "content") and block.source.data:
                    doc_data = block.source.data
                    doc_text = doc_data if isinstance(doc_data, str) else str(doc_data)
                    if doc_text:
                        parts.append({"text": doc_text})
                else:
                    # Base64 document sources become inline_data, url/file_id
                    # become file_data; plain text was handled above.
                    part = self._make_media_part(
                        block.source.type,
                        block.source.data,
                        block.source.media_type,
                        "application/pdf",
                    )
                    if part:
                        parts.append(part)
            elif isinstance(block, FileBlock):
                part = self._make_file_part(block.file_data, block.file_id, block.file_url)
                if part:
                    parts.append(part)
            elif isinstance(block, CustomToolUseBlock):
                # Custom tools are bridged to function declarations with a
                # {"content": string} schema, so the raw input is re-wrapped.
                parts.extend(self._gemini_tool_context_parts(block))
                custom_call_part: dict[str, Any] = {
                    "functionCall": {
                        "name": flatten_history_tool_name(
                            context.namespace_map if context else None, block.name
                        ),
                        "args": {"content": block.input},
                        **({"id": block.id} if block.id else {}),
                    }
                }
                if isinstance(block.extra, dict) and block.extra.get("thought_signature"):
                    custom_call_part["thoughtSignature"] = block.extra["thought_signature"]
                parts.append(custom_call_part)
            elif isinstance(block, ToolUseBlock):
                # Cached ``toolCall``/``toolResponse`` parts come first: the API
                # asks for them back verbatim, in place.
                parts.extend(self._gemini_tool_context_parts(block))
                function_call: dict[str, Any] = {
                    "name": flatten_history_tool_name(
                        context.namespace_map if context else None, block.name
                    ),
                    "args": tool_arguments_object(block, "gemini"),
                }
                # The correlation id the functionResponse must echo back;
                # Gemini 3 always issues one.
                if block.id:
                    function_call["id"] = block.id
                func_call_part: dict[str, Any] = {"functionCall": function_call}
                # thoughtSignature lives at the PART level, not inside
                # functionCall: Gemini 3.x rejects the nested field.
                if block.extra.get("thought_signature"):
                    func_call_part["thoughtSignature"] = block.extra["thought_signature"]
                parts.append(func_call_part)
            elif isinstance(block, ThinkingBlock):
                has_gemini_sig = bool(block.signature and block.signature_origin == GEMINI_ISSUER)
                if not block.thinking and not has_gemini_sig:
                    continue
                thought_part: dict[str, Any] = {"thought": True, "text": block.thinking}
                # The part field is ``thoughtSignature``, and only Gemini-issued
                # signatures replay: an Anthropic one would fail validation.
                if has_gemini_sig:
                    thought_part["thoughtSignature"] = block.signature
                parts.append(thought_part)
            elif isinstance(block, ToolResultBlock):
                raw_name = (
                    getattr(block, "name", None)
                    or (call_id_to_name or {}).get(block.tool_use_id)
                    or block.tool_use_id
                )
                func_name = flatten_history_tool_name(
                    context.namespace_map if context else None, raw_name
                )
                function_response: dict[str, Any] = {"name": func_name}
                # Gemini 3 returns an ``id`` with every functionCall and requires
                # the functionResponse to carry the same one; the client's
                # tool_call_id is that id on both the streamed and parsed paths.
                if block.tool_use_id:
                    function_response["id"] = block.tool_use_id
                response_key = "error" if block.is_error else "content"
                if isinstance(block.content, str):
                    try:
                        parsed = orjson.loads(block.content)
                        if isinstance(parsed, dict):
                            if block.is_error and "error" not in parsed:
                                function_response["response"] = {"error": parsed}
                            else:
                                function_response["response"] = parsed
                        else:
                            function_response["response"] = {response_key: block.content}
                    except orjson.JSONDecodeError, TypeError:
                        function_response["response"] = {response_key: block.content}
                elif isinstance(block.content, list):
                    # ``FunctionResponse.parts`` accepts ordered multimodal parts
                    # (Gemini 3): base64 media is inlined, and a text placeholder
                    # is kept alongside for models that ignore ``parts``.
                    text_parts: list[str] = []
                    media_parts: list[dict[str, Any]] = []
                    for sub in block.content:
                        if isinstance(sub, TextBlock):
                            if sub.text:
                                text_parts.append(sub.text)
                            continue
                        media = self._tool_result_media_part(sub)
                        if media is not None:
                            media_parts.append(media)
                        degraded = degrade_block_to_text(sub)
                        if degraded:
                            text_parts.append(degraded)
                    function_response["response"] = {response_key: "\n".join(text_parts)}
                    if media_parts:
                        function_response["parts"] = media_parts
                else:
                    function_response["response"] = {response_key: str(block.content)}
                parts.append({"functionResponse": function_response})
            else:
                # Shared degradation for unhandled blocks. A block declared as
                # supported but fallen through is degraded rather than dropped.
                is_supported = (
                    self.supported_content_blocks and type(block) in self.supported_content_blocks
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
                    parts.append({"text": degraded})

        return parts if parts else [{"text": ""}]

    @staticmethod
    def _gemini_tool_context_parts(block: Any) -> list[dict[str, Any]]:
        """The ``toolCall``/``toolResponse`` parts cached for a tool call.

        Gemini 3's tool context circulation expects them back verbatim: dropping
        them loses grounding context and can fail thought-signature validation.
        """
        cached = block.extra.get("gemini_tool_parts") if isinstance(block.extra, dict) else None
        if not isinstance(cached, list):
            return []
        return [
            part
            for part in cached
            if isinstance(part, dict) and ("toolCall" in part or "toolResponse" in part)
        ]

    # Markdown images as ![alt](data:image/<type>;base64,<data>); HTTP URLs are
    # never treated as images.
    _MARKDOWN_IMAGE_RE: re.Pattern[str] = re.compile(r"!\[[^\]]*\]\((data:[^)]+)\)")

    @staticmethod
    def _decode_data_uri(data_uri: str) -> tuple[str, str] | None:
        """Decode a data: URI into ``(mime_type, base64_data)``, or ``None`` when
        it is not a base64 data URI.

        Header parameters are dropped (``image/png`` from ``image/png;charset=utf-8``):
        the API rejects a media type that carries them. Missing padding is validated
        transparently; the returned *b64* is the payload without whitespace.
        """
        if data_uri[:5].lower() != "data:":
            return None
        header_end = data_uri.find(",")
        if header_end == -1 or ";base64" not in data_uri[:header_end].lower():
            return None
        parsed = parse_data_uri(data_uri)
        if parsed is None:
            raise ValidationError("Malformed data URI: missing media type or base64 payload")
        mime_type, b64 = parsed
        if not mime_type or not b64:
            raise ValidationError("Malformed data URI: missing media type or base64 payload")
        # Pad for validation only; the unpadded value is what gets returned.
        missing = len(b64) % 4
        padded = b64 + "=" * (4 - missing) if missing else b64
        try:
            base64.b64decode(padded, validate=True)
        except Exception as exc:
            raise ValidationError(
                f"Invalid base64 image data in data URI (media type {mime_type})"
            ) from exc
        return mime_type, b64

    @classmethod
    def _parse_gemini_markdown_images(cls, text: str) -> list[dict[str, Any]]:
        """Parse ``![alt](data:image/…;base64,…)`` into ``inline_data`` parts,
        keeping surrounding text as ``text`` parts. Supports Gemini
        image-generation models (nano banana) over ``/v1/chat/completions``.
        """
        parts: list[dict[str, Any]] = []
        last_end = 0
        found = False

        for m in cls._MARKDOWN_IMAGE_RE.finditer(text):
            found = True
            start, end = m.start(), m.end()
            data_uri = m.group(1)

            if start > last_end:
                parts.append({"text": text[last_end:start]})

            # Invalid base64 in free-text markdown degrades to literal text
            # rather than failing the request; explicit image inputs are a 400.
            try:
                decoded = cls._decode_data_uri(data_uri)
            except ValidationError:
                decoded = None
            if decoded is not None:
                mime_type, b64 = decoded
                parts.append(
                    {
                        "inline_data": {
                            "mime_type": mime_type,
                            "data": b64,
                        }
                    }
                )
            else:
                parts.append({"text": m.group(0)})

            last_end = end

        if not found:
            return [{"text": text}]

        if last_end < len(text):
            parts.append({"text": text[last_end:]})

        return parts
