"""Image generation and editing capability mixin."""

import time
from collections.abc import AsyncIterator
from typing import Any

import orjson

from llm_proxy.core.exceptions import ProviderError, ValidationError
from llm_proxy.models import InternalImageResponse
from llm_proxy.providers.capabilities.host import ImageSelf
from llm_proxy.streaming.sse_parse import parse_sse_data_line


def _image_sse_payloads(chunk: str) -> tuple[list[dict[str, Any]], bool]:
    """Decode JSON payloads and the terminal marker from one SSE chunk."""
    payloads: list[dict[str, Any]] = []
    done = False
    for line in chunk.splitlines():
        raw = parse_sse_data_line(line)
        if raw is None:
            continue
        if raw == "[DONE]":
            done = True
            continue
        try:
            value = orjson.loads(raw)
        except orjson.JSONDecodeError:
            continue
        if isinstance(value, dict):
            payloads.append(value)
    return payloads, done


def _default_image_usage() -> dict[str, Any]:
    return {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "input_tokens_details": {"text_tokens": 0, "image_tokens": 0},
    }


def _image_format_from_mime(mime_type: str | None) -> str | None:
    if not mime_type:
        return None
    lowered = mime_type.lower()
    if "jpeg" in lowered or "jpg" in lowered:
        return "jpeg"
    if "webp" in lowered:
        return "webp"
    if "png" in lowered:
        return "png"
    return None


class ImageStreamEventNormalizer:
    """Builds spec-complete OpenAI Images SSE events across a provider stream.

    State lives here (last image, partial index, usage, completed latch) so an
    image chunk followed by a separate usage chunk still produces one completed
    event carrying both the final image and the usage block.
    """

    def __init__(
        self,
        *,
        event_prefix: str = "image_generation",
        created_at: int | None = None,
        background: str | None = None,
        output_format: str | None = None,
        quality: str | None = None,
        size: str | None = None,
        partial_image_index: int = 0,
    ) -> None:
        self.event_prefix = event_prefix
        self.created_at = created_at if created_at is not None else int(time.time())
        self.metadata: dict[str, Any] = {
            "background": background or "auto",
            "output_format": output_format or "png",
            "quality": quality or "auto",
            "size": size or "auto",
        }
        self.partial_image_index = partial_image_index
        self.last_b64_json: str | None = None
        self.usage: dict[str, Any] | None = None
        self.completed = False

    def _base_event(self, kind: str, b64_json: str | None) -> dict[str, Any]:
        return {
            "type": f"{self.event_prefix}.{kind}",
            "b64_json": b64_json if b64_json is not None else "",
            "created_at": self.created_at,
            **self.metadata,
        }

    def add_image(self, b64_json: str, *, output_format: str | None = None) -> dict[str, Any]:
        self.last_b64_json = b64_json
        event = self._base_event("partial_image", b64_json)
        event["partial_image_index"] = self.partial_image_index
        if output_format:
            event["output_format"] = output_format
        self.partial_image_index += 1
        return event

    def complete(self, usage: dict[str, Any] | None = None) -> dict[str, Any] | None:
        if self.completed:
            return None
        self.completed = True
        if isinstance(usage, dict):
            self.usage = usage
        event = self._base_event("completed", self.last_b64_json)
        event["usage"] = self.usage or _default_image_usage()
        return event

    def finalize(self) -> dict[str, Any] | None:
        if self.completed:
            return None
        return self.complete()

    def process_chunk(self, chunk: str) -> list[dict[str, Any]]:
        if not isinstance(chunk, str):
            return []
        payloads, _done = _image_sse_payloads(chunk)
        normalized: list[dict[str, Any]] = []
        for payload in payloads:
            event_type = payload.get("type")
            if isinstance(event_type, str) and (
                event_type.startswith("image_generation.") or event_type.startswith("image_edit.")
            ):
                event = dict(payload)
                event["type"] = event_type
                event.setdefault("created_at", self.created_at)
                usage = event.get("usage")
                if event_type.endswith(".completed") and isinstance(usage, dict):
                    details = usage.get("input_tokens_details")
                    if isinstance(details, dict):
                        details = dict(details)
                        details.setdefault("text_tokens", 0)
                        details.setdefault("image_tokens", 0)
                        usage = dict(usage)
                        usage["input_tokens_details"] = details
                        event["usage"] = usage
                    self.usage = event["usage"]
                if event_type.endswith(".completed"):
                    self.completed = True
                if event.get("b64_json"):
                    self.last_b64_json = event["b64_json"]
                normalized.append(event)
                continue

            usage_metadata = payload.get("usageMetadata")
            candidates = payload.get("candidates")
            if not isinstance(candidates, list):
                candidates = []
            for candidate in candidates:
                if not isinstance(candidate, dict):
                    continue
                content = candidate.get("content")
                parts = content.get("parts", []) if isinstance(content, dict) else []
                if not isinstance(parts, list):
                    continue
                for part in parts:
                    if not isinstance(part, dict):
                        continue
                    inline = part.get("inlineData")
                    if not isinstance(inline, dict) or not str(
                        inline.get("mimeType", "")
                    ).startswith("image/"):
                        continue
                    b64_json = inline.get("data", "")
                    if not b64_json:
                        continue
                    normalized.append(
                        self.add_image(
                            b64_json,
                            output_format=_image_format_from_mime(inline.get("mimeType")),
                        )
                    )

            if isinstance(usage_metadata, dict):
                prompt_tokens = usage_metadata.get("promptTokenCount", 0) or 0
                output_tokens = usage_metadata.get("candidatesTokenCount", 0) or 0
                total_tokens = usage_metadata.get("totalTokenCount")
                usage = {
                    "input_tokens": prompt_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": total_tokens
                    if total_tokens is not None
                    else prompt_tokens + output_tokens,
                    "input_tokens_details": {
                        "text_tokens": prompt_tokens,
                        "image_tokens": 0,
                    },
                }
                completed = self.complete(usage)
                if completed is not None:
                    normalized.append(completed)
        return normalized


def normalize_image_stream_chunk(
    chunk: str,
    *,
    created_at: int | None = None,
    partial_image_index: int = 0,
    event_prefix: str = "image_generation",
    background: str | None = None,
    output_format: str | None = None,
    quality: str | None = None,
    size: str | None = None,
) -> list[dict[str, Any]]:
    """Translate provider image SSE payloads into OpenAI Images events.

    OpenAI-shaped events (``image_generation.*`` and ``image_edit.*``) are retained;
    Gemini's ``candidates`` and ``usageMetadata`` become ``partial_image`` /
    ``completed`` events so provider fields never cross the protocol boundary.
    """
    normalizer = ImageStreamEventNormalizer(
        event_prefix=event_prefix,
        created_at=created_at,
        background=background,
        output_format=output_format,
        quality=quality,
        size=size,
        partial_image_index=partial_image_index,
    )
    return normalizer.process_chunk(chunk)


class ImageCapabilityMixin:
    """Mixin for provider adapters that support image generation and editing.

    Adapters include it when they speak the OpenAI images wire format (OpenAI and
    the openai-compatible family via ``OpenAICompatibleBase``).
    """

    IMAGES_ENDPOINT: str = ""
    IMAGES_EDITS_ENDPOINT: str = ""

    async def image_generation(
        self: ImageSelf,
        request,
        **kwargs: Any,
    ) -> InternalImageResponse:
        raise NotImplementedError(
            f"{self.provider_name} does not have a native image generation API. "
            "Configure a separate image generation provider."
        )

    async def stream_image_generation(
        self: ImageSelf,
        request,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        return self._stream_image_request(
            request,
            url=self._image_generation_url(model=getattr(request, "model", None)),
            request_type="image_generation",
        )

    def _stream_image_request(
        self: ImageSelf,
        request,
        *,
        url: str,
        request_type: str,
    ) -> AsyncIterator[str]:
        """Shared streaming flow for image generation/edit progress events."""
        event_prefix = "image_edit" if request_type == "image_edit" else "image_generation"
        headers = self._build_headers()
        outbound = self._build_outbound_body(request, request_type=request_type)
        body = outbound.json_body
        data = outbound.form_data
        files = outbound.files
        if data is not None:
            headers.pop("Content-Type", None)
        stream_timeout = self._get_stream_timeout()
        created_at = int(time.time())
        size = getattr(request, "size", None)
        size_value = f"{size.width}x{size.height}" if size is not None else None
        if size_value is None and getattr(request, "size_auto", False):
            size_value = "auto"
        normalizer = ImageStreamEventNormalizer(
            event_prefix=event_prefix,
            created_at=created_at,
            background=getattr(request, "background", None),
            output_format=getattr(request, "output_format", None),
            quality=getattr(request, "quality", None),
            size=size_value,
        )

        async def _generator():
            client = await self._get_client()
            try:
                async with self._streaming_post(
                    client,
                    url,
                    headers=headers,
                    json=body,
                    data=data,
                    files=files,
                    timeout=stream_timeout,
                ) as response:
                    await self._raise_for_stream_status(response)
                    self._stash_stream_response_headers(response)
                    async for line_str in self._iter_stream_lines(response):
                        for event in normalizer.process_chunk(line_str):
                            event_type = event["type"]
                            yield (
                                f"event: {event_type}\n"
                                f"data: {orjson.dumps(event).decode('utf-8')}\n\n"
                            )
                        if parse_sse_data_line(line_str) == "[DONE]":
                            final_event = normalizer.finalize()
                            if final_event is not None:
                                event_type = final_event["type"]
                                yield (
                                    f"event: {event_type}\n"
                                    f"data: {orjson.dumps(final_event).decode('utf-8')}\n\n"
                                )
                            yield "data: [DONE]\n\n"
            except ProviderError:
                raise
            except Exception as e:
                error = await self._handle_http_error(e)
                raise error from e

        return self._with_retry_generator(_generator)

    async def image_edit(
        self: ImageSelf,
        request,
        **kwargs: Any,
    ) -> InternalImageResponse:
        raise NotImplementedError(
            f"{self.provider_name} does not support image editing. "
            "Configure a separate image editing provider."
        )

    async def stream_image_edit(
        self: ImageSelf,
        request,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Stream image edit progress events from the edits endpoint.

        Uses the edit URL and body so streaming edit requests are not misrouted to
        the generation endpoint.
        """
        return self._stream_image_request(
            request,
            url=self._image_edit_url(model=getattr(request, "model", None)),
            request_type="image_edit",
        )

    def _image_generation_url(self: ImageSelf, model: str | None = None) -> str:
        return self._resolve_endpoint_url("image_generation", self.IMAGES_ENDPOINT, model=model)

    def _image_edit_url(self: ImageSelf, model: str | None = None) -> str:
        return self._resolve_endpoint_url("image_edit", self.IMAGES_EDITS_ENDPOINT, model=model)

    def _build_image_request_body(self: ImageSelf, request: Any) -> dict[str, Any]:
        """Build image generation body; the dispatch's _finalize_body merges extra
        and applies the configured field policy."""
        body: dict[str, Any] = {
            "prompt": request.prompt,
        }

        model = request.model
        is_gpt_image_model = model is not None and model.startswith("gpt-image-")

        if model:
            body["model"] = model

        if request.n is not None:
            body["n"] = request.n

        if request.quality:
            body["quality"] = request.quality

        response_format = getattr(request, "response_format", None)
        if response_format and not is_gpt_image_model:
            body["response_format"] = response_format

        if request.size:
            body["size"] = f"{request.size.width}x{request.size.height}"
        elif getattr(request, "size_auto", False):
            body["size"] = "auto"

        if request.style and not is_gpt_image_model:
            body["style"] = request.style

        if request.user:
            body["user"] = request.user

        if is_gpt_image_model:
            if request.background:
                body["background"] = request.background
            if request.moderation:
                body["moderation"] = request.moderation
            if request.output_compression is not None:
                body["output_compression"] = request.output_compression
            if request.output_format:
                body["output_format"] = request.output_format
            if request.complexity:
                body["complexity"] = request.complexity
            if request.frame_count is not None:
                body["frame_count"] = request.frame_count
            if request.frame_duration_ms is not None:
                body["frame_duration_ms"] = request.frame_duration_ms
            if request.partial_images is not None:
                body["partial_images"] = request.partial_images

        if getattr(request, "safety_identifier", None) is not None:
            body["safety_identifier"] = request.safety_identifier
        if getattr(request, "svg", None) is not None:
            body["svg"] = request.svg
        if request.stream:
            body["stream"] = request.stream

        return body

    def _build_image_raw(self: ImageSelf, request: Any) -> dict[str, Any]:
        return self._build_image_request_body(request)

    def _build_image_edit_raw(self: ImageSelf, request: Any) -> tuple[dict[str, Any], Any]:
        """Build image edit JSON body and files; _finalize_body merges extra and
        applies the configured field policy."""
        body: dict[str, Any] = {"prompt": request.prompt}
        files: list[tuple[str, tuple[str, bytes | bytearray, str]]] = []
        uploaded_images = [src for src in request.images if src.file is not None]
        if uploaded_images:
            if len(uploaded_images) != len(request.images):
                raise ValidationError(
                    message="Multipart image edits require every image to be an uploaded file",
                    code="invalid_request_error",
                    status_code=400,
                )
            for src in uploaded_images:
                files.append(
                    (
                        "image[]",
                        (
                            src.filename or "image.png",
                            src.file,
                            src.content_type or "image/png",
                        ),
                    )
                )
        elif request.images:
            body["images"] = [
                {
                    k: v
                    for k, v in {"file_id": src.file_id, "image_url": src.image_url}.items()
                    if v is not None
                }
                for src in request.images
            ]
        if getattr(request, "previous_request_id", None) is not None:
            body["previous_request_id"] = request.previous_request_id
        if request.model:
            body["model"] = request.model
        if request.background:
            body["background"] = request.background
        if request.input_fidelity:
            body["input_fidelity"] = request.input_fidelity
        if request.moderation:
            body["moderation"] = request.moderation
        if request.n != 1:
            body["n"] = request.n
        if getattr(request, "response_format", None):
            body["response_format"] = request.response_format
        if request.mask:
            if request.mask.file is not None:
                files.append(
                    (
                        "mask",
                        (
                            request.mask.filename or "mask.png",
                            request.mask.file,
                            request.mask.content_type or "image/png",
                        ),
                    )
                )
            else:
                mask_fields = {
                    "file_id": request.mask.file_id,
                    "image_url": request.mask.image_url,
                }
                body["mask"] = {k: v for k, v in mask_fields.items() if v is not None}
        if request.output_compression is not None:
            body["output_compression"] = request.output_compression
        if request.output_format:
            body["output_format"] = request.output_format
        if request.partial_images is not None:
            body["partial_images"] = request.partial_images
        if request.quality:
            body["quality"] = request.quality
        if request.size:
            body["size"] = f"{request.size.width}x{request.size.height}"
        elif getattr(request, "size_auto", False):
            body["size"] = "auto"
        if request.user:
            body["user"] = request.user
        if getattr(request, "complexity", None):
            body["complexity"] = request.complexity
        if getattr(request, "encrypted_edit_state", None) is not None:
            body["encrypted_edit_state"] = request.encrypted_edit_state
        if getattr(request, "frame_count", None) is not None:
            body["frame_count"] = request.frame_count
        if getattr(request, "frame_duration_ms", None) is not None:
            body["frame_duration_ms"] = request.frame_duration_ms
        markup = getattr(request, "markup", None)
        if markup is not None:
            if markup.file is not None:
                files.append(
                    (
                        "markup",
                        (
                            markup.filename or "markup.png",
                            markup.file,
                            markup.content_type or "image/png",
                        ),
                    )
                )
            else:
                markup_fields = {
                    "file_id": markup.file_id,
                    "image_url": markup.image_url,
                }
                body["markup"] = {k: v for k, v in markup_fields.items() if v is not None}
        if getattr(request, "safety_identifier", None) is not None:
            body["safety_identifier"] = request.safety_identifier
        store = getattr(request, "store", None)
        if store is not None:
            body["store"] = store
        if getattr(request, "svg", None) is not None:
            body["svg"] = request.svg
        if request.stream:
            body["stream"] = request.stream
        return body, files


__all__ = ["ImageCapabilityMixin", "normalize_image_stream_chunk"]
