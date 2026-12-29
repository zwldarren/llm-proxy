"""Qwen provider adapter — Alibaba Cloud Model Studio (DashScope), China.

Model Studio serves Qwen from regional DashScope domains: OpenAI-compatible Chat
Completions at ``{base_url}/chat/completions``, Responses at ``{base_url}/responses``
(the older ``/api/v2/apps/protocols/...`` path is deprecated), Anthropic Messages at
``{host}/apps/anthropic/v1/messages`` on the site root (``ANTHROPIC_AUTH_TOKEN``
Bearer auth), and embeddings at ``{base_url}/embeddings``. The Anthropic URL derives
from the site root, so dedicated domains and other regions work through a
``base_url`` override; Singapore keys use ``qwen-intl``.

Images use the DashScope-native async task flow for every model, the one path Wan
and Qwen-Image share and the shape ``/v1/images/edits`` maps onto: submit with
``X-DashScope-Async: enable``, poll ``/api/v1/tasks/{task_id}``; task data and image
URLs expire after 24 hours. Speech has no OpenAI-compatible surface, so the
inherited ``/audio/*`` endpoints are blanked.
"""

import asyncio
import base64
import time
from collections.abc import AsyncIterator
from typing import Any

import orjson

from llm_proxy.core.adapter import register_adapter
from llm_proxy.core.exceptions import ProviderError, ValidationError
from llm_proxy.core.request_type import RequestType
from llm_proxy.core.thinking import is_thinking_explicitly_disabled
from llm_proxy.models import (
    InternalEmbeddingRequest,
    InternalEmbeddingResponse,
    InternalImageEditRequest,
    InternalImageRequest,
    InternalImageResponse,
)
from llm_proxy.models.image import ImageData
from llm_proxy.models.types import Usage
from llm_proxy.providers.capabilities.image import ImageStreamEventNormalizer
from llm_proxy.providers.openai_compatible._native import NativePassthroughChatBase

#: DashScope async task statuses that never transition again.
_TERMINAL_TASK_STATUSES: frozenset[str] = frozenset({"SUCCEEDED", "FAILED", "CANCELED", "UNKNOWN"})


def _task_output(body: dict[str, Any]) -> dict[str, Any]:
    """The wanx task ``output`` block, normalized to a dict.

    The block is absent until the task completes, so callers can always ``.get()``.
    """
    return body.get("output") or {}


@register_adapter("qwen")
class QwenAdapter(NativePassthroughChatBase):
    _DEFAULT_PROVIDER_NAME = "qwen"

    #: Branding for the admin provider catalog (GET /api/config/provider-types).
    DISPLAY_NAME_EN = "Qwen (Model Studio)"
    DISPLAY_NAME_ZH = "通义千问 (百炼)"
    LOBE_ICON_ID = "qwen"
    LOBE_ICON_VARIANT = "color"

    DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

    native_protocols = frozenset({"anthropic", "openresponses"})

    #: Anthropic Messages path appended to the site root
    #: (``{host}/apps/anthropic/v1/messages``, see ``_native_root_base_url``).
    ANTHROPIC_MESSAGES_PATH = "/apps/anthropic/v1/messages"

    def native_body_hook(self, body: dict[str, Any]) -> dict[str, Any]:
        body = super().native_body_hook(body)
        # DashScope's Anthropic endpoint silently disables web_search_20250305
        # unless ``system`` carries ``x-anthropic-billing-header:``.
        if "messages" in body and "input" not in body:
            tools = body.get("tools")
            has_ws = isinstance(tools, list) and any(
                isinstance(t, dict) and str(t.get("type", "")).startswith("web_search")
                for t in tools
            )
            if has_ws:
                header_line = "x-anthropic-billing-header: cc_entrypoint=cli;"
                system = body.get("system")
                if isinstance(system, list):
                    already = any(
                        isinstance(b, dict)
                        and "x-anthropic-billing-header:" in str(b.get("text", ""))
                        for b in system
                    )
                    if not already:
                        body["system"] = [{"type": "text", "text": header_line}, *system]
                elif isinstance(system, str):
                    if "x-anthropic-billing-header:" not in system:
                        body["system"] = f"{header_line}\n{system}" if system else header_line
                else:
                    body["system"] = [{"type": "text", "text": header_line}]
        return body

    #: Documented DashScope Chat Completions thinking switches; exempt from
    #: ``unknown_fields_policy``. ``preserve_thinking`` replays historical
    #: ``reasoning_content`` into the next turn's context (Qwen3.6+/3.7/3.8,
    #: kimi-k2.7-code).
    EXEMPT_EXTRA_KEYS = {
        RequestType.CHAT: frozenset({"enable_thinking", "thinking_budget", "preserve_thinking"}),
    }

    def _build_request_body(self, request: Any) -> dict[str, Any]:
        body = super()._build_request_body(request)
        if is_thinking_explicitly_disabled(request):
            # DashScope disables thinking through ``enable_thinking``; its
            # reasoning_effort ladder has no ``none``.
            body["enable_thinking"] = False
            body.pop("reasoning_effort", None)
        if body.get("enable_thinking"):
            tool_choice = body.get("tool_choice")
            if tool_choice in ("required", "any") or isinstance(tool_choice, dict):
                raise ValidationError(
                    message=(
                        "Qwen does not support tool_choice 'required' or an object "
                        "tool_choice while enable_thinking is true; use 'auto' or 'none'."
                    ),
                    status_code=400,
                )
        return body

    #: Wanx image task endpoints on the site root (the compatible-mode alias carries
    #: no image service): ``{root}/api/v1/services/...``.
    IMAGE_GENERATION_PATH = "/api/v1/services/aigc/image-generation/generation"
    IMAGE_TASKS_PATH = "/api/v1/tasks"
    #: Seconds between task-status polls.
    IMAGE_TASK_POLL_INTERVAL: float = 1.0
    #: Poll cap before the task is considered hung (~10 min at 1 s).
    IMAGE_TASK_MAX_POLLS: int = 600

    #: Square pixel sizes map to the recommended DashScope 1K/2K/4K specs. Only wanx
    #: models accept them; qwen-image needs ``{width}*{height}`` pixels.
    _SQUARE_SIZE_SPECS: dict[int, str] = {1024: "1K", 2048: "2K", 4096: "4K"}

    #: DashScope serves no OpenAI-compatible audio endpoint, so blanking the inherited
    #: constants makes every audio method answer a 400 naming the native route.
    SPEECH_ENDPOINT = ""
    TRANSCRIPTION_ENDPOINT = ""
    TRANSLATION_ENDPOINT = ""

    AUDIO_ENDPOINT_HINTS: frozendict[str, str] = frozendict(
        {
            "speech": "DashScope speech synthesis (Qwen-TTS) uses the native "
            "'/api/v1/services/aigc/multimodal-generation/generation' endpoint.",
            "transcription": "Qwen3-ASR-Flash is called through '/chat/completions' "
            "with 'input_audio' content parts.",
            "translation": "Ask for a translation in the prompt instead.",
        }
    )

    #: ``request.extra`` keys that are content rather than ``parameters``: the
    #: top-level ``image`` (and its ``images`` alias) selects the reference images for
    #: image-to-image, which DashScope wants inside ``input.messages[].content``.
    _CONTENT_EXTRA_KEYS: frozenset[str] = frozenset({"image", "images"})

    #: Documented ``dimensions`` values across the DashScope text-embedding family.
    #: Per-model subsets are narrower; the union catches genuine mistakes.
    _EMBEDDING_DIMENSIONS: frozenset[int] = frozenset(
        {2560, 2048, 1536, 1024, 768, 512, 256, 128, 64}
    )

    #: Maximum input rows per request by model prefix (a bare string is one row).
    _EMBEDDING_BATCH_LIMITS: tuple[tuple[str, int], ...] = (
        ("qwen3.7-text-embedding", 20),
        ("text-embedding-v4", 10),
        ("text-embedding-v3", 10),
        ("text-embedding-v2", 25),
        ("text-embedding-v1", 25),
    )

    async def embeddings(
        self, request: InternalEmbeddingRequest, **kwargs: Any
    ) -> InternalEmbeddingResponse:
        self._validate_embedding_request(request)
        return await super().embeddings(request, **kwargs)

    def _validate_embedding_request(self, request: InternalEmbeddingRequest) -> None:
        """Reject dimensions and batch sizes DashScope documents as invalid."""
        dimensions = request.dimensions
        if dimensions is not None and dimensions not in self._EMBEDDING_DIMENSIONS:
            allowed = ", ".join(
                str(value) for value in sorted(self._EMBEDDING_DIMENSIONS, reverse=True)
            )
            raise ValidationError(
                message=f"Invalid dimensions '{dimensions}'. Expected one of: {allowed}",
                code="invalid_request_error",
                status_code=400,
            )
        inputs = request.input
        count = len(inputs) if isinstance(inputs, list) else 1
        for prefix, limit in self._EMBEDDING_BATCH_LIMITS:
            if not (request.model or "").startswith(prefix):
                continue
            if count > limit:
                raise ValidationError(
                    message=(
                        f"{request.model} accepts at most {limit} input rows per request "
                        f"(got {count})"
                    ),
                    code="invalid_request_error",
                    status_code=400,
                )
            return

    def _native_root_base_url(self) -> str:
        """Site root hosting the Anthropic endpoint.

        The configured base_url carries the ``/compatible-mode/v1`` alias (or the
        native ``/api/v1``); the Anthropic endpoint hangs off the bare host.
        """
        base = self._base_url or self.DEFAULT_BASE_URL
        for suffix in ("/compatible-mode/v1", "/api/v1"):
            if base.endswith(suffix):
                return base[: -len(suffix)]
        return base

    #: Responses keeps the ``/compatible-mode/v1`` alias (the older
    #: ``/api/v2/apps/protocols/...`` path is deprecated), unlike Anthropic.
    RESPONSES_ON_CHAT_BASE = True

    def _image_generation_url(self, model: str | None = None) -> str:
        """Submit URL for the native wanx image task endpoint."""
        if "image_generation" in self._endpoint_base_urls:
            return self._resolve_endpoint_url("image_generation", "", model=model)
        return f"{self._native_root_base_url()}{self.IMAGE_GENERATION_PATH}"

    def _image_task_url(self, task_id: str) -> str:
        """Poll URL for a submitted wanx image task."""
        if "image_task" in self._endpoint_base_urls:
            url = self._endpoint_base_urls["image_task"].rstrip("/")
            return url.replace("{task_id}", task_id)
        return f"{self._native_root_base_url()}{self.IMAGE_TASKS_PATH}/{task_id}"

    def _dashscope_image_size(
        self, request: InternalImageRequest | InternalImageEditRequest
    ) -> str | None:
        """Map the OpenAI ``{w}x{h}`` size onto a DashScope size spec.

        Square 1K/2K/4K requests map to the ``1K|2K|4K`` specs for wanx models only;
        qwen-image accepts only ``{width}*{height}``. ``auto``/no size lets the
        provider default (2K) apply.
        """
        if request.size_auto or request.size is None:
            return None
        size = request.size
        if size.width == size.height and request.model.startswith("wan"):
            spec = self._SQUARE_SIZE_SPECS.get(size.width)
            if spec is not None:
                return spec
        return f"{size.width}*{size.height}"

    def _validate_dashscope_image_n(
        self, request: InternalImageRequest | InternalImageEditRequest
    ) -> None:
        """Reject ``n`` values the target image model family cannot produce.

        Only families with a documented cap are checked, so unknown models are left to
        the upstream: Qwen-Image generates 1-6 images, Wan 1-4 (1-12 in sequential
        ``enable_sequential`` mode).
        """
        n = getattr(request, "n", 1)
        if not isinstance(n, int):
            return
        model = request.model or ""
        if model.startswith("qwen-image"):
            maximum = 6
        elif model.startswith("wan"):
            maximum = 12 if request.extra.get("enable_sequential") else 4
        else:
            return
        if not 1 <= n <= maximum:
            raise ValidationError(
                message=f"{model} supports n between 1 and {maximum}",
                code="invalid_request_error",
                status_code=400,
            )

    def _dashscope_generation_images(self, request: InternalImageRequest) -> list[str]:
        """Reference images from the top-level ``image`` / ``images`` extension.

        DashScope takes a public URL, a base64 data URL, or an array of either;
        omitting it means text-to-image. Values pass through verbatim, since the native
        API accepts the same encodings.
        """
        raw = request.extra.get("image")
        if raw is None:
            raw = request.extra.get("images")
        if raw is None:
            return []
        values = [raw] if isinstance(raw, str) else raw
        if not isinstance(values, list):
            raise ValidationError(
                message="image must be a string or an array of strings",
                code="invalid_request_error",
                status_code=400,
            )
        sources: list[str] = []
        for value in values:
            if not isinstance(value, str) or not value:
                raise ValidationError(
                    message=(
                        "image entries must be public image URLs or base64 data URLs, "
                        "not objects or empty strings"
                    ),
                    code="invalid_request_error",
                    status_code=400,
                )
            sources.append(value)
        return sources

    def _build_dashscope_image_body(
        self,
        model: str,
        prompt: str,
        *,
        images: list[str] | None = None,
        request: InternalImageRequest | InternalImageEditRequest,
    ) -> dict[str, Any]:
        """Build the DashScope image task body (single-turn messages shape).

        ``request.extra`` keys (``seed``, ``watermark``, ``thinking_mode``,
        ``bbox_list``, ``enable_sequential``, ...) merge into ``parameters``, except the
        ``_CONTENT_EXTRA_KEYS`` reference images, which belong in the content.
        """
        content: list[dict[str, Any]] = []
        if images:
            content.extend({"image": url} for url in images)
        content.append({"text": prompt})
        parameters: dict[str, Any] = {}
        # Sequential (multi-panel) mode defaults to n=12, so an omitted n would
        # over-deliver against the OpenAI default of 1. Older image models reject an
        # explicit n, so it is only sent when it differs from the default.
        n = getattr(request, "n", 1)
        if n and (n > 1 or request.extra.get("enable_sequential")):
            parameters["n"] = n
        size = self._dashscope_image_size(request)
        if size:
            parameters["size"] = size
        parameters.update(
            {
                key: value
                for key, value in request.extra.items()
                if key not in self._CONTENT_EXTRA_KEYS
            }
        )
        body: dict[str, Any] = {
            "model": model,
            "input": {"messages": [{"role": "user", "content": content}]},
        }
        if parameters:
            body["parameters"] = parameters
        return body

    async def _submit_image_task(self, body: dict[str, Any]) -> str:
        """Submit an async wanx task; return the ``task_id``."""
        headers = self._build_headers()
        headers["X-DashScope-Async"] = "enable"
        response = await self._post_json_response_with_retry(
            self._image_generation_url(model=body.get("model")), headers, body
        )
        output = _task_output(response.json())
        task_id = output.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            raise ProviderError(
                message=f"{self.provider_name} image task submission returned no task_id",
                error_type="api_error",
                status_code=502,
                provider_name=self.provider_name,
            )
        return task_id

    async def _get_json(self, url: str, headers: dict[str, str]) -> dict[str, Any]:
        """GET a JSON resource with the standard retry/error handling."""

        async def _make_request():
            client = await self._get_client()
            response = await client.get(url, headers=headers)
            await self._check_response_status(response)
            return response.json()

        return await self._with_retry(_make_request)

    async def _poll_image_task(self, task_id: str) -> dict[str, Any]:
        """Poll until the task succeeds; raise ProviderError on failure/timeout."""
        url = self._image_task_url(task_id)
        headers = self._build_headers()
        for _ in range(self.IMAGE_TASK_MAX_POLLS):
            await asyncio.sleep(self.IMAGE_TASK_POLL_INTERVAL)
            body = await self._get_json(url, headers)
            status = _task_output(body).get("task_status")
            if status == "SUCCEEDED":
                return body
            if status in _TERMINAL_TASK_STATUSES:
                raise ProviderError(
                    message=(
                        f"{self.provider_name} image task {status.lower()}: "
                        f"{body.get('message') or 'see upstream error'}"
                    ),
                    code=body.get("code"),
                    error_type="api_error",
                    status_code=502,
                    provider_name=self.provider_name,
                )
        raise ProviderError(
            message=f"{self.provider_name} image task {task_id} did not finish in time",
            error_type="api_error",
            status_code=504,
            provider_name=self.provider_name,
        )

    def _parse_image_task_result(self, body: dict[str, Any], model: str) -> InternalImageResponse:
        """Parse the succeeded task body into the unified image response."""
        output = _task_output(body)
        images: list[ImageData] = []
        for choice in output.get("choices") or []:
            content = (choice.get("message") or {}).get("content") or []
            for item in content:
                if isinstance(item, dict) and isinstance(item.get("image"), str):
                    images.append(ImageData(url=item["image"]))
        if not images:
            raise ProviderError(
                message=f"{self.provider_name} image task succeeded without image results",
                error_type="api_error",
                status_code=502,
                provider_name=self.provider_name,
            )
        usage = None
        raw_usage = body.get("usage")
        if isinstance(raw_usage, dict):
            usage = Usage(
                input_tokens=raw_usage.get("input_tokens", 0),
                output_tokens=raw_usage.get("output_tokens", 0),
                total_tokens=raw_usage.get("total_tokens"),
            )
        result = InternalImageResponse(
            created=int(time.time()),
            data=images,
            model=model,
            usage=usage,
            request_id=body.get("request_id"),
        )
        # Stash the raw task body for debugging, deliberately NOT under
        # ``_raw_response_body``: that key is the native-passthrough signal, which
        # would bypass the OpenAI Images serialization of this response.
        result.provider_info["_dashscope_task_body"] = body
        return result

    async def image_generation(
        self, request: InternalImageRequest, **kwargs: Any
    ) -> InternalImageResponse:
        self._validate_dashscope_image_n(request)
        body = self._build_dashscope_image_body(
            request.model,
            request.prompt,
            images=self._dashscope_generation_images(request),
            request=request,
        )
        task_id = await self._submit_image_task(body)
        return self._parse_image_task_result(await self._poll_image_task(task_id), request.model)

    def _dashscope_edit_images(self, request: InternalImageEditRequest) -> list[str]:
        """Map reference images to wanx ``image`` content entries.

        URLs pass through and uploaded files become ``data:`` URLs; File API ids are
        provider-local and cannot be referenced from DashScope, so they are rejected.
        """
        if request.mask is not None and (
            request.mask.file is not None
            or request.mask.image_url is not None
            or request.mask.file_id is not None
        ):
            raise ValidationError(
                message=(
                    "Qwen (wanx) image editing has no mask concept — pass "
                    "bbox_list coordinates via extra parameters instead"
                ),
                code="invalid_request_error",
                status_code=400,
            )
        sources: list[str] = []
        for src in request.images:
            if src.image_url:
                sources.append(src.image_url)
            elif src.file is not None:
                mime = src.content_type or "image/png"
                encoded = base64.b64encode(bytes(src.file)).decode("ascii")
                sources.append(f"data:{mime};base64,{encoded}")
            elif src.file_id:
                raise ValidationError(
                    message=(
                        "Qwen (wanx) image editing needs a public image URL or "
                        "an uploaded file, not a File API id"
                    ),
                    code="invalid_request_error",
                    status_code=400,
                )
            else:
                raise ValidationError(
                    message="Image edit references contain no image data",
                    code="invalid_request_error",
                    status_code=400,
                )
        if not sources:
            raise ValidationError(
                message="Image editing requires at least one reference image",
                code="invalid_request_error",
                status_code=400,
            )
        return sources

    async def image_edit(
        self, request: InternalImageEditRequest, **kwargs: Any
    ) -> InternalImageResponse:
        self._validate_dashscope_image_n(request)
        images = self._dashscope_edit_images(request)
        body = self._build_dashscope_image_body(
            request.model, request.prompt, images=images, request=request
        )
        task_id = await self._submit_image_task(body)
        return self._parse_image_task_result(await self._poll_image_task(task_id), request.model)

    async def _fetch_image_base64(self, img: ImageData) -> str:
        if img.b64_json is not None:
            return img.b64_json
        if not img.url:
            raise ProviderError(
                message="Image task result carried neither b64_json nor a URL",
                error_type="api_error",
                status_code=502,
                provider_name=self.provider_name,
            )
        if img.url.startswith("data:"):
            _header, _sep, payload = img.url.partition(",")
            return payload
        client = await self._get_client()
        response = await client.get(img.url)
        await self._check_response_status(response)
        content = response.content
        if not content:
            raise ProviderError(
                message=f"Failed to download generated image from '{img.url}': empty body",
                error_type="api_error",
                status_code=502,
                provider_name=self.provider_name,
            )
        return base64.b64encode(bytes(content)).decode("ascii")

    def _image_task_stream_events(
        self,
        result: InternalImageResponse,
        *,
        event_prefix: str,
        request: InternalImageRequest | InternalImageEditRequest,
    ) -> AsyncIterator[str]:
        """Emit one spec-complete ``{prefix}.completed`` SSE event per image."""

        async def _generator():
            size = getattr(request, "size", None)
            size_value = f"{size.width}x{size.height}" if size is not None else None
            if size_value is None and getattr(request, "size_auto", False):
                size_value = "auto"
            usage_payload: dict[str, Any] | None = None
            if result.usage is not None:
                usage_payload = {
                    "input_tokens": result.usage.input_tokens,
                    "output_tokens": result.usage.output_tokens,
                    "total_tokens": result.usage.total_tokens,
                    "input_tokens_details": {"text_tokens": 0, "image_tokens": 0},
                }
            for img in result.data:
                b64_json = await self._fetch_image_base64(img)
                normalizer = ImageStreamEventNormalizer(
                    event_prefix=event_prefix,
                    created_at=result.created,
                    background=getattr(request, "background", None),
                    output_format=getattr(request, "output_format", None),
                    quality=getattr(request, "quality", None),
                    size=size_value,
                )
                normalizer.last_b64_json = b64_json
                event = normalizer.complete(usage_payload)
                if event is None:
                    continue
                event_type = event["type"]
                yield f"event: {event_type}\n" + (
                    f"data: {orjson.dumps(event).decode('utf-8')}\n\n"
                )
            yield "data: [DONE]\n\n"

        return _generator()

    async def stream_image_generation(
        self, request: InternalImageRequest, **kwargs: Any
    ) -> AsyncIterator[str]:
        result = await self.image_generation(request, **kwargs)
        return self._image_task_stream_events(
            result, event_prefix="image_generation", request=request
        )

    async def stream_image_edit(
        self, request: InternalImageEditRequest, **kwargs: Any
    ) -> AsyncIterator[str]:
        result = await self.image_edit(request, **kwargs)
        return self._image_task_stream_events(result, event_prefix="image_edit", request=request)


__all__ = ["QwenAdapter"]
