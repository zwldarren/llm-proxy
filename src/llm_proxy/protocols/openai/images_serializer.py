"""OpenAI Images wire format ↔ InternalImageRequest/Response/EditRequest.

Registered as both ``image_generations`` and ``image_edits``.
"""

import re
from typing import Any, cast

from llm_proxy.core.exceptions import ValidationError
from llm_proxy.models.image import (
    ImageEditSource,
    ImageSize,
    InternalImageEditRequest,
    InternalImageRequest,
    InternalImageResponse,
)
from llm_proxy.protocols.registry import register_protocol_serializer
from llm_proxy.protocols.serializer_base import ProtocolSerializer


class BaseOpenAIImagesSerializer(ProtocolSerializer):
    """Shared request parsing and response formatting for the image serializers."""

    # GPT Image accepts arbitrary WIDTHxHEIGHT; only OpenAI's universal constraints are
    # checked (edges divisible by 16, max edge 3840 px, aspect 1:3 to 3:1). Model-specific
    # pixel limits stay with the provider.
    _SIZE_PATTERN = re.compile(r"^(\d{1,4})x(\d{1,4})$")
    _SIZE_MULTIPLE = 16
    _SIZE_MAX_EDGE = 3840
    _SIZE_MAX_RATIO = 3
    _STILL_FORMATS = frozenset({"png", "jpeg", "webp"})
    _OUTPUT_FORMATS = _STILL_FORMATS | frozenset({"gif", "svg"})
    _ENVELOPE_FORMATS = frozenset({"gif", "svg"})

    #: Fields the concrete serializer consumes; every other body key is a provider
    #: extension that rides ``InternalImageRequest.extra`` /
    #: ``InternalImageEditRequest.extra`` to the adapter.
    _KNOWN_FIELDS: frozenset[str] = frozenset()

    @classmethod
    def _parse_extra(cls, data: dict[str, Any]) -> dict[str, Any]:
        """Collect unknown body keys as provider extensions.

        ``None`` values are dropped: adapters merge ``extra`` straight into the
        upstream body (e.g. DashScope's ``parameters`` block), where an explicit
        null is not the same as an omitted field.
        """
        return {
            key: value
            for key, value in data.items()
            if key not in cls._KNOWN_FIELDS and value is not None
        }

    @staticmethod
    def _validate_choice(value: Any, field: str, choices: frozenset[str]) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str) or value not in choices:
            allowed = ", ".join(sorted(choices))
            raise ValidationError(
                message=f"Invalid {field} '{value}'. Expected one of: {allowed}",
                code="invalid_request_error",
                status_code=400,
            )
        return value

    @staticmethod
    def _parse_int_range(
        value: Any,
        *,
        field: str,
        default: int | None,
        minimum: int,
        maximum: int | None = None,
    ) -> int | None:
        if value is None:
            return default
        label = f"between {minimum} and {maximum}" if maximum is not None else f"at least {minimum}"
        try:
            parsed = int(value)
        except (TypeError, ValueError) as exc:
            raise ValidationError(
                message=f"{field} must be an integer {label}",
                code="invalid_request_error",
                status_code=400,
            ) from exc
        if parsed < minimum or (maximum is not None and parsed > maximum):
            raise ValidationError(
                message=f"{field} must be {label}",
                code="invalid_request_error",
                status_code=400,
            )
        return parsed

    def _parse_size(self, size_str: str | None) -> ImageSize | None:
        if size_str is None:
            return None
        if not isinstance(size_str, str) or not size_str:
            raise ValidationError(
                message=f"Invalid size '{size_str}'",
                code="invalid_request_error",
                status_code=400,
            )
        if size_str == "auto":
            return None
        match = self._SIZE_PATTERN.prefixmatch(size_str)
        if match is None:
            raise ValidationError(
                message=(
                    f"Invalid size '{size_str}'. Expected 'auto' or a "
                    "'WIDTHxHEIGHT' resolution (edges divisible by 16)"
                ),
                code="invalid_request_error",
                status_code=400,
            )
        width, height = int(match.group(1)), int(match.group(2))
        if width < self._SIZE_MULTIPLE or height < self._SIZE_MULTIPLE:
            raise ValidationError(
                message=f"Invalid size '{size_str}': edges must be at least "
                f"{self._SIZE_MULTIPLE} pixels",
                code="invalid_request_error",
                status_code=400,
            )
        if width % self._SIZE_MULTIPLE or height % self._SIZE_MULTIPLE:
            raise ValidationError(
                message=f"Invalid size '{size_str}': width and height must be "
                f"divisible by {self._SIZE_MULTIPLE}",
                code="invalid_request_error",
                status_code=400,
            )
        if max(width, height) > self._SIZE_MAX_EDGE:
            raise ValidationError(
                message=f"Invalid size '{size_str}': the maximum supported "
                f"resolution is {self._SIZE_MAX_EDGE}x2160",
                code="invalid_request_error",
                status_code=400,
            )
        if max(width, height) > self._SIZE_MAX_RATIO * min(width, height):
            raise ValidationError(
                message=f"Invalid size '{size_str}': aspect ratio must be between "
                f"1:{self._SIZE_MAX_RATIO} and {self._SIZE_MAX_RATIO}:1",
                code="invalid_request_error",
                status_code=400,
            )
        return ImageSize(width=width, height=height)

    def _format_image_data(self, response: InternalImageResponse) -> dict[str, Any]:
        data = [
            {
                k: v
                for k, v in [
                    ("url", img.url),
                    ("b64_json", img.b64_json),
                    ("revised_prompt", img.revised_prompt),
                    ("encrypted_edit_state", img.encrypted_edit_state),
                ]
                if v is not None
            }
            for img in response.data
        ]
        result: dict[str, Any] = {
            "created": response.created,
            "data": data,
        }
        if response.model:
            result["model"] = response.model
        if response.background:
            result["background"] = response.background
        if response.output_format:
            result["output_format"] = response.output_format
        if response.quality:
            result["quality"] = response.quality
        if response.size:
            result["size"] = response.size
        if response.safety_identifier is not None:
            result["safety_identifier"] = response.safety_identifier
        if response.svg_usage is not None:
            result["svg_usage"] = response.svg_usage
        if response.usage:
            details = response.usage.prompt_tokens_details
            if isinstance(details, dict):
                text_tokens = details.get("text_tokens")
                image_tokens = details.get("image_tokens")
            else:
                text_tokens = getattr(details, "text_tokens", None)
                image_tokens = getattr(details, "image_tokens", None)
            input_tokens_details = {
                "text_tokens": text_tokens or 0,
                "image_tokens": image_tokens or 0,
            }
            usage_body: dict[str, Any] = {
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
                "total_tokens": response.usage.total_tokens,
                "input_tokens_details": input_tokens_details,
            }
            completion_details = response.usage.completion_tokens_details
            if completion_details is not None:
                out_text = getattr(completion_details, "text_tokens", None)
                out_image = getattr(completion_details, "image_tokens", None)
                if out_text is not None or out_image is not None:
                    usage_body["output_tokens_details"] = {
                        "text_tokens": out_text or 0,
                        "image_tokens": out_image or 0,
                    }
            result["usage"] = usage_body
        return result

    def _parse_svg(self, raw_svg: Any) -> dict[str, Any] | None:
        if raw_svg is None:
            return None
        if not isinstance(raw_svg, dict):
            raise ValidationError(
                message="svg must be an object",
                code="invalid_request_error",
                status_code=400,
            )
        return raw_svg

    def _parse_images(self, raw_images: list[dict] | None) -> list[ImageEditSource]:
        if not raw_images:
            return []
        if not all(isinstance(img, dict) for img in raw_images):
            raise ValidationError(
                message="images must contain image objects",
                code="invalid_request_error",
                status_code=400,
            )
        return [
            ImageEditSource(
                file_id=img.get("file_id"),
                image_url=img.get("image_url"),
                file=img.get("file"),
                filename=img.get("filename"),
                content_type=img.get("content_type"),
            )
            for img in raw_images
        ]

    def _parse_mask(self, raw_mask: dict | None) -> ImageEditSource | None:
        if not raw_mask:
            return None
        if not isinstance(raw_mask, dict):
            raise ValidationError(
                message="mask must be an object",
                code="invalid_request_error",
                status_code=400,
            )
        return ImageEditSource(
            file_id=raw_mask.get("file_id"),
            image_url=raw_mask.get("image_url"),
            file=raw_mask.get("file"),
            filename=raw_mask.get("filename"),
            content_type=raw_mask.get("content_type"),
        )


@register_protocol_serializer("image_generations")
class ImageGenerationsSerializer(BaseOpenAIImagesSerializer):
    _KNOWN_FIELDS = frozenset(
        {
            "prompt",
            "model",
            "n",
            "quality",
            "response_format",
            "size",
            "style",
            "user",
            "background",
            "moderation",
            "output_format",
            "output_compression",
            "complexity",
            "frame_count",
            "frame_duration_ms",
            "partial_images",
            "stream",
            "safety_identifier",
            "svg",
        }
    )

    @property
    def protocol_name(self) -> str:
        return "image_generations"

    def _validate_output_format_constraints(
        self,
        *,
        output_format: str | None,
        n: int,
        stream: bool,
        partial_images: int | None,
        output_compression: int | None,
        frame_count: int | None,
        frame_duration_ms: int | None,
    ) -> None:
        """Enforce the GPT Image 2.6 cross-field rules for gif/svg output."""
        has_frame_params = frame_count is not None or frame_duration_ms is not None
        if has_frame_params and output_format != "gif":
            raise ValidationError(
                message=(
                    "frame_count and frame_duration_ms are for GIF output only; "
                    f"output_format is {output_format!r}"
                ),
                code="invalid_request_error",
                status_code=400,
            )
        if output_format not in self._ENVELOPE_FORMATS:
            return
        unsupported = []
        if stream:
            unsupported.append("stream")
        if partial_images:
            # 0 means "no partial images", so only a positive count contradicts.
            unsupported.append("partial_images")
        if output_compression is not None:
            unsupported.append("output_compression")
        if unsupported:
            raise ValidationError(
                message=(
                    f"output_format '{output_format}' does not support {', '.join(unsupported)}"
                ),
                code="invalid_request_error",
                status_code=400,
            )
        if output_format == "svg" and n != 1:
            raise ValidationError(
                message="output_format 'svg' requires n to be 1",
                code="invalid_request_error",
                status_code=400,
            )

    def parse_request(self, data: dict[str, Any]) -> InternalImageRequest:
        size_raw = data.get("size")
        size = self._parse_size(size_raw)
        quality = self._validate_choice(
            data.get("quality"),
            "quality",
            frozenset({"standard", "hd", "low", "medium", "high", "xhigh", "max", "auto"}),
        )
        style = self._validate_choice(data.get("style"), "style", frozenset({"vivid", "natural"}))
        response_format = self._validate_choice(
            data.get("response_format"), "response_format", frozenset({"url", "b64_json"})
        )
        background = self._validate_choice(
            data.get("background"), "background", frozenset({"transparent", "opaque", "auto"})
        )
        moderation = self._validate_choice(
            data.get("moderation"), "moderation", frozenset({"low", "auto"})
        )
        output_format = self._validate_choice(
            data.get("output_format"), "output_format", self._OUTPUT_FORMATS
        )
        complexity = self._validate_choice(
            data.get("complexity"), "complexity", frozenset({"low", "medium", "high"})
        )
        n = self._parse_int_range(data.get("n"), field="n", default=1, minimum=1, maximum=12) or 1
        stream = bool(data.get("stream", False))
        output_compression = self._parse_int_range(
            data.get("output_compression"),
            field="output_compression",
            default=None,
            minimum=0,
            maximum=100,
        )
        partial_images = self._parse_int_range(
            data.get("partial_images"),
            field="partial_images",
            default=None,
            minimum=0,
            maximum=3,
        )
        frame_count = self._parse_int_range(
            data.get("frame_count"), field="frame_count", default=None, minimum=2, maximum=16
        )
        frame_duration_ms = self._parse_int_range(
            data.get("frame_duration_ms"),
            field="frame_duration_ms",
            default=None,
            minimum=20,
        )
        svg = self._parse_svg(data.get("svg"))
        self._validate_output_format_constraints(
            output_format=output_format,
            n=n,
            stream=stream,
            partial_images=partial_images,
            output_compression=output_compression,
            frame_count=frame_count,
            frame_duration_ms=frame_duration_ms,
        )
        return InternalImageRequest(
            model=data.get("model", ""),
            prompt=data.get("prompt", ""),
            stream=stream,
            n=n,
            size=size,
            size_auto=size_raw == "auto",
            quality=quality,
            style=style,
            response_format=response_format or "url",
            user=data.get("user"),
            background=background,
            moderation=moderation,
            output_compression=output_compression,
            output_format=output_format,
            complexity=complexity,
            frame_count=frame_count,
            frame_duration_ms=frame_duration_ms,
            partial_images=partial_images,
            safety_identifier=data.get("safety_identifier"),
            svg=svg,
            extra=self._parse_extra(data),
        )

    def format_response(self, response: object, context=None) -> dict[str, Any]:
        if isinstance(response, InternalImageResponse):
            return self._format_image_data(response)
        if isinstance(response, dict):
            return cast("dict[str, Any]", response)
        return {"error": "Invalid response type"}


@register_protocol_serializer("image_edits")
class ImageEditsSerializer(BaseOpenAIImagesSerializer):
    _KNOWN_FIELDS = frozenset(
        {
            "prompt",
            "model",
            "images",
            "mask",
            "background",
            "input_fidelity",
            "moderation",
            "n",
            "response_format",
            "output_compression",
            "output_format",
            "partial_images",
            "quality",
            "size",
            "user",
            "stream",
            "complexity",
            "encrypted_edit_state",
            "frame_count",
            "frame_duration_ms",
            "markup",
            "previous_request_id",
            "safety_identifier",
            "store",
            "svg",
        }
    )

    @property
    def protocol_name(self) -> str:
        return "image_edits"

    def _validate_edit_output_constraints(
        self,
        *,
        output_format: str | None,
        n: int,
        stream: bool,
        partial_images: int | None,
        output_compression: int | None,
        frame_count: int | None,
        frame_duration_ms: int | None,
        has_mask: bool,
        has_markup: bool,
    ) -> None:
        has_frame_params = frame_count is not None or frame_duration_ms is not None
        if has_frame_params and output_format != "gif":
            raise ValidationError(
                message=(
                    "frame_count and frame_duration_ms are for GIF output only; "
                    f"output_format is {output_format!r}"
                ),
                code="invalid_request_error",
                status_code=400,
            )
        if has_mask and has_markup:
            raise ValidationError(
                message="mask and markup cannot be combined",
                code="invalid_request_error",
                status_code=400,
            )
        if output_format == "gif" and has_mask:
            raise ValidationError(
                message="output_format 'gif' does not support mask",
                code="invalid_request_error",
                status_code=400,
            )
        if output_format not in self._ENVELOPE_FORMATS:
            return
        unsupported = []
        if stream:
            unsupported.append("stream")
        if partial_images:
            unsupported.append("partial_images")
        if output_compression is not None:
            unsupported.append("output_compression")
        if unsupported:
            raise ValidationError(
                message=(
                    f"output_format '{output_format}' does not support {', '.join(unsupported)}"
                ),
                code="invalid_request_error",
                status_code=400,
            )
        if output_format == "svg" and n != 1:
            raise ValidationError(
                message="output_format 'svg' requires n to be 1",
                code="invalid_request_error",
                status_code=400,
            )

    def parse_request(self, data: dict[str, Any]) -> InternalImageEditRequest:
        size = self._parse_size(data.get("size"))
        size_raw = data.get("size")

        n = self._parse_int_range(data.get("n"), field="n", default=1, minimum=1, maximum=12) or 1
        quality = self._validate_choice(
            data.get("quality"),
            "quality",
            frozenset({"standard", "low", "medium", "high", "xhigh", "max", "auto"}),
        )
        background = self._validate_choice(
            data.get("background"), "background", frozenset({"transparent", "opaque", "auto"})
        )
        input_fidelity = self._validate_choice(
            data.get("input_fidelity"), "input_fidelity", frozenset({"low", "high"})
        )
        moderation = self._validate_choice(
            data.get("moderation"), "moderation", frozenset({"low", "auto"})
        )
        complexity = self._validate_choice(
            data.get("complexity"), "complexity", frozenset({"low", "medium", "high"})
        )
        output_format = self._validate_choice(
            data.get("output_format"), "output_format", self._OUTPUT_FORMATS
        )
        response_format = self._validate_choice(
            data.get("response_format"), "response_format", frozenset({"url", "b64_json"})
        )
        stream = bool(data.get("stream", False))
        output_compression = self._parse_int_range(
            data.get("output_compression"),
            field="output_compression",
            default=None,
            minimum=0,
            maximum=100,
        )
        partial_images = self._parse_int_range(
            data.get("partial_images"),
            field="partial_images",
            default=None,
            minimum=0,
            maximum=3,
        )
        frame_count = self._parse_int_range(
            data.get("frame_count"), field="frame_count", default=None, minimum=2, maximum=16
        )
        frame_duration_ms = self._parse_int_range(
            data.get("frame_duration_ms"),
            field="frame_duration_ms",
            default=None,
            minimum=20,
        )

        # JSON bodies carry ``images``; multipart ``image``/``image[]``
        # uploads are handled by the endpoint.
        images = self._parse_images(data.get("images"))
        mask = self._parse_mask(data.get("mask"))
        markup = self._parse_mask(data.get("markup"))
        previous_request_id = data.get("previous_request_id")
        if not images and not previous_request_id:
            raise ValidationError(
                message="images is required unless previous_request_id is provided",
                code="invalid_request_error",
                status_code=400,
            )
        self._validate_edit_output_constraints(
            output_format=output_format,
            n=n,
            stream=stream,
            partial_images=partial_images,
            output_compression=output_compression,
            frame_count=frame_count,
            frame_duration_ms=frame_duration_ms,
            has_mask=mask is not None,
            has_markup=markup is not None,
        )
        store_value = data.get("store")
        store = store_value if isinstance(store_value, bool) else None

        return InternalImageEditRequest(
            model=data.get("model", ""),
            prompt=data.get("prompt", ""),
            images=images,
            mask=mask,
            stream=stream,
            background=background,
            input_fidelity=input_fidelity,
            moderation=moderation,
            n=n,
            response_format=response_format,
            output_compression=output_compression,
            output_format=output_format,
            partial_images=partial_images,
            quality=quality,
            size=size,
            size_auto=size_raw == "auto",
            user=data.get("user"),
            complexity=complexity,
            encrypted_edit_state=data.get("encrypted_edit_state"),
            frame_count=frame_count,
            frame_duration_ms=frame_duration_ms,
            markup=markup,
            previous_request_id=previous_request_id,
            safety_identifier=data.get("safety_identifier"),
            store=store,
            svg=self._parse_svg(data.get("svg")),
            extra=self._parse_extra(data),
        )

    def format_response(self, response: object, context=None) -> dict[str, Any]:
        if isinstance(response, InternalImageResponse):
            return self._format_image_data(response)
        if isinstance(response, dict):
            return cast("dict[str, Any]", response)
        return {"error": "Invalid response type"}


__all__ = [
    "ImageGenerationsSerializer",
    "ImageEditsSerializer",
]
