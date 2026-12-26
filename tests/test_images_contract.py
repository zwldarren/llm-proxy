"""Regression tests for the OpenAI Images HTTP contract."""

from tempfile import SpooledTemporaryFile
from types import SimpleNamespace

import orjson
import pytest
from pydantic import ValidationError as PydanticValidationError
from starlette.datastructures import FormData, UploadFile

from llm_proxy.core.exceptions import ValidationError
from llm_proxy.models.image import ImageData, ImageEditSource, InternalImageResponse
from llm_proxy.models.types import CompletionTokensDetails, PromptTokensDetails, Usage
from llm_proxy.protocols.openai.images_edits_handler import parse_image_edit_request
from llm_proxy.protocols.openai.images_serializer import (
    ImageEditsSerializer,
    ImageGenerationsSerializer,
)
from llm_proxy.protocols.openai.schemas import (
    ImageEditRequestSchema,
    ImageGenerationRequestSchema,
)
from llm_proxy.providers.capabilities.image import normalize_image_stream_chunk
from llm_proxy.providers.openai_compatible._base import OpenAICompatibleBase


def test_generation_accepts_auto_size_and_rejects_invalid_values():
    request = ImageGenerationRequestSchema.model_validate({"prompt": "cat", "size": "auto"})
    assert request.size == "auto"

    with pytest.raises(PydanticValidationError):
        ImageGenerationRequestSchema.model_validate({"prompt": "cat", "n": 0})
    with pytest.raises(PydanticValidationError):
        ImageGenerationRequestSchema.model_validate({"prompt": "cat", "n": 13})


def test_generation_accepts_provider_extension_fields():
    """Vendor extension fields are not rejected by the request schema.

    OpenAI-compatible image upstreams document extra fields flat on the body
    (DashScope's ``image`` for image-to-image, ``prompt_extend``,
    ``negative_prompt``, ``seed``, ``watermark``), and the OpenAI SDK exposes no
    ``extra_body`` for images.
    """
    request = ImageGenerationRequestSchema.model_validate(
        {"prompt": "cat", "image": "https://example.com/a.png", "prompt_extend": True}
    )
    assert request.model_extra == {
        "image": "https://example.com/a.png",
        "prompt_extend": True,
    }


def test_edit_requires_at_least_one_json_image():
    with pytest.raises(PydanticValidationError):
        ImageEditRequestSchema.model_validate({"prompt": "edit", "images": []})


def test_edit_accepts_sdk_size_and_quality_values():
    # The official SDK allows 256x256/512x512 for edits; GPT Image 2/2.5 also
    # accept custom 16-multiple resolutions such as 1792x1024.
    request = ImageEditRequestSchema.model_validate(
        {
            "prompt": "edit",
            "images": [{"image_url": "https://example.com/a.png"}],
            "size": "256x256",
            "quality": "standard",
        }
    )
    assert request.size == "256x256"
    assert request.quality == "standard"

    with pytest.raises(PydanticValidationError):
        ImageEditRequestSchema.model_validate(
            {
                "prompt": "edit",
                "images": [{"image_url": "https://example.com/a.png"}],
                "size": "1024",  # not a WIDTHxHEIGHT pair
            }
        )


def test_edit_rejects_singular_image_json_field():
    # The JSON body uses the ``images`` array; a singular ``image`` object is
    # not part of the OpenAI contract and must be rejected.
    with pytest.raises(PydanticValidationError):
        ImageEditRequestSchema.model_validate(
            {"prompt": "edit", "image": {"image_url": "https://example.com/a.png"}}
        )


def test_generation_accepts_gpt_image_2_5_quality_and_custom_sizes():
    """GPT Image 2.5 adds the xhigh/max quality tiers and custom resolutions."""
    request = ImageGenerationRequestSchema.model_validate(
        {"prompt": "cat", "quality": "xhigh", "size": "2048x2048"}
    )
    assert request.quality == "xhigh"
    assert request.size == "2048x2048"

    request = ImageGenerationRequestSchema.model_validate(
        {"prompt": "cat", "quality": "max", "size": "3840x2160"}
    )
    assert request.quality == "max"
    assert request.size == "3840x2160"


@pytest.mark.parametrize(
    "size",
    ["1500x1500", "4000x2000", "4000x1000", "100x100", "2048", "2048x2048x2", "nonsense"],
)
def test_generation_rejects_invalid_custom_sizes(size):
    """Sizes violating OpenAI's universal resolution contract are rejected.

    1500x1500 is not 16-divisible, 4000x2000 exceeds the 3840 edge cap, and
    4000x1000 exceeds the 3:1 aspect ratio limit.
    """
    serializer = ImageGenerationsSerializer()
    with pytest.raises(ValidationError) as exc_info:
        serializer.parse_request({"prompt": "cat", "size": size})
    assert exc_info.value.status_code == 400


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        ("1024x1024", (1024, 1024)),  # legacy square
        ("1792x1024", (1792, 1024)),  # dall-e-3 landscape
        ("2048x1152", (2048, 1152)),  # 2K landscape
        ("3840x2160", (3840, 2160)),  # 4K landscape
        ("2160x3840", (2160, 3840)),  # 4K portrait
        ("3840x1280", (3840, 1280)),  # 3:1 ratio boundary
        ("1536x864", (1536, 864)),  # docs example
    ],
)
def test_generation_accepts_valid_custom_sizes(size, expected):
    serializer = ImageGenerationsSerializer()
    result = serializer.parse_request({"prompt": "cat", "size": size})
    assert result.size is not None
    assert (result.size.width, result.size.height) == expected


def test_gpt_image_2_5_request_forwards_quality_and_custom_size():
    """New GPT Image 2.5 parameters survive the full outbound translation."""
    serializer = ImageGenerationsSerializer()
    internal = serializer.parse_request(
        {
            "prompt": "a cat astronaut",
            "model": "gpt-image-2.5-flare",
            "quality": "max",
            "size": "3840x2160",
            "background": "transparent",
            "output_format": "webp",
            "stream": True,
        }
    )
    adapter = OpenAICompatibleBase(api_key="test-key", base_url="https://api.openai.com/v1")
    outbound = adapter._build_outbound_body(internal, request_type="image_generation")
    assert outbound.json_body["model"] == "gpt-image-2.5-flare"
    assert outbound.json_body["quality"] == "max"
    assert outbound.json_body["size"] == "3840x2160"
    assert outbound.json_body["background"] == "transparent"
    assert outbound.json_body["output_format"] == "webp"


def test_edit_accepts_gpt_image_2_5_quality():
    """The edits endpoint accepts the xhigh/max quality tiers too."""
    request = ImageEditRequestSchema.model_validate(
        {
            "prompt": "edit",
            "images": [{"image_url": "https://example.com/a.png"}],
            "quality": "xhigh",
            "size": "2048x2048",
        }
    )
    assert request.quality == "xhigh"
    assert request.size == "2048x2048"


def test_generation_forwards_gpt_image_2_6_gif_params():
    """GIF output keeps its animation controls all the way to the upstream body."""
    request = ImageGenerationRequestSchema.model_validate(
        {
            "prompt": "a looping mascot",
            "model": "gpt-image-2.6-flare",
            "output_format": "gif",
            "frame_count": 16,
            "frame_duration_ms": 120,
            "complexity": "low",
        }
    )
    assert request.output_format == "gif"

    internal = ImageGenerationsSerializer().parse_request(request.model_dump(exclude_none=True))
    assert internal.frame_count == 16
    assert internal.frame_duration_ms == 120
    assert internal.complexity == "low"
    # Frame controls are first-class fields, so they survive the adapter's
    # unknown-fields policy instead of riding ``extra``.
    assert internal.extra == {}

    adapter = OpenAICompatibleBase(api_key="test-key", base_url="https://api.openai.com/v1")
    outbound = adapter._build_outbound_body(internal, request_type="image_generation")
    assert outbound.json_body["output_format"] == "gif"
    assert outbound.json_body["frame_count"] == 16
    assert outbound.json_body["frame_duration_ms"] == 120
    assert outbound.json_body["complexity"] == "low"


def test_generation_accepts_svg_with_single_image():
    serializer = ImageGenerationsSerializer()
    result = serializer.parse_request(
        {"prompt": "a logo", "model": "gpt-image-2.6-sunburst", "output_format": "svg"}
    )
    assert result.output_format == "svg"
    assert result.n == 1

    with pytest.raises(ValidationError) as excinfo:
        serializer.parse_request({"prompt": "a logo", "output_format": "svg", "n": 2})
    assert "requires n to be 1" in str(excinfo.value)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("stream", True),
        ("partial_images", 1),
        ("output_compression", 80),
    ],
)
@pytest.mark.parametrize("output_format", ["gif", "svg"])
def test_generation_rejects_streaming_and_compression_for_gif_svg(output_format, field, value):
    serializer = ImageGenerationsSerializer()
    with pytest.raises(ValidationError) as excinfo:
        serializer.parse_request({"prompt": "x", "output_format": output_format, field: value})
    assert f"output_format '{output_format}' does not support {field}" in str(excinfo.value)


def test_generation_allows_zero_partial_images_for_gif():
    """`partial_images: 0` already means none, so it does not contradict GIF."""
    serializer = ImageGenerationsSerializer()
    result = serializer.parse_request({"prompt": "x", "output_format": "gif", "partial_images": 0})
    assert result.partial_images == 0


def test_generation_rejects_frame_params_without_gif_output():
    serializer = ImageGenerationsSerializer()
    with pytest.raises(ValidationError) as excinfo:
        serializer.parse_request({"prompt": "x", "output_format": "webp", "frame_count": 9})
    assert "frame_count and frame_duration_ms are for GIF output only" in str(excinfo.value)

    with pytest.raises(ValidationError) as frame_range:
        serializer.parse_request({"prompt": "x", "output_format": "gif", "frame_count": 1})
    assert "frame_count must be between 2 and 16" in str(frame_range.value)

    with pytest.raises(ValidationError) as too_many:
        serializer.parse_request({"prompt": "x", "output_format": "gif", "frame_count": 17})
    assert "frame_count must be between 2 and 16" in str(too_many.value)

    # The spec caps the encoded delay at 655,350 ms but sets no 2,000 ms request cap.
    long_duration = serializer.parse_request(
        {"prompt": "x", "output_format": "gif", "frame_duration_ms": 5000}
    )
    assert long_duration.frame_duration_ms == 5000


@pytest.mark.parametrize("output_format", ["gif", "svg"])
def test_edits_accept_animated_and_vector_formats_with_constraints(output_format):
    schema = ImageEditRequestSchema.model_validate(
        {
            "prompt": "edit",
            "images": [{"image_url": "https://example.com/a.png"}],
            "output_format": output_format,
        }
    )
    assert schema.output_format == output_format
    internal = ImageEditsSerializer().parse_request(
        {
            "prompt": "edit",
            "images": [{"image_url": "https://example.com/a.png"}],
            "output_format": output_format,
        }
    )
    assert internal.output_format == output_format

    with pytest.raises(ValidationError, match="does not support stream"):
        ImageEditsSerializer().parse_request(
            {
                "prompt": "edit",
                "images": [{"image_url": "https://example.com/a.png"}],
                "output_format": output_format,
                "stream": True,
            }
        )


def test_edit_gif_rejects_mask_and_svg_requires_n_one():
    with pytest.raises(ValidationError, match="does not support mask"):
        ImageEditsSerializer().parse_request(
            {
                "prompt": "edit",
                "images": [{"image_url": "https://example.com/a.png"}],
                "mask": {"file_id": "m1"},
                "output_format": "gif",
            }
        )
    with pytest.raises(ValidationError, match="requires n to be 1"):
        ImageEditsSerializer().parse_request(
            {
                "prompt": "edit",
                "images": [{"image_url": "https://example.com/a.png"}],
                "output_format": "svg",
                "n": 2,
            }
        )


def test_edit_request_fields_and_store_false_reach_the_outbound_body():
    data = {
        "model": "gpt-image-2.6-sunburst",
        "prompt": "edit",
        "images": [{"file_id": "file-in"}],
        "store": False,
        "complexity": "high",
        "safety_identifier": "user-1",
        "svg": {"model": "svg-author", "reasoning": {"effort": "low"}},
        "output_format": "gif",
        "frame_count": 16,
        "frame_duration_ms": 5000,
    }
    schema = ImageEditRequestSchema.model_validate(data)
    internal = ImageEditsSerializer().parse_request(schema.model_dump(exclude_none=True))
    adapter = OpenAICompatibleBase(api_key="test-key", base_url="https://api.openai.com/v1")
    body = adapter._build_outbound_body(internal, request_type="image_edit").json_body
    assert body["store"] is False
    assert body["complexity"] == "high"
    assert body["safety_identifier"] == "user-1"
    assert body["svg"] == {"model": "svg-author", "reasoning": {"effort": "low"}}
    assert body["output_format"] == "gif"
    assert body["frame_count"] == 16
    assert body["frame_duration_ms"] == 5000


def test_edit_continuation_accepts_no_images_and_omits_them_upstream():
    schema = ImageEditRequestSchema.model_validate(
        {
            "model": "gpt-image-2.6-sunburst",
            "prompt": "continue",
            "previous_request_id": "req-prev",
            "store": False,
        }
    )
    internal = ImageEditsSerializer().parse_request(schema.model_dump(exclude_none=True))
    adapter = OpenAICompatibleBase(api_key="test-key", base_url="https://api.openai.com/v1")
    body = adapter._build_outbound_body(internal, request_type="image_edit").json_body
    assert body["previous_request_id"] == "req-prev"
    assert body["store"] is False
    assert "images" not in body

    with pytest.raises(PydanticValidationError, match="images is required"):
        ImageEditRequestSchema.model_validate({"model": "m", "prompt": "edit", "store": False})


def test_generation_safety_identifier_and_svg_reach_the_outbound_body():
    internal = ImageGenerationsSerializer().parse_request(
        {
            "prompt": "a logo",
            "model": "gpt-image-2.6-sunburst",
            "output_format": "svg",
            "safety_identifier": "user-1",
            "svg": {"model": "svg-author"},
        }
    )
    adapter = OpenAICompatibleBase(api_key="test-key", base_url="https://api.openai.com/v1")
    body = adapter._build_outbound_body(internal, request_type="image_generation").json_body
    assert body["safety_identifier"] == "user-1"
    assert body["svg"] == {"model": "svg-author"}


@pytest.mark.asyncio
async def test_edit_multipart_parser_preserves_repeated_image_files():
    with SpooledTemporaryFile() as file_a, SpooledTemporaryFile() as file_b:
        file_a.write(b"a")
        file_a.seek(0)
        file_b.write(b"b")
        file_b.seek(0)
        image_a = UploadFile(file_a, filename="a.png", headers={"content-type": "image/png"})
        image_b = UploadFile(file_b, filename="b.jpg", headers={"content-type": "image/jpeg"})
        request = SimpleNamespace(
            headers={"content-type": "multipart/form-data; boundary=test"},
            form=lambda: None,
        )

        async def form():
            return FormData(
                [
                    ("model", "gpt-image-1"),
                    ("prompt", "add a hat"),
                    ("image[]", image_a),
                    ("image[]", image_b),
                ]
            )

        request.form = form
        parsed = await parse_image_edit_request(request)
    assert parsed.prompt == "add a hat"
    assert len(parsed.images) == 2
    assert parsed.images[0]["file"] == b"a"
    assert parsed.images[1]["filename"] == "b.jpg"


def test_image_response_includes_required_input_token_details():
    serializer = ImageGenerationsSerializer()
    response = InternalImageResponse(
        created=123,
        data=[ImageData(url="https://example.com/a.png")],
        usage=Usage(
            input_tokens=10,
            output_tokens=20,
            total_tokens=30,
            prompt_tokens_details=PromptTokensDetails(text_tokens=7, image_tokens=3),
        ),
    )
    body = serializer.format_response(response)
    assert body["usage"]["input_tokens_details"] == {"text_tokens": 7, "image_tokens": 3}


def test_image_edit_outbound_body_uses_multipart_for_uploaded_images():
    adapter = OpenAICompatibleBase(api_key="test-key", base_url="https://api.openai.com/v1")
    request = SimpleNamespace(
        model="gpt-image-1",
        prompt="edit",
        images=[ImageEditSource(file=b"png-data", filename="source.png", content_type="image/png")],
        mask=None,
        background=None,
        input_fidelity=None,
        moderation=None,
        n=1,
        output_compression=None,
        output_format=None,
        partial_images=None,
        quality=None,
        size=None,
        user=None,
        stream=False,
        extra={},
    )
    outbound = adapter._build_outbound_body(request, request_type="image_edit")
    assert outbound.json_body is None
    assert outbound.form_data is not None
    assert outbound.files == [("image[]", ("source.png", b"png-data", "image/png"))]


def test_gemini_image_stream_is_normalized_to_openai_events():
    chunk = (
        "data: "
        + orjson.dumps(
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [{"inlineData": {"mimeType": "image/png", "data": "abc"}}]
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 4,
                    "candidatesTokenCount": 2,
                    "totalTokenCount": 6,
                },
            }
        ).decode()
        + "\n\n"
    )
    normalized = normalize_image_stream_chunk(chunk, created_at=123)
    assert len(normalized) == 2
    assert normalized[0]["type"] == "image_generation.partial_image"
    assert normalized[0]["b64_json"] == "abc"
    assert normalized[1]["type"] == "image_generation.completed"
    assert "usageMetadata" not in normalized[1]
    assert normalized[1]["usage"]["input_tokens"] == 4
    # The completed event carries the final image per the OpenAI spec.
    assert normalized[1]["b64_json"] == "abc"


def test_gemini_image_stream_no_space_sse_is_normalized():
    """Kimi-style no-space ``data:{...}`` framing must parse identically."""
    payload = orjson.dumps(
        {
            "candidates": [
                {"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": "abc"}}]}}
            ],
            "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 2},
        }
    ).decode()
    normalized = normalize_image_stream_chunk(f"data:{payload}\n\n", created_at=123)
    assert len(normalized) == 2
    assert normalized[0]["type"] == "image_generation.partial_image"
    assert normalized[1]["type"] == "image_generation.completed"
    assert normalized[1]["usage"]["total_tokens"] == 6


def test_edit_stream_events_pass_through_unchanged():
    chunk = (
        "event: image_edit.partial_image\n"
        "data: "
        + orjson.dumps(
            {
                "type": "image_edit.partial_image",
                "b64_json": "partial",
                "partial_image_index": 0,
            }
        ).decode()
        + "\n\n"
        "event: image_edit.completed\n"
        "data: "
        + orjson.dumps(
            {
                "type": "image_edit.completed",
                "b64_json": "final",
                "usage": {
                    "input_tokens": 5,
                    "output_tokens": 7,
                    "total_tokens": 12,
                    "input_tokens_details": {"text_tokens": 2, "image_tokens": 3},
                },
            }
        ).decode()
        + "\n\n"
    )
    normalized = normalize_image_stream_chunk(chunk, created_at=123)
    assert [event["type"] for event in normalized] == [
        "image_edit.partial_image",
        "image_edit.completed",
    ]
    assert normalized[0]["created_at"] == 123
    assert normalized[1]["b64_json"] == "final"
    assert normalized[1]["usage"]["input_tokens_details"] == {"text_tokens": 2, "image_tokens": 3}


def test_usage_tracker_observes_edit_completed():
    from llm_proxy.billing.image_stream_usage import ImageStreamUsageTracker

    tracker = ImageStreamUsageTracker()
    tracker.observe(
        "event: image_edit.completed\n"
        "data: "
        + orjson.dumps(
            {
                "type": "image_edit.completed",
                "b64_json": "final",
                "usage": {
                    "input_tokens": 5,
                    "output_tokens": 7,
                    "total_tokens": 12,
                    "input_tokens_details": {"text_tokens": 2, "image_tokens": 3},
                },
            }
        ).decode()
        + "\n\n"
    )
    assert tracker.images_completed == 1
    assert tracker.captured_usage["input_tokens"] == 5


def test_gemini_split_chunk_completed_keeps_final_image_metadata_and_usage():
    from llm_proxy.providers.capabilities.image import ImageStreamEventNormalizer

    normalizer = ImageStreamEventNormalizer(
        event_prefix="image_generation",
        created_at=123,
        background="opaque",
        output_format="webp",
        quality="high",
        size="1024x1024",
    )
    image_chunk = (
        "data: "
        + orjson.dumps(
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [{"inlineData": {"mimeType": "image/webp", "data": "QUJD"}}]
                        }
                    }
                ]
            }
        ).decode()
        + "\n\n"
    )
    usage_chunk = (
        "data: "
        + orjson.dumps(
            {
                "usageMetadata": {
                    "promptTokenCount": 4,
                    "candidatesTokenCount": 2,
                    "totalTokenCount": 6,
                }
            }
        ).decode()
        + "\n\n"
    )
    partials = normalizer.process_chunk(image_chunk)
    completed = normalizer.process_chunk(usage_chunk)
    assert len(partials) == 1
    assert partials[0]["type"] == "image_generation.partial_image"
    assert partials[0]["b64_json"] == "QUJD"
    assert partials[0]["background"] == "opaque"
    assert partials[0]["output_format"] == "webp"
    assert partials[0]["quality"] == "high"
    assert partials[0]["size"] == "1024x1024"
    assert partials[0]["partial_image_index"] == 0
    assert len(completed) == 1
    final = completed[0]
    assert final["type"] == "image_generation.completed"
    assert final["b64_json"] == "QUJD"
    assert final["background"] == "opaque"
    assert final["output_format"] == "webp"
    assert final["quality"] == "high"
    assert final["size"] == "1024x1024"
    assert final["usage"]["total_tokens"] == 6


def test_image_stream_done_fallback_is_spec_complete():
    from llm_proxy.providers.capabilities.image import ImageStreamEventNormalizer

    normalizer = ImageStreamEventNormalizer(
        event_prefix="image_edit",
        created_at=55,
        background="transparent",
        output_format="png",
        quality="high",
        size="auto",
    )
    normalizer.process_chunk(
        "event: image_edit.partial_image\n"
        "data: "
        + orjson.dumps(
            {
                "type": "image_edit.partial_image",
                "b64_json": "Rk9P",
                "partial_image_index": 0,
            }
        ).decode()
        + "\n\n"
    )
    fallback = normalizer.finalize()
    assert fallback is not None
    assert fallback["type"] == "image_edit.completed"
    assert fallback["b64_json"] == "Rk9P"
    assert fallback["background"] == "transparent"
    assert fallback["output_format"] == "png"
    assert fallback["quality"] == "high"
    assert fallback["size"] == "auto"
    assert fallback["usage"]["input_tokens"] == 0


def test_image_response_preserves_full_current_fields():
    serializer = ImageGenerationsSerializer()
    response = InternalImageResponse(
        created=123,
        model="gpt-image-2.6-sunburst",
        data=[
            ImageData(
                b64_json="QUJD",
                encrypted_edit_state="enc-state",
            )
        ],
        safety_identifier="user-1",
        svg_usage={"model": "svg-author", "input_tokens": 3, "output_tokens": 5, "total_tokens": 8},
        usage=Usage(
            input_tokens=10,
            output_tokens=20,
            total_tokens=30,
            prompt_tokens_details=PromptTokensDetails(text_tokens=7, image_tokens=3),
            completion_tokens_details=CompletionTokensDetails(text_tokens=1, image_tokens=2),
        ),
    )
    body = serializer.format_response(response)
    assert body["model"] == "gpt-image-2.6-sunburst"
    assert body["data"][0]["encrypted_edit_state"] == "enc-state"
    assert body["safety_identifier"] == "user-1"
    assert body["svg_usage"]["model"] == "svg-author"
    assert body["usage"]["output_tokens_details"] == {"text_tokens": 1, "image_tokens": 2}


@pytest.mark.asyncio
async def test_image_provider_response_parser_keeps_full_fields():
    adapter = OpenAICompatibleBase(
        provider_name="test", api_key="test-key", base_url="https://example.com/v1"
    )
    result = adapter.from_image_provider_format(
        {
            "created": 123,
            "model": "gpt-image-2.6-sunburst",
            "data": [{"b64_json": "QUJD", "encrypted_edit_state": "enc"}],
            "safety_identifier": "user-1",
            "svg_usage": {"model": "m", "total_tokens": 1},
            "usage": {
                "input_tokens": 1,
                "output_tokens": 2,
                "total_tokens": 3,
                "input_tokens_details": {"text_tokens": 1, "image_tokens": 0},
                "output_tokens_details": {"text_tokens": 2, "image_tokens": 0},
            },
        }
    )
    assert result.model == "gpt-image-2.6-sunburst"
    assert result.data[0].encrypted_edit_state == "enc"
    assert result.safety_identifier == "user-1"
    assert result.svg_usage == {"model": "m", "total_tokens": 1}
    assert result.usage.completion_tokens_details.text_tokens == 2


@pytest.mark.asyncio
async def test_openai_image_generation_captures_upstream_request_id():
    from llm_proxy.providers.openai.adapter import OpenAIAdapter

    class _Response:
        status_code = 200
        headers = {"x-request-id": "req-prev"}

        def json(self):
            return {"created": 123, "data": [{"b64_json": "QUJD"}]}

    adapter = OpenAIAdapter(api_key="k")

    async def fake_post(url, headers, body):
        return _Response()

    adapter._post_json_response_with_retry = fake_post
    result = await adapter.image_generation(
        ImageGenerationsSerializer().parse_request({"prompt": "a cat", "model": "gpt-image-1"})
    )
    assert result.provider_info["_rate_limit_headers"]["x-request-id"] == "req-prev"


def test_image_provider_response_requires_created_timestamp():
    from llm_proxy.core.exceptions import ValidationError

    with pytest.raises(ValidationError):
        OpenAICompatibleBase(
            provider_name="test", api_key="test-key", base_url="https://example.com/v1"
        ).from_image_provider_format({"data": []})
