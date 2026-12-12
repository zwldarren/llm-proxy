"""Tests for media-aware smart routing (ADR-0071)."""

import pytest

from llm_proxy.routing.selector import select_from_pool
from llm_proxy.routing.types import (
    CandidatePool,
    MediaDemand,
    ModelPricing,
    RoutingFailureCode,
    RoutingInfeasibleError,
    RoutingMode,
    ServedQuality,
)


def _make_pool(
    models: list[str],
    media_inputs: dict[str, tuple[str, ...]] | None = None,
) -> CandidatePool:
    return CandidatePool(
        available_models=models,
        pricing={m: ModelPricing(input_price=0.0, output_price=0.0) for m in models},
        served_qualities={m: ServedQuality.ECONOMY for m in models},
        routing_assignments={},
        media_inputs={model: frozenset(kinds) for model, kinds in (media_inputs or {}).items()},
    )


def _select(pool: CandidatePool, demand: MediaDemand | None):
    return select_from_pool(
        complexity=0.5,
        mode=RoutingMode.AUTO,
        confidence=0.8,
        reasoning_text="test",
        available_models=pool.available_models,
        estimated_input_tokens=100,
        max_output_tokens=1000,
        prompt="test",
        pricing=pool.pricing,
        served_qualities=pool.served_qualities,
        media_inputs=pool.media_inputs,
        media_demand=demand,
    )


def test_image_demand_filters_text_only_models():
    """A model that declares no image input is not a candidate for an image turn."""
    pool = _make_pool(
        models=["gpt-4o", "gpt-4o-mini", "llama-3-8b"],
        media_inputs={
            "gpt-4o": ("image",),
            "gpt-4o-mini": ("image",),
            "llama-3-8b": (),
        },
    )

    decision = _select(pool, MediaDemand(frozenset({"image"})))

    assert decision.model in ("gpt-4o", "gpt-4o-mini")


def test_image_demand_raises_when_no_vision_models():
    pool = _make_pool(models=["llama-3-8b"], media_inputs={"llama-3-8b": ()})

    with pytest.raises(RoutingInfeasibleError) as exc:
        _select(pool, MediaDemand(frozenset({"image"})))

    assert exc.value.infeasibility.code == RoutingFailureCode.NO_AVAILABLE_MODELS


def test_no_media_demand_includes_all():
    pool = _make_pool(
        models=["gpt-4o", "llama-3-8b"],
        media_inputs={"gpt-4o": ("image",), "llama-3-8b": ()},
    )

    decision = _select(pool, MediaDemand())

    assert decision.model in ("gpt-4o", "llama-3-8b")


def test_no_media_inputs_mapping_is_a_no_op():
    """A pool that declares nothing (``None``) leaves the media filter unapplied."""
    pool = _make_pool(models=["gpt-4o", "llama-3-8b"])

    decision = select_from_pool(
        complexity=0.5,
        mode=RoutingMode.AUTO,
        confidence=0.8,
        reasoning_text="test",
        available_models=pool.available_models,
        estimated_input_tokens=100,
        max_output_tokens=1000,
        prompt="test",
        pricing=pool.pricing,
        served_qualities=pool.served_qualities,
        media_inputs=None,
        media_demand=MediaDemand(frozenset({"image"})),
    )

    assert decision.model in ("gpt-4o", "llama-3-8b")


def test_audio_demand_filters_models_without_audio_input():
    pool = _make_pool(
        models=["audio-model", "text-model"],
        media_inputs={"audio-model": ("audio",), "text-model": ()},
    )

    decision = _select(pool, MediaDemand(frozenset({"audio"})))

    assert decision.model == "audio-model"


def test_video_demand_raises_when_no_model_accepts_video():
    pool = _make_pool(models=["text-model"], media_inputs={"text-model": ()})

    with pytest.raises(RoutingInfeasibleError) as exc:
        _select(pool, MediaDemand(frozenset({"video"})))

    assert exc.value.infeasibility.code is RoutingFailureCode.NO_AVAILABLE_MODELS
    assert "video input" in exc.value.infeasibility.message


def test_media_demand_detects_every_wire_spelling():
    """The router reads image, audio and video parts across all three client wires."""
    from llm_proxy.routing.api import _message_media_demand

    def demand(content) -> frozenset[str]:
        return _message_media_demand([{"role": "user", "content": content}]).modalities

    assert not demand("hello")

    assert demand([{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}]) == {
        "image"
    }
    assert demand([{"type": "input_image", "source": {"type": "base64"}}]) == {"image"}
    assert demand([{"type": "image", "source": {"type": "base64"}}]) == {"image"}
    assert demand([{"type": "inline_data", "inline_data": {"data": "..."}}]) == {"image"}

    assert demand([{"type": "input_audio", "input_audio": {"data": "AAAA"}}]) == {"audio"}
    assert demand([{"type": "audio", "source": {"type": "base64"}}]) == {"audio"}
    assert demand([{"type": "audio_url", "audio_url": {"url": "https://e/a.mp3"}}]) == {"audio"}

    assert demand([{"type": "input_video", "video_url": "https://e/v.mp4"}]) == {"video"}
    assert demand([{"type": "input_video_reference", "file_id": "file_v"}]) == {"video"}
    assert demand([{"type": "video_url", "video_url": {"url": "https://e/v.mp4"}}]) == {"video"}
    assert demand([{"type": "video", "source": {"type": "base64"}}]) == {"video"}


def test_audio_part_in_messages_requires_audio_capable_model():
    from llm_proxy.routing.api import route

    pool = _make_pool(
        models=["audio-model", "text-model"],
        media_inputs={"audio-model": ("audio",), "text-model": ()},
    )
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "transcribe this"},
                {"type": "input_audio", "audio_data": "AAAA"},
            ],
        }
    ]

    decision = route(messages, None, pool, RoutingMode.AUTO)

    assert decision.model == "audio-model"


def test_video_part_in_messages_requires_video_capable_model():
    from llm_proxy.routing.api import route

    pool = _make_pool(
        models=["video-model", "text-model"],
        media_inputs={"video-model": ("video",), "text-model": ()},
    )
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "describe this clip"},
                {"type": "input_video", "video_url": "https://example.com/v.mp4"},
            ],
        }
    ]

    decision = route(messages, None, pool, RoutingMode.AUTO)

    assert decision.model == "video-model"


def test_tool_result_media_requires_the_capability_too():
    """A media part nested in a tool result still needs a model that can read it."""
    from llm_proxy.routing.api import _message_media_demand

    anthropic = _message_media_demand(
        [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "content": [
                            {"type": "text", "text": "screenshot"},
                            {"type": "image", "source": {"type": "base64"}},
                        ],
                    }
                ],
            }
        ]
    )
    assert anthropic.modalities == {"image"}

    responses = _message_media_demand(
        [
            {
                "type": "function_call_output",
                "call_id": "c1",
                "output": [
                    {"type": "input_text", "text": "clip"},
                    {"type": "input_audio", "audio_url": "data:audio/wav;base64,AAAA"},
                ],
            }
        ]
    )
    assert responses.modalities == {"audio"}
