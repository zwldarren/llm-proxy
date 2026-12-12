"""Tests for Anthropic format_content_blocks block degradation via unsupported_block_policy."""

import pytest

from llm_proxy.core.exceptions import ProviderError
from llm_proxy.models import VideoBlock
from llm_proxy.models.types import VideoSource
from llm_proxy.serialization.anthropic.mixin import AnthropicContentMixin
from llm_proxy.serialization.context import BuildContext


def _ctx(policy: str) -> BuildContext:
    return BuildContext(
        unsupported_block_policy=policy,
        provider_name="anthropic",
        supported_content_blocks=frozenset(),
    )


def test_anthropic_degrade_emits_text():
    mixin = AnthropicContentMixin()
    parts = mixin.format_content_blocks(
        [VideoBlock(source=VideoSource(type="base64", data="abc"))],
        context=_ctx("degrade"),
    )
    assert any("Video" in str(p) for p in parts)


def test_anthropic_drop_skips():
    mixin = AnthropicContentMixin()
    parts = mixin.format_content_blocks(
        [VideoBlock(source=VideoSource(type="base64", data="abc"))],
        context=_ctx("drop"),
    )
    # The VideoBlock should be dropped, leaving only the empty-text invariant.
    assert len(parts) == 1
    assert parts[0] == {"type": "text", "text": ""}


def test_anthropic_error_raises():
    mixin = AnthropicContentMixin()
    with pytest.raises(ProviderError, match="does not support content block type"):
        mixin.format_content_blocks(
            [VideoBlock(source=VideoSource(type="base64", data="abc"))],
            context=_ctx("error"),
        )


def _audio():
    from llm_proxy.models import AudioBlock
    from llm_proxy.models.types import AudioSource

    return AudioBlock(source=AudioSource(type="base64", data="QUJD", media_type="audio/wav"))


def test_anthropic_audio_degrades_to_text():
    mixin = AnthropicContentMixin()
    parts = mixin.format_content_blocks([_audio()], context=_ctx("degrade"))
    assert parts == [{"type": "text", "text": "[Audio: audio/wav]"}]


def test_anthropic_audio_error_policy_raises():
    # The block type is "supported" only in the sense that it is formatted; the
    # payload has no Anthropic block, so the error policy must still fail loudly.
    mixin = AnthropicContentMixin()
    with pytest.raises(ProviderError, match="no audio content block"):
        mixin.format_content_blocks([_audio()], context=_ctx("error"))
