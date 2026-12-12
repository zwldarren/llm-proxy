"""Test that unsupported_block_policy is threaded through call sites.

Verifies that content_to_openai_parts reads context.unsupported_block_policy
instead of the old context.unknown_fields_policy for block degradation decisions.
"""

import pytest

from llm_proxy.core.exceptions import ProviderError
from llm_proxy.models import (
    AudioBlock,
    CustomToolUseBlock,
    DocumentBlock,
    FileBlock,
    ImageBlock,
    VideoBlock,
)
from llm_proxy.models.types import AudioSource, DocumentSource, ImageSource, VideoSource
from llm_proxy.serialization.context import BuildContext
from llm_proxy.serialization.openai.converter import content_to_openai_parts


def _ctx(block_policy: str) -> BuildContext:
    """Build a context with just the block policy and no supported blocks."""
    return BuildContext(
        unsupported_block_policy=block_policy,
        supported_content_blocks=frozenset(),
    )


def test_openai_converter_drop_skips_block() -> None:
    """With 'drop' policy, CustomToolUseBlock is silently skipped."""
    parts = content_to_openai_parts(
        [CustomToolUseBlock(id="ctu_1", name="my_tool", input='{"k":"v"}')],
        context=_ctx("drop"),
    )
    assert parts in ([], "")


def test_openai_converter_degrade_emits_text() -> None:
    """With 'degrade' policy, CustomToolUseBlock is text-degraded."""
    parts = content_to_openai_parts(
        [CustomToolUseBlock(id="ctu_1", name="my_tool", input='{"k":"v"}')],
        context=_ctx("degrade"),
    )
    assert any("my_tool" in str(p) for p in (parts if isinstance(parts, list) else [parts]))


def _media_blocks():
    return [
        AudioBlock(source=AudioSource(type="url", data="https://e/a.mp3", media_type="audio/mpeg")),
        VideoBlock(source=VideoSource(type="file_id", data="file_v", media_type=None)),
        ImageBlock(source=ImageSource(type="file_id", data="file_i", media_type="image/png")),
    ]


def test_media_payloads_raise_under_error_policy() -> None:
    """A payload the chat wire cannot carry fails the request under 'error'."""
    context = BuildContext(
        provider_type="openai",
        provider_name="openai",
        target_endpoint="chat_completions",
        unsupported_block_policy="error",
        supported_content_blocks=frozenset(),
    )
    for block in _media_blocks():
        with pytest.raises(ProviderError, match="cannot represent") as excinfo:
            content_to_openai_parts([block], context=context)
        # The client sent the payload, so the refusal is a 400; ``ProviderError``
        # would otherwise default to an opaque 500 (ADR-0071).
        assert excinfo.value.status_code == 400


def test_document_and_file_payloads_honor_the_error_policy() -> None:
    """A document/file source no chat file part accepts fails under 'error'."""
    context = BuildContext(
        provider_type="deepseek",
        provider_name="deepseek",
        target_endpoint="chat_completions",
        unsupported_block_policy="error",
        supported_content_blocks=frozenset(),
    )
    for block in (
        DocumentBlock(
            source=DocumentSource(type="base64", data="QQ==", media_type="application/pdf")
        ),
        FileBlock(file_url="https://e/f.csv", filename="data.csv"),
    ):
        with pytest.raises(ProviderError, match="cannot represent") as excinfo:
            content_to_openai_parts([block], context=context)
        assert excinfo.value.status_code == 400


def test_media_payloads_degrade_to_placeholders_by_default() -> None:
    """'drop'/'degrade' keep a placeholder so media is never lost silently."""
    context = BuildContext(
        provider_type="openai",
        provider_name="openai",
        target_endpoint="chat_completions",
        unsupported_block_policy="drop",
        supported_content_blocks=frozenset(),
    )
    parts = content_to_openai_parts(_media_blocks(), context=context)
    assert [part["type"] for part in parts] == ["text", "text", "text"]
    assert "[Audio" in parts[0]["text"]
    assert "[Video" in parts[1]["text"]
    assert "[Image" in parts[2]["text"]


def test_responses_target_video_url_honors_the_error_policy() -> None:
    """A video URL has no Responses part; 'error' fails instead of degrading."""
    context = BuildContext(
        provider_type="openai",
        provider_name="openai",
        target_endpoint="responses",
        unsupported_block_policy="error",
        supported_content_blocks=frozenset(),
    )
    with pytest.raises(ProviderError, match="cannot represent") as excinfo:
        content_to_openai_parts(
            [VideoBlock(source=VideoSource(type="url", data="https://e/v.mp4"))],
            context=context,
        )
    assert excinfo.value.status_code == 400
