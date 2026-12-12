"""Each protocol parses both wire spellings of audio and video media.

A client SDK pointed at the "wrong" endpoint (an OpenAI-shaped video part sent to
``/v1/messages``, an Anthropic ``audio`` block sent to ``/v1/chat/completions``) must
keep the payload instead of degrading it to a text marker.
"""

from llm_proxy.models import AudioBlock, VideoBlock
from llm_proxy.protocols.anthropic.serializer import AnthropicProtocolSerializer
from llm_proxy.protocols.openai.serializer import OpenAIProtocolSerializer


def test_openai_protocol_parses_anthropic_audio():
    blocks = OpenAIProtocolSerializer().parse_content_blocks(
        [{"type": "audio", "source": {"type": "base64", "media_type": "audio/wav", "data": "AAAA"}}]
    )
    assert len(blocks) == 1
    assert isinstance(blocks[0], AudioBlock)
    assert blocks[0].source.data == "AAAA"
    assert blocks[0].source.media_type == "audio/wav"


def test_anthropic_protocol_parses_openai_video():
    blocks = AnthropicProtocolSerializer().parse_content_blocks(
        [{"type": "video_url", "video_url": {"url": "https://example.com/v.mp4"}}]
    )
    assert len(blocks) == 1
    assert isinstance(blocks[0], VideoBlock)
    assert blocks[0].source.type == "url"
    assert blocks[0].source.data == "https://example.com/v.mp4"


def test_anthropic_protocol_parses_openai_audio_with_raw_pcm_format():
    blocks = AnthropicProtocolSerializer().parse_content_blocks(
        [
            {
                "type": "input_audio",
                "input_audio": {
                    "data": "AAAA",
                    "format": {"type": "audio/pcm", "sample_rate": 16000},
                },
            }
        ]
    )
    assert len(blocks) == 1
    assert isinstance(blocks[0], AudioBlock)
    assert blocks[0].source.media_type == "audio/pcm"
    assert blocks[0].extra["format"]["sample_rate"] == 16000


def test_anthropic_protocol_parses_responses_input_video():
    blocks = AnthropicProtocolSerializer().parse_content_blocks(
        [{"type": "input_video", "video_url": "https://example.com/v.mp4"}]
    )
    assert len(blocks) == 1
    assert isinstance(blocks[0], VideoBlock)
    assert blocks[0].source.type == "url"
    assert blocks[0].source.data == "https://example.com/v.mp4"


def test_anthropic_protocol_parses_responses_input_video_reference():
    blocks = AnthropicProtocolSerializer().parse_content_blocks(
        [{"type": "input_video_reference", "file_id": "file-123", "execution": "model"}]
    )
    assert len(blocks) == 1
    assert isinstance(blocks[0], VideoBlock)
    assert blocks[0].source.type == "file_id"
    assert blocks[0].source.data == "file-123"
    assert blocks[0].extra["execution"] == "model"


def test_anthropic_protocol_parses_responses_video_id_reference():
    blocks = AnthropicProtocolSerializer().parse_content_blocks(
        [{"type": "input_video_reference", "video_id": "vid-9"}]
    )
    assert len(blocks) == 1
    assert isinstance(blocks[0], VideoBlock)
    assert blocks[0].source.type == "video_id"
    assert blocks[0].source.data == "vid-9"
