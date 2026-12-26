"""Media the client wire cannot carry must surface as text, never disappear.

The Responses wire has no output part for generated audio or video, and Chat
Completions has no video slot; both formatters, and both streaming transformers,
render the block's media type (or reference) as text instead of dropping it.
"""

import orjson

from llm_proxy.models import (
    AudioBlock,
    ImageBlock,
    InternalResponse,
    VideoBlock,
)
from llm_proxy.models.types import AudioSource, ImageSource, VideoSource
from llm_proxy.protocols.anthropic.serializer import AnthropicProtocolSerializer
from llm_proxy.protocols.anthropic.streaming import AnthropicStreamingTransformer
from llm_proxy.protocols.openai.serializer import OpenAIProtocolSerializer
from llm_proxy.protocols.openai.streaming import OpenAIStreamingTransformer
from llm_proxy.protocols.openresponses.serializer import OpenResponsesProtocolSerializer
from llm_proxy.protocols.openresponses.streaming import OpenResponsesStreamingTransformer
from llm_proxy.serialization.gemini.streaming_converter import GeminiStreamingTransformer


def _blocks() -> list:
    return [
        VideoBlock(source=VideoSource(type="url", data="https://example.com/v.mp4")),
        VideoBlock(source=VideoSource(type="file_id", data="file_v")),
        AudioBlock(source=AudioSource(type="base64", data="AAAA", media_type="audio/wav")),
        ImageBlock(source=ImageSource(type="file_id", data="file_i", media_type="image/png")),
    ]


def _response() -> InternalResponse:
    return InternalResponse(id="resp_1", model="m", output=_blocks())


def test_chat_renders_media_placeholders_when_audio_metadata_is_incomplete():
    message = OpenAIProtocolSerializer().format_response(_response())["choices"][0]["message"]

    assert "[Video: https://example.com/v.mp4]" in message["content"]
    assert "[Video: file_id=file_v]" in message["content"]
    # A ``file_id`` image has no Chat URL: the placeholder keeps the reference.
    assert "[Image: file_id=file_i]" in message["content"]
    # Inline audio without a complete Chat audio envelope degrades to text.
    assert "[Audio: audio/wav]" in message["content"]
    assert "audio" not in message


def test_responses_renders_audio_natively_and_the_rest_as_text():
    output = OpenResponsesProtocolSerializer().format_response(_response())["output"]

    assert [item["type"] for item in output] == [
        "message",
        "message",
        "output_audio",
        "message",
    ]
    texts = [item["content"][0]["text"] for item in output if item["type"] == "message"]
    assert texts == [
        "[Video: https://example.com/v.mp4]",
        "[Video: file_id=file_v]",
        "[Image: file_id=file_i]",
    ]
    # ``ResponseOutputAudio``: the spec's own item, no id and no status.
    assert output[2] == {"type": "output_audio", "data": "AAAA", "transcript": ""}


def _chunks() -> list[dict]:
    return [
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {"audio": {"id": "a1", "data": "AAAA", "mime_type": "audio/L16"}},
                    "finish_reason": None,
                }
            ]
        },
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "images": [
                            {
                                "type": "image_url",
                                "image_url": {"url": "data:image/png;base64,BBBB"},
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ]
        },
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    ]


def _event_data(stream: str) -> list[dict]:
    events = []
    for line in stream.splitlines():
        if line.startswith("data: ") and line[6:].strip() != "[DONE]":
            events.append(orjson.loads(line[6:]))
    return events


def _event_types(stream: str) -> list[str]:
    return [event.get("type", "") for event in _event_data(stream)]


def test_anthropic_stream_renders_media_placeholders():
    transformer = AnthropicStreamingTransformer(model="m", request_id="msg_1")
    stream = "".join(filter(None, (transformer.transform(chunk) for chunk in _chunks())))

    deltas = [
        event["delta"]["text"]
        for event in _event_data(stream)
        if event.get("type") == "content_block_delta" and event["delta"]["type"] == "text_delta"
    ]
    assert deltas == ["[Audio: audio/L16]", "\n[Image: image/png]"]


def test_responses_stream_carries_audio_natively_and_images_as_text():
    transformer = OpenResponsesStreamingTransformer(model="m", request_id="resp_1")
    stream = "".join(filter(None, (transformer.transform(chunk) for chunk in _chunks())))
    stream += transformer.finalize()

    events = _event_data(stream)
    assert [event["delta"] for event in events if event.get("type") == "response.audio.delta"] == [
        "AAAA"
    ]
    assert [
        event["delta"] for event in events if event.get("type") == "response.output_text.delta"
    ] == ["[Image: image/png]"]

    types = _event_types(stream)
    assert "response.output_item.added" in types
    assert "response.audio.done" in types
    # The terminal snapshot closes with the same audio item the deltas announced.
    audio_item = next(
        event["item"]
        for event in events
        if event.get("type") == "response.output_item.done"
        and event["item"]["type"] == "output_audio"
    )
    assert audio_item == {"type": "output_audio", "data": "AAAA", "transcript": ""}
    completed = next(
        event for event in reversed(events) if event.get("type") == "response.completed"
    )
    assert {"type": "output_audio", "data": "AAAA", "transcript": ""} in completed["response"][
        "output"
    ]


def test_chat_stream_renders_images_as_markdown():
    """Chat Completions has a text slot only: images become markdown and the
    canonical ``images`` array does not ride the Chat delta."""
    transformer = OpenAIStreamingTransformer(model="m", request_id="c1")
    stream = "".join(filter(None, (transformer.transform(chunk) for chunk in _chunks())))

    deltas = [event["choices"][0]["delta"] for event in _event_data(stream) if event.get("choices")]
    image_delta = next(delta for delta in deltas if "content" in delta)
    assert image_delta["content"] == "![image](data:image/png;base64,BBBB)"
    assert "images" not in image_delta
    audio_delta = next(delta for delta in deltas if "audio" in delta)
    assert audio_delta["audio"] == {"id": "a1", "data": "AAAA"}


def test_anthropic_messages_renders_video_as_text():
    # The protocol output path always degrades: a client must see that the model
    # produced video, even though Messages has no video block.
    body = AnthropicProtocolSerializer().format_response(_response())
    texts = [part.get("text") for part in body["content"] if part["type"] == "text"]
    assert "[Video: https://example.com/v.mp4]" in texts
    assert "[Video: file_id=file_v]" in texts
    assert "[Audio: audio/wav]" in texts


def _gemini_chunk(inline: dict) -> dict:
    return {"candidates": [{"content": {"parts": [{"inlineData": inline}]}}]}


def _provider_chunk(inline: dict) -> dict:
    raw = GeminiStreamingTransformer(model="m").transform_chunk(_gemini_chunk(inline))
    assert raw is not None
    return orjson.loads(raw.removeprefix("data: ").strip())


def test_gemini_streamed_image_reaches_the_responses_wire():
    """A Gemini inline image is a media part end to end, not markdown text.

    The provider converter forwards the part and the Responses transformer turns it
    into a text delta; a markdown body would reach the client as model prose.
    """
    chunk = _provider_chunk({"mimeType": "image/png", "data": "BBBB"})

    transformer = OpenResponsesStreamingTransformer(model="m", request_id="resp_1")
    stream = transformer.transform(chunk) or ""

    deltas = [
        event["delta"]
        for event in _event_data(stream)
        if event.get("type") == "response.output_text.delta"
    ]
    assert deltas == ["[Image: image/png]"]


def test_gemini_streamed_audio_reaches_the_native_output_item():
    """Streamed audio arrives as ``response.audio.delta``, not as a text stand-in."""
    chunk = _provider_chunk({"mimeType": "audio/L16", "data": "AAAA"})

    transformer = OpenResponsesStreamingTransformer(model="m", request_id="resp_1")
    stream = transformer.transform(chunk) or ""

    events = _event_data(stream)
    assert [e["delta"] for e in events if e.get("type") == "response.audio.delta"] == ["AAAA"]
    assert not [e for e in events if e.get("type") == "response.output_text.delta"]


def test_anthropic_stream_closes_the_media_block_before_text():
    """The media lane's text block is balanced and does not swallow the next text.

    Segment closes must match the media wire block (its wire kind is ``media``, not
    ``text``), so every ``content_block_start`` gets its ``content_block_stop``.
    """
    transformer = AnthropicStreamingTransformer(model="m", request_id="msg_1")
    chunks = [
        *_chunks()[:-1],
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "after"},
                    "finish_reason": None,
                }
            ]
        },
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    ]
    stream = "".join(filter(None, (transformer.transform(chunk) for chunk in chunks)))
    stream += transformer.finalize()

    events = _event_data(stream)
    types = [event.get("type") for event in events]
    assert types.count("content_block_start") == types.count("content_block_stop")
    assert types.count("content_block_start") == 2
    blocks = [
        event["content_block"]["type"]
        for event in events
        if event.get("type") == "content_block_start"
    ]
    assert blocks == ["text", "text"]
