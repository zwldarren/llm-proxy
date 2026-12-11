"""Regression tests for content blocks that were silently lost during serialization.

Covers:
* Bug 3b: DocumentBlock sent to Ollama was silently dropped; it is now extracted
  as text for plain-text sources or degraded to a placeholder.
* Bug 3c: Anthropic tool_result blocks containing text + image content were sent to
  OpenAI Responses with an empty function_call_output.output string; the text is now
  preserved and images are degraded to placeholders.
"""

from llm_proxy.protocols.registry import get_protocol_serializer
from llm_proxy.serialization import get_provider_serializer
from llm_proxy.serialization.context import BuildContext


def _chat_convert(protocol: str, provider: str, raw: dict) -> dict:
    """Parse a protocol request and build the provider request body."""
    proto = get_protocol_serializer(protocol)
    internal = proto.parse_request(raw)
    prov = get_provider_serializer(provider)
    target_endpoint = "responses" if provider in {"openai"} else "chat_completions"
    ctx = BuildContext.from_request(
        internal,
        provider_name=provider,
        target_endpoint=target_endpoint,
        unknown_fields_policy="ignore",
        unsupported_block_policy="drop",
        supported_content_blocks=prov.supported_content_blocks,
    )
    return prov.build_provider_request(internal, ctx)


class TestOllamaDocumentBlockRegression:
    def test_document_text_source_is_not_dropped(self):
        body = _chat_convert(
            "anthropic",
            "ollama",
            {
                "model": "m",
                "max_tokens": 100,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "document",
                                "source": {
                                    "type": "text",
                                    "media_type": "text/plain",
                                    "data": "aGVsbG8=",
                                },
                            }
                        ],
                    }
                ],
            },
        )
        assert body["messages"], "DocumentBlock text source must not produce an empty messages list"
        assert body["messages"][0]["content"] == "aGVsbG8="

    def test_document_base64_text_is_decoded(self):
        import base64

        body = _chat_convert(
            "anthropic",
            "ollama",
            {
                "model": "m",
                "max_tokens": 100,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "hello"},
                            {
                                "type": "document",
                                "source": {
                                    "type": "base64",
                                    "media_type": "text/plain",
                                    "data": base64.b64encode(b"doc").decode(),
                                },
                                "title": "readme.md",
                            },
                        ],
                    }
                ],
            },
        )
        assert body["messages"][0]["content"] == "hello doc"

    def test_document_base64_pdf_is_degraded_not_dropped(self):
        body = _chat_convert(
            "anthropic",
            "ollama",
            {
                "model": "m",
                "max_tokens": 100,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "document",
                                "source": {
                                    "type": "base64",
                                    "media_type": "application/pdf",
                                    "data": "JVBERi0xLg==",
                                },
                                "title": "report.pdf",
                            }
                        ],
                    }
                ],
            },
        )
        assert body["messages"], "Binary document must not be silently dropped"
        assert "[Document: report.pdf]" in body["messages"][0]["content"]


class TestOpenAIToolResultImageRegression:
    def test_tool_result_with_text_and_image_preserves_content(self):
        body = _chat_convert(
            "anthropic",
            "openai",
            {
                "model": "m",
                "max_tokens": 100,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "t1",
                                "content": [
                                    {"type": "text", "text": "result"},
                                    {
                                        "type": "image",
                                        "source": {
                                            "type": "base64",
                                            "media_type": "image/png",
                                            "data": "iVBOR=",
                                        },
                                    },
                                ],
                            }
                        ],
                    }
                ],
            },
        )
        input_items = body["input"]
        function_call_outputs = [
            item for item in input_items if item.get("type") == "function_call_output"
        ]
        assert len(function_call_outputs) == 1
        assert function_call_outputs[0]["call_id"] == "t1"
        output = function_call_outputs[0]["output"]
        assert output, "function_call_output.output must not be empty"
        # For the Responses target the tool result keeps its structure: the
        # image becomes an ``input_image`` part instead of a text placeholder.
        assert output == [
            {"type": "input_text", "text": "result"},
            {"type": "input_image", "image_url": "data:image/png;base64,iVBOR="},
        ]


class TestContextManagementDroppedForChatCompletions:
    """``context_management`` must not leak into Chat Completions bodies.

    ``context_management`` is supported by both Anthropic Messages (beta
    ``context-management-2025-06-27``, object shape ``{edits: [...]}``) and the
    OpenAI Responses API (array shape ``[{type, compact_threshold}]``), but has
    no Chat Completions equivalent. For Anthropic-origin requests it is modeled
    on ``AnthropicSpecificParams`` (so Anthropic->Anthropic preserves it); for
    any request routed to an OpenAI-compatible Chat Completions provider it must
    be dropped, since the proxy cannot perform server-side context editing on a
    third-party provider.
    """

    def test_context_management_dropped_for_openrouter(self):
        body = _chat_convert(
            "anthropic",
            "openrouter",
            {
                "model": "kimi-k3",
                "max_tokens": 1000,
                "stream": True,
                "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": "high"},
                "context_management": {"edits": [{"type": "clear_tool_uses_20250919"}]},
            },
        )
        assert "context_management" not in body
        # adaptive + output_config.effort must surface as reasoning_effort, not as
        # an invalid `thinking: {type: adaptive}`.
        assert body.get("reasoning_effort") == "high"
        assert "thinking" not in body

    def test_context_management_dropped_for_deepseek(self):
        body = _chat_convert(
            "anthropic",
            "deepseek",
            {
                "model": "deepseek-chat",
                "max_tokens": 1000,
                "messages": [{"role": "user", "content": "hi"}],
                "context_management": {"edits": [{"type": "clear_thinking_20251015"}]},
            },
        )
        assert "context_management" not in body

    def test_openai_client_context_management_dropped(self):
        # Defensive: an OpenAI Chat Completions client that oddly sends
        # context_management must also have it stripped.
        body = _chat_convert(
            "openai",
            "openrouter",
            {
                "model": "kimi-k3",
                "max_tokens": 1000,
                "messages": [{"role": "user", "content": "hi"}],
                "context_management": {"edits": [{"type": "clear_tool_uses_20250919"}]},
            },
        )
        assert "context_management" not in body


class TestFileUrlNotDropped:
    """Regression: ``FileBlock.file_url`` (added so the OpenAI Responses
    ``input_file.file_url`` field survives) was ignored by every other provider
    serializer, silently dropping the file — and, for a file-only message, the
    entire user turn.
    """

    @staticmethod
    def _body(provider: str) -> dict:
        return _chat_convert(
            "openresponses",
            provider,
            {
                "model": "m",
                "input": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "summarize"},
                            {
                                "type": "input_file",
                                "file_url": "https://example.com/doc.pdf",
                            },
                        ],
                    }
                ],
            },
        )

    def test_gemini_emits_file_uri(self):
        body = self._body("gemini")
        parts = body["contents"][0]["parts"]
        assert {"file_data": {"file_uri": "https://example.com/doc.pdf"}} in parts

    def test_gemini_interactions_emits_document_uri(self):
        body = self._body("gemini-interactions")
        items = body["input"][0]["content"]
        assert {"type": "document", "uri": "https://example.com/doc.pdf"} in items

    def test_anthropic_emits_document_url(self):
        body = self._body("anthropic")
        blocks = body["messages"][0]["content"]
        # Anthropic has no ``file`` content block: the URL must arrive as a
        # ``document`` source (a ``file`` block is rejected upstream).
        assert {
            "type": "document",
            "source": {"type": "url", "url": "https://example.com/doc.pdf"},
        } in blocks

    def test_responses_target_keeps_file_url(self):
        body = self._body("openai")
        parts = body["input"][0]["content"]
        assert {"type": "input_file", "file_url": "https://example.com/doc.pdf"} in parts

    def test_chat_completions_target_carries_url_in_file_data(self):
        body = self._body("openrouter")
        parts = body["messages"][0]["content"]
        assert {"type": "file", "file": {"file_data": "https://example.com/doc.pdf"}} in parts


class TestChatCompletionsToolResultMediaRegression:
    """Regression: the Chat Completions parser flattened multimodal tool
    results to a text string, so images inside ``role: "tool"`` messages never
    reached any provider.
    """

    @staticmethod
    def _raw(image_url: str) -> dict:
        return {
            "model": "m",
            "messages": [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "shot", "arguments": "{}"},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "c1",
                    "content": [
                        {"type": "text", "text": "screenshot"},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                },
            ],
        }

    def test_gemini_emits_function_response_parts(self):
        body = _chat_convert("openai", "gemini", self._raw("data:image/png;base64,AAAA"))
        func_resp = body["contents"][1]["parts"][0]["functionResponse"]
        assert func_resp["parts"] == [{"inline_data": {"mime_type": "image/png", "data": "AAAA"}}]
        # A text placeholder is kept alongside for models that ignore ``parts``.
        assert func_resp["response"]["content"] == "screenshot\n[Image: image/png]"

    def test_gemini_url_media_becomes_a_file_reference(self):
        """A URL image keeps its place; the adapter downloads it before sending.

        ``FunctionResponsePart`` has a ``file_data`` variant, which
        ``inline_gemini_contents_media`` rewrites to ``inline_data``.
        """
        body = _chat_convert("openai", "gemini", self._raw("https://x/cat.png"))
        func_resp = body["contents"][1]["parts"][0]["functionResponse"]
        assert func_resp["parts"] == [
            {"file_data": {"mime_type": "image/png", "file_uri": "https://x/cat.png"}}
        ]

    def test_responses_function_call_output_is_an_array(self):
        body = _chat_convert("openai", "openai", self._raw("data:image/png;base64,AAAA"))
        outputs = [i for i in body["input"] if i.get("type") == "function_call_output"]
        assert outputs == [
            {
                "type": "function_call_output",
                "call_id": "c1",
                "output": [
                    {"type": "input_text", "text": "screenshot"},
                    {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
                ],
            }
        ]

    def test_plain_text_tool_result_stays_a_string(self):
        raw = {
            "model": "m",
            "messages": [
                {"role": "tool", "tool_call_id": "c1", "content": "plain result"},
            ],
        }
        body = _chat_convert("openai", "gemini", raw)
        func_resp = body["contents"][0]["parts"][0]["functionResponse"]
        assert func_resp["response"] == {"content": "plain result"}


def _file_block_body(provider: str, block: dict, *, text: str = "filed") -> dict:
    """Build *provider*'s chat body from an OpenResponses ``input_file`` part.

    ``input_file`` is the canonical carrier for a file/image part; the target
    endpoint stays Chat Completions so the ``messages`` wire is inspected.
    """
    internal = get_protocol_serializer("openresponses").parse_request(
        {
            "model": "m",
            "input": [
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": text}, block],
                }
            ],
        }
    )
    prov = get_provider_serializer(provider)
    ctx = BuildContext.from_request(
        internal,
        provider_name=provider,
        target_endpoint="chat_completions",
        unknown_fields_policy="ignore",
        unsupported_block_policy="drop",
        supported_content_blocks=prov.supported_content_blocks,
    )
    return prov.build_provider_request(internal, ctx)


class TestDataUriHeaderParameters:
    """A data URI's header parameters must not leak into the forwarded media type.

    ``data:image/png;charset=utf-8;base64,…`` is a legal URI; forwarding
    ``image/png;charset=utf-8`` as the mime type makes the provider reject or
    ignore the picture, and a case-variant ``DATA:`` used to drop it entirely.
    """

    def test_gemini_inlines_parameterised_and_wrapped_data_uris(self):
        for uri in (
            "data:image/png;charset=utf-8;base64,CCCC",
            "DATA:image/png;base64,CCCC",
            "data:image/png;base64,CC\nCC",
        ):
            body = _file_block_body(
                "gemini",
                {"type": "input_file", "file_data": uri, "filename": "a.png"},
            )
            parts = body["contents"][0]["parts"]
            assert parts[1] == {"inline_data": {"mime_type": "image/png", "data": "CCCC"}}, uri


class TestGeminiInteractionsImageFileBlock:
    """An image carried in a ``file`` part is an ``image`` item, not a document."""

    def test_data_uri_image_uses_the_image_content_type(self):
        body = _file_block_body(
            "gemini-interactions",
            {"type": "input_file", "file_data": "data:image/png;base64,CCCC", "filename": "a.png"},
        )
        content = body["input"][0]["content"]
        assert content[1] == {"type": "image", "mime_type": "image/png", "data": "CCCC"}

    def test_data_uri_pdf_stays_a_document(self):
        body = _file_block_body(
            "gemini-interactions",
            {
                "type": "input_file",
                "file_data": "data:application/pdf;base64,JVBERi0=",
                "filename": "a.pdf",
            },
        )
        content = body["input"][0]["content"]
        assert content[1] == {
            "type": "document",
            "mime_type": "application/pdf",
            "data": "JVBERi0=",
        }

    def test_url_image_by_filename_becomes_an_image_uri(self):
        body = _file_block_body(
            "gemini-interactions", {"type": "input_file", "file_url": "https://x/a.png"}
        )
        content = body["input"][0]["content"]
        assert content[1] == {"type": "image", "uri": "https://x/a.png"}

    def test_http_url_in_file_data_is_an_image_uri(self):
        body = _file_block_body(
            "gemini-interactions",
            {"type": "input_file", "file_data": "https://x/a.png", "filename": "a.png"},
        )
        content = body["input"][0]["content"]
        assert content[1] == {"type": "image", "uri": "https://x/a.png"}

    def test_image_file_id_by_filename_is_an_image_uri(self):
        body = _file_block_body(
            "gemini-interactions",
            {"type": "input_file", "file_id": "files/abc", "filename": "a.png"},
        )
        content = body["input"][0]["content"]
        assert content[1] == {"type": "image", "uri": "files/abc"}


class TestOrdinaryUrlWithBase64Suffix:
    """A plain URL containing ``;base64,`` must not be parsed as a data URI."""

    def test_gemini_leaves_it_as_a_file_uri(self):
        from llm_proxy.serialization.gemini.conversation import GeminiConversationMixin

        part = GeminiConversationMixin._make_file_part(
            "https://example.com/download;base64,abc", None
        )
        assert part == {"file_data": {"file_uri": "https://example.com/download;base64,abc"}}


class TestCohereImageVisibility:
    """Cohere v2 carries images in user content only; ``ToolContent`` is text/doc.

    An image in a ``file`` part used to be dropped whole (v2 has no ``file``
    part), and a tool-output image used to be flattened to a placeholder.
    """

    def test_image_file_block_becomes_an_image_url_block(self):
        body = _file_block_body(
            "cohere",
            {"type": "input_file", "file_data": "data:image/png;base64,CCCC", "filename": "a.png"},
        )
        assert body["messages"][0]["content"] == [
            {"type": "text", "text": "filed"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,CCCC"}},
        ]

    def test_tool_output_image_rides_a_following_user_turn(self):
        body = _chat_convert(
            "openai",
            "cohere",
            {
                "model": "command-a-vision",
                "messages": [
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {"name": "shot", "arguments": "{}"},
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "c1",
                        "content": [
                            {"type": "text", "text": "taken"},
                            {"type": "image_url", "image_url": {"url": "https://x/shot.png"}},
                        ],
                    },
                ],
            },
        )
        assert [m["role"] for m in body["messages"]] == ["assistant", "tool", "user"]
        assert body["messages"][1]["content"] == "taken"
        assert body["messages"][2]["content"] == [
            {"type": "text", "text": "Tool output image(s):"},
            {"type": "image_url", "image_url": {"url": "https://x/shot.png"}},
        ]

    def test_file_id_image_degrades_instead_of_faking_a_url(self):
        body = _file_block_body(
            "cohere",
            {"type": "input_image", "file_id": "file_123"},
        )
        assert body["messages"][0]["content"] == [
            {"type": "text", "text": "filed"},
            {"type": "text", "text": "[Image: image]"},
        ]


class TestChatFileBlockImageFallback:
    """An image ``file`` part the target cannot render still reaches the model.

    DeepSeek takes images on its own ``file`` part but has no URL field, so a
    URL-only image degraded to ``[File: …]``; and a URL parked in ``file_data``
    without a filename was not recognisable as an image at all.
    """

    def test_deepseek_forwards_a_url_only_image_as_image_url(self):
        body = _file_block_body(
            "deepseek", {"type": "input_file", "file_url": "https://x/a.png", "filename": "a.png"}
        )
        assert body["messages"][0]["content"] == [
            {"type": "text", "text": "filed"},
            {"type": "image_url", "image_url": {"url": "https://x/a.png"}},
        ]

    def test_url_in_file_data_without_filename_is_an_image(self):
        expected = {"type": "image_url", "image_url": {"url": "https://x/b.png"}}
        for provider in ("deepseek", "nanogpt", "chutes"):
            body = _file_block_body(
                provider, {"type": "input_file", "file_data": "https://x/b.png"}
            )
            assert body["messages"][0]["content"] == [
                {"type": "text", "text": "filed"},
                expected,
            ], provider


class TestEmbeddedToolResultMediaToChat:
    """A tool_result embedded in a user turn must not lose non-image media.

    Chat Completions tool messages are string-only, so documents and audio keep a
    placeholder in the tool text while every representable media part rides the
    following user turn.
    """

    def test_document_keeps_a_placeholder_and_audio_is_lifted(self):
        from llm_proxy.models import (
            AudioBlock,
            ConversationContext,
            DocumentBlock,
            DocumentSource,
            Message,
            TextBlock,
            ToolResultBlock,
        )
        from llm_proxy.models.types import AudioSource
        from llm_proxy.serialization.openai.converter import format_conversation

        conv = ConversationContext(
            messages=[
                Message(
                    role="user",
                    content=[
                        ToolResultBlock(
                            tool_use_id="c1",
                            content=[
                                TextBlock(text="result"),
                                DocumentBlock(
                                    source=DocumentSource(
                                        type="base64",
                                        data="PDF",
                                        media_type="application/pdf",
                                    ),
                                    title="d.pdf",
                                ),
                                AudioBlock(
                                    source=AudioSource(
                                        type="base64", data="AA", media_type="audio/wav"
                                    )
                                ),
                            ],
                        )
                    ],
                )
            ]
        )
        messages = format_conversation(
            conv, BuildContext(provider_name="openrouter", provider_type="openrouter")
        )

        assert messages[0]["content"] == "result[Document: d.pdf][Audio: audio/wav]"
        assert messages[1]["content"][0] == {
            "type": "text",
            "text": "Tool output content:",
        }
        assert [p["type"] for p in messages[1]["content"][1:]] == ["file", "input_audio"]
