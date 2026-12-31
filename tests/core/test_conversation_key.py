"""Tests for conversation-key derivation (conversation_key.py).

The derived key is the input to the ``session_sticky`` provider-selection
strategy, so it must be stable across turns of the same conversation for
every protocol request shape the proxy accepts — plain strings, OpenAI
content part lists, Anthropic blocks, and Responses-API items. A None key
degrades session_sticky to random, so any shape that produces None for a
normal chat is a bug.
"""

from types import SimpleNamespace

from llm_proxy.core.conversation_key import (
    conversation_key,
    first_user_text,
    session_id_from_client_metadata,
    session_id_from_request_metadata,
    sticky_conversation_key,
)


def _chat(messages: list[dict]) -> list[dict]:
    """Shape of extract_messages_for_routing output (role/content dicts)."""
    return [{"role": m["role"], "content": m["content"]} for m in messages]


def test_session_id_wins_over_messages():
    messages = _chat([{"role": "user", "content": "Hello"}])
    assert conversation_key("sess-1", messages) == "sess-1"
    assert conversation_key("sess-1", []) == "sess-1"


def test_plain_string_content_is_stable_across_turns():
    turn1 = _chat([{"role": "user", "content": "What is the capital of France?"}])
    turn2 = _chat(
        [
            {"role": "user", "content": "What is the capital of France?"},
            {"role": "assistant", "content": "Paris."},
            {"role": "user", "content": "And its population?"},
        ]
    )
    key1 = conversation_key(None, turn1)
    key2 = conversation_key(None, turn2)
    assert key1 is not None
    assert key1 == key2


def test_openai_content_part_list():
    messages = _chat(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this image"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
                ],
            }
        ]
    )
    key = conversation_key(None, messages)
    assert key is not None
    # Same text with the image part swapped out keeps the same key.
    messages_alt = _chat(
        [
            {
                "role": "user",
                "content": [{"type": "text", "text": "Describe this image"}],
            }
        ]
    )
    assert conversation_key(None, messages_alt) == key


def test_anthropic_style_blocks():
    messages = _chat(
        [
            {
                "role": "user",
                "content": [{"type": "text", "text": "Summarize this document"}],
            },
            {"role": "assistant", "content": [{"type": "text", "text": "Done."}]},
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "x", "content": "some output"}],
            },
        ]
    )
    key = conversation_key(None, messages)
    assert key is not None
    # Tool results and assistant blocks do not change the key.
    messages_alt = _chat(
        [
            {"role": "user", "content": [{"type": "text", "text": "Summarize this document"}]},
        ]
    )
    assert conversation_key(None, messages_alt) == key


def test_tool_result_only_first_user_message_is_skipped():
    messages = _chat(
        [
            # First user message carries no text (tool result only) — must
            # fall through to the next textual user message.
            {"role": "user", "content": [{"type": "tool_result", "content": "42"}]},
            {"role": "user", "content": [{"type": "text", "text": "What is 6 times 7?"}]},
        ]
    )
    key = conversation_key(None, messages)
    assert key is not None
    assert key == conversation_key(
        None,
        _chat([{"role": "user", "content": [{"type": "text", "text": "What is 6 times 7?"}]}]),
    )


def test_responses_api_string_input():
    assert conversation_key(None, [{"role": "user", "content": "Hello there"}]) is not None


def test_empty_or_non_text_content_returns_none():
    assert conversation_key(None, []) is None
    assert conversation_key(None, [{"role": "system", "content": "You are helpful"}]) is None
    assert (
        conversation_key(
            None, [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]
        )
        is None
    )
    assert conversation_key(None, [{"role": "user", "content": "   "}]) is None


def test_different_conversations_get_different_keys():
    a = conversation_key(None, [{"role": "user", "content": "Tell me a joke"}])
    b = conversation_key(None, [{"role": "user", "content": "Tell me a story"}])
    assert a != b
    assert a is not None
    assert b is not None


def test_consecutive_text_parts_join_without_separator():
    split = _chat(
        [
            {
                "role": "user",
                "content": [{"type": "text", "text": "Hello "}, {"type": "text", "text": "world"}],
            }
        ]
    )
    joined = _chat([{"role": "user", "content": "Hello world"}])
    assert conversation_key(None, split) == conversation_key(None, joined)


def test_first_user_text_strips_a_preamble_that_precedes_the_prompt():
    """Copilot puts the preamble and the prompt in the same message."""
    text = first_user_text(
        [
            {
                "role": "user",
                "content": (
                    "<environment_info>same for every chat</environment_info>\nbuild the thing"
                ),
            }
        ]
    )

    assert text == "build the thing"


def test_first_user_text_skips_a_preamble_only_message():
    text = first_user_text(
        [
            {"role": "user", "content": "<context>only preamble</context>"},
            {"role": "user", "content": "the real prompt"},
        ]
    )

    assert text == "the real prompt"


def test_first_user_text_falls_back_to_the_first_preamble():
    text = first_user_text([{"role": "user", "content": "<context>only preamble</context>"}])

    assert text == "<context>only preamble</context>"


def _request(*, openai=None, anthropic=None, extra=None):
    return SimpleNamespace(
        params=SimpleNamespace(openai=openai, anthropic=anthropic),
        extra=extra or {},
    )


def test_explicit_metadata_session_wins_over_prompt_cache_key():
    request = _request(
        openai=SimpleNamespace(
            prompt_cache_key="per-request-key",
            metadata={"session_id": "explicit-session"},
        )
    )

    assert session_id_from_request_metadata(request) == "explicit-session"


def test_prompt_cache_key_is_the_last_body_signal():
    request = _request(openai=SimpleNamespace(prompt_cache_key="cache-key", metadata={}))

    assert session_id_from_request_metadata(request) == "cache-key"


def test_responses_raw_body_session_id_is_read_from_extra():
    request = _request(
        openai=SimpleNamespace(prompt_cache_key="cache-key", metadata={}),
        extra={"responses_raw_fields": {"session_id": "responses-body-session"}},
    )

    assert session_id_from_request_metadata(request) == "responses-body-session"


def test_camel_case_body_session_ids_are_recognized():
    request = _request(extra={"sessionId": "camel-session"})
    assert session_id_from_request_metadata(request) == "camel-session"

    request = _request(extra={"responses_raw_fields": {"conversationId": "camel-conversation"}})
    assert session_id_from_request_metadata(request) == "camel-conversation"


def test_invalid_metadata_session_falls_through_to_the_next_key():
    request = _request(
        openai=SimpleNamespace(
            prompt_cache_key=None,
            metadata={"session_id": "null", "conversation_id": "real-session"},
        )
    )

    assert session_id_from_request_metadata(request) == "real-session"


def test_conversation_object_without_id_uses_its_session_alias():
    request = _request(extra={"conversation": {"sessionId": "nested-session"}})

    assert session_id_from_request_metadata(request) == "nested-session"


def test_conversation_object_without_any_session_key_is_ignored():
    request = _request(
        extra={"conversation": {"name": "not-an-id"}, "thread_id": "fallback-thread"}
    )

    assert session_id_from_request_metadata(request) == "fallback-thread"


def test_unmodeled_body_prompt_cache_key_is_read_from_extra():
    request = _request(extra={"prompt_cache_key": "body-cache-key"})

    assert session_id_from_request_metadata(request) == "body-cache-key"


def test_session_from_metadata_user_id_session_marker():
    """Claude Code's ``user_..._session_<id>`` user_id yields the suffix (mirrors
    cc-switch's ``parse_session_from_user_id``)."""
    metadata = {"user_id": "user_abc_account_111_session_sess-123"}
    assert session_id_from_client_metadata(metadata) == "sess-123"


def test_session_marker_takes_everything_after_first_occurrence():
    metadata = {"user_id": "user_a_session_b_session_c"}
    assert session_id_from_client_metadata(metadata) == "b_session_c"


def test_session_id_direct_field_fallback():
    metadata = {"session_id": "direct-sess"}
    assert session_id_from_client_metadata(metadata) == "direct-sess"


def test_empty_session_suffix_falls_through_to_session_id():
    metadata = {"user_id": "user_abc_session_", "session_id": "fallback"}
    assert session_id_from_client_metadata(metadata) == "fallback"


def test_metadata_without_session_signals():
    assert session_id_from_client_metadata({"user_id": "user_abc_account_111"}) is None
    assert session_id_from_client_metadata({}) is None


def test_invalid_metadata_returns_none():
    assert session_id_from_client_metadata(None) is None
    assert session_id_from_client_metadata("user_x_session_y") is None
    assert session_id_from_client_metadata({"user_id": ""}) is None
    assert session_id_from_client_metadata({"session_id": "   "}) is None


# --- sticky_conversation_key: the affinity key provider selection pins on ---


def test_sticky_key_prefers_the_client_session_header():
    """A client's own session header beats every body signal and the content hash."""
    request = _request(openai=SimpleNamespace(prompt_cache_key="cache-key", metadata={}))
    messages = _chat([{"role": "user", "content": "Hello"}])

    key = sticky_conversation_key(
        request, messages, header_session_id="x-claude-code-session-id", proxy_session_id=None
    )

    assert key == "x-claude-code-session-id"


def test_sticky_key_falls_back_to_metadata_before_the_content_hash():
    request = _request(openai=SimpleNamespace(prompt_cache_key="cache-key", metadata={}))
    messages = _chat([{"role": "user", "content": "Hello"}])

    assert sticky_conversation_key(request, messages) == "cache-key"


def test_sticky_key_falls_back_to_the_trusted_proxy_session_id():
    request = _request(openai=SimpleNamespace(prompt_cache_key=None, metadata={}))

    assert sticky_conversation_key(request, [], proxy_session_id="proxy-sess") == "proxy-sess"


def test_sticky_key_falls_back_to_the_first_user_message_hash():
    request = _request(openai=SimpleNamespace(prompt_cache_key=None, metadata={}))
    messages = _chat([{"role": "user", "content": "Hello"}])

    key = sticky_conversation_key(request, messages)

    assert key == conversation_key(None, messages)


def test_sticky_key_survives_a_first_message_that_the_header_pins():
    """Compaction rewrites the first message; the header keeps the conversation."""
    before = _chat([{"role": "user", "content": "Original task"}])
    after = _chat([{"role": "user", "content": "Summary of the task so far"}])
    request = _request(openai=SimpleNamespace(prompt_cache_key=None, metadata={}))

    key_before = sticky_conversation_key(request, before, header_session_id="sess-1")
    key_after = sticky_conversation_key(request, after, header_session_id="sess-1")

    assert key_before == key_after == "sess-1"


def test_sticky_key_is_none_without_any_signal():
    request = _request(openai=SimpleNamespace(prompt_cache_key=None, metadata={}))

    assert sticky_conversation_key(request, []) is None


def test_blank_header_falls_through_instead_of_pinning_nothing():
    request = _request(openai=SimpleNamespace(prompt_cache_key="cache-key", metadata={}))

    assert sticky_conversation_key(request, [], header_session_id="  ") == "cache-key"


def test_invalid_candidates_are_skipped_for_the_sticky_key():
    request = _request(
        openai=SimpleNamespace(prompt_cache_key=None, metadata={"session_id": "undefined"})
    )

    assert (
        sticky_conversation_key(
            request, [], header_session_id="null", proxy_session_id="proxy-sess"
        )
        == "proxy-sess"
    )


def test_invalid_candidates_fall_back_to_the_content_hash():
    request = _request(
        openai=SimpleNamespace(prompt_cache_key=None, metadata={"session_id": "x" * 257})
    )
    messages = _chat([{"role": "user", "content": "Hello"}])

    assert sticky_conversation_key(request, messages) == conversation_key(None, messages)


# --- protocol-level request bodies passed by the API layer ---


def test_openai_protocol_body_metadata_names_the_session():
    from llm_proxy.protocols.openai.schemas import ChatCompletionRequest

    request = ChatCompletionRequest(
        model="auto",
        messages=[{"role": "user", "content": "Hello"}],
        metadata={"session_id": "openai-sess"},
    )

    assert session_id_from_request_metadata(request) == "openai-sess"
    assert sticky_conversation_key(request, _chat(request.messages)) == "openai-sess"


def test_anthropic_protocol_body_user_id_session_survives_compaction():
    """Claude Code carries its session in metadata.user_id, not a header."""
    from llm_proxy.protocols.anthropic.schemas import MessagesRequest

    before = MessagesRequest(
        model="auto",
        max_tokens=16,
        messages=[{"role": "user", "content": "Original task"}],
        metadata={"user_id": "user_abc_account_111_session_sess-123"},
    )
    after = MessagesRequest(
        model="auto",
        max_tokens=16,
        messages=[{"role": "user", "content": "Summary of the task so far"}],
        metadata={"user_id": "user_abc_account_111_session_sess-123"},
    )

    key_before = sticky_conversation_key(before, _chat(before.messages))
    key_after = sticky_conversation_key(after, _chat(after.messages))
    assert key_before == key_after == "sess-123"


def test_responses_protocol_body_conversation_and_cache_key():
    from llm_proxy.protocols.openresponses.schemas import ResponsesRequest

    by_conversation = ResponsesRequest(model="auto", input="Hello", conversation={"id": "conv-42"})
    assert session_id_from_request_metadata(by_conversation) == "conv-42"

    by_cache_key = ResponsesRequest(model="auto", input="Hello", prompt_cache_key="pck-7")
    assert session_id_from_request_metadata(by_cache_key) == "pck-7"


def test_protocol_body_metadata_wins_over_prompt_cache_key():
    from llm_proxy.protocols.openai.schemas import ChatCompletionRequest

    request = ChatCompletionRequest(
        model="auto",
        messages=[{"role": "user", "content": "Hello"}],
        metadata={"session_id": "explicit-session"},
        prompt_cache_key="per-request-key",
    )

    assert sticky_conversation_key(request, _chat(request.messages)) == "explicit-session"


def test_raw_body_mapping_body_fields_are_read():
    raw = {
        "model": "auto",
        "input": "Hello",
        "conversation": {"id": "raw-conv"},
        "metadata": {"session_id": "raw-meta"},
    }

    assert session_id_from_request_metadata(raw) == "raw-meta"
    assert sticky_conversation_key({"model": "auto", "conversation": "raw-conv"}, []) == "raw-conv"


def test_parsed_internal_request_ignores_its_own_nonsession_fields():
    """A parsed request's ``metadata``/``conversation`` attributes are not body signals."""
    from llm_proxy.models import ConversationContext, InternalRequest

    request = InternalRequest(model="auto", conversation=ConversationContext(messages=[]))

    assert session_id_from_request_metadata(request) is None
