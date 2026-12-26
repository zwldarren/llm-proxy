"""Regression tests for streaming cache token preservation."""

import orjson

from llm_proxy.protocols.openai.streaming import OpenAIStreamingTransformer


def test_openai_streaming_usage_preserves_anthropic_cache_tokens():
    """Anthropic cache tokens must survive OpenAI protocol transformer cleaning."""
    transformer = OpenAIStreamingTransformer(model="claude-3", request_id="test")
    chunk = {
        "id": "msg_123",
        "object": "chat.completion.chunk",
        "created": 1234567890,
        "model": "claude-3",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 1500,
            "completion_tokens": 500,
            "total_tokens": 2000,
            "cache_read_input_tokens": 300,
            "cache_creation_input_tokens": 200,
        },
    }
    transformer.transform(chunk)
    usage = transformer.get_usage()
    assert usage is not None
    assert usage.input_tokens == 1500
    assert usage.output_tokens == 500
    assert usage.total_tokens == 2000
    assert usage.cache_read_input_tokens == 300
    assert usage.cache_creation_input_tokens == 200


def test_openai_streaming_usage_returns_none_without_usage():
    """Transformer should return None when the chunk has no usage field."""
    transformer = OpenAIStreamingTransformer(model="claude-3", request_id="test")
    chunk = {
        "id": "msg_123",
        "object": "chat.completion.chunk",
        "created": 1234567890,
        "model": "claude-3",
        "choices": [{"index": 0, "delta": {"content": "hello"}, "finish_reason": None}],
    }
    transformer.transform(chunk)
    assert transformer.get_usage() is None


def test_openai_streaming_fields_include_cache_tokens():
    """Cache token fields must pass through to the client-facing chunk."""
    transformer = OpenAIStreamingTransformer(
        model="claude-3", request_id="test", include_usage=True
    )
    chunk = {
        "id": "msg_123",
        "object": "chat.completion.chunk",
        "created": 1234567890,
        "model": "claude-3",
        "choices": [],
        "usage": {
            "prompt_tokens": 1500,
            "completion_tokens": 500,
            "total_tokens": 2000,
            "cache_read_input_tokens": 300,
            "cache_creation_input_tokens": 200,
        },
    }
    assert transformer.transform(chunk) is None
    final = transformer.finalize()
    data = orjson.loads(final.split("\n\n", 1)[0].removeprefix("data: "))
    usage = data["usage"]
    assert "cache_read_input_tokens" not in usage
    assert "cache_creation_input_tokens" not in usage
    assert usage["prompt_tokens_details"] == {
        "cached_tokens": 300,
        "cache_write_tokens": 200,
    }


def test_openai_streaming_usage_folds_deepseek_cache_hits():
    """DeepSeek's top-level cache fields fold into the canonical cache-read field.

    The fold is the one the chat intake adapter applies (ADR-0025), so a streamed
    DeepSeek turn and a non-streamed one record the same fact in the same place.
    """
    transformer = OpenAIStreamingTransformer(model="deepseek-chat", request_id="test")
    chunk = {
        "id": "chatcmpl-x",
        "object": "chat.completion.chunk",
        "created": 1234567890,
        "model": "deepseek-chat",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 10,
            "total_tokens": 110,
            "prompt_cache_hit_tokens": 64,
            "prompt_cache_miss_tokens": 36,
        },
    }
    transformer.transform(chunk)
    usage = transformer.get_usage()
    assert usage is not None
    assert usage.cache_read_input_tokens == 64
    assert usage.prompt_tokens_details is None
    # The flat provider alias folds into the OpenAI-dialect details object.
    assert "prompt_cache_hit_tokens" not in transformer._pending_usage
    assert transformer._pending_usage["prompt_tokens_details"]["cached_tokens"] == 64


def test_openai_streaming_usage_folds_gemini_flat_cache_and_reasoning():
    """Gemini's flat cache/reasoning counters reach Chat clients in the official shape."""
    transformer = OpenAIStreamingTransformer(
        model="gemini-2.5-pro", request_id="test", include_usage=True
    )
    chunk = {
        "id": "chatcmpl-x",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gemini-2.5-pro",
        "choices": [],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
            "cache_read_input_tokens": 40,
            "reasoning_tokens": 30,
        },
    }
    assert transformer.transform(chunk) is None
    final = transformer.finalize()
    data = orjson.loads(final.split("\n\n", 1)[0].removeprefix("data: "))
    usage = data["usage"]
    assert usage == {
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "total_tokens": 150,
        "prompt_tokens_details": {"cached_tokens": 40},
        "completion_tokens_details": {"reasoning_tokens": 30},
    }


def test_openai_streaming_usage_dedups_cache_read_dialect_copy():
    """Provider converters copy the flat cache-read count into
    prompt_tokens_details.cached_tokens for wire-dialect consumers. The
    canonical record must carry the fact once (flat field), or the
    same tokens land in both usage_records cache columns and the cache hit
    rate double-counts (>100%)."""
    transformer = OpenAIStreamingTransformer(model="claude-3", request_id="test")
    chunk = {
        "id": "msg_123",
        "object": "chat.completion.chunk",
        "created": 1234567890,
        "model": "claude-3",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 1500,
            "completion_tokens": 500,
            "total_tokens": 2000,
            "cache_read_input_tokens": 300,
            "cache_creation_input_tokens": 200,
            "prompt_tokens_details": {"cached_tokens": 300, "audio_tokens": 25},
        },
    }
    transformer.transform(chunk)
    usage = transformer.get_usage()
    assert usage is not None
    assert usage.cache_read_input_tokens == 300
    assert usage.cache_creation_input_tokens == 200
    # The dialect duplicate is dropped; unrelated details survive.
    assert usage.prompt_tokens_details is not None
    assert usage.prompt_tokens_details.cached_tokens is None
    assert usage.prompt_tokens_details.audio_tokens == 25
    # The client-facing pending usage keeps the dialect copy verbatim.
    assert transformer._pending_usage["prompt_tokens_details"]["cached_tokens"] == 300


def test_openai_streaming_usage_lifts_openai_dialect_cached_tokens():
    """OpenAI-family providers report cache reads ONLY via
    prompt_tokens_details.cached_tokens; with no flat field present the nested
    expression is lifted into the canonical one (ADR-0025).

    The fact used to survive *as nested* with a flat zero beside it, which made a
    streamed turn record a different cache-read field than a non-streamed one.
    One fact, one field.
    """
    transformer = OpenAIStreamingTransformer(model="gpt-4o", request_id="test")
    chunk = {
        "id": "chatcmpl-x",
        "object": "chat.completion.chunk",
        "created": 1234567890,
        "model": "gpt-4o",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 1000,
            "completion_tokens": 50,
            "total_tokens": 1050,
            "prompt_tokens_details": {"cached_tokens": 400},
        },
    }
    transformer.transform(chunk)
    usage = transformer.get_usage()
    assert usage is not None
    assert usage.cache_read_input_tokens == 400
    assert usage.prompt_tokens_details is None
    # The client-facing pending usage keeps the dialect copy verbatim.
    assert transformer._pending_usage["prompt_tokens_details"]["cached_tokens"] == 400


def test_anthropic_streaming_usage_dedups_cache_read_dialect_copy():
    """Anthropic protocol transformer: same canonical rule as the OpenAI one —
    the flat cache-read wins, the prompt_tokens_details copy is dropped."""
    from llm_proxy.protocols.anthropic.streaming import AnthropicStreamingTransformer

    transformer = AnthropicStreamingTransformer(model="claude-3", request_id="test")
    chunk = {
        "id": "msg_123",
        "object": "chat.completion.chunk",
        "created": 1234567890,
        "model": "claude-3",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 1500,
            "completion_tokens": 500,
            "total_tokens": 2000,
            "cache_read_input_tokens": 300,
            "cache_creation_input_tokens": 200,
            "prompt_tokens_details": {"cached_tokens": 300},
        },
    }
    transformer.transform(chunk)
    usage = transformer.get_usage()
    assert usage is not None
    assert usage.cache_read_input_tokens == 300
    assert usage.cache_creation_input_tokens == 200
    assert usage.prompt_tokens_details is None
    # The client-facing pending usage keeps the dialect copy verbatim.
    assert transformer._pending_usage["prompt_tokens_details"]["cached_tokens"] == 300


def test_anthropic_streaming_usage_lifts_openai_dialect_cached_tokens():
    """Anthropic protocol transformer serving an OpenAI-family provider: the
    nested dialect expression is the only one, so it is lifted into the canonical
    flat field (ADR-0025), exactly as the OpenAI transformer does it."""
    from llm_proxy.protocols.anthropic.streaming import AnthropicStreamingTransformer

    transformer = AnthropicStreamingTransformer(model="gpt-4o", request_id="test")
    chunk = {
        "id": "chatcmpl-x",
        "object": "chat.completion.chunk",
        "created": 1234567890,
        "model": "gpt-4o",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 1000,
            "completion_tokens": 50,
            "total_tokens": 1050,
            "prompt_tokens_details": {"cached_tokens": 400},
        },
    }
    transformer.transform(chunk)
    usage = transformer.get_usage()
    assert usage is not None
    assert usage.cache_read_input_tokens == 400
    assert usage.prompt_tokens_details is None
