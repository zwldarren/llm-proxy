"""Tests for the reasoning cache write paths (core.reasoning_cache).

The cache restores reasoning text (keyed by tool-call id, scoped by
response id) when a later openresponses materialization needs it. Every
response path — parsed, wire-reuse verbatim, and native passthrough — must
feed it; these tests pin the raw-body extractors the verbatim paths use.
"""

import types

import pytest

from llm_proxy.core import reasoning_cache
from llm_proxy.core.conversion import NativePassthroughHandler
from llm_proxy.core.reasoning_cache import (
    cache_reasoning_from_anthropic_body,
    cache_reasoning_from_chat_completion_body,
    cache_reasoning_from_responses_output,
)


@pytest.fixture(autouse=True)
def _clear_cache():
    reasoning_cache.clear()
    yield
    reasoning_cache.clear()


class TestCacheReasoningFromResponsesOutput:
    def test_reasoning_before_call(self):
        output = [
            {
                "type": "reasoning",
                "content": [{"type": "reasoning_text", "text": "chain"}],
            },
            {"type": "function_call", "call_id": "call_1", "name": "f"},
        ]
        cache_reasoning_from_responses_output(output, "resp_1", tenant="t1")
        assert reasoning_cache.get("call_1", tenant="t1") == "chain"

    def test_call_before_reasoning_backfills(self):
        """A model may emit the function_call before its reasoning."""
        output = [
            {"type": "function_call", "call_id": "call_1", "name": "f"},
            {
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "late chain"}],
            },
        ]
        cache_reasoning_from_responses_output(output, "resp_1", tenant="t1")
        assert reasoning_cache.get("call_1", tenant="t1") == "late chain"

    def test_missing_response_id_is_noop(self):
        output = [
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "x"}]},
            {"type": "function_call", "call_id": "call_1"},
        ]
        cache_reasoning_from_responses_output(output, "", tenant="t1")
        assert reasoning_cache.get("call_1", tenant="t1") is None

    def test_no_reasoning_is_noop(self):
        cache_reasoning_from_responses_output(
            [{"type": "function_call", "call_id": "call_1"}], "resp_1", tenant="t1"
        )
        assert reasoning_cache.get("call_1", tenant="t1") is None


class TestCacheReasoningFromChatCompletionBody:
    def test_pairs_reasoning_with_tool_calls(self):
        body = {
            "id": "chatcmpl-1",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "reasoning_content": "thinking hard",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "f", "arguments": "{}"},
                            }
                        ],
                    }
                }
            ],
        }
        cache_reasoning_from_chat_completion_body(body, tenant="t1")
        assert reasoning_cache.get("call_1", tenant="t1") == "thinking hard"

    def test_raw_reasoning_field_accepted(self):
        """The pre-rename provider field name still feeds the cache."""
        body = {
            "id": "chatcmpl-1",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "reasoning": "raw field",
                        "tool_calls": [{"id": "call_2", "type": "function", "function": {}}],
                    }
                }
            ],
        }
        cache_reasoning_from_chat_completion_body(body, tenant="t1")
        assert reasoning_cache.get("call_2", tenant="t1") == "raw field"

    def test_thinking_content_chunks_feed_the_cache(self):
        """Mistral reasoning models put the trace in content chunks."""
        body = {
            "id": "chatcmpl-1",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "thinking",
                                "thinking": [{"type": "text", "text": "trace"}],
                            },
                            {"type": "text", "text": "answer"},
                        ],
                        "tool_calls": [{"id": "call_t", "type": "function", "function": {}}],
                    }
                }
            ],
        }
        cache_reasoning_from_chat_completion_body(body, tenant="t1")
        assert reasoning_cache.get("call_t", tenant="t1") == "trace"

    def test_reasoning_without_tool_calls_not_cached(self):
        """Cache entries are keyed by call_id; bare reasoning has no key."""
        body = {
            "id": "chatcmpl-1",
            "choices": [{"message": {"role": "assistant", "reasoning_content": "x"}}],
        }
        cache_reasoning_from_chat_completion_body(body, tenant="t1")
        # Nothing to assert against a key — the cache must simply stay empty.
        assert reasoning_cache.get("call_1", tenant="t1") is None


class TestNativeStreamReasoningCache:
    """The native openresponses stream bypasses the chunk transformer, so the
    terminal snapshot is the only place reasoning can enter the cache."""

    def test_terminal_snapshot_feeds_cache(self):
        transformer = types.SimpleNamespace(
            state=types.SimpleNamespace(final_response_payload=None, tenant_id="t1")
        )
        chunk = (
            "event: response.completed\n"
            'data: {"type":"response.completed","response":{"id":"resp_9",'
            '"output":['
            '{"type":"reasoning","summary":[{"type":"summary_text","text":"chain"}]},'
            '{"type":"function_call","call_id":"call_9","name":"f"}'
            "]}}\n\n"
        )

        NativePassthroughHandler.maybe_capture_native_openresponses(chunk, transformer, None)

        assert reasoning_cache.get("call_9", tenant="t1") == "chain"
        # Snapshot bookkeeping still happens alongside the cache write.
        assert transformer.state.final_response_payload["id"] == "resp_9"


class TestEvictionPrunesCallIndex:
    """LRU eviction must prune the call_id -> response_ids back-links.

    Otherwise the index grows without bound and, worse, keeps pointing at
    evicted response ids so ``get()`` treats a reused call_id as ambiguous
    and returns None forever.
    """

    def test_evicted_response_is_removed_from_the_index(self, monkeypatch):
        monkeypatch.setattr(reasoning_cache, "_MAX_ENTRIES", 2)
        reasoning_cache.store("resp_1", "call_a", "one", tenant="t1")
        reasoning_cache.store("resp_2", "call_b", "two", tenant="t1")
        # Storing a third response evicts resp_1.
        reasoning_cache.store("resp_3", "call_c", "three", tenant="t1")

        assert reasoning_cache.get("call_a", tenant="t1") is None
        assert ("t1", "call_a") not in reasoning_cache._call_index
        assert reasoning_cache.get("call_b", tenant="t1") == "two"
        assert reasoning_cache.get("call_c", tenant="t1") == "three"

    def test_reused_call_id_is_not_stale_ambiguous(self, monkeypatch):
        monkeypatch.setattr(reasoning_cache, "_MAX_ENTRIES", 2)
        reasoning_cache.store("resp_1", "call_x", "old", tenant="t1")
        reasoning_cache.store("resp_2", "call_y", "two", tenant="t1")
        # Evicts resp_1; call_x's back-link must go with it.
        reasoning_cache.store("resp_3", "call_z", "three", tenant="t1")
        # Reuse the same call id in a live response: it must resolve, not be
        # treated as ambiguous against the evicted response.
        reasoning_cache.store("resp_3", "call_x", "new", tenant="t1")

        assert reasoning_cache.get("call_x", tenant="t1") == "new"


class TestTenantIsolation:
    """Reasoning cached for one tenant is never visible to another or anonymously."""

    def test_cross_tenant_lookup_misses(self):
        output = [
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "secret"}]},
            {"type": "function_call", "call_id": "shared_call", "name": "f"},
        ]
        cache_reasoning_from_responses_output(output, "resp_1", tenant="tenant-a")
        assert reasoning_cache.get("shared_call", tenant="tenant-a") == "secret"
        assert reasoning_cache.get("shared_call", tenant="tenant-b") is None
        assert reasoning_cache.get("shared_call") is None

    def test_missing_tenant_disables_writes(self):
        reasoning_cache.store("resp_1", "call_1", "secret")
        assert reasoning_cache.get("call_1", tenant="tenant-a") is None
        assert reasoning_cache.get("call_1") is None


class TestCacheReasoningFromAnthropicBody:
    def test_thinking_pairs_with_tool_use(self):
        body = {
            "id": "msg_1",
            "content": [
                {"type": "thinking", "thinking": "chain"},
                {"type": "tool_use", "id": "toolu_1", "name": "f", "input": {}},
            ],
        }
        cache_reasoning_from_anthropic_body(body, tenant="t1")
        assert reasoning_cache.get("toolu_1", tenant="t1") == "chain"
