"""In-memory reasoning cache keyed by function call_id, with response_id scoping.

Codex encrypts reasoning content but preserves ``call_id`` on the adjacent
``function_call`` item, so caching the plaintext reasoning against the call_id
it precedes lets later turns restore it after rewind, undo or reordering.

A call_id is only returned when it appears in exactly one cached response, so
stale reasoning is never used after a rewind (cc-switch style).
"""

import hashlib
from collections import OrderedDict, defaultdict
from contextlib import suppress
from typing import Any

from llm_proxy.observability.logger import get_logger

logger = get_logger(__name__)

_MAX_ENTRIES = 4096
# (tenant, response_id) -> {call_id -> reasoning_text}
_cache: OrderedDict[tuple[str, str], dict[str, str]] = OrderedDict()
# (tenant, call_id) -> set of response_ids (for ambiguity detection)
_call_index: dict[tuple[str, str], set[str]] = defaultdict(set)


def message_text_key(text: str) -> str | None:
    """Cache key pairing reasoning with an assistant message's visible text.

    Whitespace is ignored so the same turn keys identically whether the wire
    carried it as one string or as several text blocks.
    """
    compact = "".join(text.split())
    if not compact:
        return None
    return "msg:" + hashlib.sha256(compact.encode("utf-8")).hexdigest()


def store(
    response_id: str,
    call_id: str,
    reasoning_text: str,
    *,
    tenant: str | None = None,
) -> None:
    """Cache reasoning text against a function call_id, scoped by tenant + response.

    A missing tenant disables shared restoration: request identity is part of the
    cache key so one tenant can never restore another tenant's reasoning.
    """
    if not tenant or not call_id or not reasoning_text or not response_id:
        return
    key = (tenant, response_id)
    if key not in _cache:
        if len(_cache) >= _MAX_ENTRIES:
            _evict_oldest_response()
        _cache[key] = {}
    _cache[key][call_id] = reasoning_text
    _call_index[(tenant, call_id)].add(response_id)


def _evict_oldest_response() -> None:
    """LRU-evict the oldest response, pruning its ``_call_index`` back-links."""
    (evicted_tenant, evicted_id), call_ids = _cache.popitem(last=False)
    for call_id in call_ids:
        index_key = (evicted_tenant, call_id)
        response_ids = _call_index.get(index_key)
        if response_ids is None:
            continue
        response_ids.discard(evicted_id)
        if not response_ids:
            del _call_index[index_key]


def get(call_id: str, *, tenant: str | None = None) -> str | None:
    """Return cached reasoning text for a call_id, only if unique in this tenant.

    None when the tenant is missing, or when the call_id is absent or ambiguous
    (present in several cached responses), which prevents stale reasoning after
    rewind/undo and cross-tenant reads.
    """
    if not tenant:
        return None
    index_key = (tenant, call_id)
    response_ids = _call_index.get(index_key)
    if not response_ids or len(response_ids) != 1:
        return None
    response_id = next(iter(response_ids))
    return _cache.get((tenant, response_id), {}).get(call_id)


def cache_reasoning_from_blocks(
    blocks: list[Any] | None, response_id: str, *, tenant: str | None = None
) -> None:
    """Cache real reasoning text from internal response output blocks.

    Each tool-use block is paired with the nearest ``ThinkingBlock`` by index,
    because parsers may emit the tool call before or after the reasoning. Later
    turns can then restore it via :func:`get` even when the client did not echo
    it. Placeholder reasoning injected for DeepSeek-style echo never appears in
    ``InternalResponse.output``, so only genuine reasoning is cached.
    """
    if not blocks or not response_id or not tenant:
        return
    # Lazy: serialization code imports this module, and the models layer must
    # not be imported at module scope here.
    from llm_proxy.models.content_blocks import TOOL_CALL_BLOCK_TYPES, TextBlock, ThinkingBlock

    thinking_idx = [
        i
        for i, b in enumerate(blocks)
        if isinstance(b, ThinkingBlock) and getattr(b, "thinking", None)
    ]
    if not thinking_idx:
        return
    for i, block in enumerate(blocks):
        if not isinstance(block, TOOL_CALL_BLOCK_TYPES):
            continue
        call_id = getattr(block, "id", None)
        if not call_id:
            continue
        nearest = min(thinking_idx, key=lambda ti: abs(ti - i))
        thinking = getattr(blocks[nearest], "thinking", None)
        if thinking:
            store(response_id, call_id, thinking, tenant=tenant)
    visible = "".join(
        getattr(block, "text", "") for block in blocks if isinstance(block, TextBlock)
    )
    key = message_text_key(visible)
    if key:
        thinking_texts = [getattr(blocks[i], "thinking", None) for i in thinking_idx]
        store(
            response_id,
            key,
            "\n".join(text for text in thinking_texts if isinstance(text, str) and text),
            tenant=tenant,
        )


def cache_reasoning_from_response(response: Any, *, tenant: str | None = None) -> None:
    """Cache real reasoning from a parsed ``InternalResponse``."""
    if response is None:
        return
    cache_reasoning_from_blocks(
        getattr(response, "output", None),
        getattr(response, "id", "") or "",
        tenant=tenant,
    )


def try_cache_reasoning_from_response(response: Any, *, tenant: str | None = None) -> None:
    """Best-effort variant of :func:`cache_reasoning_from_response`; never raises."""
    with suppress(Exception):
        cache_reasoning_from_response(response, tenant=tenant)


def _extract_responses_reasoning_text(item: dict[str, Any]) -> str:
    for part in item.get("content", []):
        if isinstance(part, dict) and part.get("type") == "reasoning_text":
            text = part.get("text", "")
            if text:
                return text
    for part in item.get("summary", []):
        if isinstance(part, dict) and part.get("type") == "summary_text":
            text = part.get("text", "")
            if text:
                return text
    return ""


def _extract_responses_message_text(item: dict[str, Any]) -> str:
    parts = item.get("content")
    if not isinstance(parts, list):
        return ""
    texts: list[str] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        if part.get("type") in ("output_text", "text"):
            text = part.get("text")
            if isinstance(text, str):
                texts.append(text)
    return "".join(texts)


def cache_reasoning_from_responses_output(
    output: list[dict[str, Any]] | None,
    response_id: str,
    logger_prefix: str = "ReasoningCache",
    *,
    tenant: str | None = None,
) -> None:
    """Cache reasoning from raw Responses API output items (native paths).

    Verbatim bodies never become parsed blocks, so the cache is written straight
    from the wire shape. A model may emit the function_call before its reasoning
    (or carry reasoning in ``summary``), so each call is paired with the nearest
    reasoning text in either direction.
    """
    if not response_id or not output or not tenant:
        return

    last_reasoning: str | None = None
    pending_calls: list[str] = []
    cached_count = 0

    for item in output:
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        if item_type == "reasoning":
            text = _extract_responses_reasoning_text(item)
            if text:
                last_reasoning = text
                for cid in pending_calls:
                    store(response_id, cid, last_reasoning, tenant=tenant)
                    cached_count += 1
                pending_calls = []
        elif item_type == "function_call":
            call_id = item.get("call_id", "")
            if call_id:
                if last_reasoning:
                    store(response_id, call_id, last_reasoning, tenant=tenant)
                    cached_count += 1
                else:
                    pending_calls.append(call_id)
        elif item_type == "message" and last_reasoning:
            key = message_text_key(_extract_responses_message_text(item))
            if key:
                store(response_id, key, last_reasoning, tenant=tenant)
                cached_count += 1

    for cid in pending_calls:
        if last_reasoning:
            store(response_id, cid, last_reasoning, tenant=tenant)
            cached_count += 1

    if cached_count:
        logger.info(
            f"{logger_prefix}: cached {cached_count} reasoning item(s) "
            f"for response_id={response_id}",
            cached_count=cached_count,
            response_id=response_id,
        )
    else:
        # Most responses carry no reasoning items, so this only helps when
        # debugging reasoning restoration.
        logger.debug(
            f"{logger_prefix}: no reasoning items to cache for response_id={response_id} "
            f"(output has {len(output)} items)",
            output_item_count=len(output),
            response_id=response_id,
        )


def cache_reasoning_from_chat_completion_body(
    body: dict[str, Any], *, tenant: str | None = None
) -> None:
    """Cache reasoning from a raw Chat Completions response body.

    Wire-reuse bodies never become parsed blocks: the message's
    ``reasoning_content`` is built into blocks so the pairing rules stay in
    :func:`cache_reasoning_from_blocks`.
    """
    if not isinstance(body, dict) or not tenant:
        return
    response_id = body.get("id", "") or ""
    choices = body.get("choices")
    if not response_id or not isinstance(choices, list):
        return

    from llm_proxy.models.content_blocks import TextBlock, ThinkingBlock, ToolUseBlock

    blocks: list[Any] = []
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message")
        if not isinstance(message, dict):
            continue
        reasoning = message.get("reasoning_content") or message.get("reasoning")
        if not (isinstance(reasoning, str) and reasoning):
            # Mistral reasoning models carry thinking as content chunks.
            reasoning = _thinking_text_from_content(message.get("content"))
        if isinstance(reasoning, str) and reasoning:
            blocks.append(ThinkingBlock(thinking=reasoning))
        visible = _visible_chat_message_text(message.get("content"))
        if visible:
            blocks.append(TextBlock(text=visible))
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list):
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                call_id = tc.get("id")
                function = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                if call_id:
                    blocks.append(ToolUseBlock(id=call_id, name=function.get("name", ""), input={}))

    cache_reasoning_from_blocks(blocks, response_id, tenant=tenant)


def _visible_chat_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    texts: list[str] = []
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") in (None, "text"):
            text = part.get("text")
            if isinstance(text, str):
                texts.append(text)
    return "".join(texts)


def _thinking_text_from_content(content: Any) -> str:
    """Concatenated text of any ``thinking`` content chunks (Mistral shape)."""
    if not isinstance(content, list):
        return ""
    texts: list[str] = []
    for part in content:
        if not isinstance(part, dict) or part.get("type") != "thinking":
            continue
        value = part.get("thinking")
        if isinstance(value, str):
            texts.append(value)
        elif isinstance(value, list):
            texts.extend(
                item["text"]
                for item in value
                if isinstance(item, dict) and isinstance(item.get("text"), str)
            )
    return "\n".join(text for text in texts if text)


def cache_reasoning_from_anthropic_body(body: dict[str, Any], *, tenant: str | None = None) -> None:
    """Cache reasoning from a raw Anthropic Messages response body.

    Native passthrough answers never become internal blocks, so the cache is
    written straight from ``content`` (``thinking`` pairs with the nearest
    ``tool_use``, the same rule :func:`cache_reasoning_from_blocks` applies).
    """
    if not isinstance(body, dict) or not tenant:
        return
    response_id = body.get("id", "") or ""
    content = body.get("content")
    if not response_id or not isinstance(content, list):
        return

    from llm_proxy.models.content_blocks import TextBlock, ThinkingBlock, ToolUseBlock

    blocks: list[Any] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        block_type = block.get("type")
        if block_type == "thinking":
            text = block.get("thinking")
            if isinstance(text, str) and text:
                blocks.append(ThinkingBlock(thinking=text))
        elif block_type == "text":
            text = block.get("text")
            if isinstance(text, str) and text:
                blocks.append(TextBlock(text=text))
        elif block_type == "tool_use":
            call_id = block.get("id")
            if call_id:
                blocks.append(
                    ToolUseBlock(id=str(call_id), name=str(block.get("name") or ""), input={})
                )
    cache_reasoning_from_blocks(blocks, response_id, tenant=tenant)


def try_cache_reasoning_from_blocks(
    blocks: list[Any] | None, response_id: str, *, tenant: str | None = None
) -> None:
    """Best-effort variant of :func:`cache_reasoning_from_blocks`; never raises.

    The cache is an optimization, so a write failure must never fail a request;
    every raw/stream write site shares this contract (ADR-0012).
    """
    with suppress(Exception):
        cache_reasoning_from_blocks(blocks, response_id, tenant=tenant)


def try_cache_reasoning_from_responses_output(
    output: list[dict[str, Any]] | None,
    response_id: str,
    logger_prefix: str = "ReasoningCache",
    *,
    tenant: str | None = None,
) -> None:
    """Best-effort variant of :func:`cache_reasoning_from_responses_output`; never raises."""
    with suppress(Exception):
        cache_reasoning_from_responses_output(
            output, response_id, logger_prefix=logger_prefix, tenant=tenant
        )


def try_cache_reasoning_from_chat_completion_body(
    body: dict[str, Any], *, tenant: str | None = None
) -> None:
    """Best-effort variant of :func:`cache_reasoning_from_chat_completion_body`; never raises."""
    with suppress(Exception):
        cache_reasoning_from_chat_completion_body(body, tenant=tenant)


def try_cache_reasoning_from_anthropic_body(
    body: dict[str, Any], *, tenant: str | None = None
) -> None:
    """Best-effort :func:`cache_reasoning_from_anthropic_body`; never raises."""
    with suppress(Exception):
        cache_reasoning_from_anthropic_body(body, tenant=tenant)


def clear() -> None:
    """Clear all entries (tests)."""
    _cache.clear()
    _call_index.clear()
