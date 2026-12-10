"""Token counting utilities using tiktoken."""

import asyncio
import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

lazy import tiktoken

from llm_proxy.core.constants import TOKEN_ENCODING_CACHE_SIZE
from llm_proxy.models.types import Usage
from llm_proxy.observability.logger import get_logger

logger = get_logger(__name__)

_MESSAGE_CACHE_SIZE = 256
_messages_token_cache: dict[str, int] = {}


def _compute_messages_hash(messages: list[dict[str, Any]]) -> str:
    import orjson

    try:
        data = orjson.dumps(messages, option=orjson.OPT_SORT_KEYS)
        return hashlib.sha256(data).hexdigest()[:16]
    except TypeError, ValueError:
        return hashlib.sha256(str(messages).encode("utf-8")).hexdigest()[:16]


def _get_cached_messages_tokens(messages_hash: str) -> int | None:
    return _messages_token_cache.get(messages_hash)


def _set_cached_messages_tokens(messages_hash: str, count: int) -> None:
    if len(_messages_token_cache) < _MESSAGE_CACHE_SIZE:
        _messages_token_cache[messages_hash] = count


@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cache_creation_input_tokens: int = 0  # Anthropic: tokens used to create cache
    cache_read_input_tokens: int = 0  # Anthropic/Gemini: tokens read from cache
    cached_prompt_tokens: int = 0  # OpenAI: cached_tokens from prompt_tokens_details
    # Part of ``cache_creation_input_tokens`` written with a long cache lifetime
    # (OpenAI ``cache_write_tokens_details.ttl_12h_tokens``), priced above the default.
    cache_write_long_tokens: int = 0
    audio_input_tokens: int = 0  # OpenAI: audio tokens in prompt
    audio_output_tokens: int = 0  # OpenAI: audio tokens in completion
    reasoning_tokens: int = 0  # thinking tokens, already counted in completion_tokens
    image_input_tokens: int = 0  # gpt-image: image tokens in prompt
    images_generated: int = 0
    audio_duration_seconds: float = 0.0  # STT: duration of transcribed audio
    tts_characters: int = 0  # TTS: characters of the synthesized input text
    web_search_requests: int = 0


@dataclass(frozen=True)
class ProxyBillableDimensions:
    """Billable quantities the proxy itself produced (images, TTS characters,
    web searches). Not provider facts, so they are priced beside the canonical
    usage record rather than carried in it (ADR-0025).
    """

    images_generated: int | None = None
    tts_characters: int | None = None
    web_search_requests: int | None = None


def token_usage_from(
    usage: Usage | None,
    dimensions: ProxyBillableDimensions | None = None,
) -> TokenUsage:
    """Build billing's read model from the canonical usage record.

    The record's input count already includes the cache counters (the canonical
    invariant, CONTEXT.md -> Canonical usage record), so this maps fields without
    re-interpreting dialect wire shapes; a record carrying both cache-read shapes
    keeps the flat field and zeroes the nested one (same tokens).
    """
    result = TokenUsage()

    if usage is not None:
        result.prompt_tokens = usage.input_tokens
        result.completion_tokens = usage.output_tokens
        result.total_tokens = usage.total_tokens or 0
        result.cache_read_input_tokens = usage.cache_read_input_tokens or 0
        result.cache_creation_input_tokens = usage.cache_creation_input_tokens or 0
        result.audio_duration_seconds = usage.audio_duration_seconds or 0.0
        result.reasoning_tokens = usage.reasoning_tokens or 0

        prompt_details = usage.prompt_tokens_details
        if prompt_details is not None:
            result.cached_prompt_tokens = prompt_details.cached_tokens or 0
            result.cache_write_long_tokens = prompt_details.cache_write_long_tokens or 0
            result.audio_input_tokens = prompt_details.audio_tokens or 0
            result.image_input_tokens = prompt_details.image_tokens or 0
            # The nested cache-write expression is only a fallback for the flat
            # field: one fact, one billable amount.
            if not result.cache_creation_input_tokens and prompt_details.cache_write_tokens:
                result.cache_creation_input_tokens = prompt_details.cache_write_tokens

        completion_details = usage.completion_tokens_details
        if completion_details is not None:
            result.audio_output_tokens = completion_details.audio_tokens or 0
            # The flat field is the canonical expression (ADR-0025); the nested one
            # is a fallback for a record that only carries the wire shape.
            if not result.reasoning_tokens:
                result.reasoning_tokens = completion_details.reasoning_tokens or 0

    if result.cache_read_input_tokens and result.cached_prompt_tokens:
        result.cached_prompt_tokens = 0

    # A long-lifetime write is a slice of the write total: a record that lost the
    # total, or reports a slice larger than it, is read as "all writes are long"
    # rather than billing tokens never written.
    if result.cache_write_long_tokens:
        result.cache_write_long_tokens = min(
            result.cache_write_long_tokens, result.cache_creation_input_tokens
        )

    if dimensions is not None:
        result.images_generated = dimensions.images_generated or 0
        result.tts_characters = dimensions.tts_characters or 0

    # Two routes reach the count: the provider's own (in the record) and the
    # proxy-executed searches (in dimensions, already added to the record's value).
    # Dimensions win when present; the record answers for record-only callers
    # (the Realtime observer).
    if dimensions is not None and dimensions.web_search_requests is not None:
        result.web_search_requests = dimensions.web_search_requests
    elif usage is not None and usage.web_search_requests is not None:
        result.web_search_requests = usage.web_search_requests or 0

    # A record that reports no total still bills its counters.
    if not result.total_tokens and (result.prompt_tokens or result.completion_tokens):
        result.total_tokens = result.prompt_tokens + result.completion_tokens

    return result


@lru_cache(maxsize=TOKEN_ENCODING_CACHE_SIZE)
def _text_hash(text: str) -> str:
    """Stable short cache key; hashing avoids holding full texts in memory."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


_encoding = None
_token_cache: dict[str, int] = {}


def _get_encoding() -> tiktoken.Encoding:
    global _encoding
    if _encoding is None:
        _encoding = tiktoken.get_encoding("o200k_base")
    return _encoding


def _get_cached_token_count(text_hash: str) -> int | None:
    return _token_cache.get(text_hash)


def _set_cached_token_count(text_hash: str, count: int) -> None:
    if len(_token_cache) < TOKEN_ENCODING_CACHE_SIZE:
        _token_cache[text_hash] = count


def _batch_encode_texts(texts: list[str]) -> dict[str, int]:
    """Encode texts cache-first: only texts not already cached are encoded."""
    result: dict[str, int] = {}
    uncached_texts: list[tuple[str, str]] = []

    for text in texts:
        if not text:
            continue
        text_hash = _text_hash(text)
        cached = _get_cached_token_count(text_hash)
        if cached is not None:
            result[text] = cached
        else:
            uncached_texts.append((text, text_hash))

    if uncached_texts:
        encoding = _get_encoding()
        for text, text_hash in uncached_texts:
            count = len(encoding.encode(text))
            _set_cached_token_count(text_hash, count)
            result[text] = count

    return result


def count_tokens(text: str | None) -> int:
    """Count tokens in a text string using the shared o200k_base encoding."""
    if not text:
        return 0

    text_hash = _text_hash(text)
    cached = _get_cached_token_count(text_hash)
    if cached is not None:
        return cached

    encoding = _get_encoding()
    count = len(encoding.encode(text))
    _set_cached_token_count(text_hash, count)
    return count


def _extract_text_fields(item: dict[str, Any], *keys: str) -> list[str]:
    texts = []
    for key in keys:
        value = item.get(key)
        if value and isinstance(value, str):
            texts.append(value)
        elif value and isinstance(value, dict):
            texts.append(str(value))
    return texts


def _extract_text_list(content: Any) -> list[str]:
    texts = []
    if not isinstance(content, list):
        return texts

    for item in content:
        if isinstance(item, str):
            texts.append(item)
        elif isinstance(item, dict):
            part_type = item.get("type")
            if isinstance(part_type, str):
                handler = _CONTENT_TYPE_HANDLERS.get(part_type)
                if handler:
                    texts.extend(handler(item))
    return texts


def _handle_text_content(item: dict[str, Any]) -> list[str]:
    text = item.get("text", "")
    return [text] if text else []


def _handle_image_url(item: dict[str, Any]) -> list[str]:
    return []  # caller adds the fixed image-token count (approximately 85)


def _handle_thinking(item: dict[str, Any]) -> list[str]:
    texts = []
    thinking = item.get("thinking", "")
    if thinking:
        texts.append(thinking)
    signature = item.get("signature")
    if signature:
        texts.append(signature)
    return texts


def _handle_tool_use(item: dict[str, Any]) -> list[str]:
    return _extract_text_fields(item, "id", "name", "input")


def _handle_tool_result(item: dict[str, Any]) -> list[str]:
    texts = []
    tool_use_id = item.get("tool_use_id", "")
    if tool_use_id:
        texts.append(tool_use_id)
    result_content = item.get("content")
    if isinstance(result_content, str):
        texts.append(result_content)
    elif isinstance(result_content, list):
        for rc in result_content:
            if isinstance(rc, dict):
                if rc.get("type") == "text":
                    text = rc.get("text", "")
                    if text:
                        texts.append(text)
                elif isinstance(rc, str):
                    texts.append(rc)
    return texts


def _handle_server_tool_use(item: dict[str, Any]) -> list[str]:
    return _extract_text_fields(item, "id", "name", "input")


def _handle_web_search_tool_result(item: dict[str, Any]) -> list[str]:
    texts = []
    tool_use_id = item.get("tool_use_id", "")
    if tool_use_id:
        texts.append(tool_use_id)
    web_content = item.get("content")
    if isinstance(web_content, list):
        for result in web_content:
            if isinstance(result, dict):
                title = result.get("title", "")
                url = result.get("url", "")
                if title:
                    texts.append(title)
                if url:
                    texts.append(url)
    return texts


def _handle_web_fetch_tool_result(item: dict[str, Any]) -> list[str]:
    texts = []
    tool_use_id = item.get("tool_use_id", "")
    if tool_use_id:
        texts.append(tool_use_id)
    content = item.get("content")
    if isinstance(content, str):
        texts.append(content)
    elif isinstance(content, list):
        texts.extend(_extract_text_list(content))
    return texts


def _handle_code_execution_tool_result(item: dict[str, Any]) -> list[str]:
    texts = []
    tool_use_id = item.get("tool_use_id", "")
    if tool_use_id:
        texts.append(tool_use_id)
    content = item.get("content")
    if isinstance(content, str):
        texts.append(content)
    elif isinstance(content, list):
        texts.extend(_extract_text_list(content))
    return texts


def _handle_bash_code_execution_tool_result(item: dict[str, Any]) -> list[str]:
    texts = []
    tool_use_id = item.get("tool_use_id", "")
    if tool_use_id:
        texts.append(tool_use_id)
    content = item.get("content")
    if isinstance(content, str):
        texts.append(content)
    elif isinstance(content, list):
        texts.extend(_extract_text_list(content))
    return texts


def _handle_text_editor_tool_result(item: dict[str, Any]) -> list[str]:
    texts = []
    tool_use_id = item.get("tool_use_id", "")
    if tool_use_id:
        texts.append(tool_use_id)
    content = item.get("content")
    if isinstance(content, str):
        texts.append(content)
    elif isinstance(content, list):
        texts.extend(_extract_text_list(content))
    return texts


def _handle_tool_search_tool_result(item: dict[str, Any]) -> list[str]:
    texts = []
    tool_use_id = item.get("tool_use_id", "")
    if tool_use_id:
        texts.append(tool_use_id)
    content = item.get("content")
    if isinstance(content, str):
        texts.append(content)
    elif isinstance(content, list):
        texts.extend(_extract_text_list(content))
    return texts


def _handle_search_result(item: dict[str, Any]) -> list[str]:
    texts = []
    if item.get("file_id"):
        texts.append(item["file_id"])
    if item.get("title"):
        texts.append(item["title"])
    content = item.get("content")
    if isinstance(content, str):
        texts.append(content)
    elif isinstance(content, list):
        texts.extend(_extract_text_list(content))
    return texts


def _handle_container_upload(item: dict[str, Any]) -> list[str]:
    texts = []
    if item.get("file_id"):
        texts.append(item["file_id"])
    if item.get("filename"):
        texts.append(item["filename"])
    if item.get("content"):
        texts.append(item["content"])
    return texts


def _handle_tool_reference(item: dict[str, Any]) -> list[str]:
    texts = []
    if item.get("tool_id"):
        texts.append(item["tool_id"])
    if item.get("tool_name"):
        texts.append(item["tool_name"])
    if item.get("tool_type"):
        texts.append(item["tool_type"])
    return texts


# Wire content types -> text extractors; add new content block types here.
_CONTENT_TYPE_HANDLERS: dict[str, Callable[[dict[str, Any]], list[str]]] = {
    "text": _handle_text_content,
    # OpenResponses input_text/output_text/summary_text all carry a plain ``text`` key.
    "input_text": _handle_text_content,
    "output_text": _handle_text_content,
    "summary_text": _handle_text_content,
    "image_url": _handle_image_url,
    "thinking": _handle_thinking,
    "tool_use": _handle_tool_use,
    "tool_result": _handle_tool_result,
    "server_tool_use": _handle_server_tool_use,
    "web_search_tool_result": _handle_web_search_tool_result,
    "web_fetch_tool_result": _handle_web_fetch_tool_result,
    "code_execution_tool_result": _handle_code_execution_tool_result,
    "bash_code_execution_tool_result": _handle_bash_code_execution_tool_result,
    "text_editor_code_execution_tool_result": _handle_text_editor_tool_result,
    "tool_search_tool_result": _handle_tool_search_tool_result,
    "search_result": _handle_search_result,
    "container_upload": _handle_container_upload,
    "tool_reference": _handle_tool_reference,
}

_IMAGE_URL_TOKENS = 85


def _count_text_content(content: Any) -> int:
    """Count tokens across str, list and dict content shapes."""
    tokens = 0
    texts_to_encode = []

    if isinstance(content, str):
        if content:
            texts_to_encode.append(content)
    elif isinstance(content, list):
        for item in content:
            if isinstance(item, str):
                texts_to_encode.append(item)
            elif isinstance(item, dict):
                part_type = item.get("type")
                if isinstance(part_type, str):
                    handler = _CONTENT_TYPE_HANDLERS.get(part_type)
                    if handler:
                        texts_to_encode.extend(handler(item))
                    if part_type == "image_url":
                        tokens += _IMAGE_URL_TOKENS

    token_counts = _batch_encode_texts(texts_to_encode)
    tokens += sum(token_counts.values())

    return tokens


def count_messages_tokens(messages: list[dict[str, Any]]) -> int:
    """Count tokens in a message list, across OpenAI, Anthropic and Gemini
    message formats. Message- and text-level caching on top."""
    if not messages:
        return 0

    messages_hash = _compute_messages_hash(messages)
    cached = _get_cached_messages_tokens(messages_hash)
    if cached is not None:
        return cached

    total_tokens = 0
    texts_to_encode = []

    for message in messages:
        if not isinstance(message, dict):
            continue

        role = message.get("role", "")
        content = message.get("content")

        tokens_per_message = 3
        total_tokens += tokens_per_message

        if role:
            texts_to_encode.append(role)

        reasoning_content = message.get("reasoning_content")
        if reasoning_content:
            if isinstance(reasoning_content, str):
                texts_to_encode.append(reasoning_content)
            elif isinstance(reasoning_content, list):
                for item in reasoning_content:
                    if isinstance(item, dict):
                        text = item.get("text", "") or item.get("reasoning_content", "")
                        if text:
                            texts_to_encode.append(text)
            elif isinstance(reasoning_content, dict):
                text = reasoning_content.get("text", "") or reasoning_content.get(
                    "reasoning_content", ""
                )
                if text:
                    texts_to_encode.append(text)
                signature = reasoning_content.get("signature")
                if signature:
                    texts_to_encode.append(signature)

        tool_calls = message.get("tool_calls")
        if tool_calls:
            for tc in tool_calls:
                total_tokens += 6
                tc_id = tc.get("id", "")
                if tc_id:
                    texts_to_encode.append(tc_id)
                function = tc.get("function", {})
                if function:
                    func_name = function.get("name", "")
                    func_args = function.get("arguments", "")
                    if func_name:
                        texts_to_encode.append(func_name)
                    if func_args:
                        texts_to_encode.append(func_args)

        if content:
            total_tokens += _count_text_content(content)

        parts = message.get("parts")
        if parts:
            for part in parts:
                if isinstance(part, dict):
                    text = part.get("text", "")
                    if text:
                        texts_to_encode.append(text)

                    if "functionCall" in part:
                        fc = part["functionCall"]
                        func_name = fc.get("name", "")
                        args = fc.get("args", {})
                        if func_name:
                            texts_to_encode.append(func_name)
                        if args:
                            texts_to_encode.append(str(args))

                    if "functionResponse" in part:
                        fr = part["functionResponse"]
                        func_name = fr.get("name", "")
                        response = fr.get("response", {})
                        if func_name:
                            texts_to_encode.append(func_name)
                        if isinstance(response, dict):
                            content_val = response.get("content")
                            if isinstance(content_val, str):
                                texts_to_encode.append(content_val)
                            elif isinstance(content_val, list):
                                for item in content_val:
                                    if isinstance(item, dict):
                                        text = item.get("text", "")
                                        if text:
                                            texts_to_encode.append(text)

    token_counts = _batch_encode_texts(texts_to_encode)
    total_tokens += sum(token_counts.values())
    total_tokens += 3

    _set_cached_messages_tokens(messages_hash, total_tokens)
    return total_tokens


def estimate_usage_from_request(
    messages: list[dict[str, Any]] | None,
    completion_text: str | None = None,
) -> dict[str, int]:
    prompt_tokens = 0
    if messages:
        prompt_tokens = count_messages_tokens(messages)

    completion_tokens = 0
    if completion_text:
        completion_tokens = count_tokens(completion_text)

    total_tokens = prompt_tokens + completion_tokens

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


def count_tools_tokens(tools: list[Any] | None) -> int:
    """Count tokens in tool definitions, dict (Anthropic/OpenAI) or object format."""
    if not tools:
        return 0

    total_tokens = 0
    for tool in tools:
        if isinstance(tool, dict):
            name = tool.get("name", "")
            description = tool.get("description", "")
            # Anthropic: input_schema, OpenAI: parameters
            schema = tool.get("input_schema") or tool.get("parameters", {})
        else:
            name = getattr(tool, "name", "") or ""
            description = getattr(tool, "description", "") or ""
            schema = getattr(tool, "parameters", {}) or {}

        if name:
            total_tokens += count_tokens(name)
        if description:
            total_tokens += count_tokens(description)
        if schema:
            total_tokens += count_tokens(str(schema))

    return total_tokens


def count_embedding_input_tokens(input_data: str | list[str] | None) -> int:
    if not input_data:
        return 0

    if isinstance(input_data, str):
        return count_tokens(input_data)

    total = 0
    for text in input_data:
        if text and isinstance(text, str):
            total += count_tokens(text)
    return total


def estimate_embedding_usage(
    input_data: str | list[str] | None,
) -> dict[str, int]:
    """Embeddings have no completion tokens, so only ``prompt_tokens`` is set."""
    prompt_tokens = count_embedding_input_tokens(input_data)

    return {
        "prompt_tokens": prompt_tokens,
        "total_tokens": prompt_tokens,
    }


async def count_messages_tokens_async(messages: list[dict[str, Any]]) -> int:
    """Run counting in a thread pool; long conversations are CPU-heavy."""
    return await asyncio.to_thread(count_messages_tokens, messages)


async def count_tools_tokens_async(tools: list[Any] | None) -> int:
    if not tools:
        return 0
    return await asyncio.to_thread(count_tools_tokens, tools)
