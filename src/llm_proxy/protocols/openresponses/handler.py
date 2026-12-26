"""OpenResponses protocol endpoint (OpenAI Responses wire format)."""

import contextvars
from typing import Any

from llm_proxy.observability.logger import get_logger
from llm_proxy.protocols.base import ProtocolEndpoint
from llm_proxy.protocols.openresponses.input_tokens import handle_input_tokens
from llm_proxy.protocols.openresponses.schemas import (
    InputTokensRequest,
    InputTokensResponse,
    ResponsesRequest,
)
from llm_proxy.protocols.openresponses.serializer import (
    _tool_entry_name,
    _unique_raw_tools,
    conversation_to_input_items,
)
from llm_proxy.serialization.format_context import FormatContext

logger = get_logger(__name__)

_request_context: contextvars.ContextVar[FormatContext | None] = contextvars.ContextVar(
    "openresponses_format_context", default=None
)

_FORMAT_CONTEXT_FIELDS: tuple[str, ...] = (
    "instructions",
    "previous_response_id",
    "store",
    "metadata",
    "temperature",
    "top_p",
    "presence_penalty",
    "frequency_penalty",
    "truncation",
    "parallel_tool_calls",
    "max_output_tokens",
    "max_tool_calls",
    "reasoning",
    "service_tier",
    "text",
    "top_logprobs",
    "background",
    "safety_identifier",
    "prompt_cache_key",
    "include",
    "tool_choice",
    "tenant_id",
)


def _collect_raw_tools(data: dict) -> list[dict]:
    """Collect raw tool dicts from every source that can declare them.

    Tools arrive in the top-level ``tools`` array, inside ``additional_tools``
    items (Codex sends all of them that way) or inside ``tool_search_output``
    items. Downstream consumers, such as custom-tool detection, need the full set.
    """
    tools: list[dict] = [t for t in data.get("tools") or [] if isinstance(t, dict)]
    input_items = data.get("input")
    if isinstance(input_items, list):
        seen = {name for tool in tools if (name := _tool_entry_name(tool))}
        for item in input_items:
            if not isinstance(item, dict):
                continue
            if item.get("type") not in ("additional_tools", "tool_search_output"):
                continue
            tools.extend(_unique_raw_tools(item.get("tools") or [], seen))
    return tools


def set_format_context(data: dict) -> None:
    """Store the FormatContext for the current request; called before parsing."""
    kwargs: dict[str, Any] = {name: data.get(name) for name in _FORMAT_CONTEXT_FIELDS}
    # OpenAI parity: ``store`` defaults to true. Normalizing here rather than at
    # each consumer means the echoed body and the persistence decision that reads
    # it both see the effective value.
    if kwargs.get("store") is None:
        kwargs["store"] = True
    kwargs["tools"] = _collect_raw_tools(data)
    _request_context.set(FormatContext(**kwargs))


def get_format_context() -> FormatContext:
    return _request_context.get() or FormatContext()


def clear_format_context() -> None:
    _request_context.set(None)
    from llm_proxy.providers.openai.client_headers import clear_client_headers

    clear_client_headers()


async def _capture_client_headers(request: Any, fastapi_request: Any) -> None:
    """Capture Codex client headers before UnifiedProcessor runs.

    The OpenAI adapter merges them into native Responses requests; OAuth-style
    upstreams rely on these fingerprint headers to identify the client.
    """
    from llm_proxy.providers.openai.client_headers import capture_client_headers

    headers = getattr(fastapi_request, "headers", None)
    if headers is not None:
        capture_client_headers(headers)


def update_format_context(**kwargs: object) -> None:
    """Merge kwargs into the current FormatContext.

    For fields computed after parsing (e.g. ``namespace_map``) that the raw
    request dict does not carry.
    """
    ctx = get_format_context()
    for k, v in kwargs.items():
        if v is not None:
            setattr(ctx, k, v)
    _request_context.set(ctx)


def _get_streaming_transformer():
    from llm_proxy.protocols.openresponses.streaming import (
        OpenResponsesStreamingTransformer,
    )

    return OpenResponsesStreamingTransformer


def client_requested_store(request: Any, response_data: dict[str, Any] | None = None) -> bool:
    """Whether the client asked this response to be stored locally.

    The subscription route forces upstream ``store: false``; that upstream flag
    must not override the client's own storage intent (OpenAI default true).
    """
    protocol = getattr(request, "protocol_name", None)
    if protocol == "openresponses":
        raw = getattr(request, "_raw_protocol_data", None)
        if isinstance(raw, dict) and raw.get("store") is not None:
            return bool(raw["store"])
        params = getattr(request, "params", None)
        oai = getattr(params, "openai", None) if params is not None else None
        if oai is not None and getattr(oai, "store", None) is not None:
            return bool(oai.store)
        return True
    if response_data is None:
        return False
    return bool(response_data.get("store"))


def ensure_input_item_ids(value: Any) -> list[dict[str, Any]]:
    """Return input items with stable string ids, assigning missing ones once."""
    from llm_proxy.serialization.responses_toolkit import generate_item_id

    if isinstance(value, str):
        raw_items: list[Any] = [{"type": "message", "role": "user", "content": value}]
    elif isinstance(value, list):
        raw_items = value
    else:
        return []
    items: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        copied = dict(item)
        if not isinstance(copied.get("id"), str) or not copied["id"]:
            copied["id"] = generate_item_id()
        items.append(copied)
    return items


def _materialize_stored_input(
    response_data: dict[str, Any],
    unified_request: Any,
    raw_request_data: dict[str, Any],
) -> dict[str, Any]:
    """Attach the materialized conversation to a stored response body.

    Stored responses must carry the request input so ``previous_response_id`` continuations
    and ``/v1/responses/compact`` can replay the conversation. The unified request's
    conversation is already materialized, so converting it back is faithful for multi-turn
    chains; the raw request input is the fallback. The system message matching the echoed
    ``instructions`` is excluded, since continuations restore instructions from that field."""
    instructions = response_data.get("instructions")
    conversation = getattr(unified_request, "conversation", None)
    if conversation is not None and conversation.messages:
        try:
            items = conversation_to_input_items(conversation, exclude_system_text=instructions)
            if items:
                response_data["input"] = ensure_input_item_ids(items)
                return response_data
        except Exception:
            logger.debug("Failed to materialize conversation input items", exc_info=True)
    if isinstance(raw_request_data, dict) and raw_request_data.get("input") is not None:
        response_data["input"] = ensure_input_item_ids(raw_request_data["input"])
    return response_data


openresponses_protocol = ProtocolEndpoint(
    name="openresponses",
    # Aliases for base_urls that omit /v1 or double-write it ("{base}/v1" +
    # "/v1/responses"); the router registers the handler for every path.
    paths=["/v1/responses", "/responses", "/v1/v1/responses"],
    request_model=ResponsesRequest,
    streaming_transformer=_get_streaming_transformer,
    tags=["responses"],
    middleware=[_capture_client_headers],
    on_parse_request=set_format_context,
    on_format_done=clear_format_context,
    on_response_store=_materialize_stored_input,
    additional_routes=[
        (
            "/v1/responses/input_tokens",
            InputTokensRequest,
            InputTokensResponse,
            handle_input_tokens,
        )
    ],
)


__all__ = [
    "openresponses_protocol",
    "set_format_context",
    "get_format_context",
    "clear_format_context",
    "update_format_context",
    "client_requested_store",
    "ensure_input_item_ids",
]
