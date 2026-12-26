"""Anthropic Messages API protocol endpoint."""

import traceback
from contextlib import AsyncExitStack
from typing import Any

from fastapi import Request

from llm_proxy.core.errors.classification import is_key_level_status
from llm_proxy.core.exceptions import (
    AuthenticationFailedError,
    ModelNotFoundError,
    ProviderError,
)
from llm_proxy.core.reasoning_admission import WireDialect, sanitize_wire_body
from llm_proxy.models.content_blocks import TextBlock
from llm_proxy.observability.logger import get_logger
from llm_proxy.protocols.anthropic.schemas import (
    CountTokensRequest,
    CountTokensResponse,
    MessagesRequest,
)
from llm_proxy.protocols.anthropic.serializer import AnthropicProtocolSerializer  # noqa: F401
from llm_proxy.protocols.anthropic.streaming import AnthropicStreamingTransformer
from llm_proxy.protocols.base import ProtocolEndpoint
from llm_proxy.providers.anthropic.client_headers import (
    capture_client_headers,
    clear_client_headers,
    merge_body_betas,
    merge_captured_headers,
)

logger = get_logger(__name__)


async def _capture_client_headers(request: Any, fastapi_request: Any) -> None:
    """Capture Claude Code client headers before UnifiedProcessor runs.

    The Anthropic adapter merges them into native upstream requests (fingerprint
    headers and the ``anthropic-beta`` marker).
    """
    headers = getattr(fastapi_request, "headers", None)
    if headers is not None:
        capture_client_headers(headers)


def _clear_client_headers() -> None:
    """Drop the captured client headers after request formatting completes."""
    clear_client_headers()


def _merge_body_betas(raw_request_data: dict[str, Any]) -> None:
    """Protocol hook (on_parse_request): two back-compat lifts for non-SDK clients.

    A body-level ``betas`` list behaves like the ``anthropic-beta`` header. Both spellings
    are popped from the body, because the Messages API rejects unknown top-level fields and
    the native tier forwards this dict verbatim; the merged header context carries them
    upstream instead. Owns the header-context side effect so ``parse_request`` stays a pure
    conversion (ADR-0009)."""
    betas = raw_request_data.pop("betas", None)
    if isinstance(betas, list) and betas:
        merge_body_betas(betas)
    lift_body_headers(raw_request_data)


#: Body fields the official API spell as headers instead; the Messages API
#: rejects unknown top-level body fields, so these are lifted, not forwarded.
_BODY_TO_HEADER_FIELDS: frozendict[str, str] = frozendict(
    {
        "workspace_id": "anthropic-workspace-id",
        "user_profile_id": "anthropic-user-profile-id",
    }
)


def lift_body_headers(raw_request_data: dict[str, Any]) -> None:
    """Move header-spelled request fields out of the body into the header context."""
    lifted: dict[str, str] = {}
    for field_name, header_name in _BODY_TO_HEADER_FIELDS.items():
        value = raw_request_data.pop(field_name, None)
        if isinstance(value, str) and value:
            lifted[header_name] = value
    merge_captured_headers(lifted)


def _estimate_input_tokens(raw_request_data: dict[str, Any]) -> int:
    """Prompt-token estimate for the converted streaming tier.

    The wire reports the prompt count in ``message_start.usage``, but on the
    converted tier the real count only arrives in the terminal
    ``message_delta``, so the protocol estimates one with the same heuristics the
    count_tokens fallback uses.
    """
    # Function-level import: keeps tiktoken out of the startup graph.
    from llm_proxy.billing.tokens import count_messages_tokens, count_tokens, count_tools_tokens

    total_tokens = 0

    system_prompt = raw_request_data.get("system")
    if isinstance(system_prompt, str):
        total_tokens += count_tokens(system_prompt)
    elif isinstance(system_prompt, list):
        for block in system_prompt:
            if isinstance(block, dict) and block.get("type") == "text":
                total_tokens += count_tokens(block.get("text", ""))

    messages = raw_request_data.get("messages")
    if isinstance(messages, list):
        total_tokens += count_messages_tokens([m for m in messages if isinstance(m, dict)])

    tools = raw_request_data.get("tools")
    if isinstance(tools, list):
        total_tokens += count_tools_tokens(tools)

    return total_tokens


_BILLING_HEADER_PREFIX = "x-anthropic-billing-header:"


def _strip_claude_cli_billing_header(
    unified_request: Any, provider_name: str, fastapi_request: Any
) -> None:
    """Strip the ``x-anthropic-billing-header`` line Claude Code embeds in system text.

    Non-Anthropic upstreams may reject it, so it is removed on the
    ``on_provider_selected`` hook, where the upstream is known.
    """
    if provider_name.lower() in ("anthropic", "qwen", "qwen-intl"):
        return

    user_agent = getattr(fastapi_request, "headers", None)
    if user_agent is None or "claude-cli/" not in user_agent.get("user-agent", ""):
        return

    for msg in unified_request.conversation.system_messages:
        for block in msg.content:
            if not isinstance(block, TextBlock) or _BILLING_HEADER_PREFIX not in block.text:
                continue
            block.text = "\n".join(
                line for line in block.text.split("\n") if _BILLING_HEADER_PREFIX not in line
            ).strip()
    unified_request.conversation.system_messages = [
        msg for msg in unified_request.conversation.system_messages if msg.text_content.strip()
    ]


async def handle_count_tokens(
    request: CountTokensRequest, fastapi_request: Request
) -> CountTokensResponse:
    """Forward to an upstream count endpoint when there is one, else estimate.

    Native Anthropic providers return their real tokenizer count, which Claude
    Code's context decisions depend on; non-native providers and any forwarding
    failure fall back to a local heuristic.
    """
    # Client headers are captured by the protocol middleware chain (additional
    # routes run inside it). Only clear them here: this route bypasses
    # UnifiedProcessor, whose on_format_done hook would do it.
    try:
        forwarded = await _forward_count_tokens(request, fastapi_request)
        if forwarded is not None:
            return forwarded
    except AuthenticationFailedError, ModelNotFoundError:
        # Proxy-side policy decisions (key model restrictions, unknown model)
        # must reach the client: masking them with an estimate would bypass key
        # policy. Upstream transport failures fall through to the estimate.
        raise
    except ProviderError as exc:
        status = exc.status_code
        if status is not None and 400 <= status < 500 and status != 408:
            # A deterministic upstream request error (400/429/...) is actionable
            # by the client; only transport/timeout failures degrade to an estimate.
            raise
        stack_trace = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        logger.warning(
            "count_tokens upstream forwarding failed; using local estimate",
            extra={"exception": stack_trace},
        )
    except Exception as exc:  # noqa: BLE001 - unexpected failure degrades to estimate
        stack_trace = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        logger.warning(
            "count_tokens upstream forwarding failed; using local estimate",
            extra={"exception": stack_trace},
        )
    finally:
        clear_client_headers()

    return _estimate_count_tokens(request)


# Fields ``POST /v1/messages/count_tokens`` accepts (MessageCountTokensParams in
# the Anthropic SDK spec), plus the counting-relevant beta fields so a count
# matches the corresponding /v1/messages request.
_COUNT_TOKENS_FORWARD_FIELDS = frozenset(
    {
        "model",
        "messages",
        "system",
        "tools",
        "tool_choice",
        "thinking",
        "cache_control",
        "output_config",
        "context_management",
        "compaction",
        "mcp_servers",
        "speed",
    }
)


async def _forward_count_tokens(
    request: CountTokensRequest, fastapi_request: Request
) -> CountTokensResponse | None:
    """Try to count via the selected provider's upstream count endpoint.

    Key-level failures cool the current key and rotate to the next key of the
    same mapping before falling back to the local estimate; the breaker stays
    read-only (ADR-0024 / ADR-0073).
    """
    # Deferred: api.context imports protocols.registry at module level, which
    # would cycle back into this module.
    from llm_proxy.api.context import build_request_context

    context = await build_request_context(request, fastapi_request, protocol_name="anthropic")
    selection = context.orchestrator.select_next_provider(acquire_probe=False)
    if selection is None:
        return None

    while True:
        adapter = await context.services.adapter_factory(fastapi_request, selection)
        async with AsyncExitStack() as stack:
            await stack.enter_async_context(adapter)
            count_tokens_fn = getattr(adapter, "count_tokens", None)
            if count_tokens_fn is None:
                return None
            body = request.model_dump(exclude_none=True)
            # Body-level compatibility aliases (``betas``, ``workspace_id``, ...)
            # become the same headers the main Messages route would send.
            _merge_body_betas(body)
            # Strip fields the count endpoint does not define (max_tokens, stream,
            # container, ...) so a strict upstream cannot reject the body.
            body = {k: v for k, v in body.items() if k in _COUNT_TOKENS_FORWARD_FIELDS}
            if selection.provider_model_name:
                # Replace virtual/aliased model names with the upstream's real one.
                body["model"] = selection.provider_model_name
            # The body carries the client's thinking blocks; a credential minted
            # elsewhere is not admissible at this vendor (ADR-0072). No block is
            # synthesized: a token count must describe the body the client sent.
            sanitize_wire_body(
                body,
                wire=WireDialect.ANTHROPIC_MESSAGES,
                admission=adapter.target_admission(
                    WireDialect.ANTHROPIC_MESSAGES, ensure_tool_turn_text=False
                ),
            )
            try:
                data = await count_tokens_fn(body)
            except Exception as exc:  # noqa: BLE001 - rotate keys on key-level failures
                status = getattr(exc, "status_code", None)
                if is_key_level_status(status):
                    context.orchestrator.record_key_failure(exc, status)
                    if context.orchestrator.has_next_key():
                        next_selection = context.orchestrator.select_next_key()
                        if next_selection is not None:
                            selection = next_selection
                            continue
                raise
            input_tokens = data.get("input_tokens")
            if isinstance(input_tokens, bool) or not isinstance(input_tokens, int):
                return None
            return CountTokensResponse(input_tokens=input_tokens)


def _estimate_count_tokens(request: CountTokensRequest) -> CountTokensResponse:
    """Local heuristic token estimate (o200k_base) — fallback only."""
    return CountTokensResponse(
        input_tokens=_estimate_input_tokens(request.model_dump(exclude_none=True))
    )


# Aliases for base_urls that omit /v1 or double-write it ("{base}/v1" +
# "/v1/messages"); the count_tokens sub-route gets the same set.
_MESSAGES_PATHS = ("/v1/messages", "/messages", "/v1/v1/messages")


anthropic_protocol = ProtocolEndpoint(
    name="anthropic",
    paths=list(_MESSAGES_PATHS),
    request_model=MessagesRequest,
    streaming_transformer=AnthropicStreamingTransformer,
    middleware=[_capture_client_headers],
    on_parse_request=_merge_body_betas,
    on_format_done=_clear_client_headers,
    on_provider_selected=_strip_claude_cli_billing_header,
    estimate_input_tokens=_estimate_input_tokens,
    additional_routes=[
        (
            f"{messages_path}/count_tokens",
            CountTokensRequest,
            CountTokensResponse,
            handle_count_tokens,
        )
        for messages_path in _MESSAGES_PATHS
    ],
)


__all__ = ["anthropic_protocol"]
