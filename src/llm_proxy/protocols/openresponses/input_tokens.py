"""``POST /v1/responses/input_tokens``: estimate a prompt without invoking the model.

Mirrors Anthropic's ``/v1/messages/count_tokens``: forward to the selected
provider when it implements the endpoint (MiniMax's real count beats a local
heuristic), and fall back to an estimate otherwise or when the call fails.
"""

from contextlib import AsyncExitStack

from fastapi import Request

from llm_proxy.protocols.openresponses.schemas import (
    InputTokensRequest,
    InputTokensResponse,
)

#: Fields that change the prompt size; everything else a generation request
#: carries is dropped so a strict upstream cannot reject the forwarded body.
_COUNT_FIELDS = (
    "model",
    "input",
    "instructions",
    "tools",
    "tool_choice",
    "text",
    "reasoning",
    "previous_response_id",
    "conversation",
    "truncation",
    "prompt",
)


def _estimate_input_tokens(request: InputTokensRequest) -> int:
    """Local prompt-token estimate (o200k) — the fallback when the upstream cannot answer."""
    import json

    from llm_proxy.billing.tokens import count_tokens

    def count_value(value: object) -> int:
        if isinstance(value, str):
            return count_tokens(value) if value else 0
        if isinstance(value, list):
            return sum(count_value(item) for item in value)
        if isinstance(value, dict):
            subtotal = 0
            for key, item in value.items():
                if key in (
                    "text",
                    "content",
                    "refusal",
                    "thinking",
                    "arguments",
                    "description",
                    "name",
                    "instructions",
                    "output",
                    "tools",
                    "input",
                ):
                    subtotal += count_value(item)
                elif key in ("parameters", "schema") and isinstance(item, dict):
                    subtotal += count_tokens(
                        json.dumps(item, separators=(",", ":"), ensure_ascii=False)
                    )
            return subtotal
        return 0

    total = count_value(request.instructions)
    total += count_value(request.input)
    total += count_value(request.tools or [])
    return total


async def handle_input_tokens(
    request: InputTokensRequest, fastapi_request: Request
) -> InputTokensResponse:
    """Answer an input-token estimate, from the upstream when it can."""
    # Deferred: api.context imports protocols.registry at module level, which
    # would cycle back into this module.
    from llm_proxy.api.context import build_request_context

    context = await build_request_context(request, fastapi_request, protocol_name="openresponses")
    selection = context.orchestrator.select_next_provider(acquire_probe=False)
    if selection is None:
        return InputTokensResponse(input_tokens=_estimate_input_tokens(request))

    adapter = await context.services.adapter_factory(fastapi_request, selection)
    async with AsyncExitStack() as stack:
        await stack.enter_async_context(adapter)
        count_fn = getattr(adapter, "input_tokens", None)
        if count_fn is None:
            return InputTokensResponse(input_tokens=_estimate_input_tokens(request))
        body = {
            k: v for k, v in request.model_dump(exclude_none=True).items() if k in _COUNT_FIELDS
        }
        if selection.provider_model_name:
            # Replace virtual/aliased model names with the upstream's real one.
            body["model"] = selection.provider_model_name
        try:
            data = await count_fn(body)
        except Exception:
            return InputTokensResponse(input_tokens=_estimate_input_tokens(request))
        input_tokens = data.get("input_tokens") if isinstance(data, dict) else None
        if isinstance(input_tokens, bool) or not isinstance(input_tokens, int):
            return InputTokensResponse(input_tokens=_estimate_input_tokens(request))
        return InputTokensResponse(input_tokens=input_tokens)


__all__ = ["handle_input_tokens"]
