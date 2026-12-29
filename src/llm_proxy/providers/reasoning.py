"""Reasoning field normalization for providers.

Some providers emit ``reasoning``, others ``reasoning_content``. Every function
here mutates its input dict in place and returns that same object, so callers
can chain.
"""

from typing import Any

from llm_proxy.core.reasoning_admission import MISSING_REASONING_PLACEHOLDER
from llm_proxy.core.thinking import is_thinking_explicitly_disabled
from llm_proxy.observability.logger import get_logger

logger = get_logger(__name__)

# Model name markers whose assistant turns require DeepSeek-style reasoning echo.
# DeepSeek's thinking-mode API returns HTTP 400 when a request that carries
# tools has an assistant history turn without ``reasoning_content`` (the field
# must be echoed back in all subsequent turns). Kimi enforces the same rule.
# Matched case-insensitively against the model name.
REASONING_ECHO_MODEL_MARKERS: tuple[str, ...] = ("deepseek", "kimi")


def _restored_reasoning_for_tool_calls(msg: dict[str, Any], tenant_id: str | None) -> str | None:
    tool_calls = msg.get("tool_calls")
    if not isinstance(tool_calls, list):
        return None
    from llm_proxy.core.reasoning_cache import get as cached_reasoning

    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        call_id = tc.get("id")
        if call_id:
            reasoning = cached_reasoning(str(call_id), tenant=tenant_id)
            if reasoning:
                return reasoning
    return None


def ensure_reasoning_echo(body: dict[str, Any], field: str, request: Any) -> dict[str, Any]:
    """Guarantee every historical assistant turn carries the reasoning field.

    DeepSeek and Kimi require the complete ``reasoning_content`` history when a
    request carries ``tools``. Real reasoning is already restored by the
    conversation serializer or recovered from the call_id cache here; a turn
    the client dropped is filled with the neutral placeholder rather than
    failed, so a history that moved between vendors degrades instead of turning
    into a proxy 400 that trips provider fallback (ADR-0072 item 8). Skipped when
    thinking is explicitly disabled.
    """
    if is_thinking_explicitly_disabled(request):
        return body
    if not body.get("tools"):
        return body
    messages = body.get("messages")
    if not isinstance(messages, list):
        return body
    tenant_id = getattr(request, "tenant_id", None)
    filled = 0
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        if msg.get(field):
            continue
        restored = _restored_reasoning_for_tool_calls(msg, tenant_id)
        if restored:
            msg[field] = restored
            continue
        msg[field] = MISSING_REASONING_PLACEHOLDER
        filled += 1
    if filled:
        logger.info(
            f"ReasoningEcho: filled {filled} assistant turn(s) with the placeholder",
            model=getattr(request, "model", None),
        )
    return body


def detect_reasoning_field_in_message(message: dict[str, Any]) -> str | None:
    """Detect the provider's reasoning field name from a response message.

    ``reasoning_content`` wins when both fields are present; None means neither.
    """
    has_reasoning_content = (
        "reasoning_content" in message and message["reasoning_content"] is not None
    )
    has_reasoning = "reasoning" in message and message["reasoning"] is not None
    if has_reasoning_content:
        return "reasoning_content"
    if has_reasoning:
        return "reasoning"
    return None


def _detect_reasoning_field_in_first_choice(
    payload: dict[str, Any], container_key: str
) -> str | None:
    """Detect the reasoning field name from the first choice's container.

    ``container_key`` selects ``message`` (non-streaming bodies) or ``delta``
    (streaming chunks).
    """
    choices = payload.get("choices", [])
    if not isinstance(choices, list) or not choices:
        return None
    choice = choices[0]
    if not isinstance(choice, dict):
        return None
    container = choice.get(container_key)
    if not isinstance(container, dict):
        return None
    return detect_reasoning_field_in_message(container)


def detect_reasoning_field_in_response_body(body: dict[str, Any]) -> str | None:
    """Detect the reasoning field name from a non-streaming response body.

    Reads the first choice's message, the same message ``OpenAIResponseParser``
    inspects to seed the preference cache on the fully parsed tier.
    """
    return _detect_reasoning_field_in_first_choice(body, "message")


def detect_reasoning_field_in_stream_chunk(chunk: dict[str, Any]) -> str | None:
    """Detect the reasoning field name from a streaming chunk.

    Reads the first choice's delta before
    :func:`normalize_reasoning_in_stream_chunk` renames the field.
    """
    return _detect_reasoning_field_in_first_choice(chunk, "delta")


def normalize_reasoning_in_response_body(body: dict[str, Any]) -> dict[str, Any]:
    """Rename ``reasoning`` to ``reasoning_content`` in every choice's message.

    Mirrors :func:`normalize_reasoning_in_stream_chunk` so the verbatim
    response tier emits the same field names as the parsed paths.
    """
    choices = body.get("choices", [])
    if not isinstance(choices, list):
        return body
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message")
        if (
            isinstance(message, dict)
            and "reasoning" in message
            and "reasoning_content" not in message
        ):
            message["reasoning_content"] = message.pop("reasoning")
    return body


def normalize_reasoning_in_stream_chunk(chunk: dict[str, Any]) -> dict[str, Any]:
    """Rename ``reasoning`` to ``reasoning_content`` in the first choice's delta.

    Only the first choice is inspected: streaming chunks carry one choice.
    """
    choices = chunk.get("choices", [])
    if not choices:
        return chunk
    delta = choices[0].get("delta", {})
    if "reasoning" in delta and "reasoning_content" not in delta:
        delta["reasoning_content"] = delta.pop("reasoning")
    return chunk
