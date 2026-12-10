"""Reasoning field normalization for providers.

Some providers emit ``reasoning``, others ``reasoning_content``. Every function
here mutates its input dict in place and returns that same object, so callers
can chain.
"""

from typing import Any

from llm_proxy.core.thinking import resolve_thinking

# Model name markers whose tool-call turns require DeepSeek-style reasoning echo.
# DeepSeek's thinking-mode API returns HTTP 400 when a request that carries a
# tool-call assistant message without ``reasoning_content`` is sent (the field
# must be echoed back in all subsequent turns). Kimi K2.5 enforces the same
# rule. Matched case-insensitively against the model name.
REASONING_ECHO_MODEL_MARKERS: tuple[str, ...] = ("deepseek", "kimi")


def _placeholder_for_tool_calls(tool_calls: list[dict[str, Any]] | None) -> str:
    """Build a placeholder that only states a tool call happened.

    DeepSeek requires a non-empty ``reasoning_content`` on tool-call assistant
    messages, but a fabricated chain-of-thought degrades the model.
    """
    for tc in tool_calls or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function")
        name = fn.get("name") if isinstance(fn, dict) else None
        if name:
            return f"Calling {name}."
    return "Tool call."


def is_thinking_explicitly_disabled(request: Any) -> bool:
    """Whether the request explicitly disables thinking mode.

    Thinking defaults to on for capable models, so only an explicit
    ``thinking.type == "disabled"`` or ``reasoning_effort: none`` counts. No
    reasoning-content validation runs when disabled.
    """
    config = resolve_thinking(request)
    if config is None:
        return False
    if config.type == "disabled":
        return True
    return (config.effort or "").lower() == "none"


def ensure_reasoning_echo(body: dict[str, Any], field: str, request: Any) -> dict[str, Any]:
    """Guarantee every tool-call assistant message carries ``field``.

    The conversation serializer already restores real reasoning from the
    call_id cache and ``ThinkingBlock`` history, so this only fills turns that
    produced none (served elsewhere, or a cache miss after restart). Skipped
    when thinking is explicitly disabled, where no validation runs and a
    placeholder would only pollute context.
    """
    if is_thinking_explicitly_disabled(request):
        return body
    messages = body.get("messages")
    if not isinstance(messages, list):
        return body
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        if msg.get("role") != "assistant" or not msg.get("tool_calls"):
            continue
        if msg.get(field):
            continue
        msg[field] = _placeholder_for_tool_calls(msg["tool_calls"])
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
