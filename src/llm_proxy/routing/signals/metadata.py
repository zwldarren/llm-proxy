"""Signal A: metadata-based tier heuristics using only production features,
no benchmark labels (message_count, tool_calls, tool_message_count, step_ratio).

LLMRouterBench: tool calls span low=16% to high=98% of tiers. Depth is counted
in completed tool steps (``role == "tool"`` results or assistant tool calls),
not in raw message count, so a relay continuation after one simple call does
not read as a deep agent loop. Tool-call names/arguments and the latest user
ask distinguish lightweight direct-fill calls from multi-step workflows.
"""

import json
import re
from typing import Any

from llm_proxy.routing.ensemble_policy import (
    is_continuation_relay,
    is_lightweight_tool_name,
)
from llm_proxy.routing.signals.base import TierVote

_TOOL_NAME_IN_RESULT_RE = re.compile(
    r'"name"\s*:\s*"([A-Za-z0-9_.\-]+)"|\[tool result\]\s*([A-Za-z0-9_.\-]+)'
)
_TOOL_CALL_NAME_RE = re.compile(r'"name"\s*:\s*"([A-Za-z0-9_.\-]+)"')

_DIRECT_ASK_MAX_WORDS = 25
_DIRECT_ASK_MAX_CHARS = 220
_FOLLOWUP_ASK_RE = re.compile(
    r"\b(?:summari[sz]e|summary|explain|describe|report|what came back|what happened|"
    r"next step|tell me what|walk me through|review)",
    re.IGNORECASE,
)


def _has_tool_calls(messages: list[dict[str, Any]]) -> bool:
    return any(m.get("role") == "tool" or m.get("tool_calls") for m in messages)


def _count_tool_related_messages(messages: list[dict[str, Any]]) -> int:
    """Count messages related to tool usage.

    Counts both tool_calls (assistant messages invoking tools) and tool responses
    (role='tool'), so a single tool invocation contributes 2 to the count.
    """
    return sum(1 for m in messages if m.get("role") == "tool" or m.get("tool_calls"))


def _message_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for part in value:
            if isinstance(part, dict):
                p_type = part.get("type")
                if p_type in {"text", "input_text"}:
                    parts.append(str(part.get("text") or ""))
                elif p_type == "tool_result":
                    inner = part.get("content", "")
                    if isinstance(inner, str):
                        parts.append(inner)
                    elif isinstance(inner, list):
                        for item in inner:
                            if isinstance(item, dict) and item.get("type") == "text":
                                parts.append(str(item.get("text") or ""))
            elif isinstance(part, str):
                parts.append(part)
            elif hasattr(part, "text"):
                parts.append(str(getattr(part, "text", "")))
        return " ".join(parts)
    if isinstance(value, dict):
        return str(value.get("text") or "")
    if value and hasattr(value, "text"):
        return str(getattr(value, "text", ""))
    return ""


def _latest_user_text(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if isinstance(message, dict) and message.get("role") == "user":
            return _message_text(message.get("content"))
    return ""


def _arguments_are_flat_scalar(raw_args: Any) -> bool:
    """Whether tool arguments are a flat dict of scalar values (direct-fill)."""
    if raw_args is None:
        return True
    parsed: Any = raw_args
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return True
        if not stripped.startswith("{"):
            return False
        try:
            parsed = json.loads(stripped)
        except ValueError, TypeError:
            return False
        if not isinstance(parsed, dict):
            return False
    if isinstance(parsed, dict):
        return all(not isinstance(value, (dict, list, tuple)) for value in parsed.values())
    return False


def _collect_tool_names_and_flatness(
    messages: list[dict[str, Any]],
) -> tuple[list[str], bool]:
    names: list[str] = []
    flat = True
    for message in messages:
        if not isinstance(message, dict):
            continue
        calls = message.get("tool_calls")
        if isinstance(calls, list):
            for call in calls:
                if not isinstance(call, dict):
                    continue
                fn = call.get("function") if isinstance(call.get("function"), dict) else {}
                name = fn.get("name") or call.get("name")
                if name:
                    names.append(str(name))
                if not _arguments_are_flat_scalar(fn.get("arguments")):
                    flat = False
        if message.get("role") == "tool":
            text = _message_text(message.get("content"))
            for match in _TOOL_NAME_IN_RESULT_RE.finditer(text):
                found = match.group(1) or match.group(2)
                if found:
                    names.append(found)
    return names, flat


class MetadataSignal:
    """Predict tier from conversation metadata: only production features
    (message structure, tool usage, conversation depth)."""

    def predict(self, row: dict[str, Any]) -> TierVote:
        messages = row.get("messages", [])
        msg_count = len(messages)
        tool_results = sum(1 for m in messages if isinstance(m, dict) and m.get("role") == "tool")
        tool_call_count = sum(
            len(m.get("tool_calls"))
            for m in messages
            if isinstance(m, dict) and isinstance(m.get("tool_calls"), list)
        )
        has_tools = tool_results > 0 or tool_call_count > 0

        # A `tools` definition list is capability advertisement, not work done:
        # without any tool traffic metadata has read no text and stays LOW.
        if not has_tools:
            if msg_count <= 3:
                return TierVote(tier_id=0, confidence=0.75)
            if msg_count <= 6:
                return TierVote(tier_id=0, confidence=0.65)
            return TierVote(tier_id=0, confidence=0.55)

        steps = max(tool_results, tool_call_count)
        latest = _latest_user_text(messages)
        relay = is_continuation_relay(latest)
        tool_names, flat_args = _collect_tool_names_and_flatness(messages)

        # A relay continuation carries no ask of its own: the complexity is the
        # number of completed tool steps, not the message count. Deep chains
        # stay MEDIUM here (a recorded flow enumerates its calls up front);
        # agent-pressure rescue in api owns escalation on real failures.
        if relay:
            if steps <= 1:
                return TierVote(tier_id=0, confidence=0.65)
            if steps <= 3:
                return TierVote(tier_id=1, confidence=0.60 if steps == 2 else 0.57)
            return TierVote(tier_id=1, confidence=0.55)

        latest_words = len(latest.split())
        direct_ask = (
            bool(latest.strip())
            and latest_words <= _DIRECT_ASK_MAX_WORDS
            and len(latest) <= _DIRECT_ASK_MAX_CHARS
            and not _FOLLOWUP_ASK_RE.search(latest)
        )
        lightweight = (
            bool(tool_names)
            and flat_args
            and all(is_lightweight_tool_name(name) for name in tool_names)
        )
        if lightweight and steps <= 2 and direct_ask and not relay:
            return TierVote(tier_id=0, confidence=0.60)

        # Differentiate tools by depth: in multi-step agent workflows tool
        # messages accumulate from prior steps but the current step may be
        # simple, so dampen hard and let the structural signal (which reads the
        # actual last-user content) dominate.
        multi_step_workflow = msg_count > 6 and steps > 4
        conf_cap = 0.30 if multi_step_workflow else 1.0

        if steps >= 8 and msg_count > 10:
            return TierVote(tier_id=3, confidence=min(0.75, conf_cap))

        if steps >= 4 and msg_count > 8:
            return TierVote(tier_id=3, confidence=min(0.65, conf_cap))

        if steps >= 4:
            return TierVote(tier_id=2, confidence=min(0.55, conf_cap))

        if steps >= 2:
            return TierVote(tier_id=1, confidence=min(0.55, conf_cap))

        if steps == 1:
            return TierVote(tier_id=1, confidence=0.50)

        if msg_count > 6:
            return TierVote(tier_id=2, confidence=min(0.50, conf_cap))

        return TierVote(tier_id=1, confidence=0.50)
