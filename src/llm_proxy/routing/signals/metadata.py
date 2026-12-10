"""Signal A: metadata-based tier heuristics using only production features,
no benchmark labels (message_count, tool_calls, tool_message_count, step_ratio).

LLMRouterBench: tool calls span low=16% to high=98% of tiers.
"""

from typing import Any

from llm_proxy.routing.signals.base import TierVote


def _has_tool_calls(messages: list[dict[str, Any]]) -> bool:
    return any(m.get("role") == "tool" or m.get("tool_calls") for m in messages)


def _count_tool_related_messages(messages: list[dict[str, Any]]) -> int:
    """Count messages related to tool usage.

    Counts both tool_calls (assistant messages invoking tools) and tool responses
    (role='tool'), so a single tool invocation contributes 2 to the count.
    """
    return sum(1 for m in messages if m.get("role") == "tool" or m.get("tool_calls"))


class MetadataSignal:
    """Predict tier from conversation metadata: only production features
    (message structure, tool usage, conversation depth)."""

    def predict(self, row: dict[str, Any]) -> TierVote:
        messages = row.get("messages", [])
        msg_count = len(messages)
        has_tools = _has_tool_calls(messages)
        tool_msg_count = _count_tool_related_messages(messages)

        # Strongest signal: tool usage (16% low vs 98% high)
        if not has_tools:
            if msg_count <= 3:
                return TierVote(tier_id=0, confidence=0.75)
            if msg_count <= 6:
                return TierVote(tier_id=0, confidence=0.65)
            return TierVote(tier_id=0, confidence=0.55)

        # Differentiate tools by depth: in multi-step agent workflows tool
        # messages accumulate from prior steps but the current step may be
        # simple, so dampen hard and let the structural signal (which reads the
        # actual last-user content) dominate.
        multi_step_workflow = msg_count > 6 and tool_msg_count > 4
        conf_cap = 0.30 if multi_step_workflow else 1.0

        if tool_msg_count >= 8 and msg_count > 10:
            return TierVote(tier_id=3, confidence=min(0.75, conf_cap))

        if tool_msg_count >= 4 and msg_count > 8:
            return TierVote(tier_id=3, confidence=min(0.65, conf_cap))

        if tool_msg_count >= 4:
            return TierVote(tier_id=2, confidence=min(0.55, conf_cap))

        if msg_count > 6:
            return TierVote(tier_id=2, confidence=min(0.50, conf_cap))

        return TierVote(tier_id=1, confidence=0.50)
