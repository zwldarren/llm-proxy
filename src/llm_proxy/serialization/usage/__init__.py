"""Usage intake: the one place a provider wire payload becomes a ``Usage``.

Two verbs, one direction (provider wire -> canonical record): :func:`parse_usage`
for one payload, :class:`UsageAccumulator` for a streaming turn's payloads.
Emitting a client-facing usage shape stays with the protocol serializer that owns
that wire (ADR-0009); token counting/estimation (``count_tokens``) answers a
different question and stays elsewhere. See ADR-0025 and ``CONTEXT.md`` → Usage
intake. The dialect is keyed by wire shape, not provider: one dialect serves many
providers, and the native-passthrough tier has no serializer at all.
"""

from llm_proxy.serialization.usage.accumulator import UsageAccumulator
from llm_proxy.serialization.usage.adapters import (
    UsageDialect,
    count_billable_events,
    parse_usage,
)
from llm_proxy.serialization.usage.merge import (
    add_usage,
    copy_usage,
    merge_latest,
    merge_latest_anthropic,
)

__all__ = [
    "UsageAccumulator",
    "UsageDialect",
    "add_usage",
    "copy_usage",
    "count_billable_events",
    "merge_latest",
    "merge_latest_anthropic",
    "parse_usage",
]
