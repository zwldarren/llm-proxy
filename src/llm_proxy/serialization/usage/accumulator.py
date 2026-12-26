"""One streaming turn's usage, assembled in one place.

A streaming turn reports usage in pieces (prompt accounting early, completion
accounting at the terminal event, or all at once). Providers send *cumulative*
snapshots, not deltas, so accumulation merges the latest observation
(:func:`merge_latest`) rather than summing; every streaming tier uses this
accumulator instead of its own rule.
"""

from collections.abc import Mapping
from typing import Any

from llm_proxy.models.types import Usage
from llm_proxy.serialization.usage.adapters import (
    UsageDialect,
    count_billable_events,
    parse_usage,
    turn_dependent_fields,
)
from llm_proxy.serialization.usage.merge import (
    copy_usage,
    merge_latest,
    merge_latest_anthropic,
)

__all__ = ["UsageAccumulator"]


class UsageAccumulator:
    """Accumulate one streaming turn's usage from its observed payloads.

    The dialect is the wire shape the payloads speak, declared by the conversion
    path that built the accumulator, never guessed here. The accumulator owns
    both the per-chunk parse and the merge, so the transformer that holds it
    holds no dialect knowledge: ``observe()`` per payload, ``result()`` for the
    record.
    """

    def __init__(self, dialect: UsageDialect) -> None:
        self._dialect = dialect
        self._usage: Usage | None = None
        self._billable_events = 0
        self._turn_facts: dict[str, Any] | None = None
        self._last_payload: Mapping[str, Any] | None = None

    @property
    def dialect(self) -> UsageDialect:
        return self._dialect

    def observe(
        self, payload: Mapping[str, Any] | None, *, turn: Mapping[str, Any] | None = None
    ) -> None:
        """Fold one observed payload (chunk or event) into the accumulation.

        Payloads without usage pass through; billable events announced outside a
        usage block (a streamed web search call) count even when no usage object
        ever arrives. ``turn`` states facts the payload cannot carry, for the
        dialects that need them (see :func:`parse_usage`): the caller that saw
        the whole turn states them, and a chunk carrying its own statement wins.
        """
        if payload is None:
            return
        self._billable_events += count_billable_events(self._dialect, payload)
        observed = parse_usage(self._dialect, payload, turn=turn)
        if observed is None:
            return
        facts = dict(turn or {})
        if self._usage is not None and self._turn_facts is not None and facts != self._turn_facts:
            self._readopt_last_payload(facts)
        self._turn_facts = facts
        self._last_payload = payload
        if self._usage is None:
            self._usage = observed
        elif self._dialect == "anthropic":
            merge_latest_anthropic(self._usage, observed)
        else:
            merge_latest(self._usage, observed)

    def _readopt_last_payload(self, facts: dict[str, Any]) -> None:
        """Re-read the last payload under turn facts that have since changed.

        A fact the payload cannot carry can arrive later (gemini's grounding
        decides whether tool-use prompt tokens bill as input or through the
        per-request search fee); the accumulated fields those facts decide are
        dropped and restated from the provider's own cumulative snapshot before
        the new observation merges.
        """
        assert self._usage is not None
        fields = turn_dependent_fields(self._dialect)
        if not fields or self._last_payload is None:
            return
        for name in fields:
            setattr(self._usage, name, None)
        reread = parse_usage(self._dialect, self._last_payload, turn=facts)
        if reread is not None:
            merge_latest(self._usage, reread)

    def result(self) -> Usage | None:
        """A snapshot of the accumulated record, or None when nothing billable was seen.

        Isolated: the caller gets its own record and nested details blocks, so
        mutating the result never reaches back into the accumulation.
        """
        if self._usage is None and not self._billable_events:
            return None
        usage = copy_usage(self._usage) if self._usage is not None else Usage()
        if self._billable_events:
            # A provider-reported count wins; the counted events are the
            # proxy's own tally of the same fact.
            usage.web_search_requests = (
                max(usage.web_search_requests or 0, self._billable_events) or None
            )
        return usage
