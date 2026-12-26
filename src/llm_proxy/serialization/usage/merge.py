"""How two observations of usage combine.

:func:`merge_latest` for one provider response reported more than once (a
streaming turn splits its accounting across events, each a cumulative snapshot):
a field the later observation carries wins, a field it omits keeps its earlier
value. Not a sum, which would double-count. :func:`add_usage` for two independent
billed calls billed together (the web-search continuation): the facts add. Both
live here because the merge rule is part of the canonical record's contract, not
of whichever transformer happens to hold the accumulator.
"""

from dataclasses import fields, replace

from llm_proxy.models.types import CompletionTokensDetails, PromptTokensDetails, Usage

# Scalar facts a later observation may restate. ``total_tokens`` is included:
# a provider that reports it verbatim keeps ownership of it.
_SCALAR_FIELDS: tuple[str, ...] = tuple(
    field.name
    for field in fields(Usage)
    if field.name not in {"prompt_tokens_details", "completion_tokens_details"}
)

# Facts that add when two independent provider calls are billed together
# (the rule ``sum_usage`` implemented before this module owned it).
_SUMMED_FIELDS: tuple[str, ...] = (
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
    "reasoning_tokens",
    "web_search_requests",
    # Two billed calls transcribed two durations; their sum is what was charged.
    "audio_duration_seconds",
    # Two billed calls each reported their own cost; their sum is what the two
    # calls cost. Dropping it would leave tokens covering both calls while cost
    # covers one (cost.py treats a reported cost as authoritative).
    "provider_reported_cost",
)


# Accounting counters accumulate across a turn's events, so an observation that
# restates one can only raise it. Anthropic's ``message_delta`` repeats the
# prompt accounting without the cache counters reported in ``message_start``;
# letting that restatement win would drop the cached prompt from an inclusive
# ``input_tokens``.
_CUMULATIVE_FIELDS: frozenset[str] = frozenset(
    {
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "cache_read_input_tokens",
        "cache_creation_input_tokens",
        "reasoning_tokens",
        "web_search_requests",
    }
)


def merge_latest(target: Usage, source: Usage) -> None:
    """Fold a later observation of one response into ``target`` in place.

    Cumulative counters take the larger value; every other field takes the later
    non-None value. ``total_tokens`` is taken from the merged counters, because a
    dialect with no wire total (Anthropic) reports a per-event partial sum that
    max-merging alone would let contradict the counters. A wire total larger than
    the counters keeps ownership of the field: a provider's total may count
    dimensions the canonical counters do not (Gemini's ``totalTokenCount``
    includes tool-use prompt tokens a search-grounded turn bills through the
    per-request search fee), and recomputing it as ``input + output`` would
    undercount it.
    """
    for name in _SCALAR_FIELDS:
        if name == "total_tokens":
            # Taken with the others, a total synthesized from one event's
            # partial counters would win the max then contradict them.
            continue
        value = getattr(source, name)
        if value is None:
            continue
        if name in _CUMULATIVE_FIELDS:
            current = getattr(target, name)
            value = value if current is None else max(current, value)
        setattr(target, name, value)

    reported_total = getattr(source, "total_tokens", None)
    if target.input_tokens or target.output_tokens or reported_total is not None:
        # Cumulative counters never decrease, so the turn's largest total so far
        # is the turn's total: an event omitting the total does not withdraw it.
        target.total_tokens = max(
            target.total_tokens or 0,
            target.input_tokens + target.output_tokens,
            reported_total or 0,
        )

    target.prompt_tokens_details = _merge_details(
        target.prompt_tokens_details, source.prompt_tokens_details
    )
    target.completion_tokens_details = _merge_details(
        target.completion_tokens_details, source.completion_tokens_details
    )


def merge_latest_anthropic(target: Usage, source: Usage) -> None:
    """Merge an Anthropic observation, keeping the exclusive prompt components separate.

    Anthropic reports ``input_tokens`` beside (not including) the cache counters,
    and a later ``message_delta`` may restate ``input_tokens`` without repeating
    the cache fields. Each component takes its own maximum before the inclusive
    total is recomposed, matching the client-facing chunk converter.
    """
    target_raw_input = (
        target.input_tokens
        - (target.cache_read_input_tokens or 0)
        - (target.cache_creation_input_tokens or 0)
    )
    source_raw_input = (
        source.input_tokens
        - (source.cache_read_input_tokens or 0)
        - (source.cache_creation_input_tokens or 0)
    )
    merged_raw_input = max(target_raw_input, source_raw_input)
    merge_latest(target, source)
    target.input_tokens = (
        merged_raw_input
        + (target.cache_read_input_tokens or 0)
        + (target.cache_creation_input_tokens or 0)
    )
    target.total_tokens = max(target.total_tokens or 0, target.input_tokens + target.output_tokens)


def _merge_details[DetailsT: PromptTokensDetails | CompletionTokensDetails](
    target: DetailsT | None, source: DetailsT | None
) -> DetailsT | None:
    """Latest-wins merge for one nested details block, field by field."""
    if source is None:
        return target
    if target is None:
        return source
    for name, value in vars(source).items():
        if value is not None:
            setattr(target, name, value)
    return target


def _sum_details[DetailsT: PromptTokensDetails | CompletionTokensDetails](
    target: DetailsT | None, source: DetailsT | None
) -> DetailsT | None:
    """Field-by-field sum of one nested details block (two independent calls).

    Details blocks carry billable facts the record has nowhere else
    (``audio_tokens``, ``image_tokens``) and billing reads them, so they add
    rather than drop. None on either side leaves the field as it is (unknown is
    not zero); two Nones stay None.
    """
    if source is None:
        return target
    if target is None:
        return source
    for name, value in vars(source).items():
        if value is None:
            continue
        current = getattr(target, name)
        setattr(target, name, value if current is None else current + value)
    return target


def copy_usage(usage: Usage) -> Usage:
    """A copy safe to keep: the record and its nested details blocks.

    ``dataclasses.replace`` alone would share the details objects, and both merge
    rules write into them, so a kept record would move under another caller.
    """
    return replace(
        usage,
        prompt_tokens_details=(
            replace(usage.prompt_tokens_details) if usage.prompt_tokens_details else None
        ),
        completion_tokens_details=(
            replace(usage.completion_tokens_details) if usage.completion_tokens_details else None
        ),
    )


def add_usage(target: Usage, source: Usage) -> None:
    """Sum ``source`` into ``target`` in place (independent billed calls).

    A side that reported nothing contributes nothing: its None is "no known
    contribution", not an unknown invalidating the other side's fact, so a value
    only one call reports is adopted (both None stays None). Reading it the other
    way made the sum order-dependent. The nested details blocks sum too, field by
    field: they carry billable facts of their own.
    """
    for name in _SUMMED_FIELDS:
        source_value = getattr(source, name)
        if source_value is None:
            continue
        target_value = getattr(target, name)
        setattr(
            target,
            name,
            source_value if target_value is None else target_value + source_value,
        )

    target.prompt_tokens_details = _sum_details(
        target.prompt_tokens_details, source.prompt_tokens_details
    )
    target.completion_tokens_details = _sum_details(
        target.completion_tokens_details, source.completion_tokens_details
    )
