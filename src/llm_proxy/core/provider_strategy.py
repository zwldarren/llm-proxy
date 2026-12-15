"""Pluggable provider-selection strategies.

A strategy orders candidates within one priority group; the selector takes the
head, so per-request fallback walks the ordering. Every mapping carries a
``weight`` (default 1): probabilistic strategies sample in proportion to it,
ranking strategies divide their score by it, and weight 0 is a last-resort
fallback that never wins while a positive-weight candidate remains.

Strategies: ``random`` (uniform, spreads load), ``session_sticky`` (pins a
conversation for cache affinity, Redis-backed, falls back to rendezvous
hashing), ``cost_optimized`` (cheapest first), and ``balanced`` (cost plus
observed latency, with a small exploration share so stale samples refresh).
"""

import hashlib
import math
import random
import statistics
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from llm_proxy.config.types.model import (
    ModelConfig,
    ModelProviderConfig,
    ProviderSelectionStrategy,
)
from llm_proxy.core.provider_stats import DEFAULT_LATENCY_KIND, LatencyKind
from llm_proxy.observability.logger import get_logger

if TYPE_CHECKING:
    from llm_proxy.core.provider_stats import ProviderStatsStore

logger = get_logger(__name__)

# Matches smart routing's conversation-continuity TTL.
STICKY_TTL_SECONDS = 1800  # 30 min

# Weights for the balanced strategy score.
_BALANCED_COST_WEIGHT = 0.5
_BALANCED_LATENCY_WEIGHT = 0.5

# Share of balanced picks handed to a runner-up. Without it the runner-ups
# only see traffic after a failure, their samples age out, and the ordering can
# never change its mind. The cost is an occasional cold prompt cache.
_BALANCED_EXPLORE_RATE = 0.1

_default_rng = random.Random()

Candidate = tuple[ModelProviderConfig, str]


@dataclass
class StrategyContext:
    """Per-request inputs for provider selection strategies.

    ``latency_kind`` keeps TTFT and total-duration samples from being averaged
    together; ``rng`` lets tests inject a seeded instance.
    """

    model_config: ModelConfig
    model_name: str
    conversation_key: str | None = None
    redis: Any | None = None
    stats_store: ProviderStatsStore | None = None
    latency_kind: LatencyKind = DEFAULT_LATENCY_KIND
    rng: random.Random | None = None


def _sticky_redis_key(conversation_key: str, model_name: str) -> str:
    """Redis key for the sticky provider mapping of a conversation+model pair."""
    return f"routing:conv:{conversation_key}:provider:{model_name}"


def _rendezvous_score(conversation_key: str, candidate_key: str) -> str:
    """Deterministic rendezvous digest for a conversation/mapping pair, as hex."""
    return hashlib.sha256(f"{conversation_key}:{candidate_key}".encode()).hexdigest()


# Space a rendezvous digest is read into, keeping the derived value in (0, 1].
_RENDEZVOUS_HASH_SPACE = 1 << 256


def _effective_weight(provider: ModelProviderConfig) -> float:
    """Weight of a mapping, clamped to a valid range (neutral 1 on bad input)."""
    weight = getattr(provider, "weight", 1.0)
    if weight is None:
        return 1.0
    try:
        return max(0.0, float(weight))
    except TypeError, ValueError:
        return 1.0


def _preference_score(score: float, provider: ModelProviderConfig) -> float:
    """Scale a lower-is-better score by the mapping's weight.

    Ranking strategies use weight as a preference multiplier: dividing the
    score lets weight 2 tolerate twice the cost. Zero weight never wins.
    """
    weight = _effective_weight(provider)
    if weight <= 0:
        return float("inf")
    return score / weight


def _weighted_sample_ordered(available: list[Candidate], rng: random.Random) -> list[Candidate]:
    """Weighted random permutation (Efraimidis-Spirakis sampling keys).

    Sampling without replacement keeps the head weighted and guarantees the
    retry ordering never repeats a mapping. Zero-weight candidates sort last.
    """
    keyed: list[tuple[float, float, Candidate]] = []
    for candidate in available:
        weight = _effective_weight(candidate[0])
        sample = rng.random() ** (1.0 / weight) if weight > 0 else 0.0
        keyed.append((sample, rng.random(), candidate))
    keyed.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [candidate for _, _, candidate in keyed]


def _weighted_pick(available: list[Candidate], rng: random.Random) -> Candidate:
    """Pick one candidate with probability proportional to its weight."""
    weights = [_effective_weight(candidate[0]) for candidate in available]
    total = sum(weights)
    if total <= 0:
        # No preference in the set: draw uniformly rather than fail.
        return rng.choice(available)
    target = rng.random() * total
    cumulative = 0.0
    for candidate, weight in zip(available, weights, strict=True):
        if weight <= 0:
            continue
        cumulative += weight
        if cumulative > target:
            return candidate
    return available[-1]


def _estimated_cost(model_config: ModelConfig, provider: ModelProviderConfig) -> float:
    """Estimated per-1M-token cost, with per-mapping pricing and model fallback."""
    input_cost = provider.input_cost_per_1m
    if input_cost is None:
        input_cost = model_config.input_cost_per_1m
    output_cost = provider.output_cost_per_1m
    if output_cost is None:
        output_cost = model_config.output_cost_per_1m
    if input_cost is None and output_cost is None:
        return float("inf")
    return (input_cost or 0.0) + (output_cost or 0.0)


def _max_normalize(values: list[float]) -> list[float]:
    """Normalize by the maximum, preserving proportional differences.

    Max-normalization matters for two candidates: min-max would map both
    dimensions to {0, 1} and collapse the scores into a tie.
    """
    peak = max(values) if values else 0.0
    if peak <= 0:
        return [0.0] * len(values)
    return [v / peak for v in values]


def _cost_ordered(available: list[Candidate], ctx: StrategyContext) -> list[Candidate]:
    """Order candidates by ascending weighted cost; shuffle ties."""
    rng = ctx.rng or _default_rng
    # (cost, random tiebreak) spreads load across equally-priced providers.
    return sorted(
        available,
        key=lambda pk: (
            _preference_score(_estimated_cost(ctx.model_config, pk[0]), pk[0]),
            rng.random(),
        ),
    )


def _balanced_ordered(available: list[Candidate], ctx: StrategyContext) -> list[Candidate]:
    """Order candidates by combined cost+latency score (ascending).

    A small exploration share starts on a runner-up so its sample stays fresh.
    """
    rng = ctx.rng or _default_rng
    store = ctx.stats_store
    latencies = [
        store.get(k, ctx.latency_kind) if store is not None else None for _, k in available
    ]
    known = [lat for lat in latencies if lat is not None]
    if not known:
        # Cold start: no latency signal yet — behave like cost_optimized.
        return _cost_ordered(available, ctx)

    median = statistics.median(known)
    filled_latency = [lat if lat is not None else median for lat in latencies]

    costs = [_estimated_cost(ctx.model_config, p) for p, _ in available]
    finite_costs = [c for c in costs if c != float("inf")]
    worst_finite = max(finite_costs) if finite_costs else 0.0
    filled_cost = [c if c != float("inf") else worst_finite for c in costs]

    norm_cost = _max_normalize(filled_cost)
    norm_latency = _max_normalize(filled_latency)
    scored = [
        (
            _preference_score(_BALANCED_COST_WEIGHT * nc + _BALANCED_LATENCY_WEIGHT * nl, pk[0]),
            rng.random(),
            pk,
        )
        for pk, nc, nl in zip(available, norm_cost, norm_latency, strict=True)
    ]
    scored.sort(key=lambda item: (item[0], item[1]))
    ordered = [pk for _, _, pk in scored]
    # Zero-weight mappings are excluded from exploration.
    runner_ups = [pk for pk in ordered[1:] if _effective_weight(pk[0]) > 0]
    if runner_ups and rng.random() < _BALANCED_EXPLORE_RATE:
        # Weighted exploration; keep the rest of the ordering for fallback.
        head = _weighted_pick(runner_ups, rng)
        return [head, *[pk for pk in ordered if pk[1] != head[1]]]
    return ordered


def _sticky_ranked(available: list[Candidate], conv_key: str) -> list[Candidate]:
    """Weighted rendezvous-hash ordering: deterministic per conversation key.

    ``-ln(u) / weight`` keeps the head deterministic per conversation while a
    weight-2 mapping becomes head twice as often across conversations. A
    zero-weight mapping ranks last instead of being removed (it stays a
    fallback).
    """

    def score(candidate: Candidate) -> float:
        weight = _effective_weight(candidate[0])
        if weight <= 0:
            return float("inf")
        unit = (int(_rendezvous_score(conv_key, candidate[1]), 16) + 1) / _RENDEZVOUS_HASH_SPACE
        return -math.log(unit) / weight

    return sorted(available, key=score)


def _sticky_ordered(
    available: list[Candidate],
    ctx: StrategyContext,
    sticky_key: str | None,
) -> list[Candidate]:
    """Order candidates with the conversation's pinned provider first.

    ``sticky_key`` comes from :func:`resolve_sticky_key`. Without it, the
    ordering is pure rendezvous rank, so fallbacks drift consistently.
    """
    conv_key = ctx.conversation_key
    rng = ctx.rng or _default_rng
    if not conv_key:
        # No conversation signal to hash on: pick proportionally to weight.
        return _weighted_sample_ordered(available, rng)

    ordered = _sticky_ranked(available, conv_key)
    available_keys = {k for _, k in available}
    if sticky_key is None or sticky_key not in available_keys:
        return ordered
    head = [pk for pk in ordered if pk[1] == sticky_key]
    tail = [pk for pk in ordered if pk[1] != sticky_key]
    return head + tail


async def _write_sticky_pin(redis: Any, redis_key: str, stored: str, action: str) -> None:
    """Write the conversation's pin, logging and swallowing Redis errors."""
    try:
        await redis.setex(redis_key, STICKY_TTL_SECONDS, stored)
    except Exception as exc:
        logger.warning(f"Redis sticky-provider {action} failed for key {redis_key}: {exc}")


async def _refresh_sticky_ttl(
    redis: Any,
    redis_key: str,
    stored: str,
    conv_key: str,
    available: list[Candidate],
) -> None:
    """Keep a pin that hashing would not reproduce from expiring.

    A pin equal to the rendezvous head carries no information, so skipping the
    write keeps the steady state at one Redis command per request. A pin that
    differs (the conversation drifted to a warmed backup) is refreshed.
    """
    if available and _sticky_ranked(available, conv_key)[0][1] == stored:
        return
    await _write_sticky_pin(redis, redis_key, stored, "refresh")


async def persist_sticky_key(sticky_key: str, ctx: StrategyContext) -> None:
    """Persist *sticky_key* as the conversation's pin, best effort.

    Called after a fallback succeeds: the backup is now the warmed provider, so
    the next turn should keep using it instead of starting again on the failed
    head. Redis errors are logged and swallowed; losing the pin only means the
    next turn re-derives one by rendezvous hashing.
    """
    conv_key = ctx.conversation_key
    if not conv_key or ctx.redis is None or not sticky_key:
        return
    redis_key = _sticky_redis_key(conv_key, ctx.model_name)
    await _write_sticky_pin(ctx.redis, redis_key, sticky_key, "persist")


async def resolve_sticky_key(
    available: list[Candidate],
    ctx: StrategyContext,
) -> str | None:
    """Resolve the pinned provider key for a conversation via Redis.

    Returns the stored key when it is still available, otherwise the rendezvous
    head (persisted best-effort). ``None`` when there is no conversation key or
    no Redis.
    """
    conv_key = ctx.conversation_key
    if not conv_key or ctx.redis is None or not available:
        return None

    redis_key = _sticky_redis_key(conv_key, ctx.model_name)
    try:
        stored = await ctx.redis.get(redis_key)
        if stored:
            stored = stored.decode("utf-8") if isinstance(stored, bytes) else stored
            available_keys = {k for _, k in available}
            if stored in available_keys:
                await _refresh_sticky_ttl(ctx.redis, redis_key, stored, conv_key, available)
                return stored
    except Exception as exc:
        # Degrade to rendezvous hashing, but leave a diagnostic trace.
        logger.warning(f"Redis sticky-provider lookup failed for key {redis_key}: {exc}")

    chosen_key = _sticky_ranked(available, conv_key)[0][1]
    try:
        await ctx.redis.setex(redis_key, STICKY_TTL_SECONDS, chosen_key)
    except Exception as exc:
        # Losing stickiness is recoverable; log so it is diagnosable.
        logger.warning(f"Redis sticky-provider persist failed for key {redis_key}: {exc}")
    return chosen_key


def order_providers(
    available: list[Candidate],
    strategy: ProviderSelectionStrategy,
    ctx: StrategyContext,
    sticky_key: str | None = None,
) -> list[Candidate]:
    """Order same-priority candidates according to the selection strategy."""
    rng = ctx.rng or _default_rng
    if strategy is ProviderSelectionStrategy.SESSION_STICKY:
        return _sticky_ordered(available, ctx, sticky_key)
    if strategy is ProviderSelectionStrategy.COST_OPTIMIZED:
        return _cost_ordered(available, ctx)
    if strategy is ProviderSelectionStrategy.BALANCED:
        return _balanced_ordered(available, ctx)
    if strategy is not ProviderSelectionStrategy.RANDOM:
        # Unknown future strategy: preserve random behavior instead of failing.
        logger.warning(f"Unknown provider strategy '{strategy}', falling back to random")
    return _weighted_sample_ordered(available, rng)


def pick_provider(
    available: list[Candidate],
    strategy: ProviderSelectionStrategy,
    ctx: StrategyContext,
    sticky_key: str | None = None,
) -> Candidate | None:
    """Pick one provider from same-priority candidates per the strategy."""
    if not available:
        return None
    ordered = order_providers(available, strategy, ctx, sticky_key=sticky_key)
    return ordered[0]


__all__ = [
    "STICKY_TTL_SECONDS",
    "ProviderSelectionStrategy",
    "StrategyContext",
    "order_providers",
    "pick_provider",
    "persist_sticky_key",
    "resolve_sticky_key",
]
