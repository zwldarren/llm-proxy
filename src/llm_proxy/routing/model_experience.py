"""Per-model EWMA experience with Thompson-sampling support.

Process-lifetime (ADR-0021): the lifespan builds one store, hydrates it from
the ``model_experience`` table and installs it behind RuntimeServices, so the
routing read path is pure memory and the persisted EWMAs actually influence
the next selection. Updates run under a per-model lock, dirty state is flushed
in batches by one background session, and reads are synchronous.
"""

import asyncio
import contextlib
import copy
import time
from dataclasses import dataclass, field
from typing import Any

from llm_proxy.observability.logger import get_logger
from llm_proxy.routing.types import ModelExperience

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class CandidateExperience:
    """Snapshot of a candidate model's experience stats for selection."""

    reliability: float = 0.5
    latency: float = 0.5
    cache_affinity: float = 0.5
    input_cost_multiplier: float = 1.0
    reward_mean: float = 0.5
    #: Request observations; transport reliability/latency/cache affinity.
    samples: int = 0
    #: Real quality signals only; reward shrinkage uses this count so HTTP 200s
    #: never dilute quality evidence.
    quality_samples: int = 0
    # Explicit-feedback channel. Kept even when samples == 0 because feedback
    # is independent of request observations.
    preference_ewma: float = 0.0
    #: Raw scope-bucket evidence beside the legacy shrunk ``reward_mean``.
    #: Soft-lane AUTO blends the bucket once against the static prior and the
    #: model EWMA instead of shrinking the same observations twice; None/0 when
    #: no tier or task bucket applied.
    model_reward_mean: float | None = None
    bucket_reward_mean: float | None = None
    bucket_quality_samples: int = 0


@dataclass(slots=True)
class _BucketStats:
    """In-memory EWMA for one (model, scope, bucket) slice."""

    samples: int = 0
    quality_samples: int = 0
    reward_mean: float = 0.5
    quality_reward: float = 0.5
    reliability: float = 1.0
    updated_at: float = field(default_factory=time.time)


_DEFAULT = lambda name: ModelExperience(name=name)  # noqa: E731
_EWMA_ALPHA = 0.3
#: Pseudo-count of the model EWMA used to shrink low-sample tier/task buckets.
BUCKET_PRIOR_N = 3.0
_BUCKET_MIN_SAMPLES = 2
#: Buckets older than 1 day decay in effective sample weight (7-day half-life)
#: so a transient bad streak cannot starve a model indefinitely.
_BUCKET_DECAY_GRACE_S = 86_400.0
_BUCKET_DECAY_HALF_LIFE_S = 7.0 * 86_400.0
_TIER_BUCKETS = frozenset({"simple", "medium", "complex"})

# Explicit-feedback tuning (ported from UncommonRoute): the reward blends into
# reward_mean via EWMA; the preference delta projects to the persisted feedback column.
FEEDBACK_QUALITY_REWARDS: frozendict[str, float] = frozendict(
    {"ok": 0.9, "weak": 0.15, "strong": 0.35}
)
_FEEDBACK_PREFERENCE_DELTAS: frozendict[str, float] = frozendict(
    {"ok": 0.14, "weak": -0.22, "strong": -0.10}
)
FEEDBACK_SIGNALS = frozenset(FEEDBACK_QUALITY_REWARDS)


class ModelExperienceStore:
    """In-memory per-model EWMA cache; batched DB persistence.

    Observations update memory immediately and mark entries dirty. Explicit
    ``session=`` callers still persist immediately; the request callback path
    uses ``session=None`` and lets :meth:`flush_pending` or the background
    flusher batch the writes.
    """

    def __init__(self) -> None:
        self._cache: dict[str, ModelExperience] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._buckets: dict[tuple[str, str, str], _BucketStats] = {}
        self._dirty_models: set[str] = set()
        self._dirty_buckets: set[tuple[str, str, str]] = set()
        self._flusher_task: asyncio.Task[Any] | None = None
        self._flusher_session_factory: Any | None = None

    def _lock(self, name: str) -> asyncio.Lock:
        if name not in self._locks:
            self._locks[name] = asyncio.Lock()
        return self._locks[name]

    def get(self, name: str) -> ModelExperience:
        if name not in self._cache:
            self._cache[name] = _DEFAULT(name)
        return self._cache[name]

    def snapshot(self) -> dict[str, ModelExperience]:
        return dict(self._cache)

    def apply_implicit_signal(
        self,
        name: str,
        quality_signal: float,
        *,
        tier: Any = None,
        task_type: str | None = None,
    ) -> None:
        """Apply an implicit quality signal without touching HTTP reliability."""
        exp = self.get(name)
        reward = _quality_reward(quality_signal)
        exp.reward_mean = _ewma(exp.reward_mean, reward, _EWMA_ALPHA)
        exp.quality_reward = _ewma(exp.quality_reward, reward, _EWMA_ALPHA)
        exp.quality_samples += 1
        self.mark_dirty(name)
        for key in _bucket_keys(name, tier, task_type):
            self._observe_bucket_quality(key, reward)

    def mark_dirty(self, name: str, *, bucket: tuple[str, str, str] | None = None) -> None:
        """Mark a model row (and optional bucket key) pending persistence."""
        self._dirty_models.add(name)
        if bucket is not None:
            self._dirty_buckets.add(bucket)

    async def hydrate(self, session: Any) -> int:
        """Load every persisted model and bucket row into the cache.

        Returns the number of models hydrated. A failure here leaves the cache
        empty rather than raising: the caller logs and starts cold.
        """
        from sqlalchemy import select

        from llm_proxy.database.tables import (
            ModelExperienceBucketRecord,
            ModelExperienceRecord,
        )

        result = await session.execute(select(ModelExperienceRecord))
        for row in result.scalars().all():
            self._cache[row.name] = ModelExperience(
                name=row.name,
                samples=row.samples,
                quality_samples=getattr(row, "quality_samples", 0) or 0,
                reward_mean=row.reward_mean,
                latency=row.latency,
                reliability=row.reliability,
                cache_affinity=row.cache_affinity,
                feedback=row.feedback,
                quality_reward=getattr(row, "quality_reward", None) or row.reward_mean,
                # Inverse of the persisted projection (see ModelExperience),
                # so preference survives restarts without a dedicated column.
                preference_ewma=(row.feedback - 0.5) * 2.0,
            )

        bucket_result = await session.execute(select(ModelExperienceBucketRecord))
        for row in bucket_result.scalars().all():
            self._buckets[(row.name, row.scope, row.bucket)] = _BucketStats(
                samples=row.samples,
                quality_samples=getattr(row, "quality_samples", 0) or 0,
                reward_mean=row.reward_mean,
                quality_reward=getattr(row, "quality_reward", None) or row.reward_mean,
                reliability=row.reliability,
                updated_at=getattr(row, "updated_at", 0.0),
            )
        return len(self._cache)

    def observe(
        self,
        name: str,
        success: bool,
        latency_ms: int,
        cache_hit: bool = False,
        quality_signal: float | None = None,
        latency_scale_ms: float = 5000.0,
    ) -> None:
        exp = self.get(name)
        success_reward = 1.0 if success else 0.0
        exp.samples += 1
        if quality_signal is not None:
            reward = _quality_reward(quality_signal)
            exp.quality_samples += 1
            exp.reward_mean = _ewma(exp.reward_mean, reward, _EWMA_ALPHA)
            exp.quality_reward = _ewma(exp.quality_reward, reward, _EWMA_ALPHA)
        scale = max(1.0, float(latency_scale_ms))
        norm_latency = max(0.0, min(1.0, latency_ms / scale))
        exp.latency = _ewma(exp.latency, norm_latency, _EWMA_ALPHA)
        # HTTP reliability tracks the outcome, never the quality proxy.
        exp.reliability = _ewma(exp.reliability, success_reward, _EWMA_ALPHA)
        exp.cache_affinity = _ewma(exp.cache_affinity, 1.0 if cache_hit else 0.0, _EWMA_ALPHA)
        exp.name = name
        self._cache[name] = exp
        self._dirty_models.add(name)

    def record_feedback(self, name: str, signal: str) -> None:
        """Apply explicit user feedback (ok/weak/strong) to a model's experience.

        The reward update flows into Thompson sampling through ``reward_mean``
        (see selector base_quality); the preference delta is persisted via the
        ``feedback`` projection.
        """
        if signal not in FEEDBACK_QUALITY_REWARDS:
            raise ValueError(f"Unknown feedback signal: {signal!r}")
        exp = self.get(name)
        reward = FEEDBACK_QUALITY_REWARDS[signal]
        exp.quality_samples += 1
        exp.reward_mean = _ewma(exp.reward_mean, reward, _EWMA_ALPHA)
        exp.quality_reward = _ewma(exp.quality_reward, reward, _EWMA_ALPHA)
        preference = max(-1.0, min(1.0, exp.preference_ewma + _FEEDBACK_PREFERENCE_DELTAS[signal]))
        exp.preference_ewma = preference
        exp.feedback = max(0.0, min(1.0, 0.5 + preference * 0.5))
        self._cache[name] = exp
        self._dirty_models.add(name)

    async def record_feedback_async(
        self, name: str, signal: str, *, session: Any | None = None
    ) -> None:
        """Record feedback in memory, then persist it through ``session``."""
        async with self._lock(name):
            before = self._snapshot_entry(name)
            was_dirty = name in self._dirty_models
            self.record_feedback(name, signal)
            if session is not None:
                try:
                    await self._persist(name, session)
                except Exception:
                    if before is not None:
                        self._cache[name] = before
                    else:
                        self._cache.pop(name, None)
                    if was_dirty:
                        self._dirty_models.add(name)
                    else:
                        self._dirty_models.discard(name)
                    raise
                self._dirty_models.discard(name)

    async def observe_async(
        self,
        name: str,
        *,
        success: bool,
        latency_ms: int,
        cache_hit: bool = False,
        session: Any | None = None,
        quality_signal: float | None = None,
        latency_scale_ms: float = 5000.0,
    ) -> None:
        """Record one request observation in memory, then persist it.

        No re-read before the update: with a hydrated process-lifetime store
        the cache is the authority inside this process.
        """
        async with self._lock(name):
            before = self._snapshot_entry(name)
            was_dirty = name in self._dirty_models
            self.observe(
                name,
                success,
                latency_ms,
                cache_hit,
                quality_signal=quality_signal,
                latency_scale_ms=latency_scale_ms,
            )
            if session is not None:
                try:
                    await self._persist(name, session)
                except Exception:
                    if before is not None:
                        self._cache[name] = before
                    else:
                        self._cache.pop(name, None)
                    if was_dirty:
                        self._dirty_models.add(name)
                    else:
                        self._dirty_models.discard(name)
                    raise
                self._dirty_models.discard(name)

    def observe_bucket(
        self,
        name: str,
        *,
        tier: Any = None,
        task_type: str | None = None,
        quality_signal: float | None = None,
        success: bool = True,
    ) -> None:
        """Record one observation into the tier and/or task bucket(s)."""
        keys = _bucket_keys(name, tier, task_type)
        if not keys:
            return

        success_reward = 1.0 if success else 0.0
        reward = _quality_reward(quality_signal) if quality_signal is not None else None
        for key in keys:
            stats = self._buckets.get(key)
            if stats is None:
                stats = _BucketStats()
            stats.samples += 1
            if reward is not None:
                stats.quality_samples += 1
                stats.reward_mean = _ewma(stats.reward_mean, reward, _EWMA_ALPHA)
                stats.quality_reward = _ewma(stats.quality_reward, reward, _EWMA_ALPHA)
            stats.reliability = _ewma(stats.reliability, success_reward, _EWMA_ALPHA)
            stats.updated_at = time.time()
            self._buckets[key] = stats
            self._dirty_buckets.add(key)

    def _observe_bucket_quality(self, key: tuple[str, str, str], reward: float) -> None:
        stats = self._buckets.get(key)
        if stats is None:
            stats = _BucketStats()
        stats.quality_samples += 1
        stats.reward_mean = _ewma(stats.reward_mean, reward, _EWMA_ALPHA)
        stats.quality_reward = _ewma(stats.quality_reward, reward, _EWMA_ALPHA)
        stats.updated_at = time.time()
        self._buckets[key] = stats
        self._dirty_buckets.add(key)

    def get_bucket(
        self,
        name: str,
        *,
        tier: Any = None,
        task_type: str | None = None,
    ) -> CandidateExperience:
        """Candidate experience for one tier/task bucket, shrunk to model prior."""
        exp = self.get(name)
        base = candidate_experience_from_model(exp)
        candidates: list[tuple[str, str, str]] = []
        task_key = _normalize_bucket(task_type)
        tier_key = _normalize_bucket(tier)
        if task_key is not None:
            candidates.append((name, "task", task_key))
        if tier_key is not None and tier_key in _TIER_BUCKETS:
            candidates.append((name, "tier", tier_key))
        for key in candidates:
            stats = self._buckets.get(key)
            if stats is None or stats.quality_samples < _BUCKET_MIN_SAMPLES:
                continue
            blended = _blend_bucket_reward(
                exp.reward_mean, stats.reward_mean, stats.quality_samples
            )
            return CandidateExperience(
                reliability=base.reliability,
                latency=base.latency,
                cache_affinity=base.cache_affinity,
                input_cost_multiplier=base.input_cost_multiplier,
                reward_mean=blended,
                samples=stats.samples,
                quality_samples=stats.quality_samples,
                preference_ewma=base.preference_ewma,
            )
        return base

    def get_experience(
        self,
        name: str,
        *,
        tier: Any = None,
        task_type: str | None = None,
    ) -> CandidateExperience:
        """Model + tier-bucket + task-bucket experience for selection.

        When both a tier bucket and a task bucket are populated, the task bucket
        wins for ``bucket_reward_mean`` / ``bucket_quality_samples`` because
        task specialization is strictly more specific than coarse tier. Stale
        buckets (> 1 day without observations) decay smoothly toward the prior.
        """
        exp = self.get(name)
        base = candidate_experience_from_model(exp)
        model_reward = base.reward_mean
        reward = model_reward
        samples = base.samples
        quality_samples = base.quality_samples
        bucket_reward: float | None = None
        bucket_quality_samples = 0
        now = time.time()
        tier_key = _normalize_bucket(tier)
        task_key = _normalize_bucket(task_type)
        if tier_key is not None and tier_key in _TIER_BUCKETS:
            stats = self._buckets.get((name, "tier", tier_key))
            if stats is not None and stats.quality_samples >= _BUCKET_MIN_SAMPLES:
                eff_samples = _decayed_bucket_samples(stats, now)
                reward = _blend_bucket_reward(reward, stats.reward_mean, eff_samples)
                samples = stats.samples
                quality_samples = stats.quality_samples
                bucket_reward = stats.reward_mean
                bucket_quality_samples = round(eff_samples)
        if task_key is not None:
            stats = self._buckets.get((name, "task", task_key))
            if stats is not None and stats.quality_samples >= _BUCKET_MIN_SAMPLES:
                eff_samples = _decayed_bucket_samples(stats, now)
                reward = _blend_bucket_reward(reward, stats.reward_mean, eff_samples)
                samples = stats.samples
                quality_samples = stats.quality_samples
                bucket_reward = stats.reward_mean
                bucket_quality_samples = round(eff_samples)
        return CandidateExperience(
            reliability=base.reliability,
            latency=base.latency,
            cache_affinity=base.cache_affinity,
            input_cost_multiplier=base.input_cost_multiplier,
            reward_mean=reward,
            samples=samples,
            quality_samples=quality_samples,
            preference_ewma=base.preference_ewma,
            model_reward_mean=model_reward if bucket_reward is not None else None,
            bucket_reward_mean=bucket_reward,
            bucket_quality_samples=bucket_quality_samples,
        )

    def summary(self) -> list[dict[str, Any]]:
        """Read-only per-model + bucket experience snapshot for admin diagnostics."""
        buckets_by_model: dict[str, list[dict[str, Any]]] = {}
        for (model_name, scope, bucket), stats in sorted(self._buckets.items()):
            buckets_by_model.setdefault(model_name, []).append(
                {
                    "scope": scope,
                    "bucket": bucket,
                    "samples": stats.samples,
                    "quality_samples": stats.quality_samples,
                    "reward_mean": round(stats.reward_mean, 4),
                    "reliability": round(stats.reliability, 4),
                    "updated_at": stats.updated_at,
                }
            )
        model_names = sorted(
            set(self._cache) | set(buckets_by_model),
            key=lambda m: (
                -(self._cache[m].quality_samples if m in self._cache else 0),
                -(self._cache[m].samples if m in self._cache else 0),
                m,
            ),
        )
        rows: list[dict[str, Any]] = []
        for name in model_names:
            exp = self._cache.get(name) or _DEFAULT(name)
            rows.append(
                {
                    "model": name,
                    "samples": exp.samples,
                    "quality_samples": exp.quality_samples,
                    "reward_mean": round(exp.reward_mean, 4),
                    "reliability": round(exp.reliability, 4),
                    "latency": round(exp.latency, 4),
                    "cache_affinity": round(exp.cache_affinity, 4),
                    "feedback": round(exp.feedback, 4),
                    "buckets": buckets_by_model.get(name, []),
                }
            )
        return rows

    async def reset(self, model: str | None = None, *, session: Any | None = None) -> int:
        """Clear learned experience for one model or the whole store (+ DB)."""
        if model is not None:
            removed = int(model in self._cache)
            self._cache.pop(model, None)
            self._dirty_models.discard(model)
            bucket_keys = [key for key in self._buckets if key[0] == model]
            for key in bucket_keys:
                self._buckets.pop(key, None)
                self._dirty_buckets.discard(key)
            if bucket_keys:
                removed = max(removed, 1)
        else:
            removed = len(set(self._cache) | {key[0] for key in self._buckets})
            self._cache.clear()
            self._buckets.clear()
            self._dirty_models.clear()
            self._dirty_buckets.clear()

        if session is not None:
            from sqlalchemy import delete

            from llm_proxy.database.tables import (
                ModelExperienceBucketRecord,
                ModelExperienceRecord,
            )

            if model is not None:
                await session.execute(
                    delete(ModelExperienceRecord).where(ModelExperienceRecord.name == model)
                )
                await session.execute(
                    delete(ModelExperienceBucketRecord).where(
                        ModelExperienceBucketRecord.name == model
                    )
                )
            else:
                await session.execute(delete(ModelExperienceRecord))
                await session.execute(delete(ModelExperienceBucketRecord))
            await session.flush()
        return removed

    def _snapshot_entry(self, name: str) -> ModelExperience | None:
        entry = self._cache.get(name)
        if entry is None:
            return None
        return copy.deepcopy(entry)

    async def _persist(self, name: str, session: Any) -> None:
        from llm_proxy.database.tables import ModelExperienceRecord  # lazy

        exp = self.get(name)
        stmt = select_by_name(name)
        existing = await session.execute(stmt)
        row = existing.scalar_one_or_none()
        if row is None:
            row = ModelExperienceRecord(name=name)
            session.add(row)
        row.samples = exp.samples
        row.quality_samples = exp.quality_samples
        row.reward_mean = exp.reward_mean
        row.quality_reward = exp.quality_reward
        row.latency = exp.latency
        row.reliability = exp.reliability
        row.feedback = exp.feedback
        row.cache_affinity = exp.cache_affinity
        row.updated_at = time.time()
        await session.flush()

    async def flush_pending(self, session_factory: Any) -> None:
        """Batch-upsert all dirty models and buckets in one session commit."""
        dirty_models = sorted(self._dirty_models)
        dirty_buckets = sorted(self._dirty_buckets)
        if not dirty_models and not dirty_buckets:
            return
        try:
            from sqlalchemy import select

            from llm_proxy.database.tables import (
                ModelExperienceBucketRecord,
                ModelExperienceRecord,
            )

            async with session_factory() as session:
                now = time.time()
                if dirty_models:
                    result = await session.execute(
                        select(ModelExperienceRecord).where(
                            ModelExperienceRecord.name.in_(dirty_models)
                        )
                    )
                    rows = {row.name: row for row in result.scalars().all()}
                    for name in dirty_models:
                        exp = self.get(name)
                        row = rows.get(name)
                        if row is None:
                            row = ModelExperienceRecord(name=name)
                            session.add(row)
                            rows[name] = row
                        row.samples = exp.samples
                        row.quality_samples = exp.quality_samples
                        row.reward_mean = exp.reward_mean
                        row.quality_reward = exp.quality_reward
                        row.latency = exp.latency
                        row.reliability = exp.reliability
                        row.feedback = exp.feedback
                        row.cache_affinity = exp.cache_affinity
                        row.updated_at = now
                if dirty_buckets:
                    names = sorted({key[0] for key in dirty_buckets})
                    result = await session.execute(
                        select(ModelExperienceBucketRecord).where(
                            ModelExperienceBucketRecord.name.in_(names)
                        )
                    )
                    bucket_rows = {
                        (row.name, row.scope, row.bucket): row for row in result.scalars().all()
                    }
                    for key in dirty_buckets:
                        stats = self._buckets.get(key)
                        if stats is None:
                            continue
                        row = bucket_rows.get(key)
                        if row is None:
                            row = ModelExperienceBucketRecord(
                                name=key[0], scope=key[1], bucket=key[2]
                            )
                            session.add(row)
                            bucket_rows[key] = row
                        row.samples = stats.samples
                        row.quality_samples = stats.quality_samples
                        row.reward_mean = stats.reward_mean
                        row.quality_reward = stats.quality_reward
                        row.reliability = stats.reliability
                        row.updated_at = now
                await session.commit()
        except Exception:
            logger.debug("Failed to flush pending model experience", exc_info=True)
            return
        self._dirty_models.difference_update(dirty_models)
        self._dirty_buckets.difference_update(dirty_buckets)

    def start_background_flusher(self, session_factory: Any, interval_s: float = 5.0) -> None:
        """Start the periodic dirty-batch flush loop."""
        self._flusher_session_factory = session_factory
        if self._flusher_task is not None and not self._flusher_task.done():
            return
        self._flusher_task = asyncio.create_task(
            self._flush_loop(session_factory, max(0.01, float(interval_s)))
        )

    async def _flush_loop(self, session_factory: Any, interval_s: float) -> None:
        while True:
            try:
                await asyncio.sleep(interval_s)
                await self.flush_pending(session_factory)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - the background loop never dies on one bad tick
                logger.debug("Model experience flusher tick failed", exc_info=True)

    async def stop_background_flusher(self) -> None:
        """Cancel the flusher loop and flush remaining dirty state once."""
        task = self._flusher_task
        self._flusher_task = None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        factory = self._flusher_session_factory
        self._flusher_session_factory = None
        if factory is not None:
            await self.flush_pending(factory)


def _normalize_bucket(value: Any) -> str | None:
    if value is None:
        return None
    raw = getattr(value, "value", value)
    text = str(raw).strip().lower()
    return text or None


def _quality_reward(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _bucket_keys(name: str, tier: Any, task_type: str | None) -> list[tuple[str, str, str]]:
    tier_key = _normalize_bucket(tier)
    task_key = _normalize_bucket(task_type)
    keys: list[tuple[str, str, str]] = []
    if tier_key is not None and tier_key in _TIER_BUCKETS:
        keys.append((name, "tier", tier_key))
    if task_key is not None:
        keys.append((name, "task", task_key))
    return keys


def _decayed_bucket_samples(stats: _BucketStats, now: float) -> float:
    """Apply gentle time decay to buckets untouched for over a day."""
    if stats.quality_samples <= 0 or stats.updated_at <= 0.0:
        return float(stats.quality_samples)
    age = now - stats.updated_at
    if age <= _BUCKET_DECAY_GRACE_S:
        return float(stats.quality_samples)
    decay = 0.5 ** ((age - _BUCKET_DECAY_GRACE_S) / _BUCKET_DECAY_HALF_LIFE_S)
    return float(stats.quality_samples) * decay


def _blend_bucket_reward(model_reward: float, bucket_reward: float, samples: float) -> float:
    return (BUCKET_PRIOR_N * model_reward + samples * bucket_reward) / (BUCKET_PRIOR_N + samples)


def candidate_experience_from_model(exp: ModelExperience) -> CandidateExperience:
    if exp.samples == 0:
        # A model with only quality samples still has a usable reward; transport
        # fields stay at their neutral defaults because no request ran yet.
        return CandidateExperience(
            reward_mean=exp.reward_mean if exp.quality_samples > 0 else 0.5,
            samples=0,
            quality_samples=exp.quality_samples,
            preference_ewma=exp.preference_ewma,
        )
    return CandidateExperience(
        reliability=exp.reliability,
        latency=exp.latency,
        cache_affinity=exp.cache_affinity,
        input_cost_multiplier=1.0,
        reward_mean=exp.reward_mean,
        samples=exp.samples,
        quality_samples=exp.quality_samples,
        preference_ewma=exp.preference_ewma,
    )


def _ewma(prev: float, new: float, alpha: float) -> float:
    return prev + alpha * (new - prev)


def select_by_name(name: str):
    from sqlalchemy import select

    from llm_proxy.database.tables import ModelExperienceRecord

    return select(ModelExperienceRecord).where(ModelExperienceRecord.name == name)


def _extract_ttft_ms(
    event_context: Any,
    *,
    stats_store: Any | None = None,
    mapping_key: str | None = None,
) -> float | None:
    for attribute in ("ttft_ms", "time_to_first_token_ms"):
        value = getattr(event_context, attribute, None)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0:
            return float(value)

    if getattr(event_context, "is_streaming", False) is not True:
        return None
    if stats_store is None or not mapping_key:
        return None
    try:
        from llm_proxy.core.provider_stats import KIND_TTFT

        value = stats_store.get(mapping_key, KIND_TTFT)
    except Exception:  # noqa: BLE001 - stats are optional telemetry
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0:
        return float(value)
    return None


def _extract_quality_signal(event_context: Any) -> float | None:
    value = getattr(event_context, "quality_signal", None)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        metadata = getattr(event_context, "metadata", None)
        value = metadata.get("quality_signal") if isinstance(metadata, dict) else None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return max(0.0, min(1.0, float(value)))
    return None


async def observe_model_experience(
    store: ModelExperienceStore,
    event_context: Any,
    context: Any,
    *,
    success: bool,
    stats_store: Any | None = None,
    mapping_key: str | None = None,
) -> None:
    """Update the shared store's EWMA after a routed request completes.

    Records in memory only (``session=None``): the background flusher batches
    dirty rows so the request path never opens a database session.
    """
    decision = getattr(context, "routing_decision", None)
    resolved: str | None = getattr(decision, "model", None)
    if resolved is None:
        return

    latency_ms = float(getattr(event_context, "latency_ms", 0.0) or 0.0)
    ttft_ms = _extract_ttft_ms(event_context, stats_store=stats_store, mapping_key=mapping_key)
    if ttft_ms is not None:
        observed_latency_ms = ttft_ms
        latency_scale_ms = 2000.0
    else:
        observed_latency_ms = latency_ms
        latency_scale_ms = 5000.0
    # EventContext keeps normalized token counts on ``event_context.usage`` (ADR-0025).
    usage = getattr(event_context, "usage", None)
    prompt_details = getattr(usage, "prompt_tokens_details", None)
    cache_hit = bool(
        (getattr(usage, "cache_read_input_tokens", None) or 0) > 0
        or (getattr(prompt_details, "cached_tokens", None) or 0) > 0
    )
    quality_signal = _extract_quality_signal(event_context)

    try:
        await store.observe_async(
            resolved,
            success=success,
            latency_ms=int(observed_latency_ms),
            cache_hit=cache_hit,
            quality_signal=quality_signal,
            latency_scale_ms=latency_scale_ms,
            session=None,
        )
    except Exception:  # noqa: BLE001
        logger.debug("Failed to record model experience", exc_info=True)

    tier_key = _normalize_bucket(getattr(decision, "tier", None))
    task_key = _normalize_bucket(getattr(decision, "task_type", None))
    try:
        store.observe_bucket(
            resolved,
            tier=tier_key if tier_key in _TIER_BUCKETS else None,
            task_type=task_key,
            quality_signal=quality_signal,
            success=success,
        )
    except Exception:  # noqa: BLE001
        logger.debug("Failed to record bucketed model experience", exc_info=True)
