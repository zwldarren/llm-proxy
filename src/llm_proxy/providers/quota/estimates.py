"""Estimate provider quota value and depletion from recorded proxy usage.

Providers that expose only percentage windows (or no numerical quota at all) still
record every request in ``usage_records``. This module values recorded usage at
configured API model prices, calibrates model-specific quota consumption from
observed percentage changes, and projects exhaustion with the calibrated weights.
"""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Literal

from sqlalchemy.ext.asyncio import AsyncSession

from llm_proxy.billing.cost import calculate_cost
from llm_proxy.database.repositories.provider_quota_observations import (
    ProviderQuotaObservationRepository,
)
from llm_proxy.database.repositories.usage_repository import UsageRepository
from llm_proxy.models.provider_quota import (
    ProviderQuotaEstimate,
    ProviderQuotaEstimateBalance,
    ProviderQuotaEstimateUsage,
    ProviderQuotaEstimateWindow,
    ProviderQuotaModelEquivalent,
    ProviderQuotaRead,
    ProviderQuotaWindow,
    QuotaEstimateBasis,
)
from llm_proxy.models.types import CompletionTokensDetails, PromptTokensDetails, Usage

if TYPE_CHECKING:
    from llm_proxy.config.manager import DatabaseConfigManager

_DAY_SECONDS = 86_400.0
_MONTH_SECONDS = 30 * _DAY_SECONDS
_WINDOW_SECONDS_BY_ID: frozendict[str, int] = frozendict(
    {
        "session": 18_000,
        "five_hour": 18_000,
        "weekly": 604_800,
        "monthly": int(_MONTH_SECONDS),
    }
)
_RESET_INTERVAL_SECONDS: frozendict[str, int] = frozendict(
    {
        "daily": 86_400,
        "weekly": 604_800,
        "monthly": int(_MONTH_SECONDS),
    }
)
_UNPRICED_TOKEN_FIELDS: tuple[str, ...] = (
    "unpriced_prompt_tokens",
    "unpriced_completion_tokens",
    "unpriced_total_tokens",
    "unpriced_cache_creation_tokens",
    "unpriced_cache_read_tokens",
    "unpriced_cached_prompt_tokens",
    "unpriced_audio_input_tokens",
    "unpriced_audio_output_tokens",
)
#: Ignore tiny percentage changes that are indistinguishable from upstream rounding.
_PAIR_MIN_DELTA_PERCENT = 0.01
#: Relative ridge penalty pulling underdetermined weights toward the API-price prior.
_RIDGE_RATIO = 0.005
_MAX_CALIBRATION_OBSERVATIONS = 200
_MAX_CALIBRATION_MODELS = 25

Confidence = Literal["low", "medium", "high"]


@dataclass(slots=True)
class _ModelUsage:
    model: str | None
    requests: int
    total_tokens: int
    cost_usd: float | None
    unpriced_requests: int


@dataclass(slots=True)
class _UsageSnapshot:
    usage: ProviderQuotaEstimateUsage
    models: list[_ModelUsage]


@dataclass(slots=True)
class _CalibrationPair:
    costs: dict[str | None, float]
    delta_percent: float


@dataclass(slots=True)
class _Calibration:
    weights: dict[str | None, float]
    calibrated_models: set[str | None]
    pair_counts: dict[str | None, int]
    dominant_counts: dict[str | None, int]
    pairs_used: int
    basis: QuotaEstimateBasis
    prior_weight: float | None


def _money(value: float | None) -> float | None:
    if value is None:
        return None
    return round(float(value), 6)


def _model_sort_key(model: str | None) -> tuple[bool, str]:
    return (model is None, model or "")


def _parse_text_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _text_to_timestamp(value: str | None) -> float | None:
    parsed = _parse_text_datetime(value)
    return parsed.timestamp() if parsed is not None else None


def _window_duration_seconds(window: ProviderQuotaWindow) -> int | None:
    if window.window_seconds and window.window_seconds > 0:
        return int(window.window_seconds)
    fixed = _WINDOW_SECONDS_BY_ID.get(window.id)
    if fixed is not None:
        return fixed
    interval = (window.reset_interval or "").strip().lower()
    return _RESET_INTERVAL_SECONDS.get(interval)


def _window_bounds(
    window: ProviderQuotaWindow, now: datetime
) -> tuple[datetime | None, datetime | None]:
    """Return ``(window_start, resets_at)`` for the current window when inferable."""
    reset = _parse_text_datetime(window.resets_at)
    duration = _window_duration_seconds(window)
    if duration is None:
        return None, reset
    if reset is not None:
        return min(reset - timedelta(seconds=duration), now), reset
    return now - timedelta(seconds=duration), None


def _used_fraction(window: ProviderQuotaWindow) -> float | None:
    used = window.used_percent
    if used is not None and isinstance(used, int | float):
        return min(1.0, max(0.0, float(used) / 100.0))
    remaining = window.remaining_percent
    if remaining is not None and isinstance(remaining, int | float):
        return min(1.0, max(0.0, 1.0 - float(remaining) / 100.0))
    return None


def _remaining_percent(window: ProviderQuotaWindow) -> float | None:
    remaining = window.remaining_percent
    if remaining is not None and isinstance(remaining, int | float):
        return min(100.0, max(0.0, float(remaining)))
    used = window.used_percent
    if used is not None and isinstance(used, int | float):
        return min(100.0, max(0.0, 100.0 - float(used)))
    return None


def _empty_usage() -> ProviderQuotaEstimateUsage:
    return ProviderQuotaEstimateUsage(
        requests=0,
        input_tokens=0,
        output_tokens=0,
        total_tokens=0,
        equivalent_api_cost_usd=0.0,
        unpriced_requests=0,
    )


async def _price_unpriced_row(
    row: dict[str, Any],
    provider_name: str,
    config_manager: DatabaseConfigManager | None,
) -> float | None:
    model = row.get("model")
    if not isinstance(model, str) or not model or config_manager is None:
        return None

    prompt = int(row.get("unpriced_prompt_tokens") or 0)
    completion = int(row.get("unpriced_completion_tokens") or 0)
    total = int(row.get("unpriced_total_tokens") or 0)
    cache_write = int(row.get("unpriced_cache_creation_tokens") or 0)
    cache_read = int(row.get("unpriced_cache_read_tokens") or 0)
    cached_prompt = int(row.get("unpriced_cached_prompt_tokens") or 0)
    audio_input = int(row.get("unpriced_audio_input_tokens") or 0)
    audio_output = int(row.get("unpriced_audio_output_tokens") or 0)
    token_counts = (
        prompt,
        completion,
        total,
        cache_write,
        cache_read,
        cached_prompt,
        audio_input,
        audio_output,
    )
    if not any(token_counts):
        return None

    prompt_details = (
        PromptTokensDetails(
            cached_tokens=cached_prompt or None,
            audio_tokens=audio_input or None,
        )
        if cached_prompt or audio_input
        else None
    )
    completion_details = (
        CompletionTokensDetails(audio_tokens=audio_output or None) if audio_output else None
    )
    usage = Usage(
        input_tokens=prompt,
        output_tokens=completion,
        total_tokens=total or None,
        cache_read_input_tokens=cache_read or None,
        cache_creation_input_tokens=cache_write or None,
        prompt_tokens_details=prompt_details,
        completion_tokens_details=completion_details,
    )
    breakdown = await calculate_cost(
        usage=usage,
        model_name=model,
        config_manager=config_manager,
        provider_name=provider_name,
    )
    return breakdown.cost_usd


def _row_has_unpriced_tokens(row: dict[str, Any]) -> bool:
    return any(int(row.get(field) or 0) for field in _UNPRICED_TOKEN_FIELDS)


async def _row_equivalent_cost(
    row: dict[str, Any],
    provider_name: str,
    config_manager: DatabaseConfigManager | None,
) -> tuple[float | None, int]:
    stored = float(row.get("cost_usd") or 0.0)
    row_count = int(row.get("rows") or 0)
    missing = int(row.get("unpriced_requests") or 0)
    if missing <= 0 or not _row_has_unpriced_tokens(row):
        return _money(stored), 0
    fallback = await _price_unpriced_row(row, provider_name, config_manager)
    if fallback is not None:
        return _money(stored + fallback), 0
    if row_count - missing > 0:
        return _money(stored), missing
    return None, missing


async def _snapshot_from_rows(
    rows: list[dict[str, Any]],
    provider_name: str,
    config_manager: DatabaseConfigManager | None,
) -> _UsageSnapshot:
    requests = 0
    input_tokens = 0
    output_tokens = 0
    total_tokens = 0
    row_count = 0
    unpriced_total = 0
    known_cost_sum = 0.0
    any_cost_known = False
    models: list[_ModelUsage] = []

    for row in rows:
        requests += int(row.get("requests") or 0)
        input_tokens += int(row.get("prompt_tokens") or 0)
        output_tokens += int(row.get("completion_tokens") or 0)
        total_tokens += int(row.get("total_tokens") or 0)
        row_count += int(row.get("rows") or 0)
        cost, unpriced = await _row_equivalent_cost(row, provider_name, config_manager)
        if cost is not None:
            any_cost_known = True
            known_cost_sum += cost
        unpriced_total += unpriced
        model_name = row.get("model")
        models.append(
            _ModelUsage(
                model=model_name if isinstance(model_name, str) and model_name else None,
                requests=int(row.get("requests") or 0),
                total_tokens=int(row.get("total_tokens") or 0),
                cost_usd=cost,
                unpriced_requests=unpriced,
            )
        )

    if row_count == 0:
        total_cost: float | None = 0.0
    elif any_cost_known:
        total_cost = _money(known_cost_sum)
    else:
        total_cost = None

    return _UsageSnapshot(
        usage=ProviderQuotaEstimateUsage(
            requests=requests,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            equivalent_api_cost_usd=_money(total_cost),
            unpriced_requests=unpriced_total,
        ),
        models=models,
    )


def _has_usage(usage: ProviderQuotaEstimateUsage) -> bool:
    cost = usage.equivalent_api_cost_usd or 0.0
    return usage.requests > 0 or usage.total_tokens > 0 or cost > 0


def _window_burn_rate(
    usage: ProviderQuotaEstimateUsage,
    start: datetime | None,
    now: datetime,
    preferred_rate: float | None,
) -> float | None:
    cost = usage.equivalent_api_cost_usd
    if cost is not None and _has_usage(usage) and start is not None:
        elapsed = (now - start).total_seconds()
        if elapsed >= 120:
            return _money(cost / elapsed * _DAY_SECONDS)
    return preferred_rate


def _same_reset_values(left: float | None, right: float | None) -> bool:
    if left is None or right is None:
        return left is None and right is None
    return abs(left - right) <= 1.0


def _model_usage_payloads(snapshot: _UsageSnapshot) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    for model in snapshot.models:
        has_evidence = (
            model.requests > 0
            or model.total_tokens > 0
            or (model.cost_usd is not None and model.cost_usd > 0)
        )
        if not has_evidence:
            continue
        payloads.append(
            {
                "model": model.model,
                "requests": model.requests,
                "total_tokens": model.total_tokens,
                "cost_usd": _money(model.cost_usd),
            }
        )
    return payloads


async def _record_observations(
    provider_name: str,
    quota: ProviderQuotaRead,
    *,
    session: AsyncSession,
    config_manager: DatabaseConfigManager | None,
) -> None:
    """Persist fresh percentage observations plus their interval model usage."""
    repository = ProviderQuotaObservationRepository(session)
    usage_repository = UsageRepository(session)
    fetched_at = quota.fetched_at
    if fetched_at.tzinfo is None:
        fetched_at = fetched_at.replace(tzinfo=UTC)
    else:
        fetched_at = fetched_at.astimezone(UTC)
    observed_at = fetched_at.timestamp()

    for window in quota.windows:
        if window.used_percent is None:
            continue
        latest = await repository.get_latest(provider_name, window.id)
        if latest is not None and latest.observed_at >= observed_at - 1e-6:
            # Cached response, duplicate fetch, or an out-of-order older snapshot.
            continue
        reset_ts = _text_to_timestamp(window.resets_at)
        interval_usage: list[dict[str, Any]] = []
        should_insert = True
        if latest is not None and _same_reset_values(latest.resets_at, reset_ts):
            current_used = float(window.used_percent)
            previous_used = float(latest.used_percent)
            if current_used > previous_used + 1e-9:
                rows = await usage_repository.get_provider_usage_breakdown(
                    provider_name,
                    start_ts=latest.observed_at,
                    end_ts=observed_at,
                )
                snapshot = await _snapshot_from_rows(rows, provider_name, config_manager)
                interval_usage = _model_usage_payloads(snapshot)
            elif current_used < previous_used - 1e-9 and reset_ts is None:
                # A rolling window reset without a reset timestamp starts a new baseline.
                pass
            else:
                should_insert = False
        # A changed reset timestamp is a new window: insert the baseline only.
        if not should_insert:
            continue
        await repository.insert_observation(
            provider_name,
            window.id,
            observed_at=observed_at,
            used_percent=float(window.used_percent),
            resets_at=reset_ts,
            window_seconds=_window_duration_seconds(window),
            interval_usage=interval_usage,
        )


def _observation_pairs(observations: list[Any]) -> list[_CalibrationPair]:
    pairs: list[_CalibrationPair] = []
    for previous, current in zip(observations, observations[1:], strict=False):
        if previous.used_percent is None or current.used_percent is None:
            continue
        if not _same_reset_values(previous.resets_at, current.resets_at):
            continue
        delta = float(current.used_percent) - float(previous.used_percent)
        if delta < _PAIR_MIN_DELTA_PERCENT:
            continue
        raw_usage = getattr(current, "interval_usage", None) or []
        costs: dict[str | None, float] = {}
        unpriced_usage = False
        if isinstance(raw_usage, list):
            for entry in raw_usage:
                if not isinstance(entry, dict):
                    continue
                raw_cost = entry.get("cost_usd")
                if raw_cost is None or isinstance(raw_cost, bool):
                    # An unpriced model in the interval would bias its weight; skip the pair.
                    unpriced_usage = True
                    break
                cost = float(raw_cost)
                if cost <= 0:
                    continue
                raw_model = entry.get("model")
                model = raw_model if isinstance(raw_model, str) and raw_model else None
                costs[model] = costs.get(model, 0.0) + cost
        if unpriced_usage or sum(costs.values()) <= 0:
            continue
        pairs.append(_CalibrationPair(costs=costs, delta_percent=delta))
    return pairs


def _prior_weight(
    pairs: list[_CalibrationPair],
    current_costs: dict[str | None, float],
    used_percent: float | None,
) -> float | None:
    total_delta = sum(pair.delta_percent for pair in pairs)
    total_pair_cost = sum(sum(pair.costs.values()) for pair in pairs)
    if total_pair_cost > 0 and total_delta > 0:
        return total_delta / total_pair_cost
    current_cost = sum(current_costs.values())
    if current_cost > 0 and used_percent is not None and used_percent > 0:
        return float(used_percent) / current_cost
    return None


def _solve_weights(
    models: list[str | None],
    pairs: list[_CalibrationPair],
    prior: float | None,
) -> dict[str | None, float]:
    """Non-negative ridge regression of percentage change on model usage costs.

    The prior pulls model weights toward the API-price-proportional assumption when
    observations are missing or collinear, while repeated single-model or mixed
    observations move each model's weight to its calibrated value.
    """
    if not models or prior is None:
        return {}
    if not pairs:
        return {model: prior for model in models}

    size = len(models)
    matrix = [[0.0] * size for _ in range(size)]
    rhs = [0.0] * size
    for pair in pairs:
        weight = max(pair.delta_percent, _PAIR_MIN_DELTA_PERCENT)
        vector = [pair.costs.get(model, 0.0) for model in models]
        for i, cost_i in enumerate(vector):
            if cost_i <= 0:
                continue
            rhs[i] += weight * cost_i * pair.delta_percent
            row = matrix[i]
            for j, cost_j in enumerate(vector):
                if cost_j > 0:
                    row[j] += weight * cost_i * cost_j

    trace = sum(matrix[i][i] for i in range(size))
    if trace <= 0:
        return {model: prior for model in models}
    ridge = max(1e-12, _RIDGE_RATIO * trace / size)
    weights = [prior] * size
    for _ in range(100):
        max_change = 0.0
        for i in range(size):
            row = matrix[i]
            coupling = sum(row[j] * weights[j] for j in range(size) if j != i)
            denominator = row[i] + ridge
            updated = (
                max(0.0, (rhs[i] - coupling + ridge * prior) / denominator)
                if denominator > 0
                else prior
            )
            change = abs(updated - weights[i])
            if change > max_change:
                max_change = change
            weights[i] = updated
        if max_change < 1e-9:
            break
    return {model: max(0.0, weights[i]) for i, model in enumerate(models)}


def _model_costs_from_models(
    models: list[_ModelUsage],
) -> tuple[dict[str | None, float], float]:
    costs: dict[str | None, float] = {}
    for model in models:
        if model.cost_usd is None or model.cost_usd <= 0:
            continue
        costs[model.model] = costs.get(model.model, 0.0) + model.cost_usd
    return costs, sum(costs.values())


def _current_model_costs(snapshot: _UsageSnapshot) -> tuple[dict[str | None, float], float]:
    return _model_costs_from_models(snapshot.models)


def _calibrate_window(
    observations: list[Any],
    current_models: list[_ModelUsage],
    used_percent: float | None,
) -> _Calibration:
    pairs = _observation_pairs(observations)
    current_costs, _ = _model_costs_from_models(current_models)
    pair_totals: dict[str | None, float] = {}
    for pair in pairs:
        for model, cost in pair.costs.items():
            pair_totals[model] = pair_totals.get(model, 0.0) + cost

    model_keys = set(current_costs) | set(pair_totals)
    relevance = {
        model: current_costs.get(model, 0.0) + pair_totals.get(model, 0.0) for model in model_keys
    }
    models = sorted(
        model_keys,
        key=lambda model: (-relevance[model], _model_sort_key(model)),
    )[:_MAX_CALIBRATION_MODELS]
    prior = _prior_weight(pairs, current_costs, used_percent)
    weights = _solve_weights(models, pairs, prior)

    pair_counts: dict[str | None, int] = {model: 0 for model in models}
    dominant_counts: dict[str | None, int] = {model: 0 for model in models}
    for pair in pairs:
        total = sum(pair.costs.values())
        if total <= 0:
            continue
        for model in models:
            cost = pair.costs.get(model, 0.0)
            if cost > 0:
                pair_counts[model] += 1
            if cost >= 0.5 * total:
                dominant_counts[model] += 1

    calibrated = {
        model
        for model in models
        if weights.get(model, 0.0) > 0 and (dominant_counts[model] >= 1 or pair_counts[model] >= 2)
    }
    if calibrated:
        basis: QuotaEstimateBasis = "model_calibrated"
    elif weights:
        basis = "blended_mix"
    else:
        basis = "insufficient_data"
    return _Calibration(
        weights=weights,
        calibrated_models=calibrated,
        pair_counts=pair_counts,
        dominant_counts=dominant_counts,
        pairs_used=len(pairs),
        basis=basis,
        prior_weight=prior,
    )


def _weighted_percent(
    snapshot: _UsageSnapshot,
    calibration: _Calibration,
) -> float | None:
    if not calibration.weights:
        return None
    total = 0.0
    seen = False
    for model in snapshot.models:
        if model.cost_usd is None or model.cost_usd <= 0:
            continue
        weight = calibration.weights.get(model.model)
        if weight is None:
            continue
        total += weight * model.cost_usd
        seen = True
    return total if seen else None


def _window_percent_burn(
    weighted_percent: float | None,
    start: datetime | None,
    now: datetime,
    preferred_rate: float | None,
) -> float | None:
    if weighted_percent is not None and start is not None:
        elapsed = (now - start).total_seconds()
        if elapsed >= 120:
            return _money(weighted_percent / elapsed * _DAY_SECONDS)
    return preferred_rate


def _project_exhaustion(
    remaining_percent: float | None,
    percent_burn: float | None,
    *,
    now: datetime,
    reset: datetime | None,
) -> tuple[datetime | None, bool | None]:
    exhausted: datetime | None = None
    if remaining_percent is not None:
        if remaining_percent <= 0:
            exhausted = now
        elif percent_burn is not None and percent_burn > 0:
            exhausted = now + timedelta(days=remaining_percent / percent_burn)
    exhausts_before_reset: bool | None = None
    if exhausted is not None and reset is not None:
        exhausts_before_reset = exhausted < reset
    return exhausted, exhausts_before_reset


def _downgrade_confidence(confidence: Confidence, used_fraction: float | None) -> Confidence:
    if used_fraction is None:
        return "low"
    if used_fraction < 0.005:
        return "low"
    if used_fraction < 0.02:
        return "medium" if confidence == "high" else "low"
    return confidence


def _window_confidence(
    calibration: _Calibration,
    used_fraction: float | None,
    current_model_keys: set[str | None],
) -> Confidence:
    if calibration.basis == "insufficient_data" or not calibration.weights:
        return "low"
    if calibration.basis == "blended_mix":
        if used_fraction is not None and used_fraction >= 0.1:
            return "medium"
        return "low"
    if current_model_keys and current_model_keys <= calibration.calibrated_models:
        confidence: Confidence = "high"
    else:
        confidence = "medium"
    return _downgrade_confidence(confidence, used_fraction)


def _model_equivalents(
    calibration: _Calibration,
    current_models: list[_ModelUsage],
    remaining_percent: float | None,
) -> list[ProviderQuotaModelEquivalent]:
    by_model: dict[str | None, _ModelUsage] = {}
    for model in current_models:
        if model.cost_usd is None or model.cost_usd <= 0:
            continue
        by_model[model.model] = model

    equivalents: list[ProviderQuotaModelEquivalent] = []
    for model_key in calibration.weights:
        weight = calibration.weights.get(model_key)
        if weight is None or weight <= 0:
            continue
        usage = by_model.get(model_key)
        calibrated = model_key in calibration.calibrated_models
        if calibrated:
            evidence = (
                calibration.dominant_counts.get(model_key, 0) >= 1
                and calibration.pair_counts.get(model_key, 0) >= 2
            )
            confidence: Confidence = "high" if evidence else "medium"
        else:
            confidence = "low"
        equivalents.append(
            ProviderQuotaModelEquivalent(
                model=model_key,
                usage_cost_usd=_money(usage.cost_usd) if usage is not None else None,
                usage_requests=usage.requests if usage is not None else 0,
                usage_total_tokens=usage.total_tokens if usage is not None else 0,
                quota_percent_per_usd=_money(weight),
                estimated_limit_usd=_money(100.0 / weight),
                estimated_remaining_usd=(
                    _money(remaining_percent / weight) if remaining_percent is not None else None
                ),
                calibrated=calibrated,
                confidence=confidence,
            )
        )
    equivalents.sort(
        key=lambda item: (
            item.usage_cost_usd is None,
            -(item.usage_cost_usd or 0.0),
            not item.calibrated,
            _model_sort_key(item.model),
        )
    )
    return equivalents


def _balance_window_id(balance_id: str, window_ids: set[str]) -> str | None:
    if balance_id in window_ids:
        return balance_id
    if balance_id == "monthly_credits" and "monthly" in window_ids:
        return "monthly"
    if balance_id == "key_limit" and "key_limit" in window_ids:
        return "key_limit"
    return None


def _project_balance(
    balance: ProviderQuotaEstimateBalance,
    *,
    reset: datetime | None,
    now: datetime,
    burn_rate: float | None,
    percent_burn: float | None,
    limit: float | None,
) -> ProviderQuotaEstimateBalance:
    exhausted: datetime | None = None
    exhausts_before_reset: bool | None = None
    applied_rate: float | None = burn_rate if balance.currency.upper() == "USD" else None
    if balance.currency.upper() == "USD" and balance.amount is not None:
        if limit is not None and limit > 0 and percent_burn is not None and percent_burn > 0:
            credit_burn = limit * percent_burn / 100.0
            if credit_burn > 0:
                applied_rate = _money(credit_burn)
                if balance.amount <= 0:
                    exhausted = now
                else:
                    exhausted = now + timedelta(days=balance.amount / credit_burn)
        elif balance.amount <= 0:
            exhausted = now
        elif burn_rate is not None and burn_rate > 0:
            applied_rate = burn_rate
            exhausted = now + timedelta(days=balance.amount / burn_rate)
        if exhausted is not None and reset is not None:
            exhausts_before_reset = exhausted < reset
    return balance.model_copy(
        update={
            "burn_rate_usd_per_day": _money(applied_rate),
            "estimated_exhausted_at": exhausted,
            "exhausts_before_reset": exhausts_before_reset,
        }
    )


async def estimate_provider_quota(
    provider_name: str,
    quota: ProviderQuotaRead,
    *,
    session: AsyncSession,
    config_manager: DatabaseConfigManager | None = None,
    now: datetime | None = None,
    record_observations: bool = True,
) -> ProviderQuotaEstimate:
    """Build the usage-derived estimate attached to a provider quota read.

    Observations calibrate how much quota each model consumes per API-equivalent USD.
    Providers with no percentage windows still get the recorded usage and burn-rate
    summary; percentage windows also get per-model equivalent allowance and remaining
    value, weighted burn, and exhaustion projection.
    """
    current = now or datetime.now(UTC)
    current = current.replace(tzinfo=UTC) if current.tzinfo is None else current.astimezone(UTC)
    end_ts = current.timestamp()
    usage_repository = UsageRepository(session)
    observation_repository = ProviderQuotaObservationRepository(session)

    if record_observations:
        await _record_observations(
            provider_name,
            quota,
            session=session,
            config_manager=config_manager,
        )

    async def summarize(start: datetime | None) -> _UsageSnapshot:
        if start is None:
            return _UsageSnapshot(usage=_empty_usage(), models=[])
        rows = await usage_repository.get_provider_usage_breakdown(
            provider_name,
            start_ts=start.timestamp(),
            end_ts=end_ts,
        )
        return await _snapshot_from_rows(rows, provider_name, config_manager)

    snapshot_24h = await summarize(current - timedelta(hours=24))
    snapshot_7d = await summarize(current - timedelta(days=7))
    snapshot_30d = await summarize(current - timedelta(days=30))

    preference_raw_rate = _preferred_rate(snapshot_7d, snapshot_24h)

    windows: list[ProviderQuotaEstimateWindow] = []
    window_resets: dict[str, datetime | None] = {}
    window_percent_burns: dict[str, float | None] = {}
    for window in quota.windows:
        start, reset = _window_bounds(window, current)
        snapshot = await summarize(start)
        used_fraction = _used_fraction(window)
        remaining_pct = _remaining_percent(window)
        observations = await observation_repository.list_recent(
            provider_name,
            window.id,
            limit=_MAX_CALIBRATION_OBSERVATIONS,
        )
        calibration = _calibrate_window(observations, snapshot.models, window.used_percent)
        current_costs, total_current_cost = _current_model_costs(snapshot)

        current_mix_weight: float | None = None
        if calibration.weights and total_current_cost > 0:
            weighted_sum = sum(
                calibration.weights.get(model, 0.0) * cost for model, cost in current_costs.items()
            )
            if weighted_sum > 0:
                current_mix_weight = weighted_sum / total_current_cost
        effective_weight = current_mix_weight or calibration.prior_weight
        limit_usd = 100.0 / effective_weight if effective_weight and effective_weight > 0 else None
        remaining_usd = (
            remaining_pct / effective_weight
            if remaining_pct is not None and effective_weight and effective_weight > 0
            else None
        )
        if remaining_pct is not None and remaining_pct <= 0:
            remaining_usd = 0.0

        raw_burn = _window_burn_rate(snapshot.usage, start, current, preference_raw_rate)
        weighted_24h = _weighted_percent(snapshot_24h, calibration)
        weighted_7d = _weighted_percent(snapshot_7d, calibration)
        preferred_percent = None
        if calibration.weights:
            if weighted_7d is not None and _has_usage(snapshot_7d.usage):
                preferred_percent = weighted_7d / 7.0
            elif weighted_24h is not None and _has_usage(snapshot_24h.usage):
                preferred_percent = weighted_24h
        observed_used_percent = (
            float(window.used_percent)
            if window.used_percent is not None
            else (
                used_fraction * 100.0 if used_fraction is not None and used_fraction > 0 else None
            )
        )
        percent_burn = (
            _window_percent_burn(observed_used_percent, start, current, preferred_percent)
            if calibration.weights
            else None
        )
        exhausted_at, exhausts_before_reset = _project_exhaustion(
            remaining_pct,
            percent_burn,
            now=current,
            reset=reset,
        )
        confidence = _window_confidence(calibration, used_fraction, set(current_costs))
        model_equivalents = _model_equivalents(calibration, snapshot.models, remaining_pct)
        windows.append(
            ProviderQuotaEstimateWindow(
                id=window.id,
                label=window.label,
                window_start=start,
                resets_at=reset,
                usage=snapshot.usage,
                burn_rate_usd_per_day=_money(raw_burn),
                percent_burn_per_day=_money(percent_burn),
                estimated_limit_usd=_money(limit_usd),
                estimated_remaining_usd=_money(remaining_usd),
                estimated_exhausted_at=exhausted_at,
                exhausts_before_reset=exhausts_before_reset,
                confidence=confidence,
                basis=calibration.basis,
                calibration_pairs=calibration.pairs_used,
                models=model_equivalents,
            )
        )
        window_resets[window.id] = reset
        window_percent_burns[window.id] = percent_burn

    window_ids = {window.id for window in quota.windows}
    balances: list[ProviderQuotaEstimateBalance] = []
    for balance in quota.balances:
        window_id = _balance_window_id(balance.id, window_ids)
        reset = window_resets.get(window_id) if window_id is not None else None
        percent_burn = window_percent_burns.get(window_id) if window_id is not None else None
        balances.append(
            _project_balance(
                ProviderQuotaEstimateBalance(
                    id=balance.id,
                    label=balance.label,
                    amount=balance.amount,
                    currency=balance.currency,
                    resets_at=reset,
                ),
                reset=reset,
                now=current,
                burn_rate=preference_raw_rate,
                percent_burn=percent_burn,
                limit=balance.limit,
            )
        )

    snapshots = (snapshot_24h, snapshot_7d, snapshot_30d)
    burn_24h = (
        _money(snapshot_24h.usage.equivalent_api_cost_usd)
        if _has_usage(snapshot_24h.usage)
        else None
    )
    burn_7d = (
        _money(snapshot_7d.usage.equivalent_api_cost_usd / 7.0)
        if _has_usage(snapshot_7d.usage) and snapshot_7d.usage.equivalent_api_cost_usd is not None
        else None
    )
    projected_30d = _money(preference_raw_rate * 30.0) if preference_raw_rate is not None else None
    return ProviderQuotaEstimate(
        generated_at=current,
        usage_24h=snapshots[0].usage,
        usage_7d=snapshots[1].usage,
        usage_30d=snapshots[2].usage,
        burn_rate_24h_usd_per_day=burn_24h,
        burn_rate_7d_usd_per_day=burn_7d,
        burn_rate_usd_per_day=_money(preference_raw_rate),
        projected_30d_usd=projected_30d,
        windows=windows,
        balances=balances,
    )


def _preferred_rate(snapshot_7d: _UsageSnapshot, snapshot_24h: _UsageSnapshot) -> float | None:
    if _has_usage(snapshot_7d.usage):
        cost = snapshot_7d.usage.equivalent_api_cost_usd
        return _money(cost / 7.0) if cost is not None else None
    if _has_usage(snapshot_24h.usage):
        return _money(snapshot_24h.usage.equivalent_api_cost_usd)
    return None


__all__ = ["estimate_provider_quota"]
