"""API key budget period helpers.

Budget windows follow UTC calendar boundaries: ``daily`` from midnight,
``weekly`` from Monday, ``monthly`` from the 1st or the configured ``reset_day``.
A ``None`` period is a lifetime budget, and a manual ``budget_reset_at``
truncates any window to ``max(period_start, budget_reset_at)``.
"""

from calendar import monthrange
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Final, Literal, cast, get_args

from llm_proxy.core.exceptions import ValidationError

BudgetPeriod = Literal["daily", "weekly", "monthly"]

# Accepted ``budget_period`` values, derived from the literal so they cannot drift.
_BUDGET_PERIOD_VALUES: Final[frozenset[str]] = frozenset(get_args(BudgetPeriod))

# Lifetime budgets count from the epoch, i.e. everything.
_EPOCH: Final = datetime(1970, 1, 1, tzinfo=UTC)


def _monthly_reset_start(now: datetime, reset_day: int) -> datetime:
    """Start of the monthly window anchored on ``reset_day`` (clamped to month end)."""
    year, month = now.year, now.month
    day = min(reset_day, monthrange(year, month)[1])
    candidate = now.replace(day=day, hour=0, minute=0, second=0, microsecond=0)
    if now >= candidate:
        return candidate
    # The anchor day has not arrived yet this month: step back one month.
    if month == 1:
        year, month = year - 1, 12
    else:
        month -= 1
    day = min(reset_day, monthrange(year, month)[1])
    return now.replace(year=year, month=month, day=day, hour=0, minute=0, second=0, microsecond=0)


def get_budget_period_start(
    period: BudgetPeriod, now: datetime, *, reset_day: int | None = None
) -> datetime:
    """UTC calendar start of the budget window containing ``now``.

    Naive input is assumed UTC. ``reset_day`` applies to monthly windows only.
    """
    now = now.replace(tzinfo=UTC) if now.tzinfo is None else now.astimezone(UTC)

    if period == "daily":
        return now.replace(hour=0, minute=0, second=0, microsecond=0)
    if period == "weekly":
        monday = now - timedelta(days=now.weekday())
        return monday.replace(hour=0, minute=0, second=0, microsecond=0)
    if period == "monthly":
        if reset_day is not None:
            return _monthly_reset_start(now, reset_day)
        return now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    raise ValueError(f"Unknown budget period: {period!r}")


def parse_budget_period(period: str | None) -> BudgetPeriod | None:
    """Validate a raw budget-period string into the typed literal.

    The single boundary between untyped strings and the known periods; ``None``
    passes through and anything unexpected raises ``ValueError``.
    """
    if period is None:
        return None
    if period not in _BUDGET_PERIOD_VALUES:
        raise ValueError(f"Unknown budget period: {period!r}")
    return cast(BudgetPeriod, period)


def get_effective_budget_start_ts(
    period: BudgetPeriod | None,
    budget_reset_at: datetime | None,
    *,
    now: datetime | None = None,
    reset_day: int | None = None,
) -> float:
    """Unix timestamp from which current-period spend is counted.

    The later of the calendar period start and the manual reset. A ``None``
    period starts at the epoch; raw strings must go through
    :func:`parse_budget_period` first.
    """
    if now is None:
        now = datetime.now(UTC)
    start = _EPOCH if period is None else get_budget_period_start(period, now, reset_day=reset_day)
    if budget_reset_at is not None:
        reset = (
            budget_reset_at.replace(tzinfo=UTC)
            if budget_reset_at.tzinfo is None
            else budget_reset_at.astimezone(UTC)
        )
        start = max(start, reset)
    return start.timestamp()


@dataclass(frozen=True)
class BudgetEnvelope:
    """A spending cap and the window its spend is counted against.

    ``budget_usd=None`` means unlimited, ``budget_period=None`` a lifetime cap,
    and ``budget_reset_day`` applies to monthly windows only.
    """

    budget_usd: float | None = None
    budget_period: str | None = None
    budget_reset_day: int | None = None
    budget_reset_at: datetime | None = None

    @classmethod
    def from_orm_fields(cls, source: Any) -> BudgetEnvelope:
        """Build an envelope from an object carrying the four ``budget_*`` fields."""
        return cls(
            budget_usd=source.budget_usd,
            budget_period=source.budget_period,
            budget_reset_day=source.budget_reset_day,
            budget_reset_at=source.budget_reset_at,
        )

    def effective_start_ts(self, *, now: datetime | None = None) -> float:
        """Unix timestamp from which current-period spend is counted."""
        return get_effective_budget_start_ts(
            parse_budget_period(self.budget_period),
            self.budget_reset_at,
            now=now,
            reset_day=self.budget_reset_day,
        )


def validate_budget_envelope(
    budget_usd: float | None,
    budget_period: str | None,
    budget_reset_day: int | None,
) -> None:
    """Validate a budget envelope's internal consistency.

    A window without a cap is meaningless, and a reset day requires a monthly
    window. Raises ``ValidationError`` (HTTP 400) for contradictory effective
    values.
    """
    if budget_period is not None and budget_usd is None:
        raise ValidationError(message="budget_period requires budget_usd to be set")
    if budget_reset_day is not None and budget_period != "monthly":
        raise ValidationError(message="budget_reset_day requires a monthly budget_period")


def effective_budget_window(
    budget_usd: float | None,
    budget_period: str | None,
    budget_reset_day: int | None,
) -> tuple[float | None, str | None, int | None]:
    """The window configuration that takes effect for the given envelope.

    A ``None`` cap clears the window; a reset day survives only on a monthly
    window. The team router and user repository both normalize through here.
    """
    if budget_usd is None:
        return None, None, None
    if budget_period != "monthly":
        budget_reset_day = None
    return budget_usd, budget_period, budget_reset_day
