"""Model configuration types."""

import re
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from functools import lru_cache
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, Field, field_validator, model_validator

from llm_proxy.config.types.validation import ParameterOverridesValidators
from llm_proxy.core.exceptions import ValidationError
from llm_proxy.core.utils import read_field
from llm_proxy.routing.types import LEGACY_TASK_TYPE_ALIASES, TASK_TYPES

#: Shared description for the ``supports_systemone`` capability flag, declared by
#: the config model and both admin schemas: one copy instead of three drifting
#: ``Field(description=...)`` sites.
SUPPORTS_SYSTEMONE_DESCRIPTION = (
    "Whether this model serves evaluation requests — System One "
    "(/v1/systemone) and Decisions (/v1/decisions), which the provider bridges "
    "onto whichever envelope its upstream speaks. Gates both endpoints, and "
    "gates being selected as the routing judge. Additive like the other "
    "capability flags"
)


class ProviderSelectionStrategy(StrEnum):
    """Strategy for picking among same-priority providers of a model; per-request
    fallback walks the same ordering skipping providers already tried, and
    higher-priority groups are always tried first regardless of strategy.

    RANDOM rotates uniformly (prompt caches re-warm every turn); SESSION_STICKY
    pins a conversation to one provider for cache affinity, via Redis when
    available and rendezvous hashing otherwise; COST_OPTIMIZED deterministically
    picks the cheapest mapping (per-mapping pricing, model-level fallback);
    BALANCED scores 0.5 * normalized cost + 0.5 * normalized observed latency
    (in-memory EWMA) with a small exploration share, degrading to COST_OPTIMIZED
    without latency samples."""

    RANDOM = "random"
    SESSION_STICKY = "session_sticky"
    COST_OPTIMIZED = "cost_optimized"
    BALANCED = "balanced"


#: The strategy every deployment starts with and the fallback for a missing or
#: unparseable ``server_config.provider_selection`` row. Session sticky wins
#: because most traffic is multi-turn agent work, where re-warming a prompt
#: cache on a different provider every turn costs more than the even load
#: ``random`` buys; requests without a usable conversation key degrade to the
#: random ordering anyway.
DEFAULT_PROVIDER_SELECTION_STRATEGY = ProviderSelectionStrategy.SESSION_STICKY


class TokenRateOverrides(BaseModel):
    """Per-1M token rates an overlay (tier, time window, service tier) may replace.

    An unset rate inherits the effective base rate of the same dimension.
    Unit-based prices (image, minute, character, search) are not overlayable:
    no upstream tiers them."""

    input_cost_per_1m: float | None = Field(
        default=None, ge=0, description="Cost per 1M input tokens in USD"
    )
    output_cost_per_1m: float | None = Field(
        default=None, ge=0, description="Cost per 1M output tokens in USD"
    )
    cached_read_cost_per_1m: float | None = Field(
        default=None, ge=0, description="Cost per 1M cached read tokens in USD"
    )
    cached_write_cost_per_1m: float | None = Field(
        default=None, ge=0, description="Cost per 1M cached write tokens in USD"
    )
    cached_write_long_cost_per_1m: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Cost per 1M cached write tokens in USD when the write asks for a long "
            "minimum cache lifetime (OpenAI's 12-hour writes); unset bills them at "
            "the plain cached write rate"
        ),
    )
    reasoning_cost_per_1m: float | None = Field(
        default=None, ge=0, description="Cost per 1M reasoning (thinking) tokens in USD"
    )
    audio_input_cost_per_1m: float | None = Field(
        default=None, ge=0, description="Cost per 1M audio input tokens in USD"
    )
    audio_output_cost_per_1m: float | None = Field(
        default=None, ge=0, description="Cost per 1M audio output tokens in USD"
    )
    image_input_cost_per_1m: float | None = Field(
        default=None, ge=0, description="Cost per 1M image input tokens in USD"
    )


class PricingTierConfig(TokenRateOverrides):
    """Context-based pricing tier, applying when a request's input token count
    reaches ``threshold``; unset rates fall back to the base rate they overlap."""

    threshold: int = Field(
        ..., ge=0, description="Input token count at which this tier starts applying"
    )


#: ``HH:MM`` on a 24-hour clock, the only form a time window accepts.
_TIME_OF_DAY_RE = re.compile(r"([01]\d|2[0-3]):([0-5]\d)")


def minutes_of_day(value: Any) -> int | None:
    """Read a ``HH:MM`` wall-clock time as minutes since midnight; ``None`` for
    anything else, so the billing path can ignore a malformed stored window."""
    if not isinstance(value, str):
        return None
    match = _TIME_OF_DAY_RE.fullmatch(value)
    if match is None:
        return None
    return int(match.group(1)) * 60 + int(match.group(2))


class PricingTimeWindowConfig(TokenRateOverrides):
    """A time-of-day price band: peak or off-peak pricing.

    Several upstreams price by the wall clock (Volcengine Ark's peak/off-peak
    rates, DeepSeek's former off-peak discount), which models.dev cannot express
    (its cost schema has a single ``context`` tier type). A window overlays the
    token rates of any request that started inside it; requests outside every
    window bill at the base rates. ``end <= start`` crosses midnight and ``days``
    names the day the window starts on, so a Friday 22:00-08:00 band also covers
    Saturday's small hours."""

    start: str = Field(..., description="Window start, HH:MM in `timezone` (inclusive)")
    end: str = Field(
        ...,
        description=(
            "Window end, HH:MM in `timezone` (exclusive); a value at or before "
            "`start` wraps the window past midnight"
        ),
    )
    days: list[int] = Field(
        default_factory=list,
        description=(
            "ISO weekdays the window starts on (0=Monday .. 6=Sunday); empty means every day"
        ),
    )
    timezone: str = Field(
        default="UTC",
        description=(
            "IANA timezone the window's clock is read in, e.g. Asia/Shanghai. The "
            "request's start time is converted into it before the window is tested."
        ),
    )

    @field_validator("start", "end")
    @classmethod
    def validate_clock_time(cls, v: str) -> str:
        if minutes_of_day(v) is None:
            raise ValidationError("pricing time window start/end must be HH:MM (00:00-23:59)")
        return v

    @field_validator("days")
    @classmethod
    def validate_days(cls, v: list[int]) -> list[int]:
        if any(day < 0 or day > 6 for day in v):
            raise ValidationError("pricing time window days must be 0 (Monday) to 6 (Sunday)")
        return sorted(set(v))

    @field_validator("timezone")
    @classmethod
    def validate_timezone(cls, v: str) -> str:
        try:
            ZoneInfo(v)
        except (ZoneInfoNotFoundError, ValueError) as _:
            raise ValidationError(f"unknown timezone for pricing time window: {v!r}") from None
        return v

    @model_validator(mode="after")
    def validate_not_empty(self) -> PricingTimeWindowConfig:
        if minutes_of_day(self.start) == minutes_of_day(self.end):
            raise ValidationError("pricing time window start and end must differ")
        return self


def _window_span(window: Any, day: int) -> tuple[int, int]:
    """Absolute-minute interval a window covers when it starts on ``day``."""
    start = minutes_of_day(read_field(window, "start"))
    end = minutes_of_day(read_field(window, "end"))
    if start is None or end is None:
        return (0, 0)
    start += day * 1440
    end += day * 1440
    if end <= start:
        end += 1440
    return (start, end)


def _window_timezone(window: Any) -> str:
    return str(read_field(window, "timezone") or "UTC")


#: Year the cross-timezone comparison reads each zone's UTC offsets from. A fixed
#: year keeps validation deterministic; a later DST rule can only move a boundary.
_OFFSET_REFERENCE_YEAR = 2025

#: Sampling step for the offset pairs two zones actually share. DST switches
#: happen at most twice a year, so a 6-hour grid cannot miss a regime.
_OFFSET_SAMPLE_STEP = timedelta(hours=6)


def _offset_minutes(moment: datetime, zone: ZoneInfo) -> int:
    """The zone's UTC offset at ``moment``, in minutes east of UTC."""
    offset = moment.astimezone(zone).utcoffset() or timedelta(0)
    return int(offset.total_seconds() // 60)


@lru_cache(maxsize=128)
def _coexisting_offsets(left_zone: str, right_zone: str) -> frozenset[tuple[int, int]]:
    """The UTC-offset pairs the two zones had at the same instant, over a year.

    A DST zone has two offsets, and testing every combination invents pairings
    no date produces (two same-instant bands would collide under a phantom
    pairing). Sampling the same instants keeps only offsets that really
    coexisted, so the check rejects a genuine collision without rejecting
    disjoint regional bands."""
    left, right = ZoneInfo(left_zone), ZoneInfo(right_zone)
    moment = datetime(_OFFSET_REFERENCE_YEAR, 1, 1, tzinfo=UTC)
    end = datetime(_OFFSET_REFERENCE_YEAR + 1, 1, 1, tzinfo=UTC)
    pairs: set[tuple[int, int]] = set()
    while moment < end:
        pairs.add((_offset_minutes(moment, left), _offset_minutes(moment, right)))
        moment += _OFFSET_SAMPLE_STEP
    return frozenset(pairs)


def _windows_overlap(left: Any, right: Any) -> bool:
    """Whether two windows cover the same real instant (UTC).

    Windows in the same timezone are compared as written; otherwise each span
    is shifted by its zone's offset into UTC, for every offset pair the two
    zones actually shared."""
    left_zone = _window_timezone(left)
    right_zone = _window_timezone(right)
    offset_pairs = (
        frozenset({(0, 0)})
        if left_zone == right_zone
        else _coexisting_offsets(left_zone, right_zone)
    )
    left_spans = _window_intervals(left)
    right_spans = _window_intervals(right)
    return any(
        left_start - left_offset < right_end - right_offset
        and right_start - right_offset < left_end - left_offset
        for left_offset, right_offset in offset_pairs
        for left_start, left_end in left_spans
        for right_start, right_end in right_spans
    )


def _window_intervals(window: Any) -> list[tuple[int, int]]:
    """Every absolute-minute span ``window`` covers, Monday 00:00 of week 0 = 0.

    A window is anchored on the weekday it starts on but may run past midnight,
    so two windows can collide even with disjoint start-day sets (a Sunday
    22:00-08:00 band covers Monday 01:00). Enumerating each start day over two
    consecutive weeks turns that into an ordinary interval overlap and covers a
    band wrapping past the week boundary."""
    days = read_field(window, "days")
    start_days = sorted(set(days)) if days else list(range(7))
    return [_window_span(window, anchor) for day in start_days for anchor in (day, day + 7)]


def normalize_pricing_time_windows(windows: Any) -> Any:
    """Validate and order the time windows of one price list.

    Windows are evaluated first-match-wins, so their order is the list's own
    (sorted by timezone and start) and an overlap would make billing depend on
    list order; it fails loudly. Overlaps are checked in UTC over the spans
    each window actually covers, since a midnight-crossing window also covers
    the next weekday's small hours and two windows in different timezones can
    cover the same real instant.

    A falsy value, or a payload whose fields cannot be read, is returned
    unchanged so field validation reports the offending path."""
    if not windows:
        return windows

    starts = [minutes_of_day(read_field(window, "start")) for window in windows]
    ends = [minutes_of_day(read_field(window, "end")) for window in windows]
    if any(start is None for start in starts) or any(end is None for end in ends):
        return windows

    # The cross-timezone comparison asks the tz database for an offset, so an
    # unreadable zone must be left to field validation instead of raising here.
    for window in windows:
        try:
            ZoneInfo(_window_timezone(window))
        except (ZoneInfoNotFoundError, ValueError) as _:
            return windows

    ordered = sorted(
        windows,
        key=lambda window: (
            _window_timezone(window),
            minutes_of_day(read_field(window, "start")) or 0,
        ),
    )

    for index, left in enumerate(ordered):
        for right in ordered[index + 1 :]:
            if _windows_overlap(left, right):
                raise ValidationError("pricing time windows must not overlap")

    return ordered


def normalize_service_tier_pricing(tiers: Any) -> Any:
    """Lowercase the service-tier keys so a lookup never misses on case.

    The request's ``service_tier`` is matched case-insensitively, so storing one
    spelling makes that contract hold for every writer (config load, admin
    schemas, models.dev sync)."""
    if not tiers:
        return tiers
    if not isinstance(tiers, dict):
        return tiers
    return {str(key).strip().lower(): value for key, value in tiers.items() if str(key).strip()}


def _tier_threshold(tier: Any) -> int | None:
    """Threshold of a validated tier model or a raw tier payload."""
    return read_field(tier, "threshold")


def normalize_pricing_tiers(tiers: Any) -> Any:
    """Order tier bands ascending by threshold, rejecting duplicate thresholds
    (ambiguous, and would make billing order-dependent).

    Every boundary that accepts tiers runs this (config load, admin schemas,
    pricing-apply schema), so both shapes are accepted. A falsy value, or a
    payload whose thresholds cannot be read, is returned unchanged so field
    validation reports the offending path."""
    if not tiers:
        return tiers

    thresholds: list[int] = []
    for tier in tiers:
        threshold = _tier_threshold(tier)
        if threshold is None:
            return tiers
        thresholds.append(threshold)

    if len(set(thresholds)) != len(thresholds):
        raise ValidationError("pricing_tiers thresholds must be unique")

    return [
        tier for _, tier in sorted(zip(thresholds, tiers, strict=True), key=lambda pair: pair[0])
    ]


class PricingValidationMixin:
    """Shared validators for every model shape that accepts pricing overlays."""

    @field_validator("pricing_tiers", mode="before", check_fields=False)
    @classmethod
    def validate_pricing_tiers(cls, v):
        return normalize_pricing_tiers(v)

    @field_validator("pricing_time_windows", mode="before", check_fields=False)
    @classmethod
    def validate_pricing_time_windows(cls, v):
        return normalize_pricing_time_windows(v)

    @field_validator("service_tier_pricing", mode="before", check_fields=False)
    @classmethod
    def validate_service_tier_pricing(cls, v):
        return normalize_service_tier_pricing(v)


class ModelProviderConfig(BaseModel, PricingValidationMixin, ParameterOverridesValidators):
    provider: str = Field(..., description="Provider name")
    priority: int = Field(
        default=0,
        ge=0,
        description="Priority for provider selection (higher = preferred)",
    )
    weight: float = Field(
        default=1.0,
        ge=0,
        description=(
            "Relative weight inside its priority group (1 = normal, 0 = last-resort "
            "only). random samples proportionally; session_sticky weights the "
            "conversation hash; cost_optimized/balanced divide their score by it"
        ),
    )
    provider_model_name: str | None = Field(
        default=None,
        description="Upstream model name for this specific provider",
    )
    input_cost_per_1m: float | None = Field(
        default=None,
        ge=0,
        description="Cost per 1M input tokens in USD for this specific provider",
    )
    output_cost_per_1m: float | None = Field(
        default=None,
        ge=0,
        description="Cost per 1M output tokens in USD for this specific provider",
    )
    cached_read_cost_per_1m: float | None = Field(
        default=None,
        ge=0,
        description="Cost per 1M cached read tokens in USD for this specific provider",
    )
    cached_write_cost_per_1m: float | None = Field(
        default=None,
        ge=0,
        description="Cost per 1M cached write tokens in USD for this specific provider",
    )
    cached_write_long_cost_per_1m: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Cost per 1M cached write tokens in USD for this specific provider when the "
            "write asks for a long minimum cache lifetime"
        ),
    )
    audio_input_cost_per_1m: float | None = Field(
        default=None,
        ge=0,
        description="Cost per 1M audio input tokens in USD for this specific provider",
    )
    audio_output_cost_per_1m: float | None = Field(
        default=None,
        ge=0,
        description="Cost per 1M audio output tokens in USD for this specific provider",
    )
    image_input_cost_per_1m: float | None = Field(
        default=None,
        ge=0,
        description="Cost per 1M image input tokens in USD for this specific provider",
    )
    cost_per_image: float | None = Field(
        default=None,
        ge=0,
        description="Cost per generated image in USD for this specific provider",
    )
    audio_cost_per_minute: float | None = Field(
        default=None,
        ge=0,
        description="Cost per minute of audio (STT) in USD for this specific provider",
    )
    tts_cost_per_1m_chars: float | None = Field(
        default=None,
        ge=0,
        description="Cost per 1M characters (TTS) in USD for this specific provider",
    )
    web_search_cost_per_1k: float | None = Field(
        default=None,
        ge=0,
        description="Cost per 1k web search requests in USD for this specific provider",
    )
    reasoning_cost_per_1m: float | None = Field(
        default=None,
        ge=0,
        description="Cost per 1M reasoning (thinking) tokens in USD for this provider",
    )
    pricing_tiers: list[PricingTierConfig] | None = Field(
        default=None,
        description=(
            "Context-based pricing tiers for this specific provider; null inherits the "
            "model-level list, an empty list disables it for this provider"
        ),
    )
    pricing_time_windows: list[PricingTimeWindowConfig] | None = Field(
        default=None,
        description=(
            "Time-of-day (peak/off-peak) price windows for this specific provider; null "
            "inherits the model-level list, an empty list disables it for this provider"
        ),
    )
    service_tier_pricing: dict[str, TokenRateOverrides] | None = Field(
        default=None,
        description=(
            "Per-service-tier price overrides keyed by mode name (flex, priority, ...); "
            "the request's service_tier selects one. Null inherits the model-level map, an "
            "empty map disables it for this provider"
        ),
    )
    parameter_overrides: dict[str, Any] = Field(
        default_factory=dict,
        description="Parameter overrides to enforce for requests via this provider",
    )


#: Model fields stored in ``model_metadata`` rather than a column; persisted and
#: projected by the repository, the mapper, the admin router and the schemas.
MODEL_METADATA_FIELDS: tuple[str, ...] = (
    "parameter_overrides",
    "supports_tools",
    "routing_effort_by_tier",
    "routing_capabilities",
    "routing_benchmark_slug",
)


class RoutingProfileValidators:
    """Shared validators for the routing-profile fields on config and admin schemas."""

    @field_validator("routing_effort_by_tier", mode="before", check_fields=False)
    @classmethod
    def _validate_routing_effort_by_tier(cls, v: Any) -> dict[str, str] | None:
        if v is None or v == {}:
            return None
        if not isinstance(v, dict):
            raise ValidationError("routing_effort_by_tier must be an object mapping tier to effort")
        valid_tiers = {"simple", "medium", "complex"}
        valid_efforts = {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
        normalized: dict[str, str] = {}
        for raw_tier, raw_effort in v.items():
            tier = str(raw_tier).strip().lower()
            if tier not in valid_tiers:
                raise ValidationError(
                    f"routing_effort_by_tier key {raw_tier!r} must be one of {sorted(valid_tiers)}"
                )
            if raw_effort is None or not str(raw_effort).strip():
                continue
            effort = str(raw_effort).strip().lower()
            if effort not in valid_efforts:
                raise ValidationError(
                    f"routing_effort_by_tier[{tier!r}] value {raw_effort!r} must be one of "
                    f"{sorted(valid_efforts)}"
                )
            normalized[tier] = effort
        return normalized or None

    @field_validator("routing_benchmark_slug", mode="before", check_fields=False)
    @classmethod
    def _validate_routing_benchmark_slug(cls, v: Any) -> str | None:
        if v is None:
            return None
        if not isinstance(v, str):
            raise ValidationError("routing_benchmark_slug must be a string")
        slug = v.strip()
        if not slug:
            return None
        if len(slug) > 200:
            raise ValidationError("routing_benchmark_slug must be at most 200 characters")
        if any(ch.isspace() for ch in slug):
            raise ValidationError("routing_benchmark_slug must not contain whitespace")
        return slug

    @field_validator("routing_capabilities", mode="before", check_fields=False)
    @classmethod
    def _validate_routing_capabilities(cls, v: Any) -> dict[str, float] | None:
        if v is None or v == {}:
            return None
        if not isinstance(v, dict):
            raise ValidationError("routing_capabilities must be an object mapping task to score")
        valid_keys = frozenset((*TASK_TYPES, "overall"))
        normalized: dict[str, float] = {}
        legacy_expansions: list[tuple[tuple[str, ...], float]] = []
        for raw_key, raw_val in v.items():
            key = str(raw_key).strip().lower()
            is_legacy = key in LEGACY_TASK_TYPE_ALIASES
            if key not in valid_keys and not is_legacy:
                raise ValidationError(
                    f"routing_capabilities key {raw_key!r} must be one of {sorted(valid_keys)}"
                )
            score = float(raw_val)
            if not 0.0 <= score <= 1.0:
                raise ValidationError(
                    f"routing_capabilities[{key!r}] must be in [0, 1], got {score}"
                )
            if is_legacy:
                legacy_expansions.append((LEGACY_TASK_TYPE_ALIASES[key], score))
            else:
                normalized[key] = score
        for targets, score in legacy_expansions:
            for target in targets:
                normalized.setdefault(target, score)
        return normalized or None


class ModelConfig(
    BaseModel, PricingValidationMixin, ParameterOverridesValidators, RoutingProfileValidators
):
    providers: list[ModelProviderConfig] = Field(
        ...,
        description="List of providers with priorities for fallback support",
        min_length=1,
    )
    model_name: str | None = Field(
        default=None,
        description="Default upstream provider's model name",
    )
    timeout: float | None = Field(default=None, description="Request timeout override")
    max_retries: int | None = Field(default=None, description="Max retries override")
    parameter_overrides: dict[str, Any] = Field(
        default_factory=dict,
        description="Parameter overrides to enforce for all requests to this model",
    )
    input_cost_per_1m: float | None = Field(
        default=None,
        ge=0,
        description="Cost per 1M input tokens in USD",
    )
    output_cost_per_1m: float | None = Field(
        default=None,
        ge=0,
        description="Cost per 1M output tokens in USD",
    )
    cached_read_cost_per_1m: float | None = Field(
        default=None,
        ge=0,
        description="Cost per 1M cached read tokens in USD",
    )
    cached_write_cost_per_1m: float | None = Field(
        default=None,
        ge=0,
        description="Cost per 1M cached write tokens in USD",
    )
    cached_write_long_cost_per_1m: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Cost per 1M cached write tokens in USD when the write asks for a long "
            "minimum cache lifetime"
        ),
    )
    audio_input_cost_per_1m: float | None = Field(
        default=None,
        ge=0,
        description="Cost per 1M audio input tokens in USD",
    )
    audio_output_cost_per_1m: float | None = Field(
        default=None,
        ge=0,
        description="Cost per 1M audio output tokens in USD",
    )
    image_input_cost_per_1m: float | None = Field(
        default=None,
        ge=0,
        description="Cost per 1M image input tokens in USD",
    )
    cost_per_image: float | None = Field(
        default=None,
        ge=0,
        description="Cost per generated image in USD",
    )
    audio_cost_per_minute: float | None = Field(
        default=None,
        ge=0,
        description="Cost per minute of audio (STT) in USD",
    )
    tts_cost_per_1m_chars: float | None = Field(
        default=None,
        ge=0,
        description="Cost per 1M characters (TTS) in USD",
    )
    web_search_cost_per_1k: float | None = Field(
        default=None,
        ge=0,
        description="Cost per 1k web search requests in USD",
    )
    reasoning_cost_per_1m: float | None = Field(
        default=None,
        ge=0,
        description="Cost per 1M reasoning (thinking) tokens in USD",
    )
    pricing_tiers: list[PricingTierConfig] = Field(
        default_factory=list,
        description="Context-based pricing tiers (fallback when the provider sets none)",
    )
    pricing_time_windows: list[PricingTimeWindowConfig] = Field(
        default_factory=list,
        description=(
            "Time-of-day (peak/off-peak) price windows (fallback when the provider sets none)"
        ),
    )
    service_tier_pricing: dict[str, TokenRateOverrides] = Field(
        default_factory=dict,
        description=("Per-service-tier price overrides (fallback when the provider sets none)"),
    )
    auto_eligible: bool = Field(
        default=False, description="Eligible for smart routing candidate pool"
    )
    quality_tier: str | None = Field(
        default=None, description="Served quality tier: ECONOMY | BALANCED | PREMIUM"
    )
    routing_assignments: list[str] | None = Field(
        default=None,
        description=(
            "Virtual model modes this model participates in: auto, fast, best. "
            "Null means all modes."
        ),
    )
    routing_effort_by_tier: dict[str, str] | None = Field(
        default=None,
        description=(
            "Optional per-tier reasoning_effort map for smart routing "
            "(keys: simple, medium, complex; values: none, minimal, low, medium, high, xhigh, max)"
        ),
    )
    routing_capabilities: dict[str, float] | None = Field(
        default=None,
        description=(
            "Per-task capability priors in [0, 1] for smart routing (keys: coding, "
            "frontend_ui, graphics_3d, math_reasoning, factual_qa, creative_writing, "
            "translation, extraction_format, analysis_strategy, general, plus optional "
            "'overall' override)"
        ),
    )
    routing_benchmark_slug: str | None = Field(
        default=None,
        description=(
            "OpenRouter model id or canonical slug whose synced benchmark scores "
            "this model should use; null auto-matches by model/provider names"
        ),
    )
    supports_images: bool = Field(
        default=False,
        description="Whether this model supports image input",
    )
    supports_audio_input: bool = Field(
        default=False,
        description="Whether this model accepts audio input (smart-routing filter)",
    )
    supports_video_input: bool = Field(
        default=False,
        description="Whether this model accepts video input (smart-routing filter)",
    )
    supports_tools: bool | None = Field(
        default=None,
        description=(
            "Explicit tool-calling capability override for smart routing; "
            "null treats the model as tool-capable, false excludes it from tool requests"
        ),
    )
    supports_image_generation: bool = Field(
        default=False,
        description="Whether this is an image generation model",
    )
    supports_tts: bool = Field(
        default=False,
        description="Whether this is a text-to-speech model",
    )
    supports_stt: bool = Field(
        default=False,
        description="Whether this is a speech-to-text (transcription) model",
    )
    supports_embedding: bool = Field(
        default=False,
        description="Whether this is an embedding model",
    )
    supports_rerank: bool = Field(
        default=False,
        description="Whether this is a reranker model (e.g. /v1/rerank)",
    )
    supports_realtime: bool = Field(
        default=False,
        description="Whether this model is served through the Realtime WebSocket relay",
    )
    supports_systemone: bool = Field(
        default=False,
        description=SUPPORTS_SYSTEMONE_DESCRIPTION,
    )
    context_length: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Maximum context length in tokens; used for smart-routing context-capacity filtering"
        ),
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metadata for the model",
    )

    @field_validator("routing_assignments", mode="before")
    @classmethod
    def _normalize_empty_routing_assignments(cls, v):
        # An empty list means "no restriction" just like None, otherwise the
        # routing pool would exclude the model from every virtual mode.
        if v == []:
            return None
        return v

    def get_providers_by_priority(self) -> list[ModelProviderConfig]:
        return sorted(self.providers, key=lambda p: p.priority, reverse=True)
