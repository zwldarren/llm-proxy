"""Tests for usage-derived provider quota estimates."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest

from llm_proxy.database.repositories.provider_quota_observations import (
    ProviderQuotaObservationRepository,
)
from llm_proxy.database.repositories.usage_repository import UsageRepository
from llm_proxy.models.provider_quota import (
    ProviderBalanceItem,
    ProviderQuotaRead,
    ProviderQuotaWindow,
)
from llm_proxy.providers.quota.estimates import estimate_provider_quota

NOW = datetime(2026, 12, 30, 12, 0, tzinfo=UTC)
RESET_AT = datetime(2026, 12, 30, 14, 0, tzinfo=UTC)


def _row(
    *,
    model: str = "gpt-test",
    requests: int = 1,
    prompt_tokens: int = 1000,
    completion_tokens: int = 500,
    total_tokens: int | None = None,
    cost_usd: float = 0.0,
    unpriced_requests: int = 0,
    unpriced_prompt_tokens: int = 0,
    unpriced_completion_tokens: int = 0,
    unpriced_total_tokens: int = 0,
) -> dict[str, Any]:
    return {
        "model": model,
        "rows": max(requests, 1),
        "requests": requests,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": (
            total_tokens if total_tokens is not None else prompt_tokens + completion_tokens
        ),
        "cost_usd": cost_usd,
        "unpriced_requests": unpriced_requests,
        "unpriced_prompt_tokens": unpriced_prompt_tokens,
        "unpriced_completion_tokens": unpriced_completion_tokens,
        "unpriced_total_tokens": unpriced_total_tokens,
        "unpriced_cache_creation_tokens": 0,
        "unpriced_cache_read_tokens": 0,
        "unpriced_cached_prompt_tokens": 0,
        "unpriced_audio_input_tokens": 0,
        "unpriced_audio_output_tokens": 0,
    }


def _quota(
    *,
    windows: list[ProviderQuotaWindow] | None = None,
    balances: list[ProviderBalanceItem] | None = None,
    provider_type: str = "openai-chatgpt",
    supported: bool = True,
) -> ProviderQuotaRead:
    return ProviderQuotaRead(
        provider_name="p",
        provider_type=provider_type,
        supported=supported,
        kind="mixed" if supported else "none",
        status="ok" if supported else "web_only",
        windows=windows or [],
        balances=balances or [],
        fetched_at=NOW,
    )


def _patch_storage(
    monkeypatch: pytest.MonkeyPatch,
    rows_by_start: dict[float, list[dict[str, Any]]],
    *,
    observations_by_window: dict[str, list[Any]] | None = None,
) -> None:
    async def fake_usage(
        _self: Any,
        provider_name: str,
        *,
        start_ts: float | None = None,
        end_ts: float | None = None,
    ) -> list[dict[str, Any]]:
        assert provider_name == "p"
        assert end_ts is not None
        if start_ts is None:
            return []
        for key, rows in rows_by_start.items():
            if abs(start_ts - key) < 2.0:
                return rows
        return []

    async def fake_list_recent(
        _self: Any,
        provider_name: str,
        window_id: str,
        *,
        limit: int = 200,
    ) -> list[Any]:
        assert provider_name == "p"
        return list((observations_by_window or {}).get(window_id, []))

    monkeypatch.setattr(UsageRepository, "get_provider_usage_breakdown", fake_usage)
    monkeypatch.setattr(ProviderQuotaObservationRepository, "list_recent", fake_list_recent)


def _start_keys() -> dict[str, float]:
    return {
        "24h": (NOW - timedelta(hours=24)).timestamp(),
        "7d": (NOW - timedelta(days=7)).timestamp(),
        "30d": (NOW - timedelta(days=30)).timestamp(),
        "five_hour_start": (NOW - timedelta(hours=3)).timestamp(),
        "weekly_start": (NOW - timedelta(days=4)).timestamp(),
        "interval_start": (NOW - timedelta(minutes=30)).timestamp(),
    }


def _observation(
    *,
    observed_at: datetime,
    used_percent: float,
    resets_at: float | None,
    interval_usage: list[dict[str, Any]] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        observed_at=observed_at.timestamp(),
        used_percent=used_percent,
        resets_at=resets_at,
        interval_usage=interval_usage or [],
    )


@pytest.mark.asyncio
async def test_percentage_window_estimates_equivalent_limit_and_remaining(monkeypatch):
    keys = _start_keys()
    _patch_storage(
        monkeypatch,
        {
            keys["24h"]: [_row(requests=20, cost_usd=5.0)],
            keys["7d"]: [_row(requests=40, cost_usd=14.0)],
            keys["30d"]: [_row(requests=60, cost_usd=30.0)],
            keys["five_hour_start"]: [_row(requests=10, cost_usd=2.5)],
        },
    )
    quota = _quota(
        windows=[
            ProviderQuotaWindow(
                id="five_hour",
                label="5h",
                used_percent=25.0,
                remaining_percent=75.0,
                resets_at=RESET_AT.isoformat(),
                window_seconds=18000,
            )
        ]
    )

    estimate = await estimate_provider_quota(
        "p",
        quota,
        session=SimpleNamespace(),
        now=NOW,
        record_observations=False,
    )

    assert estimate.usage_24h.requests == 20
    assert estimate.usage_24h.equivalent_api_cost_usd == 5.0
    assert estimate.usage_7d.equivalent_api_cost_usd == 14.0
    assert estimate.burn_rate_7d_usd_per_day == 2.0
    assert estimate.burn_rate_usd_per_day == 2.0
    assert estimate.projected_30d_usd == 60.0

    window = estimate.windows[0]
    assert window.id == "five_hour"
    assert window.window_start == NOW - timedelta(hours=3)
    assert window.usage.equivalent_api_cost_usd == 2.5
    assert window.estimated_limit_usd == 10.0
    assert window.estimated_remaining_usd == 7.5
    assert window.burn_rate_usd_per_day == 20.0
    assert window.percent_burn_per_day == 200.0
    assert window.estimated_exhausted_at == NOW + timedelta(hours=9)
    assert window.exhausts_before_reset is False
    assert window.basis == "blended_mix"
    assert window.confidence == "medium"
    assert window.models[0].model == "gpt-test"
    assert window.models[0].estimated_limit_usd == 10.0
    assert window.models[0].calibrated is False


@pytest.mark.asyncio
async def test_percentage_window_projects_exhaustion_before_reset(monkeypatch):
    keys = _start_keys()
    _patch_storage(
        monkeypatch,
        {
            keys["24h"]: [_row(requests=5, cost_usd=15.0)],
            keys["7d"]: [_row(requests=20, cost_usd=42.0)],
            keys["30d"]: [_row(requests=40, cost_usd=60.0)],
            keys["weekly_start"]: [_row(requests=20, cost_usd=60.0)],
        },
    )
    quota = _quota(
        windows=[
            ProviderQuotaWindow(
                id="weekly",
                label="Weekly",
                used_percent=60.0,
                remaining_percent=40.0,
                resets_at="2027-01-02T12:00:00+00:00",
                window_seconds=604800,
            )
        ]
    )

    estimate = await estimate_provider_quota(
        "p",
        quota,
        session=SimpleNamespace(),
        now=NOW,
        record_observations=False,
    )

    window = estimate.windows[0]
    assert window.window_start == NOW - timedelta(days=4)
    assert window.estimated_limit_usd == 100.0
    assert window.estimated_remaining_usd == 40.0
    assert window.burn_rate_usd_per_day == 15.0
    assert window.percent_burn_per_day == 15.0
    assert window.estimated_exhausted_at == NOW + timedelta(days=40 / 15)
    assert window.exhausts_before_reset is True


@pytest.mark.asyncio
async def test_calibrates_model_specific_quota_allowances(monkeypatch):
    keys = _start_keys()
    reset_ts = RESET_AT.timestamp()
    observations = [
        _observation(observed_at=NOW - timedelta(hours=2), used_percent=0.0, resets_at=reset_ts),
        _observation(
            observed_at=NOW - timedelta(hours=1, minutes=30),
            used_percent=10.0,
            resets_at=reset_ts,
            interval_usage=[
                {"model": "model-a", "requests": 1, "total_tokens": 100, "cost_usd": 100.0}
            ],
        ),
        _observation(
            observed_at=NOW - timedelta(hours=1),
            used_percent=20.0,
            resets_at=reset_ts,
            interval_usage=[
                {"model": "model-b", "requests": 1, "total_tokens": 100, "cost_usd": 150.0}
            ],
        ),
    ]
    _patch_storage(
        monkeypatch,
        {
            keys["24h"]: [
                _row(model="model-a", cost_usd=100.0),
                _row(model="model-b", cost_usd=150.0),
            ],
            keys["7d"]: [
                _row(model="model-a", cost_usd=100.0),
                _row(model="model-b", cost_usd=150.0),
            ],
            keys["30d"]: [
                _row(model="model-a", cost_usd=100.0),
                _row(model="model-b", cost_usd=150.0),
            ],
            keys["five_hour_start"]: [
                _row(model="model-a", requests=1, cost_usd=100.0),
                _row(model="model-b", requests=1, cost_usd=150.0),
            ],
        },
        observations_by_window={"five_hour": observations},
    )
    quota = _quota(
        windows=[
            ProviderQuotaWindow(
                id="five_hour",
                label="5h",
                used_percent=20.0,
                remaining_percent=80.0,
                resets_at=RESET_AT.isoformat(),
                window_seconds=18000,
            )
        ]
    )

    estimate = await estimate_provider_quota(
        "p",
        quota,
        session=SimpleNamespace(),
        now=NOW,
        record_observations=False,
    )

    window = estimate.windows[0]
    assert window.basis == "model_calibrated"
    assert window.calibration_pairs == 2
    assert window.percent_burn_per_day == pytest.approx(160.0, rel=0.02)
    assert window.estimated_exhausted_at is not None
    assert window.estimated_exhausted_at.timestamp() == pytest.approx(
        (NOW + timedelta(hours=12)).timestamp(), abs=120.0
    )
    by_model = {item.model: item for item in window.models}
    assert by_model["model-a"].calibrated is True
    assert by_model["model-b"].calibrated is True
    assert by_model["model-a"].estimated_limit_usd == pytest.approx(1000.0, rel=0.01)
    assert by_model["model-b"].estimated_limit_usd == pytest.approx(1500.0, rel=0.01)
    assert by_model["model-a"].estimated_remaining_usd == pytest.approx(800.0, rel=0.02)
    assert by_model["model-b"].estimated_remaining_usd == pytest.approx(1200.0, rel=0.02)
    assert window.estimated_remaining_usd == pytest.approx(1000.0, rel=0.02)


@pytest.mark.asyncio
async def test_records_observation_interval_usage_for_calibration(monkeypatch):
    keys = _start_keys()
    reset_ts = RESET_AT.timestamp()
    inserted: list[dict[str, Any]] = []

    async def fake_get_latest(
        _self: Any, provider_name: str, window_id: str
    ) -> SimpleNamespace | None:
        assert provider_name == "p"
        assert window_id == "five_hour"
        return SimpleNamespace(
            observed_at=(NOW - timedelta(minutes=30)).timestamp(),
            used_percent=5.0,
            resets_at=reset_ts,
        )

    async def fake_insert(
        _self: Any,
        provider_name: str,
        window_id: str,
        *,
        observed_at: float,
        used_percent: float,
        resets_at: float | None,
        window_seconds: int | None,
        interval_usage: list[dict[str, Any]],
    ) -> bool:
        inserted.append(
            {
                "provider_name": provider_name,
                "window_id": window_id,
                "observed_at": observed_at,
                "used_percent": used_percent,
                "resets_at": resets_at,
                "window_seconds": window_seconds,
                "interval_usage": interval_usage,
            }
        )
        return True

    _patch_storage(
        monkeypatch,
        {
            keys["24h"]: [],
            keys["7d"]: [],
            keys["30d"]: [],
            keys["five_hour_start"]: [],
            keys["interval_start"]: [_row(model="model-a", requests=2, cost_usd=2.0)],
        },
    )
    monkeypatch.setattr(ProviderQuotaObservationRepository, "get_latest", fake_get_latest)
    monkeypatch.setattr(ProviderQuotaObservationRepository, "insert_observation", fake_insert)
    quota = _quota(
        windows=[
            ProviderQuotaWindow(
                id="five_hour",
                label="5h",
                used_percent=20.0,
                remaining_percent=80.0,
                resets_at=RESET_AT.isoformat(),
                window_seconds=18000,
            )
        ]
    )

    await estimate_provider_quota(
        "p", quota, session=SimpleNamespace(), now=NOW, record_observations=True
    )

    assert len(inserted) == 1
    row = inserted[0]
    assert row["used_percent"] == 20.0
    assert row["window_seconds"] == 18000
    assert row["interval_usage"] == [
        {
            "model": "model-a",
            "requests": 2,
            "total_tokens": 1500,
            "cost_usd": 2.0,
        }
    ]


@pytest.mark.asyncio
async def test_no_upstream_windows_still_reports_recorded_usage(monkeypatch):
    keys = _start_keys()
    _patch_storage(
        monkeypatch,
        {
            keys["24h"]: [_row(requests=3, cost_usd=1.5)],
            keys["7d"]: [_row(requests=12, cost_usd=9.1)],
            keys["30d"]: [_row(requests=30, cost_usd=35.0)],
        },
    )
    quota = _quota(supported=False)

    estimate = await estimate_provider_quota(
        "p",
        quota,
        session=SimpleNamespace(),
        now=NOW,
        record_observations=False,
    )

    assert estimate.windows == []
    assert estimate.balances == []
    assert estimate.usage_24h.requests == 3
    assert estimate.usage_24h.equivalent_api_cost_usd == 1.5
    assert estimate.burn_rate_24h_usd_per_day == 1.5
    assert estimate.burn_rate_7d_usd_per_day == 1.3
    assert estimate.burn_rate_usd_per_day == 1.3
    assert estimate.projected_30d_usd == 39.0


@pytest.mark.asyncio
async def test_explicit_balance_projection_uses_matching_window_reset(monkeypatch):
    keys = _start_keys()
    _patch_storage(
        monkeypatch,
        {
            keys["24h"]: [_row(requests=10, cost_usd=4.0)],
            keys["7d"]: [_row(requests=70, cost_usd=14.0)],
            keys["30d"]: [_row(requests=100, cost_usd=20.0)],
        },
    )
    quota = _quota(
        provider_type="ollama-cloud",
        windows=[
            ProviderQuotaWindow(
                id="monthly",
                label="Monthly",
                used_percent=27.5,
                remaining_percent=72.5,
                resets_at="2027-01-09T12:00:00+00:00",
            )
        ],
        balances=[
            ProviderBalanceItem(
                id="monthly_credits",
                label="Included credits",
                amount=72.5,
                currency="USD",
                limit=100.0,
                used=27.5,
            ),
            ProviderBalanceItem(
                id="purchased_credits",
                label="Purchased credits",
                amount=25.0,
                currency="USD",
            ),
        ],
    )

    estimate = await estimate_provider_quota(
        "p",
        quota,
        session=SimpleNamespace(),
        now=NOW,
        record_observations=False,
    )

    monthly, purchased = estimate.balances
    assert monthly.id == "monthly_credits"
    assert monthly.resets_at == datetime(2027, 1, 9, 12, 0, tzinfo=UTC)
    assert monthly.burn_rate_usd_per_day == 2.0
    assert monthly.estimated_exhausted_at == NOW + timedelta(days=36.25)
    assert monthly.exhausts_before_reset is False
    assert purchased.id == "purchased_credits"
    assert purchased.resets_at is None
    assert purchased.estimated_exhausted_at == NOW + timedelta(days=12.5)
    assert purchased.exhausts_before_reset is None


@pytest.mark.asyncio
async def test_credits_point_balances_are_not_projected_with_usd_burn(monkeypatch):
    keys = _start_keys()
    _patch_storage(
        monkeypatch,
        {
            keys["24h"]: [_row(requests=10, cost_usd=4.0)],
            keys["7d"]: [_row(requests=70, cost_usd=14.0)],
            keys["30d"]: [_row(requests=100, cost_usd=20.0)],
        },
    )
    quota = _quota(
        provider_type="openai-chatgpt",
        balances=[
            ProviderBalanceItem(
                id="credits",
                label="Credits",
                amount=50.0,
                currency="credits",
            )
        ],
    )

    estimate = await estimate_provider_quota(
        "p",
        quota,
        session=SimpleNamespace(),
        now=NOW,
        record_observations=False,
    )

    (credits,) = estimate.balances
    assert credits.burn_rate_usd_per_day is None
    assert credits.estimated_exhausted_at is None


@pytest.mark.asyncio
async def test_unpriced_usage_falls_back_to_configured_model_pricing(monkeypatch):
    row = _row(
        cost_usd=0.0,
        unpriced_requests=1,
        unpriced_prompt_tokens=1000,
        unpriced_completion_tokens=500,
        unpriced_total_tokens=1500,
    )
    keys = _start_keys()
    _patch_storage(
        monkeypatch,
        {keys["24h"]: [row], keys["7d"]: [row], keys["30d"]: [row]},
    )

    class ConfigManager:
        async def get_model_config(self, model: str) -> Any:
            assert model == "gpt-test"
            return SimpleNamespace(
                providers=[],
                input_cost_per_1m=1.0,
                output_cost_per_1m=2.0,
            )

    estimate = await estimate_provider_quota(
        "p",
        _quota(supported=False),
        session=SimpleNamespace(),
        config_manager=ConfigManager(),  # type: ignore[arg-type]
        now=NOW,
        record_observations=False,
    )

    assert estimate.usage_24h.equivalent_api_cost_usd == 0.002
    assert estimate.usage_24h.unpriced_requests == 0


@pytest.mark.asyncio
async def test_unpriced_usage_without_pricing_reports_null_cost(monkeypatch):
    row = _row(
        cost_usd=0.0,
        unpriced_requests=1,
        unpriced_prompt_tokens=1000,
        unpriced_completion_tokens=500,
        unpriced_total_tokens=1500,
    )
    keys = _start_keys()
    _patch_storage(
        monkeypatch,
        {keys["24h"]: [row], keys["7d"]: [row], keys["30d"]: [row]},
    )

    estimate = await estimate_provider_quota(
        "p",
        _quota(supported=False),
        session=SimpleNamespace(),
        now=NOW,
        record_observations=False,
    )

    assert estimate.usage_24h.equivalent_api_cost_usd is None
    assert estimate.usage_24h.unpriced_requests == 1
    assert estimate.burn_rate_usd_per_day is None
