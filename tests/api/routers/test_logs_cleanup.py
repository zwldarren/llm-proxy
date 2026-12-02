"""Manual log cleanup prunes both tables the retention window governs.

``request_logs`` and ``usage_records`` share one window (ADR-0016): deleting
only the first left the usage dashboard and the budget's spend history holding
rows the operator had just asked to drop. The endpoint therefore reports two
counts, and ``delete_all`` is the escape hatch for history written before a
settings change (retention cannot reach anything inside its own window).
"""

import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from starlette.requests import Request

from llm_proxy.api.routers import logs as logs_router
from llm_proxy.config.types.logging_config import LoggingConfig


def _request() -> Request:
    app = FastAPI()
    scope = {
        "type": "http",
        "method": "DELETE",
        "path": "/api/logs/cleanup",
        "raw_path": b"/api/logs/cleanup",
        "query_string": b"",
        "headers": [],
        "client": ("127.0.0.1", 1234),
        "scheme": "http",
        "server": ("testserver", 80),
        "app": app,
    }
    return Request(scope)


class _FakeRequestLogService:
    def __init__(self, deleted: int) -> None:
        self.deleted = deleted
        self.cutoffs: list[float] = []

    async def delete_old_logs(self, *, older_than_ts: float, user_id: int | None = None) -> int:
        self.cutoffs.append(older_than_ts)
        return self.deleted


def _usage_repo(deleted: int) -> MagicMock:
    repo = MagicMock()
    repo.delete_old_usage = AsyncMock(return_value=deleted)
    return repo


async def test_cleanup_prunes_logs_and_usage_on_one_cutoff():
    request = _request()
    service = _FakeRequestLogService(deleted=12)
    usage_repo = _usage_repo(deleted=34)
    usage_repo_cls = MagicMock(return_value=usage_repo)
    reclaim = AsyncMock()

    with (
        patch.object(logs_router, "resolve_logging_config", return_value=LoggingConfig()),
        patch.object(logs_router, "RequestLogService", MagicMock(return_value=service)),
        patch.object(logs_router, "UsageRepository", usage_repo_cls),
        patch.object(logs_router, "reclaim_sqlite_space", reclaim),
    ):
        result = await logs_router.delete_old_logs(
            request, session=MagicMock(), older_than_days=7, delete_all=False
        )

    assert result == {"deleted": 12, "usage_deleted": 34}
    cutoff = service.cutoffs[0]
    assert (time.time() - cutoff) / (24 * 60 * 60) == pytest.approx(7, abs=0.01)
    usage_repo.delete_old_usage.assert_awaited_once_with(older_than_ts=cutoff)
    reclaim.assert_awaited_once()


async def test_cleanup_uses_the_configured_window_when_no_age_is_given():
    request = _request()
    service = _FakeRequestLogService(deleted=0)
    usage_repo = _usage_repo(deleted=0)

    with (
        patch.object(
            logs_router,
            "resolve_logging_config",
            return_value=LoggingConfig(retention_days=14),
        ),
        patch.object(logs_router, "RequestLogService", MagicMock(return_value=service)),
        patch.object(logs_router, "UsageRepository", MagicMock(return_value=usage_repo)),
        patch.object(logs_router, "reclaim_sqlite_space", AsyncMock()),
    ):
        await logs_router.delete_old_logs(
            request, session=MagicMock(), older_than_days=None, delete_all=False
        )

    cutoff = service.cutoffs[0]
    assert (time.time() - cutoff) / (24 * 60 * 60) == pytest.approx(14, abs=0.01)


async def test_keep_forever_retention_prunes_nothing():
    request = _request()
    service = _FakeRequestLogService(deleted=5)
    usage_repo_cls = MagicMock()

    with (
        patch.object(
            logs_router,
            "resolve_logging_config",
            return_value=LoggingConfig(retention_days=0),
        ),
        patch.object(logs_router, "RequestLogService", MagicMock(return_value=service)),
        patch.object(logs_router, "UsageRepository", usage_repo_cls),
        patch.object(logs_router, "reclaim_sqlite_space", AsyncMock()),
    ):
        result = await logs_router.delete_old_logs(
            request, session=MagicMock(), older_than_days=None, delete_all=False
        )

    assert result == {"deleted": 0, "usage_deleted": 0}
    assert service.cutoffs == []
    usage_repo_cls.assert_not_called()


async def test_delete_all_ignores_the_window_and_reaches_todays_rows():
    request = _request()
    service = _FakeRequestLogService(deleted=7)
    usage_repo = _usage_repo(deleted=9)

    with (
        patch.object(logs_router, "resolve_logging_config", return_value=LoggingConfig()),
        patch.object(logs_router, "RequestLogService", MagicMock(return_value=service)),
        patch.object(logs_router, "UsageRepository", MagicMock(return_value=usage_repo)),
        patch.object(logs_router, "reclaim_sqlite_space", AsyncMock()),
    ):
        result = await logs_router.delete_old_logs(
            request, session=MagicMock(), older_than_days=None, delete_all=True
        )

    assert result == {"deleted": 7, "usage_deleted": 9}
    assert service.cutoffs[0] >= time.time()
    usage_repo.delete_old_usage.assert_awaited_once()


async def test_nothing_deleted_skips_the_space_reclaim():
    request = _request()
    reclaim = AsyncMock()

    with (
        patch.object(logs_router, "resolve_logging_config", return_value=LoggingConfig()),
        patch.object(
            logs_router,
            "RequestLogService",
            MagicMock(return_value=_FakeRequestLogService(deleted=0)),
        ),
        patch.object(logs_router, "UsageRepository", MagicMock(return_value=_usage_repo(0))),
        patch.object(logs_router, "reclaim_sqlite_space", reclaim),
    ):
        await logs_router.delete_old_logs(
            request, session=MagicMock(), older_than_days=30, delete_all=False
        )

    reclaim.assert_not_awaited()
