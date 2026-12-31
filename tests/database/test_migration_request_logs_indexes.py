"""Migration and query-plan contract for request_logs query indexes."""

import pytest
from sqlalchemy import text


async def _init_temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr("llm_proxy.database.connection._db_initialized", False)
    monkeypatch.setattr("llm_proxy.database.connection._migrations_run", False)
    monkeypatch.setattr("llm_proxy.database.connection._engine", None)
    monkeypatch.setattr("llm_proxy.database.connection._async_session_factory", None)
    monkeypatch.setattr("llm_proxy.config.settings._settings", None)
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path}/indexes.db")
    monkeypatch.setenv("JWT_SECRET", "test-jwt-secret-for-request-logs-idx")

    from llm_proxy.database.connection import get_engine, init_db

    await init_db()
    return get_engine()


async def _explain(conn, sql: str) -> str:
    rows = (await conn.execute(text(f"EXPLAIN QUERY PLAN {sql}"))).fetchall()
    return " | ".join(str(row[3]) for row in rows)


@pytest.mark.asyncio
async def test_request_logs_query_indexes_exist_and_cover_hot_queries(tmp_path, monkeypatch):
    engine = await _init_temp_db(tmp_path, monkeypatch)

    async with engine.connect() as conn:
        indexes = {
            row[1]
            for row in (await conn.execute(text("PRAGMA index_list(request_logs)"))).fetchall()
        }
        assert "ix_request_logs_log_type_ts_status" in indexes
        assert "ix_request_logs_user_type_ts" in indexes
        assert "ix_request_logs_fallback_ts" in indexes

        exists_plan = await _explain(
            conn, "SELECT 1 FROM request_logs WHERE log_type = 'endpoint' LIMIT 1"
        )
        assert "COVERING INDEX ix_request_logs_log_type_ts_status" in exists_plan

        stats_plan = await _explain(
            conn,
            "SELECT max(timestamp), count(*) FROM request_logs WHERE log_type = 'endpoint'",
        )
        assert "COVERING INDEX ix_request_logs_log_type_ts_status" in stats_plan

        status_plan = await _explain(
            conn,
            "SELECT count(*), "
            "sum(CASE WHEN status_code >= 200 AND status_code < 300 THEN 1 ELSE 0 END) "
            "FROM request_logs "
            "WHERE log_type = 'endpoint' AND timestamp >= 100 AND timestamp <= 200",
        )
        assert "COVERING INDEX ix_request_logs_log_type_ts_status" in status_plan

        fallback_plan = await _explain(
            conn,
            "SELECT count(*) FROM request_logs "
            "WHERE log_type = 'endpoint' AND timestamp >= 100 AND timestamp <= 200 "
            "AND fallback_count > 0",
        )
        assert "ix_request_logs_fallback_ts" in fallback_plan


_ADDED_INDEXES: frozendict[str, frozenset[str]] = frozendict(
    {
        "request_logs": frozenset(
            {
                "ix_request_logs_log_type_ts_status",
                "ix_request_logs_user_type_ts",
                "ix_request_logs_fallback_ts",
                "ix_request_logs_type_api_key_ts",
                "ix_request_logs_audit_seq",
            }
        ),
        "usage_records": frozenset(
            {
                "ix_usage_records_api_key_ts",
                "ix_usage_records_user_ts",
                "ix_usage_records_provider_ts",
            }
        ),
        "batch_files": frozenset({"ix_batch_files_created_at"}),
        "batch_jobs": frozenset(
            {
                "ix_batch_jobs_created_at",
                "ix_batch_jobs_input_file_id",
                "ix_batch_jobs_output_file_id",
                "ix_batch_jobs_error_file_id",
            }
        ),
        "feedback_records": frozenset({"ix_feedback_records_created_at"}),
    }
)


async def _index_names(conn, table: str) -> set[str]:
    return {row[1] for row in (await conn.execute(text(f"PRAGMA index_list({table})"))).fetchall()}


@pytest.mark.asyncio
async def test_migration_creates_and_cleanly_downgrades_all_added_indexes(tmp_path, monkeypatch):
    import asyncio
    from pathlib import Path

    from alembic import command
    from alembic.config import Config

    engine = await _init_temp_db(tmp_path, monkeypatch)
    alembic_config = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))

    async with engine.connect() as conn:
        for table, expected in _ADDED_INDEXES.items():
            assert expected <= await _index_names(conn, table)

    await asyncio.to_thread(command.downgrade, alembic_config, "b3e7c9a1d2f4")
    async with engine.connect() as conn:
        for table, dropped in _ADDED_INDEXES.items():
            assert not (dropped & await _index_names(conn, table))

    await asyncio.to_thread(command.upgrade, alembic_config, "head")
    async with engine.connect() as conn:
        for table, expected in _ADDED_INDEXES.items():
            assert expected <= await _index_names(conn, table)


@pytest.mark.asyncio
async def test_query_plans_use_the_new_indexes(tmp_path, monkeypatch):
    engine = await _init_temp_db(tmp_path, monkeypatch)
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "WITH RECURSIVE seq(i) AS ("
                "  SELECT 0 UNION ALL SELECT i + 1 FROM seq WHERE i < 199"
                ") "
                "INSERT INTO request_logs ("
                "  timestamp, request_id, endpoint, log_type, method, "
                "  request_headers, request_body, response_headers, response_body, "
                "  log_metadata, sequence_number"
                ") "
                "SELECT i, 'req-' || i, '/x', "
                "  CASE WHEN i % 20 = 0 THEN 'audit' ELSE 'endpoint' END, "
                "  'POST', '{}', '{}', '{}', '{}', '{}', "
                "  CASE WHEN i % 20 = 0 THEN i ELSE NULL END "
                "FROM seq"
            )
        )
        # Seed planner statistics so SQLite compares index costs instead of
        # falling back to its no-stats heuristic.
        await conn.execute(text("ANALYZE"))

        key_spend_plan = await _explain(
            conn,
            "SELECT coalesce(sum(cost_usd), 0.0) FROM usage_records "
            "WHERE api_key_name = 'k' AND log_type IN ('endpoint', 'judge', 'batch') "
            "AND timestamp >= 100",
        )
        assert "ix_usage_records_api_key_ts" in key_spend_plan

        user_spend_plan = await _explain(
            conn,
            "SELECT coalesce(sum(cost_usd), 0.0) FROM usage_records "
            "WHERE user_id = 7 AND log_type IN ('endpoint', 'judge', 'batch') "
            "AND timestamp >= 100",
        )
        assert "ix_usage_records_user_ts" in user_spend_plan

        provider_plan = await _explain(
            conn,
            "SELECT model, sum(cost_usd) FROM usage_records "
            "WHERE provider = 'p1' AND timestamp >= 100 AND timestamp <= 200 "
            "GROUP BY model",
        )
        assert "ix_usage_records_provider_ts" in provider_plan

        api_key_plan = await _explain(
            conn,
            "SELECT id, timestamp FROM request_logs "
            "WHERE log_type = 'endpoint' AND api_key_name = 'k' AND timestamp >= 100 "
            "ORDER BY timestamp DESC LIMIT 20",
        )
        assert "ix_request_logs_type_api_key_ts" in api_key_plan

        audit_plan = await _explain(
            conn,
            "SELECT * FROM request_logs "
            "WHERE log_type = 'audit' AND sequence_number IS NOT NULL "
            "ORDER BY sequence_number LIMIT 500",
        )
        assert "ix_request_logs_audit_seq" in audit_plan
        assert "TEMP B-TREE" not in audit_plan

        orphan_plan = await _explain(
            conn,
            "SELECT batch_files.id FROM batch_files "
            "WHERE batch_files.created_at < 100 "
            "AND NOT (EXISTS (SELECT batch_jobs.id FROM batch_jobs "
            "  WHERE batch_jobs.input_file_id = batch_files.id)) "
            "AND NOT (EXISTS (SELECT batch_jobs.id FROM batch_jobs "
            "  WHERE batch_jobs.output_file_id = batch_files.id)) "
            "AND NOT (EXISTS (SELECT batch_jobs.id FROM batch_jobs "
            "  WHERE batch_jobs.error_file_id = batch_files.id)) "
            "LIMIT 2000",
        )
        assert "ix_batch_files_created_at" in orphan_plan
        assert "ix_batch_jobs_input_file_id" in orphan_plan
        assert "ix_batch_jobs_output_file_id" in orphan_plan
        assert "ix_batch_jobs_error_file_id" in orphan_plan
        assert "SCAN batch_jobs" not in orphan_plan

        feedback_plan = await _explain(
            conn,
            "SELECT request_id, signal FROM feedback_records "
            "WHERE created_at >= 100 ORDER BY created_at, request_id LIMIT 5000",
        )
        assert "ix_feedback_records_created_at" in feedback_plan

        batch_jobs_plan = await _explain(
            conn,
            "SELECT id FROM batch_jobs WHERE created_at < 100",
        )
        assert "ix_batch_jobs_created_at" in batch_jobs_plan
