"""Tests for the SQLite to PostgreSQL migration command."""

from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch

import pytest
from sqlalchemy import JSON, Boolean, Column, DateTime, String, Text, func, select
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

import llm_proxy.database.tables as _tables  # noqa: F401  registers tables on Base.metadata
from llm_proxy.cli import migrate
from llm_proxy.cli.migrate import (
    MigrationError,
    MigrationReport,
    TableCopyResult,
    _adapt_value,
    _reset_postgres_sequences,
    _source_url,
    _target_url,
    migrate_database,
)
from llm_proxy.database.base import Base
from llm_proxy.database.connection import run_migrations


async def _seed_source(source_url: str) -> None:
    import asyncio

    await asyncio.to_thread(run_migrations, database_url=source_url)

    tables = Base.metadata.tables
    engine = create_async_engine(source_url, poolclass=NullPool)
    async with engine.begin() as conn:
        await conn.execute(
            tables["users"].insert(),
            {
                "username": "admin",
                "password_hash": "hash",
                "created_at": datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC),
            },
        )
        await conn.execute(
            tables["api_keys"].insert(),
            {
                "name": "client",
                "key_hash": "client-hash",
                "user_id": 1,
                "allowed_models": ["gpt-4o"],
            },
        )
        await conn.execute(
            tables["providers"].insert(),
            {
                "name": "openai-main",
                "type": "openai",
                "api_key": "encrypted-key",
                "custom_headers": {"X-Test": "yes"},
                "provider_metadata": {"region": "us"},
            },
        )
        await conn.execute(tables["models"].insert(), {"name": "gpt-4o"})
        await conn.execute(
            tables["model_providers"].insert(),
            {"model_id": 1, "provider_id": 1, "priority": 0, "weight": 1.0},
        )
        await conn.execute(
            tables["usage_records"].insert(),
            {
                "timestamp": 1767225600.0,
                "model": "gpt-4o",
                "user_id": 1,
                "api_key_name": "client",
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "cost_usd": 0.001,
            },
        )
        await conn.execute(
            tables["request_logs"].insert(),
            {
                "timestamp": 1767225600.5,
                "request_id": "req-1",
                "endpoint": "/v1/chat/completions",
                "log_type": "endpoint",
                "method": "POST",
                "status_code": 200,
                "request_headers": {"authorization": "Bearer **"},
                "request_body": {
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "hi"}],
                },
                "response_headers": {"content-type": "application/json"},
                "response_body": {"choices": []},
                "log_metadata": {"fallback": False},
            },
        )
        await conn.execute(
            tables["server_config"].insert(),
            {
                "key": "jwt_secret",
                "value": {"key": "secret-value", "version": 1},
                "description": "JWT secret",
            },
        )
        await conn.execute(
            tables["audit_sequence"].insert(),
            {
                "id": 1,
                "current_sequence": 5,
                "last_hash": "abc",
                "updated_at": 1767225600.0,
            },
        )
    await engine.dispose()


@pytest.mark.asyncio
async def test_migrate_database_copies_rows_and_preserves_json_types(tmp_path):
    source_url = f"sqlite+aiosqlite:///{tmp_path}/source.db"
    target_url = f"sqlite+aiosqlite:///{tmp_path}/target.db"
    await _seed_source(source_url)

    report = await migrate_database(source_url, target_url, batch_size=2)

    assert report.total_rows == 9
    table_names = {result.table: result.rows for result in report.tables}
    assert table_names["users"] == 1
    assert table_names["request_logs"] == 1
    assert table_names["server_config"] == 1

    engine = create_async_engine(target_url, poolclass=NullPool)
    try:
        async with engine.connect() as conn:
            tables = Base.metadata.tables
            user = (await conn.execute(select(tables["users"]))).one()
            assert user.username == "admin"
            assert user.created_at is not None

            api_key = (await conn.execute(select(tables["api_keys"]))).one()
            assert api_key.allowed_models == ["gpt-4o"]

            provider = (await conn.execute(select(tables["providers"]))).one()
            assert provider.custom_headers == {"X-Test": "yes"}
            assert provider.provider_metadata == {"region": "us"}

            log = (await conn.execute(select(tables["request_logs"]))).one()
            assert log.request_headers == {"authorization": "Bearer **"}
            assert log.request_body == {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "hi"}],
            }
            assert log.log_metadata == {"fallback": False}

            config = (await conn.execute(select(tables["server_config"]))).one()
            assert config.value == {"key": "secret-value", "version": 1}

            sequence = (await conn.execute(select(tables["audit_sequence"]))).one()
            assert sequence.current_sequence == 5
            assert sequence.last_hash == "abc"
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_migrate_database_rolls_back_target_rows_on_copy_error(tmp_path, monkeypatch):
    source_url = f"sqlite+aiosqlite:///{tmp_path}/source.db"
    target_url = f"sqlite+aiosqlite:///{tmp_path}/target.db"
    await _seed_source(source_url)

    real_copy = migrate._copy_table
    copies = 0

    async def copy_first_then_fail(
        source_conn, target_conn, source_table, target_table, *, batch_size
    ):
        nonlocal copies
        copies += 1
        if copies > 1:
            raise MigrationError(f"copy failed on {target_table.name}")
        return await real_copy(
            source_conn, target_conn, source_table, target_table, batch_size=batch_size
        )

    monkeypatch.setattr(migrate, "_copy_table", copy_first_then_fail)

    with pytest.raises(MigrationError, match="copy failed"):
        await migrate_database(source_url, target_url)

    engine = create_async_engine(target_url, poolclass=NullPool)
    try:
        async with engine.connect() as conn:
            for table in Base.metadata.tables.values():
                count = (await conn.execute(select(func.count()).select_from(table))).scalar_one()
                assert count == 0, f"{table.name} kept rows after rollback"
    finally:
        await engine.dispose()


class _FakeResult:
    def __init__(self, rows=(), scalar=None):
        self._rows = list(rows)
        self._scalar = scalar

    def all(self):
        return self._rows

    def scalar(self):
        return self._scalar


class _FakePreparer:
    @staticmethod
    def quote(identifier: str) -> str:
        return f'"{identifier}"'

    @staticmethod
    def quote_schema(schema: str) -> str:
        return f'"{schema}"'


class _FakeDialect:
    def __init__(self, name: str) -> None:
        self.name = name
        self.identifier_preparer = _FakePreparer()


class _FakePostgresConnection:
    def __init__(self, column_rows, max_values=None, dialect_name="postgresql"):
        self.dialect = _FakeDialect(dialect_name)
        self._column_rows = column_rows
        self._max_values = max_values or {}
        self.calls: list[tuple[str, object]] = []

    async def execute(self, statement, parameters=None):
        sql = str(statement)
        self.calls.append((sql, parameters))
        if "information_schema.columns" in sql:
            return _FakeResult(rows=self._column_rows)
        if sql.startswith("SELECT max("):
            for marker, value in self._max_values.items():
                if marker in sql:
                    return _FakeResult(scalar=value)
            return _FakeResult(scalar=None)
        return _FakeResult()


@pytest.mark.asyncio
async def test_reset_postgres_sequences_advances_copied_tables_only():
    column_rows = [
        ("public", "users", "id", "public.users_id_seq"),
        ("public", "api_keys", "id", "public.api_keys_id_seq"),
        ("public", "audit_sequence", "id", None),
        ("public", "request_logs", "id", "public.request_logs_id_seq"),
    ]
    conn = _FakePostgresConnection(
        column_rows,
        max_values={
            '"public"."users"': 41,
            '"public"."request_logs"': None,
        },
    )

    await _reset_postgres_sequences(conn, {"users", "audit_sequence", "request_logs"})

    selects = [sql for sql, _ in conn.calls if sql.startswith("SELECT max(")]
    assert selects == [
        'SELECT max("id") FROM "public"."users"',
        'SELECT max("id") FROM "public"."request_logs"',
    ]
    setvals = [parameters for sql, parameters in conn.calls if "setval(" in sql]
    assert setvals == [
        {"sequence": "public.users_id_seq", "value": 42},
        {"sequence": "public.request_logs_id_seq", "value": 1},
    ]


@pytest.mark.asyncio
async def test_reset_postgres_sequences_is_a_noop_on_other_dialects():
    conn = _FakePostgresConnection([], dialect_name="sqlite")

    await _reset_postgres_sequences(conn, {"users"})

    assert conn.calls == []


@pytest.mark.asyncio
async def test_migrate_database_refuses_non_empty_target(tmp_path):
    source_url = f"sqlite+aiosqlite:///{tmp_path}/source.db"
    target_url = f"sqlite+aiosqlite:///{tmp_path}/target.db"
    await _seed_source(source_url)
    await migrate_database(source_url, target_url)

    with pytest.raises(MigrationError, match="Target database is not empty"):
        await migrate_database(source_url, target_url)


@pytest.mark.asyncio
async def test_migrate_database_rejects_same_source_and_target(tmp_path):
    url = f"sqlite+aiosqlite:///{tmp_path}/same.db"
    with pytest.raises(MigrationError, match="must differ"):
        await migrate_database(url, url)


@pytest.mark.asyncio
async def test_migrate_database_rejects_missing_source_without_creating_databases(tmp_path):
    source_url = f"sqlite+aiosqlite:///{tmp_path}/missing.db"
    target_url = f"sqlite+aiosqlite:///{tmp_path}/target.db"
    with pytest.raises(MigrationError, match="not found"):
        await migrate_database(source_url, target_url)
    assert not (tmp_path / "missing.db").exists()
    assert not (tmp_path / "target.db").exists()


@pytest.mark.asyncio
async def test_migrate_database_upgrades_target_before_source(tmp_path, monkeypatch):
    source = tmp_path / "source.db"
    source.write_bytes(b"")
    source_url = f"sqlite+aiosqlite:///{source}"
    target_url = f"sqlite+aiosqlite:///{tmp_path}/target.db"
    calls: list[str] = []

    def fake_run_migrations(*, database_url):
        calls.append(database_url)
        if database_url == target_url:
            raise RuntimeError("target failed")

    monkeypatch.setattr(
        "llm_proxy.database.connection.run_migrations",
        fake_run_migrations,
    )
    with pytest.raises(RuntimeError, match="target failed"):
        await migrate_database(source_url, target_url)
    assert calls == [target_url]


@pytest.mark.asyncio
async def test_migrate_database_hides_statement_parameters(tmp_path, monkeypatch):
    source_url = f"sqlite+aiosqlite:///{tmp_path}/source.db"
    target_url = f"sqlite+aiosqlite:///{tmp_path}/target.db"
    await _seed_source(source_url)

    engine_kwargs: list[dict[str, object]] = []
    real_create_async_engine = migrate.create_async_engine

    def spy(*args, **kwargs):
        engine_kwargs.append(kwargs)
        return real_create_async_engine(*args, **kwargs)

    monkeypatch.setattr(migrate, "create_async_engine", spy)
    await migrate_database(source_url, target_url)
    assert len(engine_kwargs) == 2
    assert all(kwargs.get("hide_parameters") is True for kwargs in engine_kwargs)


def test_run_migrations_works_from_another_directory(tmp_path, monkeypatch):
    import sqlite3

    database_path = tmp_path / "from-elsewhere.db"
    monkeypatch.chdir(tmp_path)
    run_migrations(database_url=f"sqlite+aiosqlite:///{database_path}")

    with sqlite3.connect(database_path) as connection:
        tables = {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    assert "alembic_version" in tables
    assert "request_logs" in tables


def test_adapt_value_handles_legacy_text_json_and_naive_datetimes():
    source_text = Column("x", Text())
    target_json = Column("x", JSON())
    assert _adapt_value('{"a": 1}', source_text, target_json) == {"a": 1}
    assert _adapt_value(b"[1, 2]", source_text, target_json) == [1, 2]
    assert _adapt_value(None, source_text, target_json) is None

    source_string = Column("x", String())
    target_boolean = Column("x", Boolean())
    assert _adapt_value("true", source_string, target_boolean) is True
    assert _adapt_value("0", source_string, target_boolean) is False

    target_datetime = Column("x", DateTime(timezone=True))
    converted = _adapt_value("2026-01-02 03:04:05", source_string, target_datetime)
    assert converted.tzinfo is UTC


def test_source_and_target_url_validation(tmp_path, monkeypatch):
    missing = tmp_path / "missing.db"
    with pytest.raises(MigrationError, match="not found"):
        _source_url(str(missing))

    missing_url = tmp_path / "missing-url.db"
    with pytest.raises(MigrationError, match="not found"):
        _source_url(f"sqlite:///{missing_url.resolve().as_posix()}")
    with pytest.raises(MigrationError, match="existing SQLite"):
        _source_url("sqlite+aiosqlite:///:memory:")

    existing = tmp_path / "config.db"
    existing.write_bytes(b"")
    assert _source_url(str(existing)) == f"sqlite+aiosqlite:///{existing.resolve().as_posix()}"
    assert _source_url(f"sqlite:///{existing.resolve().as_posix()}").startswith(
        "sqlite+aiosqlite:///"
    )

    prefixed = tmp_path / "sqlite-data.db"
    prefixed.write_bytes(b"")
    monkeypatch.chdir(tmp_path)
    assert _source_url("sqlite-data.db") == (f"sqlite+aiosqlite:///{prefixed.resolve().as_posix()}")

    with pytest.raises(MigrationError, match="PostgreSQL URL"):
        _target_url("sqlite:///tmp/x.db")
    with pytest.raises(MigrationError, match="PostgreSQL URL"):
        _target_url("mysql://user@host/db")
    assert (
        _target_url("postgresql://user:pass@localhost:5432/llmproxy")
        == "postgresql+asyncpg://user:pass@localhost:5432/llmproxy"
    )
    assert (
        _target_url("postgres://user:pass@localhost:5432/llmproxy")
        == "postgresql+asyncpg://user:pass@localhost:5432/llmproxy"
    )


def test_main_prints_summary_without_password(monkeypatch, capsys):
    report = MigrationReport([TableCopyResult("users", 2), TableCopyResult("api_keys", 3)])
    monkeypatch.setattr(
        "sys.argv",
        ["llm-proxy-migrate", "--source", "/tmp/source.db", "--target", "postgresql://u:p@h/db"],
    )
    with (
        patch.object(migrate, "migrate_database", new=AsyncMock(return_value=report)),
        patch.object(migrate, "_source_url", return_value="sqlite+aiosqlite:////tmp/source.db"),
    ):
        migrate.main()
    out = capsys.readouterr().out
    assert "2 tables, 5 rows" in out
    assert "postgresql+asyncpg://u:***@h/db" in out
    assert "u:p@" not in out


def test_main_failure_prints_error_and_exits_1(monkeypatch, capsys):
    monkeypatch.setattr(
        "sys.argv",
        ["llm-proxy-migrate", "--source", "/tmp/source.db", "--target", "postgresql://u:p@h/db"],
    )
    with (
        patch.object(migrate, "_source_url", return_value="sqlite+aiosqlite:////tmp/source.db"),
        patch.object(
            migrate, "migrate_database", new=AsyncMock(side_effect=MigrationError("boom"))
        ),
        pytest.raises(SystemExit) as exc_info,
    ):
        migrate.main()
    assert exc_info.value.code == 1
    assert "Migration failed: boom" in capsys.readouterr().err
