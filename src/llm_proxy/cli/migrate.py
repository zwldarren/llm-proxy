"""Offline SQLite to PostgreSQL migration for LLM Proxy.

Run it while the proxy is stopped. The command upgrades both databases to the
current Alembic head, copies every application table in foreign-key order inside
one PostgreSQL transaction, resets serial sequences, and verifies row counts.
Target data is never overwritten: the PostgreSQL database must have no rows in
the application tables.
"""

import argparse
import asyncio
import json
import os
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# SQLAlchemy is the third-party SDK boundary; the CLI's own database stack is
# imported inside the functions that use it so `--help` does not load either.
lazy from sqlalchemy import JSON, Boolean, DateTime, MetaData, Table, func, select, text
lazy from sqlalchemy.engine import URL, make_url
lazy from sqlalchemy.exc import SQLAlchemyError
lazy from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, create_async_engine
lazy from sqlalchemy.pool import NullPool

#: Rows sent per executemany batch. Large JSON log rows make bigger batches
#: memory-hungry without much throughput gain.
DEFAULT_BATCH_SIZE = 1000

#: Print progress for long tables at least this often.
_PROGRESS_ROWS = 100_000


class MigrationError(Exception):
    """A migration precondition or data copy failed."""


@dataclass(frozen=True, slots=True)
class TableCopyResult:
    table: str
    rows: int


@dataclass(frozen=True, slots=True)
class MigrationReport:
    tables: list[TableCopyResult]

    @property
    def total_rows(self) -> int:
        return sum(result.rows for result in self.tables)


def _adapt_value(value: Any, source_column: Any, target_column: Any) -> Any:
    """Convert one value read through the source reflection to the target column shape."""
    if value is None:
        return None

    target_type = target_column.type
    source_type = source_column.type

    # A legacy SQLite table may store JSON as TEXT instead of the declared JSON
    # type; SQLAlchemy then hands us the raw text.
    if isinstance(target_type, JSON) and not isinstance(source_type, JSON):
        if isinstance(value, bytes | bytearray):
            value = value.decode("utf-8")
        if isinstance(value, str):
            return json.loads(value)

    if isinstance(target_type, Boolean) and not isinstance(value, bool):
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "t", "yes", "on"}
        return bool(value)

    if isinstance(target_type, DateTime):
        if isinstance(value, str):
            value = datetime.fromisoformat(value)
        if (
            isinstance(value, datetime)
            and getattr(target_type, "timezone", False)
            and value.tzinfo is None
        ):
            value = value.replace(tzinfo=UTC)

    return value


def _qualified_table(conn: AsyncConnection, schema: str, table: str) -> str:
    preparer = conn.dialect.identifier_preparer
    return f"{preparer.quote_schema(schema)}.{preparer.quote(table)}"


async def _reset_postgres_sequences(target_conn: AsyncConnection, copied_tables: set[str]) -> None:
    """Advance every copied table's serial/identity sequence past its max value."""
    if target_conn.dialect.name != "postgresql":
        return

    rows = (
        await target_conn.execute(
            text(
                """
                SELECT table_schema, table_name, column_name,
                       pg_get_serial_sequence(
                           format('%I.%I', table_schema, table_name), column_name
                       ) AS sequence_name
                FROM information_schema.columns
                WHERE table_schema = current_schema()
                  AND (is_identity = 'YES' OR column_default LIKE 'nextval(%')
                """
            )
        )
    ).all()

    preparer = target_conn.dialect.identifier_preparer
    for schema, table, column, sequence_name in rows:
        if table not in copied_tables or not sequence_name:
            continue
        qualified = _qualified_table(target_conn, schema, table)
        quoted_column = preparer.quote(column)
        max_value = (
            await target_conn.execute(text(f"SELECT max({quoted_column}) FROM {qualified}"))
        ).scalar()
        next_value = (int(max_value) if max_value is not None else 0) + 1
        await target_conn.execute(
            text("SELECT setval(CAST(CAST(:sequence AS text) AS regclass), :value, false)"),
            {"sequence": sequence_name, "value": next_value},
        )


async def _copy_table(
    source_conn: AsyncConnection,
    target_conn: AsyncConnection,
    source_table: Table,
    target_table: Table,
    *,
    batch_size: int,
) -> int:
    source_columns = {column.name: column for column in source_table.columns}
    target_columns = list(target_table.columns)

    result = await source_conn.stream(select(source_table))
    copied = 0
    next_progress = _PROGRESS_ROWS
    try:
        async for batch in result.partitions(batch_size):
            rows: list[dict[str, Any]] = []
            for row in batch:
                mapping = row._mapping
                converted: dict[str, Any] = {}
                for target_column in target_columns:
                    name = target_column.name
                    try:
                        converted[name] = _adapt_value(
                            mapping[name], source_columns[name], target_column
                        )
                    except (TypeError, ValueError) as exc:
                        raise MigrationError(
                            f"Could not convert column '{name}' in table '{target_table.name}': "
                            f"{exc}"
                        ) from exc
                rows.append(converted)

            await target_conn.execute(target_table.insert(), rows)
            copied += len(rows)
            if copied >= next_progress:
                print(f"  {target_table.name}: {copied} rows", flush=True)
                next_progress += _PROGRESS_ROWS
    finally:
        await result.close()

    return copied


async def migrate_database(
    source_url: str,
    target_url: str,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> MigrationReport:
    """Copy every LLM Proxy table from a source database into an empty target.

    Both schemas are upgraded to the current Alembic head first. Every row is
    copied inside one target transaction; an error rolls the data copy back and
    leaves the migrated target schema empty.
    """
    from llm_proxy.database.base import Base
    from llm_proxy.database.connection import run_migrations
    from llm_proxy.database.db_config import normalize_database_url

    if batch_size < 1:
        raise MigrationError("batch_size must be at least 1")

    source_url = normalize_database_url(source_url)
    target_url = normalize_database_url(target_url)
    if source_url == target_url:
        raise MigrationError("Source and target database URLs must differ")
    _validate_source_file(source_url)

    # Migrate the target first so a bad target URL or credentials fail before
    # the source SQLite schema is upgraded in place.
    await asyncio.to_thread(run_migrations, database_url=target_url)
    await asyncio.to_thread(run_migrations, database_url=source_url)

    source_engine: AsyncEngine = create_async_engine(
        source_url, poolclass=NullPool, hide_parameters=True
    )
    target_engine: AsyncEngine = create_async_engine(
        target_url, poolclass=NullPool, hide_parameters=True
    )
    try:
        async with source_engine.connect() as source_conn:
            source_meta = MetaData()
            await source_conn.run_sync(source_meta.reflect)

            async with target_engine.begin() as target_conn:
                target_meta = MetaData()
                await target_conn.run_sync(target_meta.reflect)

                expected = set(Base.metadata.tables)
                target_names = set(target_meta.tables)
                missing_target = sorted(expected - target_names)
                if missing_target:
                    raise MigrationError(
                        "Target schema is missing tables after migration: "
                        + ", ".join(missing_target)
                    )
                target_tables = [
                    table for table in target_meta.sorted_tables if table.name in expected
                ]

                non_empty: list[str] = []
                for table in target_tables:
                    first_column = next(iter(table.columns))
                    row = (await target_conn.execute(select(first_column).limit(1))).first()
                    if row is not None:
                        non_empty.append(table.name)
                if non_empty:
                    raise MigrationError(
                        "Target database is not empty (found rows in "
                        + ", ".join(non_empty)
                        + "). Point --target at a new empty PostgreSQL database."
                    )

                results: list[TableCopyResult] = []
                for target_table in target_tables:
                    source_table = source_meta.tables.get(target_table.name)
                    if source_table is None:
                        raise MigrationError(
                            f"Source schema is missing table '{target_table.name}' after migration"
                        )

                    source_column_names = set(source_table.columns.keys())
                    target_column_names = set(target_table.columns.keys())
                    if source_column_names != target_column_names:
                        missing = sorted(target_column_names - source_column_names)
                        extra = sorted(source_column_names - target_column_names)
                        details: list[str] = []
                        if missing:
                            details.append("missing " + ", ".join(missing))
                        if extra:
                            details.append("extra " + ", ".join(extra))
                        raise MigrationError(
                            f"Column mismatch on table '{target_table.name}' after migration "
                            f"({'; '.join(details)})"
                        )

                    print(f"Copying {target_table.name}...", flush=True)
                    copied = await _copy_table(
                        source_conn,
                        target_conn,
                        source_table,
                        target_table,
                        batch_size=batch_size,
                    )
                    print(f"  {target_table.name}: {copied} rows", flush=True)
                    results.append(TableCopyResult(target_table.name, copied))

                for table, result in zip(target_tables, results, strict=True):
                    target_count = (
                        await target_conn.execute(select(func.count()).select_from(table))
                    ).scalar_one()
                    if target_count != result.rows:
                        raise MigrationError(
                            f"Row count mismatch on '{table.name}': "
                            f"source {result.rows}, target {target_count}"
                        )

                await _reset_postgres_sequences(target_conn, expected)

                return MigrationReport(results)
    except SQLAlchemyError as exc:
        raise MigrationError(f"Database error: {exc}") from exc
    finally:
        await source_engine.dispose()
        await target_engine.dispose()


def _validate_source_file(source_url: str) -> None:
    """Reject a source URL that would silently create a brand-new empty SQLite file."""
    parsed = make_url(source_url)
    if parsed.get_backend_name() != "sqlite":
        raise MigrationError("Source must be a SQLite database")
    database = parsed.database
    if not database or database == ":memory:" or parsed.query.get("mode") == "memory":
        raise MigrationError("Source must be an existing SQLite database file")
    path = Path(database)
    if not path.is_file():
        raise MigrationError(f"Source SQLite database not found: {path.resolve()}")


def _path_source_url(raw: str) -> str:
    path = Path(raw).expanduser().resolve()
    if not path.is_file():
        raise MigrationError(f"Source SQLite database not found: {path}")
    # URL.create percent-encodes characters such as "?" that would otherwise be
    # parsed as a query string.
    return URL.create("sqlite+aiosqlite", database=str(path)).render_as_string(hide_password=False)


def _source_url(raw: str) -> str:
    value = raw.strip()
    if value.startswith("sqlite"):
        if value.startswith("sqlite+aiosqlite://"):
            url = value
        elif value.startswith("sqlite://"):
            url = value.replace("sqlite://", "sqlite+aiosqlite://", 1)
        elif "://" in value:
            raise MigrationError("Source must be a SQLite path or sqlite+aiosqlite:// URL")
        else:
            # A relative file name such as "sqlite-data.db" is a path, not a URL.
            return _path_source_url(value)
        _validate_source_file(url)
        return url

    return _path_source_url(value)


def _target_url(raw: str) -> str:
    from llm_proxy.database.db_config import normalize_database_url

    value = normalize_database_url(raw.strip())
    if not value.startswith("postgresql+asyncpg://"):
        raise MigrationError(
            "Target must be a PostgreSQL URL (postgresql:// or postgresql+asyncpg://)"
        )
    make_url(value)
    return value


def _default_source() -> str:
    from llm_proxy.database.db_config import DEFAULT_DB_PATH

    return os.environ.get("LLM_PROXY_DB_PATH") or str(DEFAULT_DB_PATH)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Migrate an LLM Proxy SQLite database to PostgreSQL. Stop the proxy first; "
            "the source and target schemas are upgraded before data is copied."
        )
    )
    parser.add_argument(
        "--source",
        default=None,
        help=(
            "SQLite database path or sqlite+aiosqlite:// URL "
            "(default: LLM_PROXY_DB_PATH or ~/.local/share/llm-proxy/config.db)"
        ),
    )
    parser.add_argument(
        "--target",
        required=True,
        help="PostgreSQL database URL (postgresql:// or postgresql+asyncpg://)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Rows inserted per batch (default: {DEFAULT_BATCH_SIZE})",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    try:
        source = args.source if args.source is not None else _default_source()
        source_url = _source_url(source)
        target_url = _target_url(args.target)
        report = asyncio.run(migrate_database(source_url, target_url, batch_size=args.batch_size))
    except (MigrationError, OSError, SQLAlchemyError, ValueError) as exc:
        print(f"Migration failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    display_target = make_url(target_url).render_as_string(hide_password=True)
    print(
        f"Migration completed: {len(report.tables)} tables, "
        f"{report.total_rows} rows -> {display_target}"
    )


if __name__ == "__main__":
    main()
