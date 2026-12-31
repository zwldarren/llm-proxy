import asyncio
import os
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from llm_proxy.config.settings import get_settings
from llm_proxy.database.db_config import get_db_url, is_sqlite
from llm_proxy.observability.logger import get_logger

logger = get_logger(__name__)

_engine = None
_async_session_factory = None
_writer_engine = None
_writer_session_factory = None
_db_initialized = False
_migrations_run = False

#: Total PostgreSQL connections the automatic pool sizing allocates across all
#: worker processes (pool + overflow). Kept under PostgreSQL's default
#: ``max_connections=100`` with headroom for the launcher, migrations and
#: administrative connections.
_DB_CONNECTION_BUDGET = 80


def _get_worker_count() -> int:
    """Number of uvicorn worker processes sharing this database.

    Propagated via the ``LLM_PROXY_WORKER_COUNT`` env var by ``__main__``;
    defaults to 1 for direct ``uvicorn`` launches and tests, never below 1.
    """
    try:
        return max(1, int(os.environ.get("LLM_PROXY_WORKER_COUNT", "1")))
    except ValueError:
        return 1


def _calculate_writer_pool_size() -> int:
    """Per-worker connection count reserved for the background writers.

    Log and usage writers have their own engine so a full batch cannot starve
    request-path reads; theirs is part of the same global budget, and the
    request pool gets what is left.
    """
    budget_per_worker = _DB_CONNECTION_BUDGET // (2 * _get_worker_count())
    return max(1, min(3, budget_per_worker // 2))


def _calculate_pool_size() -> int:
    """Per-worker request-pool size: the smaller of two bounds.

    ``(cpu*2 + 1) / workers`` scales with the machine, but every worker builds
    its own pool so the total grows with CPU count; the budget bound
    (``_DB_CONNECTION_BUDGET / (2 * workers)`` minus the writer pool, overflow
    doubles each pool) caps the total under PostgreSQL's ``max_connections``.
    """
    try:
        cpu_count = os.cpu_count() or 4
    except Exception:
        logger.debug("Failed to get CPU count, defaulting to 4", exc_info=True)
        cpu_count = 4
    workers = _get_worker_count()
    cpu_pool = max(3, (cpu_count * 2 + 1) // workers)
    budget_pool = max(1, _DB_CONNECTION_BUDGET // (2 * workers) - _calculate_writer_pool_size())
    return min(cpu_pool, budget_pool)


def _build_engine_kwargs(
    *, pool_size: int | None = None, max_overflow: int | None = None
) -> dict[str, Any]:
    """Engine options shared by the request and background-writer engines."""
    engine_kwargs: dict[str, Any] = {"echo": False, "future": True}
    if is_sqlite():
        return engine_kwargs

    settings = get_settings().db
    calculated = _calculate_pool_size()
    resolved_pool = (
        pool_size
        if pool_size is not None
        else (settings.pool_size if settings.pool_size is not None else calculated)
    )
    resolved_overflow = (
        max_overflow
        if max_overflow is not None
        else (settings.max_overflow if settings.max_overflow is not None else resolved_pool)
    )
    engine_kwargs.update(
        pool_size=resolved_pool,
        max_overflow=resolved_overflow,
        pool_pre_ping=True,
        pool_recycle=settings.pool_recycle_seconds,
        pool_timeout=settings.pool_timeout_seconds,
    )
    return engine_kwargs


def get_engine():
    """Get or create the async engine used by request-path sessions."""
    global _engine
    if _engine is None:
        engine_kwargs = _build_engine_kwargs()
        if not is_sqlite():
            logger.info(
                "Database connection pool configured: "
                f"pool_size={engine_kwargs['pool_size']}, "
                f"max_overflow={engine_kwargs['max_overflow']}, "
                f"pool_recycle={engine_kwargs['pool_recycle']}s, "
                f"pool_timeout={engine_kwargs['pool_timeout']}s "
                f"(workers={_get_worker_count()})"
            )

        _engine = create_async_engine(get_db_url(), **engine_kwargs)
        if is_sqlite():
            from sqlalchemy import event

            @event.listens_for(_engine.sync_engine, "connect")
            def set_sqlite_pragma(dbapi_connection, _connection_record):
                cursor = dbapi_connection.cursor()
                # Must precede ``journal_mode``: once WAL has initialized the
                # file, SQLite refuses the change without a full VACUUM. Only
                # applies to a file created with it; an existing database
                # keeps its mode and needs a one-time VACUUM.
                cursor.execute("PRAGMA auto_vacuum=INCREMENTAL")
                cursor.execute("PRAGMA journal_mode=WAL")
                cursor.execute("PRAGMA synchronous=NORMAL")
                cursor.execute("PRAGMA foreign_keys=ON")
                # Default SQLite cache is 2 MiB; 32 MiB keeps B-tree interior
                # nodes and covering indexes resident on multi-GB log stores.
                cursor.execute("PRAGMA cache_size=-32000")
                cursor.execute("PRAGMA temp_store=MEMORY")
                cursor.close()

    return _engine


def get_writer_engine():
    """Engine for the background log/usage writers.

    Writers batch rows asynchronously but each batch still holds a pool
    connection while SQLAlchemy builds and sends the INSERT; sharing the
    request pool let a busy writer starve request-path reads. SQLite keeps one
    engine (its connection is a single file handle anyway).
    """
    global _writer_engine
    if is_sqlite():
        return get_engine()
    if _writer_engine is None:
        pool_size = _calculate_writer_pool_size()
        _writer_engine = create_async_engine(
            get_db_url(), **_build_engine_kwargs(pool_size=pool_size, max_overflow=pool_size)
        )
    return _writer_engine


def get_session_factory():
    global _async_session_factory
    if _async_session_factory is None:
        _async_session_factory = async_sessionmaker(
            get_engine(),
            class_=AsyncSession,
            expire_on_commit=False,
        )
    return _async_session_factory


def get_writer_session_factory():
    global _writer_session_factory
    if _writer_session_factory is None:
        _writer_session_factory = async_sessionmaker(
            get_writer_engine(),
            class_=AsyncSession,
            expire_on_commit=False,
        )
    return _writer_session_factory


async def _session_generator(
    factory_getter: Any = get_session_factory,
) -> AsyncIterator[AsyncSession]:
    factory = factory_getter()
    session = factory()
    try:
        yield session
        await session.commit()
    except BaseException:
        with suppress(Exception, asyncio.CancelledError):
            await asyncio.shield(session.rollback())
        raise
    finally:
        with suppress(Exception, asyncio.CancelledError):
            await asyncio.shield(session.close())


async def get_async_session() -> AsyncIterator[AsyncSession]:
    """Async session for FastAPI ``Depends()``: commits on success, rolls back
    on exception. For code outside the request lifecycle use
    ``get_async_session_context()``.
    """
    async for session in _session_generator():
        yield session


@asynccontextmanager
async def get_writer_session_context() -> AsyncGenerator[AsyncSession]:
    """Background-writer session context, same commit/rollback/close semantics
    as the request-path context.
    """
    async for session in _session_generator(get_writer_session_factory):
        yield session


@asynccontextmanager
async def get_async_session_context() -> AsyncGenerator[AsyncSession]:
    """Session context manager for code outside FastAPI's dependency injection.

    Must be used with ``async with`` or connections leak and the pool can
    exhaust. Prefer ``get_async_session()`` with ``Depends()`` in route
    handlers.
    """
    async for session in _session_generator():
        yield session


#: Pages (4 KiB each ⇒ ~200 MiB) reclaimed per retention sweep. Bounded so the
#: vacuum cannot hold the write lock for an unbounded time on a large store;
#: whatever is left is reclaimed by the next sweep.
_SQLITE_RECLAIM_PAGES = 50_000


async def reclaim_sqlite_space(session: AsyncSession) -> None:
    """Hand pages freed by a retention sweep back to the filesystem (SQLite only).

    ``DELETE`` alone never shrinks a SQLite file: the pages stay on the
    freelist until WAL checkpointing and a bounded ``incremental_vacuum``
    (a no-op unless the file was created with ``auto_vacuum=INCREMENTAL``)
    release them. PostgreSQL's autovacuum needs none of this.
    """
    if not is_sqlite():
        return

    await session.execute(text(f"PRAGMA incremental_vacuum({_SQLITE_RECLAIM_PAGES})"))
    await session.execute(text("PRAGMA wal_checkpoint(TRUNCATE)"))
    await session.commit()


def run_migrations(database_url: str | None = None) -> None:
    """Run Alembic migrations synchronously, via ``asyncio.to_thread()``.

    Alembic's ``env.py`` uses ``asyncio.run()`` internally, which is safe here
    because the thread has no running event loop. ``database_url`` targets one
    explicit database instead of the process-wide configured URL.
    """
    from pathlib import Path

    from alembic import command
    from alembic.config import Config

    possible_paths = [
        Path.cwd() / "alembic.ini",
        Path(__file__).parent.parent.parent.parent / "alembic.ini",
    ]

    alembic_ini = None
    for path in possible_paths:
        if path.exists():
            alembic_ini = path.resolve()
            break

    if alembic_ini is None:
        raise FileNotFoundError(
            "Could not find alembic.ini. Database migrations are required for schema management."
        )

    config = Config(str(alembic_ini))
    # ``alembic.ini`` stores ``script_location`` relative to the repository root;
    # resolve it against the config file so the CLI works from another directory.
    script_location = config.get_main_option("script_location")
    if script_location and not Path(script_location).is_absolute():
        config.set_main_option(
            "script_location", str((alembic_ini.parent / script_location).resolve())
        )
    if database_url is not None:
        config.attributes["database_url"] = database_url
    logger.info("Running database migrations...")
    command.upgrade(config, "head")
    logger.info("Database migrations completed successfully")


def _migrations_done_by_launcher() -> bool:
    """True when the launching process already migrated the schema.

    ``__main__`` runs migrations before ``uvicorn.run()``; uvicorn spawns
    workers as fresh interpreters (not forks), so without this flag every
    worker would re-run Alembic concurrently.
    """
    return os.environ.get("LLM_PROXY_MIGRATIONS_DONE") == "1"


async def init_db() -> None:
    """Run Alembic migrations; the schema has a single source of truth.

    There is no ``create_all`` fallback: migration failure fails startup
    loudly so the problem can be diagnosed.
    """
    global _db_initialized, _migrations_run
    if _db_initialized:
        return

    import asyncio

    if not _migrations_run:
        if _migrations_done_by_launcher():
            # Spawned worker of a launcher that already migrated: connect only.
            _migrations_run = True
        else:
            await asyncio.to_thread(run_migrations)
            _migrations_run = True

    _db_initialized = True

    if is_sqlite():
        _restrict_sqlite_permissions()


def _restrict_sqlite_permissions() -> None:
    """Best-effort ``0600`` on the SQLite file (secrets live in this database)."""
    try:
        from sqlalchemy.engine import make_url

        database = make_url(get_db_url()).database
        if not database or database == ":memory:":
            return
        path = Path(database)
        if path.exists():
            path.chmod(0o600)
    except Exception as e:  # noqa: BLE001 - permissions are defence in depth
        logger.debug(f"Could not restrict SQLite file permissions: {e}")


async def close_db() -> None:
    global _engine, _async_session_factory, _writer_engine, _writer_session_factory, _db_initialized
    if _engine is not None:
        await _engine.dispose()
        _engine = None
        _async_session_factory = None
        _db_initialized = False
    if _writer_engine is not None:
        await _writer_engine.dispose()
        _writer_engine = None
        _writer_session_factory = None
