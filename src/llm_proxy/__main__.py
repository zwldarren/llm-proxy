"""CLI entry point for the LLM Proxy server."""

import argparse
import asyncio
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from dotenv import load_dotenv
lazy import uvicorn

from llm_proxy.observability.logger import get_logger
lazy from llm_proxy.cli.workers import resolve_workers
lazy from llm_proxy.config import DatabaseConfigManager
lazy from llm_proxy.config.settings import get_settings
lazy from llm_proxy.database import close_db, init_db

load_dotenv()

FRONTEND_DIR = Path(__file__).parent.parent.parent / "frontend"
LOGGER = get_logger(__name__)

# Bind address defaults; overridable via --host/--port.
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8080


def ensure_frontend_deps() -> bool:
    if not FRONTEND_DIR.exists():
        LOGGER.warning("Frontend directory not found")
        return False

    if not shutil.which("bun"):
        LOGGER.error(
            "Failed to setup frontend: 'bun' executable not found in PATH. "
            "Please install bun from https://bun.sh/"
        )
        return False

    try:
        if not (FRONTEND_DIR / "node_modules").exists():
            LOGGER.info("Installing frontend dependencies")
            subprocess.run(["bun", "install"], cwd=FRONTEND_DIR, check=True)
        return True
    except subprocess.CalledProcessError as e:
        LOGGER.error("Failed to install frontend dependencies", extra={"error": str(e)})
        return False


def _proxy_header_kwargs() -> dict:
    """Trust X-Forwarded-* headers from the configured trusted proxies.

    Keeps uvicorn's access log client IP consistent with get_client_ip(): behind a
    reverse proxy the raw peer is the proxy, not the client.
    """
    return {
        "proxy_headers": True,
        "forwarded_allow_ips": get_settings().security.trusted_proxies,
    }


def build_frontend() -> None:
    if not ensure_frontend_deps():
        sys.exit(1)

    try:
        LOGGER.info("Building frontend")
        subprocess.run(["bun", "run", "build"], cwd=FRONTEND_DIR, check=True)
    except subprocess.CalledProcessError as e:
        LOGGER.error("Failed to build frontend", extra={"error": str(e)})
        sys.exit(1)


async def main() -> None:
    parser = argparse.ArgumentParser(description="LLM Proxy Server")
    parser.add_argument(
        "--config",
        type=str,
        help="Database path for configuration (overrides default)",
    )
    parser.add_argument(
        "--host",
        type=str,
        help="Host to bind the server to (overrides config)",
    )
    parser.add_argument(
        "--port",
        type=int,
        help="Port to bind the server to (overrides config)",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        help="Log level (overrides config)",
    )
    parser.add_argument(
        "--log-file",
        type=str,
        help="Write logs to this file in addition to console",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help=(
            "Number of uvicorn worker processes "
            "(default: auto — CPU budget capped at 16, 1 for SQLite)"
        ),
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for development",
    )
    parser.add_argument(
        "--build-frontend",
        action="store_true",
        help="Build frontend before starting server",
    )
    args = parser.parse_args()

    if args.build_frontend:
        build_frontend()

    if args.config:
        os.environ["LLM_PROXY_DB_PATH"] = args.config

    await init_db()
    # The launching process owns the schema: uvicorn spawns workers as fresh
    # interpreters, so each would otherwise re-run Alembic. Propagate the
    # completion so spawned workers only connect (see database.init_db).
    os.environ["LLM_PROXY_MIGRATIONS_DONE"] = "1"

    from llm_proxy.config import ensure_secrets, get_encryption_key
    from llm_proxy.security.encryption import init_encryption

    await ensure_secrets()
    # The fail-fast load below decrypts provider API keys, before any worker's
    # lifespan reaches init_encryption(), so initialize the module here too.
    init_encryption(get_encryption_key())

    config_manager = DatabaseConfigManager()
    # Load once to fail fast on invalid database configuration before binding
    # the port.
    await config_manager.load()

    await close_db()

    host = args.host or DEFAULT_HOST
    port = args.port or DEFAULT_PORT
    # Single log-level channel: --log-level overrides LOG_LEVEL (config default INFO).
    log_level = args.log_level or get_settings().logging.level

    # LLM_PROXY_LOG_LEVEL is internal propagation, not a user-facing config
    # entry: it must be set before uvicorn.run() so that worker processes
    # (uvicorn --reload) inherit it, since they never go through main().
    os.environ["LLM_PROXY_LOG_LEVEL"] = log_level
    # Same for the worker count, so each worker can size its database pool
    # against the host total (see database/connection.py::_calculate_pool_size).
    workers = resolve_workers(args.workers, reload=args.reload)
    os.environ["LLM_PROXY_WORKER_COUNT"] = str(workers)
    from llm_proxy.observability.logger import get_logging_manager

    get_logging_manager().set_level(log_level)
    if workers > 1 and not (
        get_settings().redis.enabled and get_settings().redis.rate_limit_enabled
    ):
        # Per-worker windows/counters multiply with the worker count; Redis keeps
        # them exact across processes.
        LOGGER.warning(
            f"Running {workers} uvicorn workers without Redis rate limiting: "
            "rate limits, account lockout and circuit-breaker state are per worker. "
            "Enable REDIS_RATE_LIMIT_ENABLED or set UVICORN_WORKERS=1."
        )

    if args.log_file:
        # Also propagate via env var so uvicorn --reload workers pick it up.
        os.environ["LLM_PROXY_LOG_FILE"] = args.log_file
        get_logging_manager().enable_file_logging(args.log_file)

    timeout_keep_alive = get_settings().uvicorn.timeout_keepalive

    if args.reload:
        if args.workers is not None and args.workers > 1:
            print("Warning: --reload and --workers > 1 are incompatible, ignoring --workers")
        uvicorn.run(
            "llm_proxy.api:app",
            host=host,
            port=port,
            log_level=log_level.lower(),
            reload=True,
            # ``__main__.py`` sits in the package directory, so this is the same
            # tree the imported module's ``__file__`` reported.
            reload_dirs=[str(Path(__file__).parent)],
            timeout_keep_alive=timeout_keep_alive,
            **_proxy_header_kwargs(),
        )
    elif workers > 1:
        uvicorn.run(
            "llm_proxy.api:app",
            host=host,
            port=port,
            workers=workers,
            log_level=log_level.lower(),
            timeout_keep_alive=timeout_keep_alive,
            **_proxy_header_kwargs(),
        )
    else:
        server = uvicorn.Server(
            uvicorn.Config(
                "llm_proxy.api:app",
                host=host,
                port=port,
                log_level=log_level.lower(),
                reload=False,
                timeout_keep_alive=timeout_keep_alive,
                **_proxy_header_kwargs(),
            )
        )
        await server.serve()


def main_wrapper() -> None:
    """Sync wrapper to run the async main function.

    The loop factory is passed explicitly because the single-worker branch awaits
    ``Server.serve()`` inside our own ``asyncio.run()``, where uvicorn never
    installs it; without this, uvloop would be silently ignored.
    """
    asyncio.run(main(), loop_factory=_loop_factory())


def _loop_factory() -> Callable[[], asyncio.AbstractEventLoop] | None:
    """Prefer uvloop, falling back to the stdlib loop when it is unavailable."""
    try:
        import uvloop
    except ImportError:  # pragma: no cover - uvloop is a standard extra on POSIX
        return None
    return uvloop.new_event_loop


def main_wrapper_dev() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--port", type=int, default=9911)
    parser.add_argument("--host", type=str, default="localhost")
    args, extra_args = parser.parse_known_args()

    from llm_proxy.cli.dev_server import start_dev_servers

    start_dev_servers(
        backend_port=args.port,
        backend_host=args.host,
        extra_args=extra_args,
    )


if __name__ == "__main__":
    main_wrapper()
