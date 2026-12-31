from pathlib import Path

import platformdirs
from pydantic import ValidationError

from llm_proxy.observability.logger import get_logger

logger = get_logger(__name__)

DEFAULT_DB_PATH = Path(platformdirs.user_data_dir("llm-proxy", ensure_exists=True)) / "config.db"


def normalize_database_url(database_url: str) -> str:
    """Rewrite bare PostgreSQL URL schemes to the asyncpg driver."""
    if database_url.startswith("postgresql://"):
        return database_url.replace("postgresql://", "postgresql+asyncpg://", 1)
    if database_url.startswith("postgres://"):
        return database_url.replace("postgres://", "postgresql+asyncpg://", 1)
    return database_url


def get_db_url() -> str:
    """Resolve the database URL.

    ``DATABASE_URL`` wins and is rewritten to ``postgresql+asyncpg://`` when it
    omits the async driver; otherwise SQLite at ``LLM_PROXY_DB_PATH`` or the
    platform data dir. Settings validation failure propagates to fail fast
    rather than silently falling back to SQLite.
    """
    from llm_proxy.config.settings import get_settings

    settings = get_settings().db

    database_url = settings.database_url
    if database_url:
        return normalize_database_url(database_url)

    db_path = settings.db_path or str(DEFAULT_DB_PATH)
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite+aiosqlite:///{db_path}"


def is_sqlite() -> bool:
    try:
        return get_db_url().startswith("sqlite")
    except ValidationError:
        # Fail fast rather than guessing the backend.
        raise
    except Exception:
        # Unknown failures count as non-SQLite.
        return False
