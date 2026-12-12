"""The audio/video input flags reach the models table on an upgraded DB."""

import pytest
from sqlalchemy import text


@pytest.mark.asyncio
async def test_media_input_flag_columns_exist(tmp_path, monkeypatch):
    monkeypatch.setattr("llm_proxy.database.connection._db_initialized", False)
    monkeypatch.setattr("llm_proxy.database.connection._migrations_run", False)
    monkeypatch.setattr("llm_proxy.database.connection._engine", None)
    monkeypatch.setattr("llm_proxy.database.connection._async_session_factory", None)
    monkeypatch.setattr("llm_proxy.config.settings._settings", None)
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path}/media.db")

    from llm_proxy.database.connection import get_engine, init_db

    await init_db()
    engine = get_engine()
    async with engine.connect() as conn:
        columns = {
            row[1] for row in (await conn.execute(text("PRAGMA table_info(models)"))).fetchall()
        }

    assert {"supports_audio_input", "supports_video_input"} <= columns
