"""Provider key ring persistence: migration columns, repository CRUD and config mapping."""

import pytest
from sqlalchemy import text


async def _init_temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr("llm_proxy.database.connection._db_initialized", False)
    monkeypatch.setattr("llm_proxy.database.connection._migrations_run", False)
    monkeypatch.setattr("llm_proxy.database.connection._engine", None)
    monkeypatch.setattr("llm_proxy.database.connection._async_session_factory", None)
    monkeypatch.setattr("llm_proxy.config.settings._settings", None)
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path}/keys.db")
    monkeypatch.setenv("JWT_SECRET", "test-jwt-secret-for-provider-keys-32chars")

    from llm_proxy.database.connection import get_engine, init_db

    await init_db()
    return get_engine()


@pytest.mark.asyncio
async def test_key_ring_table_and_attribution_columns_exist(tmp_path, monkeypatch):
    engine = await _init_temp_db(tmp_path, monkeypatch)
    async with engine.connect() as conn:
        key_columns = {
            row[1]
            for row in (await conn.execute(text("PRAGMA table_info(provider_api_keys)"))).fetchall()
        }
        log_columns = {
            row[1]
            for row in (await conn.execute(text("PRAGMA table_info(request_logs)"))).fetchall()
        }
        usage_columns = {
            row[1]
            for row in (await conn.execute(text("PRAGMA table_info(usage_records)"))).fetchall()
        }
        batch_columns = {
            row[1] for row in (await conn.execute(text("PRAGMA table_info(batch_jobs)"))).fetchall()
        }

    assert {"id", "provider_id", "label", "api_key", "weight", "enabled"} <= key_columns
    assert {"provider_key_id", "provider_key_label"} <= log_columns
    assert {"provider_key_id", "provider_key_label"} <= usage_columns
    assert {"provider_key_id", "provider_key_label"} <= batch_columns


@pytest.mark.asyncio
async def test_legacy_create_creates_one_key_row_and_mirrors_primary(tmp_path, monkeypatch):
    await _init_temp_db(tmp_path, monkeypatch)
    from llm_proxy.database.connection import get_async_session_context
    from llm_proxy.database.repositories.config_providers import ProviderRepository

    async with get_async_session_context() as session:
        repo = ProviderRepository(session)
        await repo.create_provider(name="p", type="openai", api_key="sk-legacy")
        await session.commit()
        provider = await repo.get_provider("p")
        assert provider is not None
        assert provider.api_key == "sk-legacy"
        assert len(provider.api_keys) == 1
        assert provider.api_keys[0].api_key == "sk-legacy"
        assert provider.api_keys[0].weight == 1.0
        assert provider.api_keys[0].enabled is True


@pytest.mark.asyncio
async def test_create_with_key_ring_and_full_list_update_semantics(tmp_path, monkeypatch):
    await _init_temp_db(tmp_path, monkeypatch)
    from llm_proxy.database.connection import get_async_session_context
    from llm_proxy.database.repositories.config_providers import ProviderRepository

    async with get_async_session_context() as session:
        repo = ProviderRepository(session)
        await repo.create_provider(
            name="p",
            type="openai",
            api_key="",
            api_keys=[
                {"label": "primary", "api_key": "k1", "weight": 2, "enabled": True},
                {"label": "backup", "api_key": "k2", "weight": 1, "enabled": True},
            ],
        )
        await session.commit()
        loaded = await repo.get_provider("p")
        assert loaded is not None
        first_id = loaded.api_keys[0].id
        second_id = loaded.api_keys[1].id
        assert [k.api_key for k in loaded.api_keys] == ["k1", "k2"]
        assert loaded.api_key == "k1"

        # Rotate the first secret, keep the second without a secret, add a third.
        await repo.update_provider(
            "p",
            api_keys=[
                {
                    "id": first_id,
                    "label": "primary-renamed",
                    "api_key": "k1-new",
                    "weight": 3,
                    "enabled": True,
                },
                {"id": second_id, "label": "backup", "weight": 1, "enabled": False},
                {"label": "third", "api_key": "k3", "weight": 0.5, "enabled": True},
            ],
        )
        await session.commit()
        loaded = await repo.get_provider("p")
        assert loaded is not None
        assert [k.id for k in loaded.api_keys[:2]] == [first_id, second_id]
        assert loaded.api_keys[0].api_key == "k1-new"
        assert loaded.api_keys[0].label == "primary-renamed"
        assert loaded.api_keys[0].weight == 3.0
        assert loaded.api_keys[1].api_key == "k2"
        assert loaded.api_keys[1].enabled is False
        assert loaded.api_keys[2].label == "third"
        assert loaded.api_keys[2].api_key == "k3"
        assert loaded.api_keys[2].weight == 0.5
        assert loaded.api_key == "k1-new"

        # Empty list clears the ring and the legacy mirror.
        await repo.update_provider("p", api_keys=[])
        await session.commit()
        loaded = await repo.get_provider("p")
        assert loaded is not None
        assert loaded.api_keys == []
        assert loaded.api_key == ""


@pytest.mark.asyncio
async def test_legacy_api_key_update_rotates_first_ring_key(tmp_path, monkeypatch):
    await _init_temp_db(tmp_path, monkeypatch)
    from llm_proxy.database.connection import get_async_session_context
    from llm_proxy.database.repositories.config_providers import ProviderRepository

    async with get_async_session_context() as session:
        repo = ProviderRepository(session)
        await repo.create_provider(
            name="p",
            type="openai",
            api_key="",
            api_keys=[{"api_key": "k1"}, {"api_key": "k2"}],
        )
        await session.commit()
        await repo.update_provider("p", api_key="k1-rotated")
        await session.commit()
        loaded = await repo.get_provider("p")
        assert loaded is not None
        assert [k.api_key for k in loaded.api_keys] == ["k1-rotated", "k2"]
        assert loaded.api_key == "k1-rotated"


@pytest.mark.asyncio
async def test_repository_rejects_new_key_entries_without_a_secret(tmp_path, monkeypatch):
    await _init_temp_db(tmp_path, monkeypatch)
    from llm_proxy.core.exceptions import ValidationError
    from llm_proxy.database.connection import get_async_session_context
    from llm_proxy.database.repositories.config_providers import ProviderRepository

    async with get_async_session_context() as session:
        repo = ProviderRepository(session)
        with pytest.raises(ValidationError, match="require api_key"):
            await repo.create_provider(
                name="p",
                type="openai",
                api_key="",
                api_keys=[{"label": "missing-secret"}],
            )
        await repo.create_provider(
            name="p", type="openai", api_key="", api_keys=[{"api_key": "k1"}]
        )
        await session.commit()
        with pytest.raises(ValidationError, match="require api_key"):
            await repo.update_provider("p", api_keys=[{"label": "new-without-secret"}])


@pytest.mark.asyncio
async def test_config_manager_loads_key_ring_into_provider_config(tmp_path, monkeypatch):
    await _init_temp_db(tmp_path, monkeypatch)
    from llm_proxy.config.manager import DatabaseConfigManager
    from llm_proxy.core.provider_keys import key_slots_from_provider
    from llm_proxy.database.connection import get_async_session_context
    from llm_proxy.database.repositories.config_providers import ProviderRepository

    async with get_async_session_context() as session:
        repo = ProviderRepository(session)
        await repo.create_provider(
            name="p",
            type="openai",
            api_key="",
            api_keys=[
                {"label": "a", "api_key": "k1", "weight": 2},
                {"label": "b", "api_key": "k2", "weight": 1, "enabled": False},
            ],
        )
        await session.commit()

    config = await DatabaseConfigManager().load()
    provider_config = config.provider_configs["p"]
    assert [k.label for k in provider_config.api_keys] == ["a", "b"]
    assert [k.api_key.get_secret_value() for k in provider_config.api_keys] == ["k1", "k2"]
    slots = key_slots_from_provider(provider_config)
    assert [(slot.id, slot.api_key) for slot in slots] == [(provider_config.api_keys[0].id, "k1")]


@pytest.mark.asyncio
async def test_key_rows_are_encrypted_at_rest_and_decrypted_on_read(tmp_path, monkeypatch):
    await _init_temp_db(tmp_path, monkeypatch)
    from sqlalchemy import select

    from llm_proxy.database.connection import get_async_session_context
    from llm_proxy.database.repositories.config_providers import ProviderRepository
    from llm_proxy.database.tables import ProviderApiKeyRecord
    from llm_proxy.security.encryption import init_encryption

    init_encryption("k" * 32)
    try:
        async with get_async_session_context() as session:
            repo = ProviderRepository(session)
            await repo.create_provider(
                name="p",
                type="openai",
                api_key="",
                api_keys=[{"label": "a", "api_key": "sk-secret-one"}],
            )
            await session.commit()

        async with get_async_session_context() as session:
            stored = (await session.execute(select(ProviderApiKeyRecord.api_key))).scalar_one()
            assert stored.startswith("enc:")

        async with get_async_session_context() as session:
            repo = ProviderRepository(session)
            loaded = await repo.get_provider("p", decrypt=True)
            assert loaded is not None
            assert loaded.api_keys[0].api_key == "sk-secret-one"
    finally:
        init_encryption(None)
