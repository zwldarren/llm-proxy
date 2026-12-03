"""Tests for batch model endpoints (import, update, delete)."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from llm_proxy.api.routers.config.models import (
    batch_delete_models,
    batch_import_models,
    batch_update_models,
)
from llm_proxy.api.schemas.models import (
    ModelBatchDeleteRequest,
    ModelBatchImportItem,
    ModelBatchImportRequest,
    ModelBatchProviderOperation,
    ModelBatchUpdateRequest,
)
from llm_proxy.core.exceptions import NotFoundError, ValidationError
from llm_proxy.database.base import Base
from llm_proxy.database.repositories.config import ConfigRepository


@pytest_asyncio.fixture
async def db_session():
    """Provide a fresh in-memory SQLite async session with full schema."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as session:
        yield session

    await engine.dispose()


@pytest.fixture
def mock_request():
    return MagicMock()


class TestBatchImportModels:
    """Tests for POST /api/config/models/batch-import."""

    @pytest.mark.asyncio
    async def test_imports_new_models_and_skips_existing(self, db_session, mock_request):
        repo = ConfigRepository(db_session)
        await repo.create_provider(name="openai", type="openai", api_key="sk-test")
        await repo.create_model(
            name="gpt-4o",
            providers=[{"provider_name": "openai", "provider_model_name": "gpt-4o"}],
        )
        await db_session.commit()

        req = ModelBatchImportRequest(
            provider_name="openai",
            conflict_strategy="skip",
            default_priority=5,
            default_weight=1.5,
            models=[
                ModelBatchImportItem(name="gpt-4o", provider_model_name="gpt-4o"),
                ModelBatchImportItem(
                    name="gpt-4o-mini",
                    provider_model_name="gpt-4o-mini",
                    context_length=128000,
                    input_cost_per_1m=0.15,
                    output_cost_per_1m=0.6,
                    supports_images=True,
                ),
                # Duplicate in same request should be skipped cleanly
                ModelBatchImportItem(name="gpt-4o-mini", provider_model_name="gpt-4o-mini"),
            ],
        )

        with patch(
            "llm_proxy.api.routers.config.models.commit_and_reload", new=AsyncMock()
        ) as mock_reload:
            res = await batch_import_models(req, mock_request, db_session)

        assert res.created == ["gpt-4o-mini"]
        assert res.skipped == ["gpt-4o", "gpt-4o-mini"]
        assert res.attached == []
        assert res.failed == []
        mock_reload.assert_awaited_once()

        loaded = await repo.get_model_with_provider("gpt-4o-mini")
        assert loaded is not None
        assert loaded.context_length == 128000
        assert loaded.supports_images is True
        assert len(loaded.provider_mappings) == 1
        assert loaded.provider_mappings[0].priority == 5
        assert loaded.provider_mappings[0].weight == 1.5
        assert loaded.provider_mappings[0].input_cost_per_1m == 0.15

    @pytest.mark.asyncio
    async def test_attach_provider_merges_onto_existing_models(self, db_session, mock_request):
        repo = ConfigRepository(db_session)
        await repo.create_provider(name="openai", type="openai", api_key="sk-1")
        await repo.create_provider(name="openrouter", type="openrouter", api_key="sk-2")
        await repo.create_model(
            name="gpt-4o",
            providers=[
                {"provider_name": "openai", "provider_model_name": "gpt-4o", "priority": 10}
            ],
        )
        await db_session.commit()

        req = ModelBatchImportRequest(
            provider_name="openrouter",
            conflict_strategy="attach_provider",
            default_priority=2,
            models=[
                ModelBatchImportItem(name="gpt-4o", provider_model_name="openai/gpt-4o"),
                ModelBatchImportItem(name="claude-3.5", provider_model_name="anthropic/claude-3.5"),
            ],
        )

        with patch("llm_proxy.api.routers.config.models.commit_and_reload", new=AsyncMock()):
            res = await batch_import_models(req, mock_request, db_session)

        assert res.created == ["claude-3.5"]
        assert res.attached == ["gpt-4o"]
        assert res.skipped == []

        # Calling again should skip both since mappings already exist
        with patch(
            "llm_proxy.api.routers.config.models.commit_and_reload", new=AsyncMock()
        ) as mock_reload:
            res2 = await batch_import_models(req, mock_request, db_session)
        assert res2.created == []
        assert res2.attached == []
        assert res2.skipped == ["gpt-4o", "claude-3.5"]
        mock_reload.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_missing_provider_raises_not_found(self, db_session, mock_request):
        req = ModelBatchImportRequest(
            provider_name="nonexistent",
            models=[ModelBatchImportItem(name="m1", provider_model_name="m1")],
        )
        with pytest.raises(NotFoundError):
            await batch_import_models(req, mock_request, db_session)


class TestBatchUpdateModels:
    """Tests for POST /api/config/models/batch-update."""

    @pytest.mark.asyncio
    async def test_updates_fields_and_preserves_omitted(self, db_session, mock_request):
        repo = ConfigRepository(db_session)
        await repo.create_provider(name="openai", type="openai", api_key="sk-1")
        await repo.create_model(
            name="m1",
            providers=[{"provider_name": "openai", "provider_model_name": "m1"}],
            timeout=30.0,
            status="beta",
            supports_images=True,
        )
        await repo.create_model(
            name="m2",
            providers=[{"provider_name": "openai", "provider_model_name": "m2"}],
            timeout=60.0,
        )
        await db_session.commit()

        req = ModelBatchUpdateRequest(
            names=["m1", "m2", "missing"],
            auto_eligible=True,
            quality_tier="BALANCED",
            reasoning=True,
            status=None,  # explicitly passed -> clears status
        )

        with patch(
            "llm_proxy.api.routers.config.models.commit_and_reload", new=AsyncMock()
        ) as mock_reload:
            res = await batch_update_models(req, mock_request, db_session)

        assert res.updated == ["m1", "m2"]
        assert res.failed_count == 1
        assert res.failed[0].name == "missing"
        mock_reload.assert_awaited_once()

        m1 = await repo.get_model("m1")
        assert m1 is not None
        assert m1.auto_eligible is True
        assert m1.quality_tier == "BALANCED"
        assert m1.reasoning is True
        assert m1.status is None
        # Omitted fields remain untouched
        assert m1.timeout == 30.0
        assert m1.supports_images is True

    @pytest.mark.asyncio
    async def test_provider_operations_add_update_and_safe_remove(self, db_session, mock_request):
        repo = ConfigRepository(db_session)
        await repo.create_provider(name="p1", type="openai", api_key="sk-1")
        await repo.create_provider(name="p2", type="openai", api_key="sk-2")
        await repo.create_model(
            name="m1",
            providers=[{"provider_name": "p1", "provider_model_name": "m1", "priority": 1}],
        )
        await repo.create_model(
            name="m2",
            providers=[
                {"provider_name": "p1", "provider_model_name": "m2", "priority": 1},
                {"provider_name": "p2", "provider_model_name": "m2", "priority": 2},
            ],
        )
        await db_session.commit()

        # Add p2 to m1 (m2 already has p2 so skipped)
        add_req = ModelBatchUpdateRequest(
            names=["m1", "m2"],
            provider_operation=ModelBatchProviderOperation(
                action="add",
                provider_name="p2",
                provider_model_name_template="org/{name}",
                priority=5,
                weight=2.0,
            ),
        )
        with patch("llm_proxy.api.routers.config.models.commit_and_reload", new=AsyncMock()):
            add_res = await batch_update_models(add_req, mock_request, db_session)
        assert add_res.updated == ["m1"]
        assert add_res.skipped == ["m2"]

        m1 = await repo.get_model_with_provider("m1")
        assert m1 is not None
        p2_mapping = next(m for m in m1.provider_mappings if m.provider.name == "p2")
        assert p2_mapping.provider_model_name == "org/m1"
        assert p2_mapping.priority == 5
        assert p2_mapping.weight == 2.0

        # Update priority and weight of p2 on m1 and m2
        prio_req = ModelBatchUpdateRequest(
            names=["m1", "m2"],
            provider_operation=ModelBatchProviderOperation(
                action="update_priority",
                provider_name="p2",
                priority=9,
                weight=3.0,
            ),
        )
        with patch("llm_proxy.api.routers.config.models.commit_and_reload", new=AsyncMock()):
            prio_res = await batch_update_models(prio_req, mock_request, db_session)
        assert prio_res.updated == ["m1", "m2"]
        m1 = await repo.get_model_with_provider("m1")
        assert m1 is not None
        p2_mapping = next(m for m in m1.provider_mappings if m.provider.name == "p2")
        assert p2_mapping.priority == 9
        assert p2_mapping.weight == 3.0

        # Remove p2 from m1 and m2 succeeds (both also have p1)
        rm_p2_req = ModelBatchUpdateRequest(
            names=["m1", "m2"],
            provider_operation=ModelBatchProviderOperation(action="remove", provider_name="p2"),
        )
        with patch("llm_proxy.api.routers.config.models.commit_and_reload", new=AsyncMock()):
            rm_res = await batch_update_models(rm_p2_req, mock_request, db_session)
        assert rm_res.updated == ["m1", "m2"]

        # Now removing p1 (last remaining provider) must fail safely
        rm_p1_req = ModelBatchUpdateRequest(
            names=["m1"],
            provider_operation=ModelBatchProviderOperation(action="remove", provider_name="p1"),
        )
        with patch(
            "llm_proxy.api.routers.config.models.commit_and_reload", new=AsyncMock()
        ) as mock_reload:
            rm_fail = await batch_update_models(rm_p1_req, mock_request, db_session)
        assert rm_fail.updated == []
        assert rm_fail.failed_count == 1
        assert "only remaining" in rm_fail.failed[0].reason
        mock_reload.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_empty_update_raises_validation_error(self, db_session, mock_request):
        req = ModelBatchUpdateRequest(names=["m1"])
        with pytest.raises(ValidationError):
            await batch_update_models(req, mock_request, db_session)


class TestBatchDeleteModels:
    """Tests for POST /api/config/models/batch-delete."""

    @pytest.mark.asyncio
    async def test_deletes_existing_and_reports_missing(self, db_session, mock_request):
        repo = ConfigRepository(db_session)
        await repo.create_provider(name="openai", type="openai", api_key="sk-1")
        await repo.create_model(
            name="m1", providers=[{"provider_name": "openai", "provider_model_name": "m1"}]
        )
        await repo.create_model(
            name="m2", providers=[{"provider_name": "openai", "provider_model_name": "m2"}]
        )
        await db_session.commit()

        req = ModelBatchDeleteRequest(names=["m1", "m2", "ghost", "m1"])
        with patch(
            "llm_proxy.api.routers.config.models.commit_and_reload", new=AsyncMock()
        ) as mock_reload:
            res = await batch_delete_models(req, mock_request, db_session)

        assert res.deleted == ["m1", "m2"]
        assert res.not_found == ["ghost"]
        mock_reload.assert_awaited_once()
        assert await repo.get_all_models() == []
