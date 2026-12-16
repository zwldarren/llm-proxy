"""Admin API for provider key rings: masking, reveal, cooldown and edit semantics."""

import random
from dataclasses import dataclass, field
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr

from llm_proxy.api.dependencies import (
    get_async_session,
    require_admin_role,
    require_authenticated,
)
from llm_proxy.api.middleware.exceptions import register_exception_handlers
from llm_proxy.api.routers.config.config import router as config_router
from llm_proxy.config.types.provider import ProviderApiKeyConfig, ProviderConfig
from llm_proxy.core.provider_keys import ProviderKeyRuntime, key_slots_from_provider
from llm_proxy.services import runtime_services


@dataclass
class MockKeyRow:
    id: int
    label: str | None
    api_key: str
    weight: float = 1.0
    enabled: bool = True


@dataclass
class MockProviderRecord:
    id: int = 1
    name: str = "p"
    type: str = "openai"
    api_key: str = "sk-k1-123456"
    base_url: str | None = None
    api_version: str | None = None
    timeout: float = 300.0
    rate_limit: int | None = None
    custom_headers: dict = field(default_factory=dict)
    provider_models: list = field(default_factory=list)
    enabled: bool = True
    priority: int = 0
    provider_metadata: dict = field(default_factory=dict)
    parameter_overrides: dict = field(default_factory=dict)
    endpoint_base_urls: dict = field(default_factory=dict)
    icon_url: str | None = None
    native_web_search: bool = False
    app_attribution: dict = field(default_factory=dict)
    model_provider_mappings: list = field(default_factory=list)
    oauth_status: None = None
    api_keys: list = field(
        default_factory=lambda: [
            MockKeyRow(id=7, label="primary", api_key="sk-k1-123456", weight=2.0, enabled=True),
            MockKeyRow(id=8, label="backup", api_key="sk-k2-abcdef", weight=1.0, enabled=False),
        ]
    )


def _setup_app(app: FastAPI, *, runtime: ProviderKeyRuntime | None = None):
    mock_config_manager = MagicMock()
    mock_config_manager.reload = AsyncMock()
    mock_config_manager.get_config = AsyncMock(return_value=MagicMock())
    runtime_services(app).install_config_manager(mock_config_manager)
    if runtime is not None:
        runtime_services(app).install_provider_keys(runtime)
    app.dependency_overrides[require_authenticated] = lambda: None
    app.dependency_overrides[require_admin_role] = lambda: None
    mock_session = AsyncMock()
    mock_session.commit = AsyncMock()
    app.dependency_overrides[get_async_session] = lambda: mock_session
    return app


@pytest.fixture
def runtime():
    return ProviderKeyRuntime(clock=lambda: 1000.0, rng=random.Random(1))


@pytest.fixture
def app(runtime):
    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(config_router)
    return _setup_app(app, runtime=runtime)


@pytest.fixture
def client(app):
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


def _repo(record=None, records=None):
    record = record or MockProviderRecord()
    repo = MagicMock()
    repo.get_provider = AsyncMock(return_value=record)
    repo.get_provider_with_models = AsyncMock(return_value=record)
    repo.get_all_providers = AsyncMock(return_value=records or [record])
    repo.create_provider = AsyncMock(return_value=record)
    repo.update_provider = AsyncMock(return_value=record)
    return repo


def test_list_and_detail_expose_masked_keys_and_cooldown(client, runtime):
    record = MockProviderRecord()
    provider_config = ProviderConfig(
        type="openai",
        api_keys=[
            ProviderApiKeyConfig(id=7, label="primary", api_key=SecretStr("sk-k1-123456")),
            ProviderApiKeyConfig(id=8, label="backup", api_key=SecretStr("sk-k2-abcdef")),
        ],
    )
    slots = key_slots_from_provider(provider_config)
    runtime.record_failure("p", slots[0], 401)

    with patch(
        "llm_proxy.api.routers.config.providers.get_config_repository",
        return_value=_repo(record),
    ):
        list_resp = client.get("/api/config/providers")
        detail_resp = client.get("/api/config/providers/p")

    assert list_resp.status_code == 200, list_resp.text
    assert detail_resp.status_code == 200, detail_resp.text
    assert "sk-k1-123456" not in list_resp.text
    data = detail_resp.json()
    assert [key["id"] for key in data["api_keys"]] == [7, 8]
    assert data["api_keys"][0]["masked_api_key"] == "sk-...3456"
    assert data["api_keys"][0]["weight"] == 2.0
    assert data["api_keys"][1]["enabled"] is False
    assert data["api_keys"][0]["cooldown"]["cooling"] is True
    assert data["api_keys"][1]["cooldown"] is None
    assert data["masked_api_key"] == "sk-...3456"


def test_create_rejects_both_api_key_and_api_keys(client):
    repo = _repo()
    with patch(
        "llm_proxy.api.routers.config.providers.get_config_repository",
        return_value=repo,
    ):
        resp = client.post(
            "/api/config/providers",
            json={
                "name": "p",
                "type": "openai",
                "api_key": "legacy",
                "api_keys": [{"label": "a", "api_key": "k1"}],
            },
        )
    assert resp.status_code == 422
    repo.create_provider.assert_not_called()


def test_create_rejects_new_key_without_secret(client):
    repo = _repo()
    with patch(
        "llm_proxy.api.routers.config.providers.get_config_repository",
        return_value=repo,
    ):
        resp = client.post(
            "/api/config/providers",
            json={
                "name": "p",
                "type": "openai",
                "api_keys": [{"label": "a"}],
            },
        )
    assert resp.status_code == 422
    repo.create_provider.assert_not_called()


def test_create_forwards_key_ring_payload(client):
    record = MockProviderRecord(api_keys=[MockKeyRow(id=9, label="a", api_key="k1")])
    repo = _repo(record)
    with patch(
        "llm_proxy.api.routers.config.providers.get_config_repository",
        return_value=repo,
    ):
        resp = client.post(
            "/api/config/providers",
            json={
                "name": "p",
                "type": "openai",
                "api_keys": [
                    {"label": "a", "api_key": "k1", "weight": 2, "enabled": True},
                    {"label": "b", "api_key": "k2", "enabled": False},
                ],
            },
        )
    assert resp.status_code in (200, 201), resp.text
    kwargs = repo.create_provider.call_args.kwargs
    assert kwargs["api_keys"][0]["label"] == "a"
    assert kwargs["api_keys"][0]["weight"] == 2.0
    assert kwargs["api_keys"][1]["enabled"] is False
    assert "api_key" not in resp.json()


def test_reveal_individual_key_is_audited(client):
    record = MockProviderRecord()
    repo = _repo(record)
    with (
        patch(
            "llm_proxy.api.routers.config.providers.get_config_repository",
            return_value=repo,
        ),
        patch("llm_proxy.api.routers.config.providers.record_key_reveal") as audit,
    ):
        resp = client.post("/api/config/providers/p/keys/8/reveal")
        missing = client.post("/api/config/providers/p/keys/99/reveal")
    assert resp.status_code == 200, resp.text
    assert resp.json() == {
        "name": "p",
        "api_key": "sk-k2-abcdef",
        "key_id": 8,
        "label": "backup",
    }
    audit.assert_called_once()
    assert missing.status_code == 404


def test_reset_key_cooldown_clears_runtime_state(client, runtime):
    provider_config = ProviderConfig(
        type="openai",
        api_keys=[ProviderApiKeyConfig(id=7, api_key=SecretStr("sk-k1-123456"))],
    )
    slot = key_slots_from_provider(provider_config)[0]
    runtime.record_failure("p", slot, 401)
    assert runtime.is_cooling("p", 7)

    resp = client.post("/api/config/providers/p/keys/7/reset")
    assert resp.status_code == 200, resp.text
    assert resp.json()["reset"] is True
    assert not runtime.is_cooling("p", 7)


def test_update_full_key_list_resets_cooldown_for_rotated_secret(client, runtime):
    record = MockProviderRecord()
    repo = _repo(record)
    provider_config = ProviderConfig(
        type="openai",
        api_keys=[ProviderApiKeyConfig(id=7, api_key=SecretStr("sk-k1-123456"))],
    )
    slot = key_slots_from_provider(provider_config)[0]
    runtime.record_failure("p", slot, 401)
    assert runtime.is_cooling("p", 7)

    with patch(
        "llm_proxy.api.routers.config.providers.get_config_repository",
        return_value=repo,
    ):
        resp = client.put(
            "/api/config/providers/p",
            json={
                "api_keys": [
                    {"id": 7, "label": "primary", "api_key": "rotated", "weight": 2},
                    {"id": 8, "label": "backup"},
                    {"label": "third", "api_key": "k3"},
                ]
            },
        )
    assert resp.status_code == 200, resp.text
    update_kwargs = repo.update_provider.call_args.kwargs
    assert [entry.get("id") for entry in update_kwargs["api_keys"]] == [7, 8, None]
    assert "api_key" not in update_kwargs
    assert not runtime.is_cooling("p", 7)


def test_update_rejects_both_api_key_and_api_keys(client):
    repo = _repo()
    with patch(
        "llm_proxy.api.routers.config.providers.get_config_repository",
        return_value=repo,
    ):
        resp = client.put(
            "/api/config/providers/p",
            json={"api_key": "legacy", "api_keys": [{"id": 7}]},
        )
    assert resp.status_code == 422
    repo.update_provider.assert_not_called()
