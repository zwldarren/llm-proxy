from typing import Any

from llm_proxy.database.repositories.base import BaseRepository
from llm_proxy.database.repositories.config_mcp import McpServerRepository
from llm_proxy.database.repositories.config_models import ModelRepository
from llm_proxy.database.repositories.config_providers import ProviderRepository
from llm_proxy.database.repositories.config_server import ServerConfigRepository
from llm_proxy.database.tables import (
    McpServerRecord,
    ModelRecord,
    ProviderRecord,
    ServerConfigRecord,
)


class ConfigRepository(BaseRepository):
    """Facade aggregating the specialized configuration repositories.

    For direct access, use the specialized repositories themselves.
    """

    def __init__(self, session) -> None:
        super().__init__(session)
        self._providers = ProviderRepository(session)
        self._models = ModelRepository(session)
        self._server_config = ServerConfigRepository(session)
        self._mcp_servers = McpServerRepository(session)

    @property
    def mcp_servers(self) -> McpServerRepository:
        """Exposed for callers that hand the sub-repository itself to a collaborator
        (``MCPProxyManager`` takes one to start/stop/restart server processes)
        rather than reaching for the private attribute.
        """
        return self._mcp_servers

    def _prepare_provider_data(self, **kwargs: Any) -> dict[str, Any]:
        """Moves parameter_overrides and endpoint_base_urls into provider_metadata."""
        return self._providers._prepare_provider_data(**kwargs)

    async def create_provider(
        self,
        name: str,
        type: str,
        api_key: str,
        **kwargs: Any,
    ) -> ProviderRecord:
        """The API key is encrypted before storage if encryption is enabled."""
        return await self._providers.create_provider(name, type, api_key, **kwargs)

    async def get_provider(self, name: str, decrypt: bool = True) -> ProviderRecord | None:
        return await self._providers.get_provider(name, decrypt=decrypt)

    async def get_provider_with_models(
        self, name: str, decrypt: bool = True
    ) -> ProviderRecord | None:
        """Provider with its models loaded via provider mappings."""
        return await self._providers.get_provider_with_models(name, decrypt=decrypt)

    async def get_all_providers(self, decrypt: bool = True) -> list[ProviderRecord]:
        return await self._providers.get_all_providers(decrypt=decrypt)

    async def update_provider(
        self,
        name: str,
        **kwargs: Any,
    ) -> ProviderRecord | None:
        """Encrypts ``api_key`` before storage when provided."""
        return await self._providers.update_provider(name, **kwargs)

    async def delete_provider(self, name: str) -> bool:
        return await self._providers.delete_provider(name)

    def _prepare_model_data(self, **kwargs: Any) -> dict[str, Any]:
        """Moves parameter_overrides into model_metadata."""
        return self._models._prepare_model_data(**kwargs)

    async def create_model(
        self,
        name: str,
        providers: list[dict[str, Any]],
        **kwargs: Any,
    ) -> ModelRecord | None:
        """``providers`` dicts carry: provider_name, priority (default 0),
        provider_model_name, input_cost_per_1m, output_cost_per_1m. Returns
        None when no valid provider is found.
        """
        return await self._models.create_model(name, providers, **kwargs)

    async def get_model(self, name: str) -> ModelRecord | None:
        return await self._models.get_model(name)

    async def get_model_with_provider(self, name: str) -> ModelRecord | None:
        return await self._models.get_model_with_provider(name)

    async def get_all_models(self) -> list[ModelRecord]:
        """Models with their provider mappings loaded."""
        return await self._models.get_all_models()

    async def update_model(
        self,
        name: str,
        providers: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> ModelRecord | None:
        """``providers`` (when given) replaces the existing mappings, same dict
        shape as :meth:`create_model`.
        """
        return await self._models.update_model(name, providers, **kwargs)

    async def delete_model(self, name: str) -> bool:
        return await self._models.delete_model(name)

    async def set_server_config(
        self,
        key: str,
        value: Any,
        description: str | None = None,
    ) -> ServerConfigRecord:
        return await self._server_config.set_server_config(key, value, description)

    async def get_server_config(self, key: str) -> ServerConfigRecord | None:
        return await self._server_config.get_server_config(key)

    async def get_all_server_config(self) -> list[ServerConfigRecord]:
        return await self._server_config.get_all_server_config()

    async def delete_server_config(self, key: str) -> bool:
        return await self._server_config.delete_server_config(key)

    async def get_tracing_config(self) -> dict[str, Any] | None:
        return await self._server_config.get_tracing_config()

    async def set_tracing_config(
        self, config: dict[str, Any], description: str | None = None
    ) -> ServerConfigRecord:
        return await self._server_config.set_tracing_config(config, description)

    async def get_web_search_config(self) -> dict[str, Any] | None:
        return await self._server_config.get_web_search_config()

    async def set_web_search_config(
        self, config: dict[str, Any], description: str | None = None
    ) -> ServerConfigRecord:
        return await self._server_config.set_web_search_config(config, description)

    async def create_mcp_server(
        self,
        name: str,
        type: str,
        command: str | None = None,
        args: list[str] | None = None,
        base_url: str | None = None,
        env: dict[str, str] | None = None,
        enabled: bool = True,
    ) -> McpServerRecord:
        return await self._mcp_servers.create_server(
            name, type, command, args, base_url, env, enabled
        )

    async def get_mcp_server(self, name: str) -> McpServerRecord | None:
        return await self._mcp_servers.get_server(name)

    async def get_all_mcp_servers(self, enabled_only: bool = False) -> list[McpServerRecord]:
        return await self._mcp_servers.get_all_servers(enabled_only)

    async def update_mcp_server(
        self,
        name: str,
        **kwargs: Any,
    ) -> McpServerRecord | None:
        return await self._mcp_servers.update_server(name, **kwargs)

    async def delete_mcp_server(self, name: str) -> bool:
        return await self._mcp_servers.delete_server(name)
