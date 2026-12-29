from typing import Any

from sqlalchemy.sql import select

from llm_proxy.database.repositories.base import BaseRepository
from llm_proxy.database.tables import ServerConfigRecord


class ServerConfigRepository(BaseRepository):
    async def set_server_config(
        self,
        key: str,
        value: Any,
        description: str | None = None,
    ) -> ServerConfigRecord:
        config = await self.get_server_config(key)
        if config:
            config.value = value
            config.description = description
        else:
            config = ServerConfigRecord(
                key=key,
                value=value,
                description=description,
            )
            self.session.add(config)

        await self.session.flush()
        await self.session.refresh(config)
        return config

    async def get_server_config(
        self, key: str, *, populate_existing: bool = False
    ) -> ServerConfigRecord | None:
        """Fetch one config row by key.

        ``populate_existing`` forces the read past the identity map, for callers
        that re-read a row another session may have rotated (token refresh locks).
        """
        stmt = select(ServerConfigRecord).where(ServerConfigRecord.key == key)
        if populate_existing:
            stmt = stmt.execution_options(populate_existing=True)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_all_server_config(self) -> list[ServerConfigRecord]:
        stmt = select(ServerConfigRecord).order_by(ServerConfigRecord.key)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def delete_server_config(self, key: str) -> bool:
        config = await self.get_server_config(key)
        if not config:
            return False

        await self.session.delete(config)
        return True

    async def get_tracing_config(self) -> dict[str, Any] | None:
        config = await self.get_server_config("tracing_config")
        return config.value if config else None

    async def set_tracing_config(
        self, config: dict[str, Any], description: str | None = None
    ) -> ServerConfigRecord:
        return await self.set_server_config(
            key="tracing_config",
            value=config,
            description=description or "Tracing configuration",
        )

    async def get_web_search_config(self) -> dict[str, Any] | None:
        config = await self.get_server_config("web_search_config")
        return config.value if config else None

    async def set_web_search_config(
        self, config: dict[str, Any], description: str | None = None
    ) -> ServerConfigRecord:
        return await self.set_server_config(
            key="web_search_config",
            value=config,
            description=description or "Web search tool configuration for non-Anthropic providers",
        )
