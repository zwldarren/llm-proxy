"""Redis caching layer for provider configurations and model mappings."""

import asyncio
from functools import cache
from typing import Any

import orjson

# Until first use these names are lazy proxies — not redis exception classes.
lazy from redis.exceptions import ConnectionError as RedisConnectionError
lazy from redis.exceptions import TimeoutError as RedisTimeoutError

from llm_proxy.config.types.model import ModelConfig
from llm_proxy.config.types.provider import ProviderConfig
from llm_proxy.config.types.redis import RedisCacheConfig
from llm_proxy.database.redis_client import RedisClient, get_redis_client_async
from llm_proxy.database.redis_utils import delete_keys_pipeline, scan_keys
from llm_proxy.observability.logger import get_logger

logger = get_logger(__name__)


@cache
def _connection_errors() -> tuple[type[BaseException], ...]:
    """The retryable error classes, with the redis ones resolved on first use."""
    return (
        ConnectionError,
        TimeoutError,
        RedisConnectionError,
        RedisTimeoutError,
        OSError,
    )


#: TTL for the shared configuration generation token. It is a change signal, not
#: data, so it only has to outlive the slowest worker refresh: a week keeps a stale
#: worker from missing changes.
_CONFIG_GENERATION_TTL = 7 * 24 * 3600


def _is_connection_error(exc: Exception) -> bool:
    if isinstance(exc, _connection_errors()):
        return True
    if exc.__cause__ is not None and isinstance(exc.__cause__, Exception):
        return _is_connection_error(exc.__cause__)
    return False


def _empty_cache_stats() -> dict[str, int]:
    return {
        "hits": 0,
        "misses": 0,
        "sets": 0,
        "deletes": 0,
        "errors": 0,
    }


class RedisCache:
    """Redis-based cache for provider configurations and model mappings.

    Entries carry the TTLs from :class:`RedisCacheConfig`, every operation feeds the
    hit/miss/set/delete/error counters, and one async client is cached for reuse.
    """

    def __init__(
        self,
        redis_client: RedisClient | None = None,
        config: RedisCacheConfig | None = None,
    ):
        self._redis_client = redis_client
        self.config = config or RedisCacheConfig()
        self._stats = _empty_cache_stats()

        self._cached_async_client = None
        self._client_lock = asyncio.Lock()

    async def _get_client(self) -> Any:
        if self._cached_async_client is not None:
            return self._cached_async_client

        async with self._client_lock:
            if self._cached_async_client is not None:
                return self._cached_async_client

            self._cached_async_client = await get_redis_client_async(self._redis_client)
            return self._cached_async_client

    async def _invalidate_cached_client(self) -> None:
        async with self._client_lock:
            self._cached_async_client = None

    def _get_key(self, key_type: str, key: str) -> str:
        return f"{self.config.prefix}{key_type}:{key}"

    async def get_provider_config(self, provider_name: str) -> ProviderConfig | None:
        try:
            redis_client = await self._get_client()
            key = self._get_key("provider", provider_name)
            data = await redis_client.get(key)

            if data is None:
                self._stats["misses"] += 1
                return None

            self._stats["hits"] += 1
            config_dict = orjson.loads(data)
            return ProviderConfig(**config_dict)

        except Exception as e:
            self._stats["errors"] += 1
            logger.warning(f"Failed to get provider config from cache: {e}")
            if _is_connection_error(e):
                await self._invalidate_cached_client()
            return None

    async def set_provider_config(
        self,
        provider_name: str,
        config: ProviderConfig,
        ttl: int | None = None,
    ) -> bool:
        """Cache provider configuration; ``ttl`` defaults to the configured one."""
        try:
            redis_client = await self._get_client()
            key = self._get_key("provider", provider_name)

            data = orjson.dumps(config.model_dump())

            cache_ttl = ttl or self.config.ttl_provider_config
            await redis_client.setex(key, cache_ttl, data)

            self._stats["sets"] += 1
            return True

        except Exception as e:
            self._stats["errors"] += 1
            logger.warning(f"Failed to cache provider config: {e}")
            if _is_connection_error(e):
                await self._invalidate_cached_client()
            return False

    async def invalidate_provider_config(self, provider_name: str) -> bool:

        try:
            redis_client = await self._get_client()
            key = self._get_key("provider", provider_name)
            result = await redis_client.delete(key)

            self._stats["deletes"] += 1
            return result > 0

        except Exception as e:
            self._stats["errors"] += 1
            logger.warning(f"Failed to invalidate provider config cache: {e}")
            if _is_connection_error(e):
                await self._invalidate_cached_client()
            return False

    async def get_model_config(self, model_name: str) -> ModelConfig | None:
        try:
            redis_client = await self._get_client()
            key = self._get_key("model", model_name)
            data = await redis_client.get(key)

            if data is None:
                self._stats["misses"] += 1
                return None

            self._stats["hits"] += 1
            config_dict = orjson.loads(data)
            return ModelConfig(**config_dict)

        except Exception as e:
            self._stats["errors"] += 1
            logger.warning(f"Failed to get model config from cache: {e}")
            if _is_connection_error(e):
                await self._invalidate_cached_client()
            return None

    async def set_model_config(
        self,
        model_name: str,
        config: ModelConfig,
        ttl: int | None = None,
    ) -> bool:
        """Cache model configuration; ``ttl`` defaults to the configured one."""
        try:
            redis_client = await self._get_client()
            key = self._get_key("model", model_name)

            data = orjson.dumps(config.model_dump())

            cache_ttl = ttl or self.config.ttl_model_mapping
            await redis_client.setex(key, cache_ttl, data)

            self._stats["sets"] += 1
            return True

        except Exception as e:
            self._stats["errors"] += 1
            logger.warning(f"Failed to cache model config: {e}")
            if _is_connection_error(e):
                await self._invalidate_cached_client()
            return False

    async def invalidate_model_config(self, model_name: str) -> bool:

        try:
            redis_client = await self._get_client()
            key = self._get_key("model", model_name)
            result = await redis_client.delete(key)

            self._stats["deletes"] += 1
            return result > 0

        except Exception as e:
            self._stats["errors"] += 1
            logger.warning(f"Failed to invalidate model config cache: {e}")
            if _is_connection_error(e):
                await self._invalidate_cached_client()
            return False

    async def get(self, key: str) -> Any | None:
        try:
            redis_client = await self._get_client()
            full_key = f"{self.config.prefix}{key}"
            data = await redis_client.get(full_key)

            if data is None:
                self._stats["misses"] += 1
                return None

            self._stats["hits"] += 1
            return orjson.loads(data)

        except Exception as e:
            self._stats["errors"] += 1
            logger.warning(f"Failed to get from cache: {e}")
            if _is_connection_error(e):
                await self._invalidate_cached_client()
            return None

    async def set(self, key: str, value: Any, ttl: int = 300) -> bool:
        try:
            redis_client = await self._get_client()
            full_key = f"{self.config.prefix}{key}"
            data = orjson.dumps(value)
            await redis_client.setex(full_key, ttl, data)

            self._stats["sets"] += 1
            return True

        except Exception as e:
            self._stats["errors"] += 1
            logger.warning(f"Failed to set cache: {e}")
            if _is_connection_error(e):
                await self._invalidate_cached_client()
            return False

    async def delete(self, key: str) -> bool:
        try:
            redis_client = await self._get_client()
            full_key = f"{self.config.prefix}{key}"
            result = await redis_client.delete(full_key)

            self._stats["deletes"] += 1
            return result > 0

        except Exception as e:
            self._stats["errors"] += 1
            logger.warning(f"Failed to delete from cache: {e}")
            if _is_connection_error(e):
                await self._invalidate_cached_client()
            return False

    async def invalidate_all(self) -> int:
        """Invalidate all cached entries; returns the number of keys deleted."""
        try:
            redis_client = await self._get_client()
            pattern = f"{self.config.prefix}*"

            all_keys = await scan_keys(redis_client, pattern, count=1000)
            deleted_count = 0
            if all_keys:
                deleted_count = await delete_keys_pipeline(redis_client, all_keys)

            self._stats["deletes"] += deleted_count
            logger.info(f"Invalidated {deleted_count} cache entries")
            return deleted_count

        except Exception as e:
            self._stats["errors"] += 1
            logger.warning(f"Failed to invalidate all cache entries: {e}")
            if _is_connection_error(e):
                await self._invalidate_cached_client()
            return 0

    async def get_config_generation(self) -> str | None:
        """Read the shared configuration generation token.

        The token changes whenever any worker mutates configuration; a worker compares
        it against its own in-memory generation to decide whether that snapshot is
        stale. ``None`` means the token is unset or the cache is unavailable.
        """
        try:
            redis_client = await self._get_client()
            token = await redis_client.get(self._get_key("config", "generation"))
            if isinstance(token, bytes):
                # The pooled client returns bytes (``decode_responses`` is silently
                # ignored when a pre-built connection pool is passed to
                # ``redis.Redis``); normalize before the caller's str comparison, or
                # every generation check reads as "unset" and peers never refresh.
                token = token.decode("utf-8")
            if not isinstance(token, str):
                self._stats["misses"] += 1
                return None
            self._stats["hits"] += 1
            return token

        except Exception as e:
            self._stats["errors"] += 1
            logger.warning(f"Failed to read config generation from cache: {e}")
            if _is_connection_error(e):
                await self._invalidate_cached_client()
            return None

    async def set_config_generation(self, token: str) -> bool:
        """Publish a new configuration generation token for peer workers.

        A random token rather than a counter, so ``invalidate_all`` expiring the key
        cannot make two consecutive changes collide on the same value.
        """
        try:
            redis_client = await self._get_client()
            key = self._get_key("config", "generation")
            await redis_client.setex(key, _CONFIG_GENERATION_TTL, token)

            self._stats["sets"] += 1
            return True

        except Exception as e:
            self._stats["errors"] += 1
            logger.warning(f"Failed to publish config generation to cache: {e}")
            if _is_connection_error(e):
                await self._invalidate_cached_client()
            return False


_redis_cache: RedisCache | None = None


async def get_redis_cache(
    redis_client: RedisClient | None = None,
    config: RedisCacheConfig | None = None,
) -> RedisCache:
    """Get the global Redis cache instance, building it on first use."""
    global _redis_cache

    if _redis_cache is None:
        _redis_cache = RedisCache(
            redis_client=redis_client,
            config=config,
        )

    return _redis_cache


async def invalidate_cache(
    provider_name: str | None = None,
    model_name: str | None = None,
) -> None:
    """Invalidate this provider's and/or model's entries; neither means all."""
    global _redis_cache

    if _redis_cache is None:
        return

    if provider_name:
        await _redis_cache.invalidate_provider_config(provider_name)

    if model_name:
        await _redis_cache.invalidate_model_config(model_name)

    if not provider_name and not model_name:
        await _redis_cache.invalidate_all()


__all__ = [
    "RedisCache",
    "get_redis_cache",
    "invalidate_cache",
]
