from typing import Any, cast

# Until first use these names are lazy proxies — do not isinstance()/introspect
# them (e.g. the exception classes) before a redis call has resolved them.
lazy import redis.asyncio as redis
lazy from redis.asyncio.connection import ConnectionPool
lazy from redis.exceptions import RedisError

from llm_proxy.config.types.redis import RedisConfig
from llm_proxy.core.exceptions import ConfigurationError
from llm_proxy.core.url_redaction import redact_url
from llm_proxy.observability.logger import get_logger

logger = get_logger(__name__)


def _redact_redis_url(url: str) -> str:
    return redact_url(url, empty_host="<redis>")


class RedisClient:
    """Async Redis client with connection pooling and health checks.

    Reads return ``bytes``: ``decode_responses`` is silently ignored by
    redis-py when a pre-built pool is passed to ``redis.Redis``, so consumers
    must decode (or use ``orjson.loads``, which accepts bytes).
    """

    def __init__(self, config: RedisConfig | None = None):
        """If ``config`` is None, Redis stays disabled."""
        self.config = config
        self._client: redis.Redis | None = None
        self._pool: ConnectionPool | None = None

    async def initialize(self) -> None:
        """Initialize Redis connection if enabled."""
        if not self.config or not self.config.enabled:
            logger.info("Redis is disabled, skipping initialization")
            return

        try:
            self._pool = ConnectionPool.from_url(
                self.config.url,
                max_connections=self.config.pool_size,
                socket_timeout=self.config.timeout,
                socket_connect_timeout=self.config.timeout,
            )

            # decode_responses is intentionally absent (see class docstring):
            # re-adding it here is ignored, it must go on the pool.
            self._client = redis.Redis(
                connection_pool=self._pool,
            )

            try:
                await cast(Any, self._client.ping())
                logger.info(f"Redis connected to {_redact_redis_url(self.config.url)}")
            except Exception as ping_error:
                raise ConfigurationError(f"Redis ping failed: {ping_error}") from ping_error

        except Exception as e:
            logger.error(f"Failed to initialize Redis: {e}", exc_info=True)
            self._client = None
            self._pool = None
            raise ConfigurationError(f"Redis initialization failed: {e}") from e

    async def close(self) -> None:
        if self._pool:
            await self._pool.disconnect()
            self._pool = None
            self._client = None
            logger.info("Redis connection pool closed")

    @property
    def client(self) -> redis.Redis | None:
        return self._client

    @property
    def is_connected(self) -> bool:
        return self._client is not None

    async def health_check(self) -> bool:
        if not self.is_connected or not self._client:
            return False

        try:
            await cast(Any, self._client.ping())
            return True
        except RedisError as e:
            logger.warning(f"Redis health check failed: {e}")
            return False


_redis_client: RedisClient | None = None


async def get_redis_client(config: RedisConfig | None = None) -> RedisClient:
    """Get or create the client singleton; ``config`` is required on the first call."""
    global _redis_client

    if _redis_client is None:
        if config is None:
            raise ConfigurationError("Redis configuration is required for first call")
        _redis_client = RedisClient(config)
        await _redis_client.initialize()

    return _redis_client


async def close_redis_client() -> None:
    global _redis_client

    if _redis_client:
        await _redis_client.close()
        _redis_client = None


async def get_redis_client_async(
    redis_client: RedisClient | None = None,
) -> redis.Redis:
    """Redis client from an injected instance or the global singleton."""
    try:
        client = redis_client if redis_client is not None else await get_redis_client()
    except Exception as e:
        logger.warning(f"Failed to get Redis client: {e}")
        raise ConfigurationError(
            "Redis client is not available. Make sure Redis is enabled and configured."
        ) from e

    if client is None or client.client is None:
        raise ConfigurationError(
            "Redis client is not available. Make sure Redis is enabled and configured."
        )
    return client.client


__all__ = [
    "RedisClient",
    "get_redis_client",
    "close_redis_client",
    "get_redis_client_async",
]
