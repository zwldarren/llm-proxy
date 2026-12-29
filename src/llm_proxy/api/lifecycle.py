import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI

from llm_proxy.config.manager import (
    DatabaseConfigManager,
    resolve_logging_config,
)
from llm_proxy.config.settings import get_settings
from llm_proxy.config.types import LoggingConfig, ProxyConfig
from llm_proxy.http.client import ProviderHTTPClientManager
from llm_proxy.observability.logger import get_logger
from llm_proxy.observability.service import (
    request_log_retention_sweep,
    request_usage_retention_sweep,
    start_background_log_writer,
    start_background_usage_writer,
    stop_background_log_writer,
    stop_background_usage_writer,
)
from llm_proxy.services import runtime_services

# The function-level imports further down are deliberately not hoisted into module-scope
# `lazy` imports: tests patch the source modules and rely on the per-call late binding.
lazy from llm_proxy.database import close_db, init_db
lazy from llm_proxy.database.redis_client import close_redis_client, get_redis_client
lazy from llm_proxy.mcp import MCPProxyManager
lazy from llm_proxy.security.encryption import init_encryption

logger = get_logger(__name__)


async def startup_database(app: FastAPI) -> None:
    await init_db()


async def startup_http_client(app: FastAPI) -> None:
    settings = get_settings()
    http_client = ProviderHTTPClientManager(
        max_connections=settings.http.max_connections,
        max_keepalive_connections=settings.http.max_keepalive,
        disable_http2=settings.http.disable_http2,
    )
    runtime_services(app).install_http_client(http_client)
    logger.debug(
        f"HTTP client manager started: max_keepalive={settings.http.max_keepalive}, "
        f"max_connections={settings.http.max_connections}, "
        f"http2={'disabled' if settings.http.disable_http2 else 'enabled'}"
    )


async def startup_config(app: FastAPI) -> DatabaseConfigManager:
    from llm_proxy.config import ensure_secrets, get_encryption_key
    from llm_proxy.config.secrets import reencrypt_plaintext_provider_keys

    await ensure_secrets()

    init_encryption(get_encryption_key())

    # Repair plaintext provider keys written by the old read-then-commit path.
    await reencrypt_plaintext_provider_keys()

    config_manager = DatabaseConfigManager()
    await config_manager.load()
    runtime_services(app).install_config_manager(config_manager)

    # The global lockout managers are created lazily outside request context and
    # resolve UI-managed security parameters from this manager.
    from llm_proxy.api.middleware.security import set_security_config_manager

    set_security_config_manager(config_manager)
    return config_manager


async def startup_protocols(app: FastAPI, config_manager: DatabaseConfigManager) -> None:
    from llm_proxy.core.processing.unified import create_unified_processor
    from llm_proxy.protocols.base import ProtocolEndpoint
    from llm_proxy.protocols.registry import get_protocol, list_protocols

    services = runtime_services(app)
    for protocol_name in list_protocols():
        endpoint = get_protocol(protocol_name)
        if endpoint is None:
            logger.warning(f"Protocol '{protocol_name}' not found in registry")
            continue

        if not isinstance(endpoint, ProtocolEndpoint):
            logger.warning(f"Protocol '{protocol_name}' is not a valid ProtocolEndpoint, skipping")
            continue

        try:
            processor = create_unified_processor(protocol_endpoint=endpoint)
            services.install_protocol_processor(protocol_name, processor)
            logger.debug(f"Initialized UnifiedProcessor for protocol '{protocol_name}'")
        except Exception as e:
            logger.error(
                f"Failed to initialize processor for protocol '{protocol_name}': {e}",
                exc_info=e,
            )


async def startup_url_validation(app: FastAPI) -> None:
    """Install the bounded pool that keeps blocking DNS off the event loop.

    ``validate_server_url`` resolves a hostname, which blocks. A viewer-reachable route
    (a self-service tracing collector) must not occupy every default-executor thread
    that API-key verification also uses, so the pool is small and joined at shutdown.
    """
    runtime_services(app).install_url_validation_executor(
        ThreadPoolExecutor(max_workers=2, thread_name_prefix="tracing-url-check")
    )


async def startup_tracing(app: FastAPI, config_manager: DatabaseConfigManager) -> None:
    from llm_proxy.observability.log_intake import configure as configure_log_intake
    from llm_proxy.observability.tracing.handlers import (
        AuditLogHandler,
        LoggingHandler,
        register_tracing_handler,
    )
    from llm_proxy.observability.user_tracing import get_user_tracing_manager

    # One-time migration of legacy system-level tracing into each admin's personal
    # config (see ``_migrate_global_tracing_to_admins``).
    await _migrate_global_tracing_to_admins()

    # The global tracing registry holds only the always-on internal handlers (console
    # logging + database audit). A user without a personal config falls back to it and
    # is therefore never traced by an admin's Langfuse.
    logging_handler = LoggingHandler(enabled=True)
    register_tracing_handler(logging_handler)
    logger.debug("LoggingHandler registered for console logging")

    # Log intake owns log-row construction and resolves the live logging config from
    # the manager on every write (body switch, masking, retention).
    configure_log_intake(config_manager=config_manager)
    audit_handler = AuditLogHandler(enabled=True)
    register_tracing_handler(audit_handler)
    logger.debug("AuditLogHandler registered for database logging")

    # A user's personal registry includes these always-on system handlers alongside
    # their own tracing backends.
    get_user_tracing_manager().set_system_handlers([logging_handler, audit_handler])


async def _migrate_global_tracing_to_admins() -> None:
    """Copy any legacy system-level tracing config into admin users' personal config.

    Idempotent: only runs when ``server_config.tracing_config`` still exists. Each admin
    without a personal config inherits the legacy global config, then the system-level
    key is removed so tracing becomes strictly per-user.
    """
    from llm_proxy.database import ConfigRepository, UserRepository, get_async_session_context

    async with get_async_session_context() as session:
        config_repo = ConfigRepository(session)
        global_config = await config_repo.get_tracing_config()
        if global_config is None:
            return

        user_repo = UserRepository(session)
        migrated = 0
        for user in await user_repo.list_users():
            if user.role == "admin" and user.tracing_config is None:
                user.tracing_config = global_config
                migrated += 1
        await config_repo.delete_server_config("tracing_config")
        await session.commit()
        if migrated:
            logger.info(
                f"Migrated system-level tracing config to {migrated} admin user(s) "
                "as personal config; removed the system-level tracing_config key."
            )
        else:
            logger.info("Removed obsolete system-level tracing_config key.")


async def startup_redis(app: FastAPI, config_manager: DatabaseConfigManager) -> None:
    config = await config_manager.get_config()
    services = runtime_services(app)

    if config.redis.enabled:
        connection = await get_redis_client(config.redis)
        services.install_redis(connection)

        from llm_proxy.cache.redis_cache import RedisCache

        # The generation channel is a change *signal* for process-local state (web
        # search, circuit breaker, MCP processes, API-key/role caches), so it is enabled
        # whenever Redis is connected. Config caching is opt-in via REDIS_CACHE_ENABLED.
        generation_cache = RedisCache(redis_client=connection, config=config.redis.cache)
        if config.redis.cache.enabled:
            config_manager.enable_cache(generation_cache)
        else:
            config_manager.set_generation_channel(generation_cache)
        # Adopt the shared generation the snapshot was loaded from, so a peer worker's
        # earlier mutation does not force a redundant reload on the first request.
        await config_manager.sync_generation()
    else:
        services.install_redis(None)

    # A shared client lets a personal tracing config change made on one worker
    # invalidate the cached registry on every other worker.
    from llm_proxy.observability.user_tracing import get_user_tracing_manager

    redis_client = services.redis_client()
    get_user_tracing_manager().set_redis_client(redis_client)

    # Same for the ChatGPT OAuth token manager: its refresh lock has to cover the
    # request path, where an adapter calls it without request services at hand.
    # Without a client, two workers can rotate one refresh token at every expiry.
    from llm_proxy.providers.openai_chatgpt.token_manager import get_oauth_token_manager

    get_oauth_token_manager().set_redis_client(redis_client)


async def startup_derived_caches(config_manager: DatabaseConfigManager) -> None:
    """Register reload listeners for caches derived from non-ProxyConfig tables.

    The API-key, user-role and MCP security-policy caches are built from database rows
    outside :class:`ProxyConfig`. When this worker adopts a generation published by a
    peer's mutation these listeners drop them, so a key revocation or role change takes
    effect in about a second on every worker instead of waiting out the cache TTL.
    """
    from llm_proxy.api.middleware.api_key_cache import invalidate_api_key_cache
    from llm_proxy.api.routers.logs import clear_user_role_cache

    async def _drop_identity_caches(_config: ProxyConfig) -> None:
        invalidate_api_key_cache()
        clear_user_role_cache()

    config_manager.add_reload_listener(_drop_identity_caches)

    async def _reset_mcp_policy_cache(_config: ProxyConfig) -> None:
        from llm_proxy.api.routers.mcp import mcp_proxy_app

        mcp_proxy_app.reset_policy_cache()

    config_manager.add_reload_listener(_reset_mcp_policy_cache)


async def startup_web_search(app: FastAPI, config_manager: DatabaseConfigManager) -> None:
    from llm_proxy.web_search.runtime import ensure_web_search_interceptor

    config = await config_manager.get_config()
    await ensure_web_search_interceptor(app, config.server_params.web_search)

    async def _sync_web_search_interceptor(config: ProxyConfig) -> None:
        await ensure_web_search_interceptor(app, config.server_params.web_search)

    config_manager.add_reload_listener(_sync_web_search_interceptor)


def _mcp_reconcile_listener(app: FastAPI) -> Callable[[ProxyConfig], Awaitable[None]]:
    """Build the reload listener that reconciles this worker's MCP processes."""

    async def _listener(_config: ProxyConfig) -> None:
        await _reconcile_mcp_servers(app)

    return _listener


async def _reconcile_mcp_servers(app: FastAPI) -> None:
    """Start/stop/restart MCP server processes to match the persisted state.

    MCP servers are child processes owned per worker, and their enable/disable
    mutations live outside :class:`ProxyConfig`, so a worker that did not handle the
    admin request must reconcile them when it adopts a new generation. A definition
    edit (command/args/env/base_url/type) keeps the enabled set but changes the
    fingerprint, which restarts the process.
    """
    from llm_proxy.database import ConfigRepository, get_async_session_context
    from llm_proxy.mcp.manager import MCPProxyManager

    manager = runtime_services(app).mcp_manager()
    if manager is None:
        return

    async with get_async_session_context() as session:
        repo = ConfigRepository(session)
        mcp_repo = repo.mcp_servers
        enabled = await mcp_repo.get_all_servers(enabled_only=True)
        desired = {server.name: MCPProxyManager.server_fingerprint(server) for server in enabled}
        active = await manager.list_server_fingerprints()

        for name in set(active) - set(desired):
            try:
                await manager.stop_server(mcp_repo, name)
                logger.debug(f"Stopped MCP server disabled on a peer: {name}")
            except Exception as e:
                logger.warning(f"Failed to stop stale MCP server '{name}': {e}")

        for name in set(desired) - set(active):
            try:
                await manager.start_server(mcp_repo, name)
                logger.debug(f"Started MCP server enabled on a peer: {name}")
            except Exception as e:
                logger.warning(f"Failed to start MCP server '{name}': {e}")

        for name in set(active) & set(desired):
            if active[name] == desired[name]:
                continue
            try:
                await manager.restart_server(mcp_repo, name)
                logger.debug(f"Restarted MCP server after a definition change: {name}")
            except Exception as e:
                logger.warning(f"Failed to restart MCP server '{name}': {e}")


async def startup_mcp_servers(app: FastAPI, config_manager: DatabaseConfigManager) -> None:
    from llm_proxy.database import ConfigRepository, get_async_session_context

    mcp_manager = MCPProxyManager()
    runtime_services(app).install_mcp_manager(mcp_manager)

    async with get_async_session_context() as session:
        repo = ConfigRepository(session)
        mcp_repo = repo.mcp_servers
        enabled_servers = await mcp_repo.get_all_servers(enabled_only=True)
        for server in enabled_servers:
            try:
                await mcp_manager.start_server(mcp_repo, server.name)
                logger.debug(f"Auto-started MCP server: {server.name}")
            except Exception as e:
                logger.error(f"Failed to auto-start MCP server {server.name}: {e}", exc_info=True)
                # Continue with remaining servers; do not crash app startup.

    config_manager.add_reload_listener(_mcp_reconcile_listener(app))


async def startup_background_services(app: FastAPI) -> None:
    # Use the config manager's cached config so UI-managed logging settings (retention,
    # masking, sampling, the body switch) apply to the background writers too; they keep
    # the manager and re-resolve per batch, so later changes apply without a restart.
    config_manager = runtime_services(app).config_manager_or_none()
    logging_config = resolve_logging_config(config_manager)

    start_background_log_writer(logging_config, config_manager)
    # Usage records follow the same UI-managed retention window as the logs.
    start_background_usage_writer(logging_config.retention_days, config_manager)

    # Batch storage has its own window: the sweeper owns the files and job rows, not the
    # log writer, and re-reads the setting per sweep like the writers do.
    from llm_proxy.batch.retention import BatchRetentionSweeper

    services = runtime_services(app)
    sweeper = BatchRetentionSweeper(logging_config.batch_retention_days, config_manager)
    services.install_batch_retention_sweeper(sweeper)
    sweeper.start()

    if config_manager is not None:
        # The writers re-read the window on every sweep, but their next tick is up to a
        # day away. Prune on the settings change itself, so shortening retention visibly
        # takes effect.
        config_manager.add_reload_listener(_retention_sweep_listener(app, logging_config))


def _retention_sweep_listener(
    app: FastAPI, initial: LoggingConfig
) -> Callable[[ProxyConfig], Awaitable[None]]:
    """Build the reload listener that sweeps when a retention window changes.

    The windows are compared against the last seen values, so an unrelated settings save
    (auth, models, tracing...) does not run three delete passes it has no reason to run.
    """

    def _windows(logging_config: LoggingConfig) -> tuple[int, int, int]:
        return (
            logging_config.retention_days,
            logging_config.get_retention_days("audit"),
            logging_config.batch_retention_days,
        )

    last_seen = _windows(initial)

    async def _listener(config: ProxyConfig) -> None:
        nonlocal last_seen
        current = _windows(config.server_params.logging)
        if current == last_seen:
            return
        last_seen = current
        request_log_retention_sweep()
        request_usage_retention_sweep()
        if sweeper := runtime_services(app).batch_retention_sweeper():
            sweeper.request_sweep()

    return _listener


async def _sync_circuit_breaker_config(app: FastAPI, config: ProxyConfig) -> None:
    from llm_proxy.core.circuit_breaker import CircuitBreakerConfig
    from llm_proxy.core.provider_selector import provider_mapping_keys

    store = runtime_services(app).circuit_breaker()
    if store is None:
        return

    cb = config.server_params.circuit_breaker
    new_config = CircuitBreakerConfig(
        enabled=cb.enabled,
        failure_threshold=cb.failure_threshold,
        cooldown_seconds=cb.cooldown_seconds,
    )
    if store.config != new_config:
        store.update_config(new_config)

    valid_keys = {key for model in config.models.values() for key in provider_mapping_keys(model)}
    store.prune(valid_keys)


async def startup_circuit_breaker(app: FastAPI) -> None:
    from llm_proxy.core.circuit_breaker import CircuitBreakerConfig, CircuitBreakerStore

    # Startup order guarantees the config manager: this step runs after
    # ``startup_config``, so the store gets the operator's thresholds rather than the
    # defaults of a breaker built before the settings were read.
    config_manager = runtime_services(app).config_manager()
    config = await config_manager.get_config()
    cb = config.server_params.circuit_breaker
    cb_config = CircuitBreakerConfig(
        enabled=cb.enabled,
        failure_threshold=cb.failure_threshold,
        cooldown_seconds=cb.cooldown_seconds,
    )

    runtime_services(app).install_circuit_breaker(CircuitBreakerStore(config=cb_config))
    logger.debug("Circuit breaker store initialized")

    async def _sync_circuit_breaker(config: ProxyConfig) -> None:
        await _sync_circuit_breaker_config(app, config)

    # A peer's resilience edit must retune every worker, not just the one that served
    # the admin request.
    config_manager.add_reload_listener(_sync_circuit_breaker)


async def startup_provider_stats(app: FastAPI) -> None:
    """Initialize the per-provider EWMA latency stats store on app state.

    Feeds the ``balanced`` selection strategy. Stats are process-local and lost on
    restart; the strategy degrades to cost ordering while the store is cold.
    """
    from llm_proxy.core.provider_stats import ProviderStatsStore

    runtime_services(app).install_provider_stats(ProviderStatsStore())
    logger.debug("Provider stats store initialized")


async def startup_provider_keys(app: FastAPI) -> None:
    """Initialize key cooldown and round-robin state, pruned on config reloads."""
    from llm_proxy.core.provider_keys import ProviderKeyRuntime

    runtime = ProviderKeyRuntime()
    config_manager = runtime_services(app).config_manager()
    config = await config_manager.get_config()
    runtime.sync_providers(config.provider_configs)
    runtime_services(app).install_provider_keys(runtime)

    async def _sync_keys(fresh: ProxyConfig) -> None:
        runtime.sync_providers(fresh.provider_configs)

    config_manager.add_reload_listener(_sync_keys)
    logger.debug("Provider key runtime initialized")


async def startup_provider_quota_cache(app: FastAPI) -> None:
    """Install the per-worker provider quota TTL cache."""
    from llm_proxy.providers.quota.cache import ProviderQuotaCache

    runtime_services(app).install_provider_quota_cache(ProviderQuotaCache())
    logger.debug("Provider quota cache initialized")


async def startup_experience_store(app: FastAPI) -> None:
    """Hydrate the routing experience store once, after migrations.

    The store is the process-lifetime cache the routing read path reads. Runs after
    ``startup_database`` so the table exists. A hydration failure starts the cache cold
    rather than failing startup; observations re-create the rows.
    """
    from llm_proxy.routing.model_experience import ModelExperienceStore

    store = ModelExperienceStore()
    from llm_proxy.database import get_async_session_context

    try:
        async with get_async_session_context() as session:
            hydrated = await store.hydrate(session)
    except Exception:  # noqa: BLE001 - a cold cache must not block startup
        logger.warning("Experience store hydration failed; starting cold", exc_info=True)
    else:
        logger.debug(f"Experience store hydrated: {hydrated} models")
    runtime_services(app).install_experience_store(store)
    store.start_background_flusher(get_async_session_context, interval_s=5.0)


async def startup_benchmark_sync(
    app: FastAPI,
) -> tuple[asyncio.Task[None], asyncio.Event]:
    """Launch the benchmark-prior refresh loop without blocking startup.

    The loop re-reads the config each tick, so operator changes (enabled flag,
    interval, URL) apply without a restart. Fetch errors stay contained so a
    benchmark outage can never fail the lifespan.
    """
    from llm_proxy.routing.benchmark_sync import benchmark_sync_loop, get_benchmark_store

    services = runtime_services(app)
    services.install_benchmark_store(get_benchmark_store())
    config_manager = services.config_manager()

    async def _http_client_getter():
        # Resolve per tick so the loop always uses the live shared pool.
        manager = runtime_services(app).http_client()
        if isinstance(manager, ProviderHTTPClientManager):
            return await manager.get_client("benchmark-sync")
        return manager.client

    stop_event = asyncio.Event()

    async def _run() -> None:
        try:
            await benchmark_sync_loop(config_manager, _http_client_getter, stop_event)
        except Exception as exc:  # noqa: BLE001 - background task must never fail lifespan
            logger.warning(f"Benchmark sync task stopped unexpectedly: {exc}")

    task = asyncio.create_task(_run(), name="benchmark-sync")
    return task, stop_event


async def shutdown_benchmark_sync(
    task: asyncio.Task[None] | None,
    stop_event: asyncio.Event | None,
) -> None:
    """Signal the sync loop to stop, waiting briefly before cancelling it."""
    if stop_event is not None:
        stop_event.set()
    if task is None:
        return
    try:
        await asyncio.wait_for(task, timeout=5)
    except TimeoutError, asyncio.CancelledError:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


async def shutdown_services(app: FastAPI) -> None:
    from llm_proxy.database import get_async_session_context
    from llm_proxy.observability.observation.database import database_bus
    from llm_proxy.observability.tracing.handlers.registry import get_tracing_registry

    services = runtime_services(app)
    tracing_registry = get_tracing_registry()
    await tracing_registry.shutdown()

    from llm_proxy.observability.user_tracing import get_user_tracing_manager

    await get_user_tracing_manager().shutdown_all()

    # The database sinks are the stores' own writers, so the bus closes before the
    # writers stop: flush first, as the sink contract (`ObservationSink.flush`) promises
    # for shutdown — a buffering sink would lose its tail otherwise.
    await database_bus().flush()
    await database_bus().close()

    await stop_background_log_writer()
    await stop_background_usage_writer()

    if sweeper := services.batch_retention_sweeper():
        await sweeper.stop()
        services.install_batch_retention_sweeper(None)

    if executor := services.url_validation_executor():
        executor.shutdown(wait=False, cancel_futures=True)
        services.install_url_validation_executor(None)

    if http_client := services.http_client_or_none():
        await http_client.close()

    if config_manager := services.config_manager_or_none():
        config = await config_manager.get_config()
        if config.redis.enabled:
            await close_redis_client()

    if web_search_interceptor := services.web_search_interceptor():
        await web_search_interceptor.close()
        logger.info("Web search interceptor closed")

    if experience_store := services.experience_store():
        await experience_store.stop_background_flusher()

    # MCP shutdown needs database sessions (McpServerRepository), so it must run before
    # the engine is disposed. close_db() stays last: any component that lazily recreates
    # the engine (get_session_factory) would otherwise leak an undisposed engine.
    if mcp_manager := services.mcp_manager():
        await mcp_manager.shutdown_all(session_factory=get_async_session_context)

    await close_db()
