"""One typed view over the process-lifetime services stored on ``app.state``.

Every subsystem that outlives a request (config manager, pooled HTTP client,
Redis, circuit breaker, provider stats, experience store, MCP manager, batch
retention, protocol processors, web-search runtime, and the routing process
caches: conversation session, implicit-feedback tracker, static pool, embedding
signal) is read through this view instead of probing ``app.state`` by attribute
name. Required services raise
:class:`~llm_proxy.core.exceptions.ConfigurationError` when the lifespan did not
install them; optional ones return ``None`` and say so in the name. The
production carrier is FastAPI's ``app.state``; ``RuntimeServices(State())`` is
the in-memory test adapter, and ``app.state.limiter`` stays slowapi's own slot.
"""

import asyncio
from typing import TYPE_CHECKING, Any

from starlette.datastructures import State

from llm_proxy.core.exceptions import ConfigurationError

if TYPE_CHECKING:
    from concurrent.futures import ThreadPoolExecutor

    from fastapi import FastAPI, Request, WebSocket
    from redis.asyncio import Redis

    from llm_proxy.batch.retention import BatchRetentionSweeper
    from llm_proxy.config.manager import DatabaseConfigManager
    from llm_proxy.core.circuit_breaker import CircuitBreakerStore
    from llm_proxy.core.processing.unified import UnifiedProcessor
    from llm_proxy.core.provider_keys import ProviderKeyRuntime
    from llm_proxy.core.provider_stats import ProviderStatsStore
    from llm_proxy.database.redis_client import RedisClient
    from llm_proxy.http.client import ProviderHTTPClientManager
    from llm_proxy.mcp.manager import MCPProxyManager
    from llm_proxy.providers.quota.cache import ProviderQuotaCache
    from llm_proxy.routing.benchmark_sync import BenchmarkPriorStore
    from llm_proxy.routing.implicit_feedback import ImplicitFeedbackTracker
    from llm_proxy.routing.model_experience import ModelExperienceStore
    from llm_proxy.routing.orchestrator import ConversationSessionCache
    from llm_proxy.routing.pool import StaticPoolCache
    from llm_proxy.routing.signals.embedding_api import EmbeddingSignalCache
    from llm_proxy.web_search.alpha_search import AlphaSearchSessionCache
    from llm_proxy.web_search.interceptor import WebSearchInterceptor


class RuntimeServices:
    """Typed view over the process-lifetime services stored on ``app.state``.

    Construct one per call site through :func:`runtime_services`; instances are
    cheap and stateless. Only the lifespan (and the web-search runtime) installs.
    """

    __slots__ = ("_state",)

    def __init__(self, state: Any) -> None:
        """Wrap an ``app.state``-shaped object (production: ``app.state``)."""
        self._state = state

    # Required: absence is a startup bug, not a configuration.

    def config_manager(self) -> DatabaseConfigManager:
        """The live config manager. Raises when the lifespan did not run.

        Defaulting would serve code defaults while the operator's settings
        silently do not apply.
        """
        manager = self.config_manager_or_none()
        if manager is None:
            raise ConfigurationError(
                "Config manager not initialized. Ensure lifespan is properly configured."
            )
        return manager

    def http_client_or_none(self) -> ProviderHTTPClientManager | None:
        """Like :meth:`http_client`, for callers that can run without the pool."""
        return self._read("http_client")

    def http_client(self) -> ProviderHTTPClientManager:
        """The pooled provider HTTP client manager, or raise if absent.

        An unpooled client per call defeats every connection limit the operator set.
        """
        manager = self.http_client_or_none()
        if manager is None:
            raise ConfigurationError(
                "HTTP client not initialized. Ensure lifespan is properly configured."
            )
        return manager

    def provider_keys(self) -> ProviderKeyRuntime:
        """The per-worker key cooldown / rotation store, or raise if absent.

        Request paths must share one store so key cooldowns and rotation survive
        across requests; a per-request fallback would defeat both.
        """
        runtime = self.provider_keys_or_none()
        if runtime is None:
            raise ConfigurationError(
                "Provider key runtime not initialized. Ensure lifespan is properly configured."
            )
        return runtime

    # Optional: absence is a legal state (feature off, or not built yet).

    def config_manager_or_none(self) -> DatabaseConfigManager | None:
        """Like :meth:`config_manager`, for the tolerant ``resolve_*`` readers."""
        return self._read("config_manager")

    def redis(self) -> RedisClient | None:
        """The Redis wrapper, or ``None`` when Redis is disabled."""
        return self._read("redis_client")

    def redis_client(self) -> Redis | None:
        """The raw async Redis client, or ``None`` when Redis is disabled."""
        wrapper = self.redis()
        return wrapper.client if wrapper is not None else None

    def circuit_breaker(self) -> CircuitBreakerStore | None:
        """The per-worker circuit-breaker store, or ``None`` when unavailable.

        The store carries the enabled flag, so a caller that finds it simply
        records no failures.
        """
        return self._read("circuit_breaker")

    def provider_stats(self) -> ProviderStatsStore | None:
        """The provider latency store, or ``None`` when unavailable.

        Process-local; ``balanced`` selection falls back to cost ordering while cold.
        """
        return self._read("provider_stats")

    def provider_keys_or_none(self) -> ProviderKeyRuntime | None:
        """Like :meth:`provider_keys`, for display paths that tolerate absence."""
        return self._read("provider_keys")

    def experience_store(self) -> ModelExperienceStore | None:
        """The routing experience store, or ``None`` before startup completes.

        Resolution then falls back to a request-local store with neutral priors.
        """
        return self._read("experience_store")

    def routing_session_cache(self) -> ConversationSessionCache:
        """The process-local conversation model-continuity cache.

        Created on first use (same mutable-slot pattern as ``background_tasks``)
        so both the router and the cascade path share one bounded cache.
        """
        from llm_proxy.routing.orchestrator import ConversationSessionCache

        cache = self._read("routing_session_cache")
        if not isinstance(cache, ConversationSessionCache):
            cache = ConversationSessionCache()
            self._state.routing_session_cache = cache
        return cache

    def implicit_feedback_tracker(self) -> ImplicitFeedbackTracker:
        """The process-local implicit-feedback conversation tracker."""
        from llm_proxy.routing.implicit_feedback import ImplicitFeedbackTracker

        tracker = self._read("implicit_feedback_tracker")
        if not isinstance(tracker, ImplicitFeedbackTracker):
            tracker = ImplicitFeedbackTracker()
            self._state.implicit_feedback_tracker = tracker
        return tracker

    def benchmark_store(self) -> BenchmarkPriorStore:
        """The process-level benchmark-prior store (ADR-0021)."""
        from llm_proxy.routing.benchmark_sync import BenchmarkPriorStore, get_benchmark_store

        store = self._read("benchmark_store")
        if not isinstance(store, BenchmarkPriorStore):
            store = get_benchmark_store()
            self._state.benchmark_store = store
        return store

    def static_pool_cache(self) -> StaticPoolCache:
        """The bounded static candidate-pool cache keyed by ``config.models``."""
        from llm_proxy.routing.pool import StaticPoolCache

        cache = self._read("static_pool_cache")
        if not isinstance(cache, StaticPoolCache):
            cache = StaticPoolCache()
            self._state.static_pool_cache = cache
        return cache

    def embedding_signal_cache(self) -> EmbeddingSignalCache:
        """The in-memory embedding-vector and probe cache for remote Signal C."""
        from llm_proxy.routing.signals.embedding_api import EmbeddingSignalCache

        cache = self._read("embedding_signal_cache")
        if not isinstance(cache, EmbeddingSignalCache):
            cache = EmbeddingSignalCache()
            self._state.embedding_signal_cache = cache
        return cache

    def batch_retention_sweeper(self) -> BatchRetentionSweeper | None:
        """The process-lifetime batch-retention sweeper, or ``None`` when uninstalled."""
        return self._read("batch_retention_sweeper")

    def mcp_manager(self) -> MCPProxyManager | None:
        """The per-worker MCP server manager, or ``None`` when it was not built."""
        return self._read("mcp_manager")

    def web_search_interceptor(self) -> WebSearchInterceptor | None:
        """The live web-search interceptor, or ``None`` when search is off.

        Rebuilt from the request path by the web-search runtime, which owns the
        config snapshot it was built from.
        """
        return self._read("web_search_interceptor")

    def alpha_search_cache(self) -> AlphaSearchSessionCache:
        """Per-worker session ref/page cache for Codex ``/v1/alpha/search``."""
        from llm_proxy.web_search.alpha_search import AlphaSearchSessionCache

        cache = self._read("alpha_search_cache")
        if not isinstance(cache, AlphaSearchSessionCache):
            cache = AlphaSearchSessionCache()
            self._state.alpha_search_cache = cache
        return cache

    def protocol_processor(self, protocol: str) -> UnifiedProcessor | None:
        """The processor installed for one protocol, or ``None``.

        The caller owns the absence policy: the HTTP router refuses the request,
        the OpenResponses websocket closes with a 503 frame.
        """
        processors: dict[str, UnifiedProcessor] = self._read("protocol_processors") or {}
        return processors.get(protocol)

    # Mutable slots: exactly one owner, here.

    def background_tasks(self) -> set[asyncio.Task[Any]]:
        """The strong-reference set for fire-and-forget tasks, created on demand.

        The event loop holds only weak references, so detached tasks must be kept
        here until shutdown drains them.
        """
        tasks: set[asyncio.Task[Any]] | None = self._read("background_tasks")
        if tasks is None:
            tasks = set()
            self._state.background_tasks = tasks
        return tasks

    def background_response_tasks(self) -> dict[tuple[str, str], asyncio.Task[Any]]:
        """In-flight background Responses tasks keyed by ``(api_key_name, response_id)``.

        Lets the cancel endpoint abort the live upstream task in this worker.
        """
        tasks: dict[tuple[str, str], asyncio.Task[Any]] | None = self._read(
            "background_response_tasks"
        )
        if tasks is None:
            tasks = {}
            self._state.background_response_tasks = tasks
        return tasks

    def url_validation_executor(self) -> ThreadPoolExecutor | None:
        """The bounded pool for blocking URL/DNS validation, or ``None``.

        Without it, paths that run before the lifespan use the loop's default
        executor; when installed, shutdown joins the pool.
        """
        return self._read("url_validation_executor")

    def provider_quota_cache(self) -> ProviderQuotaCache | None:
        """The per-worker provider quota TTL cache, or ``None`` when not installed."""
        return self._read("provider_quota_cache")

    # Installation: the only writers of these slots. Called by the lifespan,
    # except the web-search interceptor, which the runtime swaps from the request path.
    # Called by the lifespan, except ``install_web_search_interceptor``, which the
    # web-search runtime calls from the request path when it swaps a rebuilt
    # interceptor (it owns that rebuild invariant).

    def install_config_manager(self, manager: DatabaseConfigManager) -> None:
        """Install the config manager (``startup_config``)."""
        self._state.config_manager = manager

    def install_http_client(self, manager: ProviderHTTPClientManager) -> None:
        """Install the pooled HTTP client manager (``startup_http_client``)."""
        self._state.http_client = manager

    def install_url_validation_executor(self, executor: ThreadPoolExecutor | None) -> None:
        """Install (or clear) the URL-validation pool (``startup_url_validation``)."""
        self._state.url_validation_executor = executor

    def install_redis(self, connection: RedisClient | None) -> None:
        """Install Redis, or record that Redis is disabled (``startup_redis``)."""
        self._state.redis_client = connection

    def install_circuit_breaker(self, store: CircuitBreakerStore) -> None:
        """Install the circuit-breaker store (``startup_circuit_breaker``)."""
        self._state.circuit_breaker = store

    def install_provider_stats(self, store: ProviderStatsStore) -> None:
        """Install the provider latency store (``startup_provider_stats``)."""
        self._state.provider_stats = store

    def install_provider_keys(self, runtime: ProviderKeyRuntime) -> None:
        """Install the provider key cooldown/rotation runtime (``startup_provider_keys``)."""
        self._state.provider_keys = runtime

    def install_provider_quota_cache(self, cache: ProviderQuotaCache) -> None:
        """Install the provider quota TTL cache (``startup_provider_quota_cache``)."""
        self._state.provider_quota_cache = cache

    def install_experience_store(self, store: ModelExperienceStore) -> None:
        """Install the routing experience store (``startup_experience_store``)."""
        self._state.experience_store = store

    def install_benchmark_store(self, store: BenchmarkPriorStore) -> None:
        """Install the benchmark-prior store (``startup_benchmark_sync``)."""
        self._state.benchmark_store = store

    def install_batch_retention_sweeper(self, sweeper: BatchRetentionSweeper | None) -> None:
        """Install (or clear) the batch-retention sweeper (``startup_background_services``)."""
        self._state.batch_retention_sweeper = sweeper

    def install_mcp_manager(self, manager: MCPProxyManager) -> None:
        """Install the MCP server manager (``startup_mcp_servers``)."""
        self._state.mcp_manager = manager

    def install_protocol_processor(self, protocol: str, processor: UnifiedProcessor) -> None:
        """Install the processor for one protocol (``startup_protocols``).

        One mapping keyed by protocol name, so a lookup is a visible mapping miss
        rather than a dynamic ``app.state`` attribute.
        """
        processors: dict[str, UnifiedProcessor] = self._read("protocol_processors")
        if processors is None:
            processors = {}
            self._state.protocol_processors = processors
        processors[protocol] = processor

    def install_web_search_interceptor(self, interceptor: WebSearchInterceptor | None) -> None:
        """Install the live web-search interceptor (written by the runtime).

        Installed before the paired config snapshot, so a reader that sees the
        new snapshot sees the new interceptor.
        """
        self._state.web_search_interceptor = interceptor

    # Internals.

    def _read(self, name: str) -> Any:
        """Read one owned slot without a default the type checker cannot see."""
        return getattr(self._state, name, None)


def runtime_services(target: FastAPI | Request | WebSocket | State) -> RuntimeServices:
    """Return the services view for an app, request, websocket or state object.

    A test double must be unambiguous about which of the four it stands in for:
    a bare ``MagicMock`` answers every attribute with a mock, so the view would
    read a service nobody installed.
    """
    if isinstance(target, State):
        return RuntimeServices(target)
    app = getattr(target, "app", None)
    if app is None or not hasattr(app, "state"):
        app = target
    return RuntimeServices(app.state)


__all__ = ["RuntimeServices", "runtime_services"]
