import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from slowapi.errors import RateLimitExceeded
from starlette.middleware.gzip import GZipMiddleware
from starlette.responses import Response
from starlette.types import Scope

from llm_proxy import providers  # noqa: F401
from llm_proxy.api.fast_path import FastPathEntry, install_protocol_fast_path
from llm_proxy.api.lifecycle import (
    shutdown_benchmark_sync,
    shutdown_services,
    startup_background_services,
    startup_benchmark_sync,
    startup_circuit_breaker,
    startup_config,
    startup_database,
    startup_derived_caches,
    startup_experience_store,
    startup_http_client,
    startup_mcp_servers,
    startup_protocols,
    startup_provider_keys,
    startup_provider_quota_cache,
    startup_provider_stats,
    startup_redis,
    startup_tracing,
    startup_url_validation,
    startup_web_search,
)
from llm_proxy.api.middleware.api_key_auth import ApiKeyAuthMiddleware
from llm_proxy.api.middleware.body_limit import BodySizeLimitMiddleware
from llm_proxy.api.middleware.content_encoding import ContentEncodingMiddleware
from llm_proxy.api.middleware.context_reset import ContextResetMiddleware
from llm_proxy.api.middleware.cors import CORSMiddleware
from llm_proxy.api.middleware.exceptions import register_exception_handlers
from llm_proxy.api.middleware.form_encoded import FormEncodedMiddleware
from llm_proxy.api.middleware.jwt_auth import JWTAuthMiddleware
from llm_proxy.api.middleware.logging import HttpLoggingMiddleware
from llm_proxy.api.middleware.mcp_proxy import MCPProxyMiddleware
from llm_proxy.api.middleware.model_restriction import ModelRestrictionMiddleware
from llm_proxy.api.middleware.overhead import OverheadHeaderMiddleware
from llm_proxy.api.middleware.security import (
    SecurityHeadersMiddleware,
    rate_limit_exceeded_handler,
)
from llm_proxy.api.routers import (
    alpha_search_router,
    api_keys_router,
    auth_router,
    batches_router,
    catalog_router,
    config_router,
    create_all_protocol_routers,
    create_protocol_list_router,
    feedback_router,
    health_router,
    import_registered_protocol_modules,
    invitations_public_router,
    invitations_router,
    logs_router,
    mcp_proxy_app,
    mcp_public_router,
    mcp_router,
    me_router,
    me_tracing_router,
    models_router,
    oauth_public_router,
    oauth_router,
    openresponses_router,
    openresponses_ws_router,
    passkeys_public_router,
    passkeys_router,
    realtime_ws_router,
    routing_export_router,
    system_router,
    team_router,
    two_factor_router,
)
from llm_proxy.core.errors import register_formatter_factory
from llm_proxy.core.exceptions import NotFoundError
from llm_proxy.core.utils import install_asyncgen_close_race_filter
from llm_proxy.observability.logger import get_logger
from llm_proxy.services import runtime_services
from llm_proxy.version import get_display_version

logger = get_logger(__name__)


class ImmutableStaticFiles(StaticFiles):
    """Static mount for content-hashed build assets.

    Vite emits `name-<hash>.<ext>` filenames, so a one-year immutable cache is
    safe: any content change produces a new URL.
    """

    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        if response.status_code == 200:
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return response


@asynccontextmanager
async def lifespan(app: FastAPI):
    from llm_proxy.api.error_responses import ErrorResponseBuilder

    register_formatter_factory(ErrorResponseBuilder)
    restore_loop_handler = install_asyncgen_close_race_filter()
    try:
        await startup_database(app)
        await startup_experience_store(app)
        await startup_http_client(app)
        config_manager = await startup_config(app)

        await startup_protocols(app, config_manager)
        await startup_url_validation(app)
        await startup_tracing(app, config_manager)
        await startup_redis(app, config_manager)
        await startup_derived_caches(config_manager)
        await startup_web_search(app, config_manager)
        await startup_mcp_servers(app, config_manager)
        await startup_background_services(app)
        await startup_circuit_breaker(app)
        await startup_provider_stats(app)
        await startup_provider_keys(app)
        await startup_provider_quota_cache(app)
        benchmark_task, benchmark_stop = await startup_benchmark_sync(app)
        yield
        # Cancel any in-flight background OpenResponses tasks (e.g. background
        # mode responses) so they do not outlive the event loop.
        background_tasks = runtime_services(app).background_tasks()
        for task in list(background_tasks):
            task.cancel()
        await asyncio.gather(*background_tasks, return_exceptions=True)
        await shutdown_benchmark_sync(benchmark_task, benchmark_stop)
        await shutdown_services(app)
    finally:
        restore_loop_handler()


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="LLM Proxy",
        description=("A proxy server that unifies different LLM providers to OpenAI format"),
        version=get_display_version(),
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    # All function middlewares are plain ASGI callables (api/middleware/asgi_utils.py):
    # Starlette's BaseHTTPMiddleware allocates a task group per request even for a
    # pass-through, which dominated tail latency under load.
    #
    # CORS origins are UI-managed and hot-reloadable; registered first so it sits
    # innermost among the function middlewares.
    app.add_middleware(CORSMiddleware)

    # ``add_middleware`` inserts at position 0, so registration order is the
    # reverse of execution order: model_restriction -> api_key_auth -> jwt_auth.
    app.add_middleware(ModelRestrictionMiddleware)
    app.add_middleware(ApiKeyAuthMiddleware)
    app.add_middleware(JWTAuthMiddleware)
    app.add_middleware(HttpLoggingMiddleware)
    app.add_middleware(FormEncodedMiddleware)

    app.add_middleware(ContextResetMiddleware)

    # The body limit must run before audit logging buffers the body; registered
    # after context_reset so it is the outermost of these layers.
    app.add_middleware(BodySizeLimitMiddleware)

    # Decompression runs before the body limit so the limit applies to the
    # decompressed body, and before form_encoded so a compressed form body is
    # still converted (Codex Desktop sends zstd).
    app.add_middleware(ContentEncodingMiddleware)

    # Security headers must be the outermost function-middleware layer so that
    # short-circuited 401/413/429 responses carry them too. The only layer further
    # out is MCPProxyMiddleware, which adds the same header set itself.
    app.add_middleware(SecurityHeadersMiddleware)

    from llm_proxy.api.middleware.rate_limiting import get_rate_limiter

    limiter = get_rate_limiter()
    # slowapi resolves the limiter by this exact ``app.state`` name; it is the
    # library's contract, not one of llm_proxy.services' slots.
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, rate_limit_exceeded_handler)

    # Registration import: protocol modules must register before routers are built.
    import_registered_protocol_modules()

    app.include_router(auth_router)
    app.include_router(invitations_public_router)
    app.include_router(invitations_router)
    app.include_router(passkeys_public_router)
    app.include_router(passkeys_router)
    app.include_router(two_factor_router)
    app.include_router(oauth_public_router)
    app.include_router(oauth_router)
    app.include_router(models_router)
    app.include_router(config_router)
    app.include_router(catalog_router)
    app.include_router(logs_router)
    app.include_router(api_keys_router)
    app.include_router(batches_router)  # /v1/files + /v1/batches (batch mode)
    app.include_router(health_router)
    app.include_router(mcp_router)
    app.include_router(mcp_public_router)
    app.include_router(openresponses_router)
    app.include_router(alpha_search_router)
    app.include_router(openresponses_ws_router)
    app.include_router(realtime_ws_router)  # OpenAI Realtime API WebSocket relay
    app.include_router(team_router)
    app.include_router(me_router)
    app.include_router(feedback_router)
    app.include_router(routing_export_router)
    app.include_router(me_tracing_router)
    app.include_router(system_router)

    # Pure ASGI mount: the MCP proxy runs outside FastAPI's middleware stack.
    app.mount("/servers", mcp_proxy_app, name="mcp_proxy")

    app.include_router(create_protocol_list_router())

    fast_path_registry: dict[str, FastPathEntry] = {}
    for router in create_all_protocol_routers(fast_path_registry=fast_path_registry):
        app.include_router(router)

    register_exception_handlers(app)

    static_dir = Path(__file__).parent.parent.parent.parent / "frontend" / "dist"
    if static_dir.exists():
        app.mount("/assets", ImmutableStaticFiles(directory=static_dir / "assets"), name="assets")

        # The resolved static root is the security boundary the request path
        # must not escape.
        static_root = static_dir.resolve()

        @app.get("/{full_path:path}")
        async def serve_frontend(full_path: str):
            return serve_frontend_response(static_root, full_path)

    # Overhead accounting (x-llm-proxy-overhead-duration-ms): wall time minus
    # upstream wait. Registered before MCPProxyMiddleware so it sits just inside
    # it and covers the whole function-middleware stack.
    app.add_middleware(OverheadHeaderMiddleware)

    # Compression sits just inside the MCP proxy short-circuit so /servers/* keeps
    # its own transport, and outside the rest so every API and static response
    # benefits. SSE, fonts and images are excluded by GZipMiddleware's defaults.
    app.add_middleware(GZipMiddleware, minimum_size=1024)

    # The MCP proxy must run before the main FastAPI middleware stack:
    # StreamableHTTPSessionManager creates its own anyio task groups, and wrapping
    # it in BaseHTTPMiddleware task groups corrupts cancel scopes.
    app.add_middleware(
        MCPProxyMiddleware,
        main_app=app,
        mcp_app=mcp_proxy_app,
    )

    # Installed on the router so it runs inside the middleware stack and
    # FastAPI's exception middleware. See llm_proxy.api.fast_path.
    install_protocol_fast_path(app, fast_path_registry)

    return app


def resolve_frontend_file(static_root: Path, full_path: str) -> Path:
    """Resolve a requested frontend path, confining it to ``static_root``.

    ASGI already percent-decodes the URL, so dot-dot segments are literal.
    """
    try:
        file_path = (static_root / full_path).resolve()
    except OSError, ValueError:
        raise NotFoundError(message="Requested file not found") from None

    try:
        file_path.relative_to(static_root)
    except ValueError:
        raise NotFoundError(message="Requested file not found") from None

    return file_path


def serve_frontend_response(static_root: Path, full_path: str) -> FileResponse:
    """Serve a file from ``static_root`` or fall back to index.html (SPA).

    Any path escaping ``static_root`` is answered with 404.
    """
    if full_path.startswith(("api/", "v1/")):
        raise NotFoundError(message="API endpoint not found")

    if full_path.startswith("servers/"):
        raise NotFoundError(message="MCP server endpoint not found")

    file_path = resolve_frontend_file(static_root, full_path)
    if file_path.exists() and file_path.is_file():
        # index.html names the hashed asset URLs, so it must never be cached,
        # including when requested directly rather than via the SPA fallback.
        if file_path.name == "index.html":
            return FileResponse(file_path, headers={"Cache-Control": "no-cache"})
        return FileResponse(file_path)

    index_path = resolve_frontend_file(static_root, "index.html")
    return FileResponse(index_path, headers={"Cache-Control": "no-cache"})


app = create_app()

__all__ = [
    "app",
    "create_app",
    "ImmutableStaticFiles",
    "resolve_frontend_file",
    "serve_frontend_response",
]
