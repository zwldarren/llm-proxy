"""Configuration management API endpoints; aggregates the config sub-routers."""

from fastapi import APIRouter

from llm_proxy.api.routers.config.circuit_breaker import (
    router as circuit_breaker_router,
)
from llm_proxy.api.routers.config.metadata import router as metadata_router
from llm_proxy.api.routers.config.models import (
    public_router as models_public_router,
)
from llm_proxy.api.routers.config.models import router as models_router
from llm_proxy.api.routers.config.pricing import router as pricing_router
from llm_proxy.api.routers.config.provider_models import (
    router as provider_models_router,
)
from llm_proxy.api.routers.config.provider_oauth import (
    public_router as provider_oauth_public_router,
)
from llm_proxy.api.routers.config.provider_oauth import (
    router as provider_oauth_router,
)
from llm_proxy.api.routers.config.provider_quota import (
    router as provider_quota_router,
)
from llm_proxy.api.routers.config.providers import (
    router as providers_router,
)
from llm_proxy.api.routers.config.server import router as server_router

# Sub-routers carry their own auth dependencies.
router = APIRouter(
    prefix="/api/config",
    tags=["configuration"],
)

# More specific routes must register before greedy ones: provider_oauth,
# provider_models and provider_quota paths must match before providers_router's
# catch-all.
router.include_router(provider_oauth_public_router)
router.include_router(provider_oauth_router)
router.include_router(provider_models_router)
router.include_router(provider_quota_router)
router.include_router(providers_router)
router.include_router(models_router)
router.include_router(models_public_router)
router.include_router(server_router)
router.include_router(circuit_breaker_router)
router.include_router(pricing_router)
router.include_router(metadata_router)

__all__ = ["router"]
