"""Request-free adapter construction and internal out-of-band provider calls.

An internal caller (the routing judge, ADR-0018) has a ``ProxyConfig``, a model
name and ``app_state``, but no ``Request``; the request-free half of adapter
construction lives here so ``routing`` never imports ``api``. Such calls are
invisible to the pipeline: not traced, billed, or logged. Two rules follow from
sharing infrastructure with client traffic: the caller owns the deadline (one
attempt, no retry), and these helpers never record a circuit-breaker failure.
"""

import asyncio
import time
from dataclasses import dataclass

from llm_proxy.config.types.model import ModelConfig, ProviderSelectionStrategy
from llm_proxy.config.types.provider import ProviderConfig
from llm_proxy.core.adapter import BaseAdapter, get_adapter, list_providers
from llm_proxy.core.circuit_breaker import CircuitBreakerStore
from llm_proxy.core.errors.classification import is_key_level_status
from llm_proxy.core.exceptions import (
    AdapterNotFoundError,
    ConfigurationError,
    NotFoundError,
    ValidationError,
)
from llm_proxy.core.provider_keys import ProviderKeyRuntime
from llm_proxy.core.provider_selector import ProviderSelectionResult, create_provider_selector
from llm_proxy.core.provider_stats import ProviderStatsStore
from llm_proxy.http.client import AsyncSession, ProviderHTTPClientManager
from llm_proxy.models.systemone import InternalSystemOneRequest, InternalSystemOneResponse
from llm_proxy.observability.logger import get_logger

logger = get_logger(__name__)

#: Default deadline for an internal call; the caller is holding a client open.
DEFAULT_INTERNAL_DEADLINE_S = 3.0

#: Attempts for an internal call (no retries). ``RetryPolicy`` counts attempts,
#: so ``0`` would never try at all.
INTERNAL_CALL_ATTEMPTS = 1

#: Grace period for closing a client this call opened; it must not stall the client.
INTERNAL_CLOSE_TIMEOUT_S = 1.0


@dataclass(frozen=True)
class InternalCallOutcome:
    """What an internal call returned, or how it failed.

    Failure is data: the caller's fallback (for the judge, "the ensemble
    decides") treats every failure mode identically.
    """

    response: InternalSystemOneResponse | None = None
    error: str | None = None
    latency_ms: float = 0.0
    provider_name: str | None = None
    provider_model_name: str | None = None

    @property
    def ok(self) -> bool:
        """True when a response came back."""
        return self.response is not None


def build_provider_adapter(
    provider_name: str,
    provider_config: ProviderConfig,
    http_client: AsyncSession | None = None,
    unknown_fields_policy: str | None = None,
    unsupported_block_policy: str | None = None,
    http_client_manager: ProviderHTTPClientManager | None = None,
    max_retries: int = 3,
    api_key: str | None = None,
) -> BaseAdapter:
    """Build a provider adapter from configuration alone, with no ``Request``.

    With neither client nor manager the adapter opens its own unpooled client;
    pass the shared manager when one is available.
    """
    if not provider_config.type or not provider_config.type.strip():
        raise ValidationError(
            message=(
                f"Provider '{provider_name}' has no type configured. "
                f"Please ensure provider_config.type is set (e.g., 'ollama', 'openai')."
            ),
        )

    try:
        return get_adapter(
            provider_config.type,
            provider_name=provider_name,
            api_key=api_key if api_key is not None else provider_config.get_api_key(),
            base_url=provider_config.base_url,
            timeout=provider_config.timeout,
            max_retries=max_retries,
            custom_headers=provider_config.custom_headers,
            parameter_overrides=provider_config.parameter_overrides,
            endpoint_base_urls=provider_config.endpoint_base_urls,
            # Kill switch for native-protocol endpoints; adapters read it from
            # ``AdapterConfig.extra``.
            native_passthrough=provider_config.metadata.get("native_passthrough", True),
            # Gemini API dialect ("generate_content" default or "interactions").
            api_variant=provider_config.metadata.get("api_variant", "generate_content"),
            # models.dev catalog the OpenCode adapter resolves wire dialects from.
            opencode_catalog_url=provider_config.metadata.get("opencode_catalog_url"),
            # App-attribution identity (OpenRouter's HTTP-Referer / title).
            app_attribution=provider_config.app_attribution.model_dump(),
            unknown_fields_policy=unknown_fields_policy,
            unsupported_block_policy=unsupported_block_policy,
            http_client=http_client,
            http_client_manager=http_client_manager,
        )
    except AdapterNotFoundError as e:
        raise NotFoundError(
            message=f"Provider '{provider_name}' not found. Available: {list_providers()}",
        ) from e
    except ConfigurationError:
        raise
    except Exception as e:
        raise ConfigurationError(
            message=f"Failed to create provider adapter: {e}",
        ) from e


def select_internal_provider(
    model_config: ModelConfig,
    provider_configs: dict[str, ProviderConfig],
    *,
    circuit_breaker: CircuitBreakerStore | None = None,
    stats_store: ProviderStatsStore | None = None,
    key_runtime: ProviderKeyRuntime | None = None,
) -> ProviderSelectionResult | None:
    """Pick the first available provider for a model, without HTTP or Redis.

    Plain ``RANDOM``: an internal call has no session affinity and no fallback
    walk; the caller falls back to its own default instead. The breaker view is
    read-only (``acquire_probe=False``) and failures are never recorded, so a
    judge timeout cannot mark a provider unhealthy for real traffic (ADR-0018).
    """
    selector = create_provider_selector(
        model_config=model_config,
        provider_configs=provider_configs,
        key_runtime=key_runtime if key_runtime is not None else ProviderKeyRuntime(),
        circuit_breaker=circuit_breaker,
        strategy=ProviderSelectionStrategy.RANDOM,
        stats_store=stats_store,
        default_max_retries=INTERNAL_CALL_ATTEMPTS,
    )
    return selector.select_next_provider(acquire_probe=False)


async def call_systemone(
    request: InternalSystemOneRequest,
    *,
    model_config: ModelConfig | None,
    provider_configs: dict[str, ProviderConfig],
    http_client: AsyncSession | None = None,
    http_client_manager: ProviderHTTPClientManager | None = None,
    circuit_breaker: CircuitBreakerStore | None = None,
    stats_store: ProviderStatsStore | None = None,
    key_runtime: ProviderKeyRuntime | None = None,
    unknown_fields_policy: str | None = None,
    unsupported_block_policy: str | None = None,
    deadline_s: float = DEFAULT_INTERNAL_DEADLINE_S,
) -> InternalCallOutcome:
    """Evaluate a System One request inside a hard deadline, never raising.

    A key-level failure may rotate to the next key of the same provider within the
    same deadline; provider-level failures are not retried (ADR-0018).
    """
    started = time.perf_counter()
    if model_config is None:
        return InternalCallOutcome(error="unknown model", latency_ms=0.0)

    selector = create_provider_selector(
        model_config=model_config,
        provider_configs=provider_configs,
        key_runtime=key_runtime if key_runtime is not None else ProviderKeyRuntime(),
        circuit_breaker=circuit_breaker,
        strategy=ProviderSelectionStrategy.RANDOM,
        stats_store=stats_store,
        default_max_retries=INTERNAL_CALL_ATTEMPTS,
    )
    selection = selector.select_next_provider(acquire_probe=False)
    if selection is None:
        return InternalCallOutcome(
            error="no available provider",
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )

    # An adapter built without a client opens and owns one; resolve the pooled
    # session first so it does not leak a client of its own.
    owns_client = http_client is None
    http_client_resolved = http_client
    response: InternalSystemOneResponse | None = None
    failure: Exception | None = None
    try:
        if http_client_resolved is None and http_client_manager is not None:
            http_client_resolved = await http_client_manager.get_client(selection.provider_name)
            owns_client = False
        async with asyncio.timeout(deadline_s):
            while True:
                adapter = build_provider_adapter(
                    selection.provider_name,
                    selection.provider_config,
                    http_client=http_client_resolved,
                    unknown_fields_policy=unknown_fields_policy,
                    unsupported_block_policy=unsupported_block_policy,
                    http_client_manager=http_client_manager,
                    # One attempt, never a retry: a retry inside a client's request
                    # is a stall.
                    max_retries=INTERNAL_CALL_ATTEMPTS,
                    api_key=selection.api_key,
                )
                try:
                    response = await adapter.systemone(request)
                    break
                except Exception as exc:  # noqa: BLE001 - classify and maybe rotate key
                    status = getattr(exc, "status_code", None)
                    if is_key_level_status(status):
                        selector.record_key_failure(exc, status)
                        if selector.has_next_key():
                            next_selection = selector.select_next_key()
                            if next_selection is not None:
                                selection = next_selection
                                failure = None
                                continue
                    failure = exc
                    break
                finally:
                    if owns_client:
                        try:
                            await asyncio.wait_for(
                                adapter.close(), timeout=INTERNAL_CLOSE_TIMEOUT_S
                            )
                        except Exception:  # noqa: BLE001 - cleanup failure is not fatal
                            logger.debug("internal call client close failed", exc_info=True)
    except TimeoutError:
        # The caller's deadline, not the transport's minutes-long read timeout.
        return InternalCallOutcome(
            error=f"deadline exceeded ({deadline_s:g}s)",
            latency_ms=(time.perf_counter() - started) * 1000.0,
            provider_name=selection.provider_name,
            provider_model_name=selection.provider_model_name,
        )
    except Exception as exc:  # noqa: BLE001 - an internal failure is an abstention
        failure = exc

    if failure is not None or response is None:
        detail = str(failure).strip() if failure is not None else ""
        return InternalCallOutcome(
            error=(
                f"{failure.__class__.__name__}: {detail}"
                if failure is not None and detail
                else (failure.__class__.__name__ if failure is not None else "empty response")
            ),
            latency_ms=(time.perf_counter() - started) * 1000.0,
            provider_name=selection.provider_name,
            provider_model_name=selection.provider_model_name,
        )

    return InternalCallOutcome(
        response=response,
        latency_ms=(time.perf_counter() - started) * 1000.0,
        provider_name=selection.provider_name,
        provider_model_name=selection.provider_model_name,
    )


__all__ = [
    "DEFAULT_INTERNAL_DEADLINE_S",
    "INTERNAL_CALL_ATTEMPTS",
    "INTERNAL_CLOSE_TIMEOUT_S",
    "InternalCallOutcome",
    "build_provider_adapter",
    "call_systemone",
    "select_internal_provider",
]
