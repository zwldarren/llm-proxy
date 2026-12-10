"""Shared helpers for tracing configuration endpoints.

Tracing is strictly per-user: everyone, admins included, manages their own
backends via ``/api/me/tracing``, and their config applies only to their own
requests. This module hosts the helpers (masked-secret preservation, config
shaping, SSRF validation) shared by the router and tests.
"""

import asyncio
import functools
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from llm_proxy.api.schemas.tracing import (
    TracingConfigRead,
    TracingConfigWrite,
    TracingProviderRead,
    _mask_settings,
)
from llm_proxy.http.client import validate_server_url, validate_url_format
from llm_proxy.observability.logger import get_logger
from llm_proxy.observability.tracing_config import TracingConfig, TracingProviderConfig

logger = get_logger(__name__)


def _is_masked_key(value: Any) -> bool:
    return isinstance(value, str) and "****" in value


def _restore_masked_dict(
    values: dict[str, Any],
    existing_values: dict[str, Any],
    context: str = "",
) -> dict[str, Any]:
    """Replace masked placeholders with stored values; unmatched keys are dropped."""
    result = {}
    for key, value in values.items():
        if _is_masked_key(value):
            if key in existing_values:
                result[key] = existing_values[key]
            else:
                logger.warning(
                    f"Masked{context} '{key}' has no existing counterpart; key will be dropped"
                )
            continue
        result[key] = value
    return result


def _preserve_masked_values(
    settings: dict[str, Any], existing_settings: dict[str, Any]
) -> dict[str, Any]:
    """Restore masked top-level and header values from the stored settings."""
    result = _restore_masked_dict(settings, existing_settings)

    headers = result.get("headers")
    existing_headers = existing_settings.get("headers")
    if isinstance(headers, dict):
        if not isinstance(existing_headers, dict):
            existing_headers = {}
        result["headers"] = _restore_masked_dict(headers, existing_headers, context=" header")

    return result


def _build_config_read(config_dict: dict) -> TracingConfigRead:
    """Build the read shape, masking secrets once; the write shape restores them."""
    config = TracingConfig.from_dict(config_dict)
    providers = [
        TracingProviderRead(
            provider=p.provider,
            name=p.name,
            enabled=p.enabled,
            settings=_mask_settings(p.settings),
        )
        for p in config.providers
    ]
    return TracingConfigRead(enabled=config.enabled, providers=providers)


#: Settings whose value is the URL the backend sends traces to: Langfuse's
#: ``base_url``, the OTLP collector's ``endpoint``, LangSmith's OTLP endpoint.
_URL_SETTING_KEYS: tuple[str, ...] = ("base_url", "endpoint")


def _validate_tracing_provider_urls(
    providers: list[TracingProviderConfig], *, allow_private_hosts: bool = True
) -> None:
    """Validate every tracing provider URL setting for SSRF.

    Admin-managed tracing may point at a private/self-hosted collector, so the
    default stays format-only. Self-service configs pass
    ``allow_private_hosts=False``: a viewer must not turn the exporter into a
    blind SSRF primitive. ``HTTP_ALLOWED_HOSTS`` still permits specific internal
    hosts.
    """
    for provider in providers:
        for key in _URL_SETTING_KEYS:
            url = provider.settings.get(key)
            if not url or not isinstance(url, str):
                continue
            label = f"tracing provider '{provider.name}' {key}"
            if allow_private_hosts:
                validate_url_format(url, label=label)
            else:
                validate_server_url(url, label=label, fail_closed=True)


async def _validate_tracing_provider_urls_async(
    providers: list[TracingProviderConfig],
    *,
    allow_private_hosts: bool = True,
    executor: ThreadPoolExecutor | None = None,
) -> None:
    """Run URL validation on the lifespan-owned executor; DNS resolution blocks.

    A caller without an executor (tests, early startup) resolves on the loop's
    default one.
    """
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(
        executor,
        functools.partial(
            _validate_tracing_provider_urls,
            providers,
            allow_private_hosts=allow_private_hosts,
        ),
    )


def build_persisted_tracing_dict(
    config_data: TracingConfigWrite,
    existing_config: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build the dict to persist, restoring ``****`` values from the stored config."""
    existing_providers: list[TracingProviderConfig] = []
    if existing_config:
        existing_providers = TracingConfig.from_dict(existing_config).providers

    existing_by_name: dict[str, TracingProviderConfig] = {}
    duplicate_names: set[str] = set()
    for ep in existing_providers:
        if ep.name in existing_by_name:
            duplicate_names.add(ep.name)
        existing_by_name[ep.name] = ep

    incoming_names: list[str] = [p.name for p in config_data.providers]
    if len(incoming_names) != len(set(incoming_names)):
        logger.warning(f"Duplicate provider names detected in incoming config: {incoming_names}")

    def _find_existing_settings(p, idx):
        """Stored settings by name, or by position when the name is duplicated."""
        if p.name in existing_by_name and p.name not in duplicate_names:
            return existing_by_name[p.name].settings
        if idx < len(existing_providers):
            if p.name in duplicate_names:
                logger.warning(
                    f"Duplicate provider name '{p.name}' detected; falling back to "
                    f"index-based matching for masked value preservation"
                )
            return existing_providers[idx].settings
        return None

    providers: list[dict[str, Any]] = []
    for idx, p in enumerate(config_data.providers):
        settings = dict(p.settings)
        existing = _find_existing_settings(p, idx)
        if existing is not None:
            settings = _preserve_masked_values(settings, existing)

        providers.append(
            {
                "provider": p.provider,
                "name": p.name,
                "enabled": p.enabled,
                "settings": settings,
            }
        )

    return {"enabled": config_data.enabled, "providers": providers}


__all__ = [
    "_build_config_read",
    "_preserve_masked_values",
    "_validate_tracing_provider_urls_async",
    "build_persisted_tracing_dict",
]
