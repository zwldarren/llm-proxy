"""Provider serializer registry, separate from the protocol serializer registry.

Thin facade over ``CachedRegistry`` (``core/registry_base``).
"""

from collections.abc import Callable
from typing import TYPE_CHECKING, overload

from llm_proxy.core.registry_base import CachedRegistry
from llm_proxy.observability.logger import get_logger

if TYPE_CHECKING:
    from llm_proxy.serialization.providers.base import ProviderSerializer

logger = get_logger(__name__)

ProviderSerializerClass = type["ProviderSerializer"]


def _import_locations(name: str) -> tuple[str, str]:
    """On-demand import candidates for a provider serializer.

    Family dialect serializers live next to their dialect knowledge
    (ADR-0003); provider-local ones stay in providers/.
    """
    return (
        f"llm_proxy.providers.{name}.serializer",
        f"llm_proxy.serialization.{name}.serializer",
    )


def _post_create(instance: ProviderSerializer, name: str) -> None:
    instance._registered_provider_name = name


_serializers = CachedRegistry["ProviderSerializer"](
    label="provider serializer",
    import_locations=_import_locations,
    post_create=_post_create,
)


@overload
def register_provider_serializer(
    name: str,
    serializer_cls: ProviderSerializerClass,
) -> ProviderSerializerClass: ...


@overload
def register_provider_serializer(
    name: str,
    serializer_cls: None = None,
) -> Callable[[ProviderSerializerClass], ProviderSerializerClass]: ...


def register_provider_serializer(
    name: str,
    serializer_cls: ProviderSerializerClass | None = None,
) -> Callable[[ProviderSerializerClass], ProviderSerializerClass] | ProviderSerializerClass:
    """Register a provider serializer class under *name* (decorator or direct call)."""

    def decorator(cls: ProviderSerializerClass) -> ProviderSerializerClass:
        _serializers.register(name, cls)
        logger.debug(
            f"Registered provider serializer '{_serializers.canonical(name)}' "
            f"from {cls.__module__}.{cls.__name__}"
        )
        return cls

    if serializer_cls is not None:
        return decorator(serializer_cls)
    return decorator


def get_provider_serializer(name: str) -> ProviderSerializer:
    """Provider serializer instance by name; instances are cached and stateless.

    Auto-discovery: with no registration for *name*, the registry imports
    ``llm_proxy.providers.{name}.serializer`` then
    ``llm_proxy.serialization.{name}.serializer`` on demand, running their
    ``@register_provider_serializer`` decorators first. Names are
    case-insensitive. Raises ``ConfigurationError`` when nothing is registered.
    """
    return _serializers.get(name)


__all__ = [
    "register_provider_serializer",
    "get_provider_serializer",
]
