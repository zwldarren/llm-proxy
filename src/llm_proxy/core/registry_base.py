"""Thread-safe registry base classes for name-keyed lookup tables."""

import importlib
from collections.abc import Callable, Iterable
from threading import RLock
from typing import TypeVar

from llm_proxy.core.exceptions import ConfigurationError

T = TypeVar("T")


class ThreadSafeRegistry[T]:
    """Name-keyed store whose operations are serialized by an RLock."""

    def __init__(self) -> None:
        self._registry: dict[str, T] = {}
        self._lock = RLock()

    def register(self, name: str, value: T) -> None:
        with self._lock:
            self._registry[name] = value

    def get(self, name: str) -> T | None:
        with self._lock:
            return self._registry.get(name)

    def list_all(self) -> list[str]:
        with self._lock:
            return list(self._registry.keys())

    def get_all(self) -> dict[str, T]:
        """Return a shallow copy, so callers cannot mutate the store."""
        with self._lock:
            return dict(self._registry)

    def clear(self) -> None:
        with self._lock:
            self._registry.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._registry)

    def __contains__(self, name: str) -> bool:
        with self._lock:
            return name in self._registry


class CachedRegistry[I]:
    """Thread-safe class registry with singleton instance caching.

    Classes register under canonical lowercase names; instances are created
    lazily, cached and reused (serializers are stateless). On a miss, optional
    ``import_locations`` are imported in order, which triggers decorator-based
    registration. ``label`` names the registry in miss errors.

    The instance lock is reentrant: on-demand imports run module-level code and
    adapter modules call back into ``get()`` at import time, so a plain ``Lock``
    would self-deadlock the same thread (ADR-0004).
    """

    def __init__(
        self,
        *,
        label: str,
        import_locations: Callable[[str], Iterable[str]] | None = None,
        post_create: Callable[[I, str], None] | None = None,
    ) -> None:
        self._label = label
        self._classes: ThreadSafeRegistry[type[I]] = ThreadSafeRegistry()
        self._instances: dict[str, I] = {}
        self._lock = RLock()
        self._import_locations = import_locations
        self._post_create = post_create

    @staticmethod
    def canonical(name: str) -> str:
        """Return the canonical (lowercase) form of a registry key."""
        return name.lower()

    def register(self, name: str, cls: type[I]) -> type[I]:
        """Register a class under the canonical name; returns it unchanged."""
        self._classes.register(self.canonical(name), cls)
        return cls

    def get_class(self, name: str) -> type[I] | None:
        return self._classes.get(self.canonical(name))

    def list_all(self) -> list[str]:
        return self._classes.list_all()

    def get(self, name: str) -> I:
        """Return the cached singleton, importing on a miss.

        Raises ``ConfigurationError`` when the name is not registered, either
        before or after the imports.
        """
        canonical = self.canonical(name)
        cached = self._instances.get(canonical)
        if cached is not None:
            return cached

        with self._lock:
            cached = self._instances.get(canonical)
            if cached is not None:
                return cached

            cls = self._classes.get(canonical)
            imported = False
            if cls is None and self._import_locations is not None:
                for location in self._import_locations(canonical):
                    try:
                        importlib.import_module(location)
                        imported = True
                    except ModuleNotFoundError:
                        continue
                    cls = self._classes.get(canonical)
                    if cls is not None:
                        break

            if cls is None:
                available = ", ".join(sorted(self.list_all())) or "none"
                if imported:
                    raise ConfigurationError(
                        message=f"Serializer module for '{name}' exists but did not "
                        f"register any {self._label}. Available: {available}"
                    )
                raise ConfigurationError(
                    message=f"No {self._label} registered for '{name}'. Available: {available}"
                )

            instance = cls()
            if self._post_create is not None:
                self._post_create(instance, canonical)
            self._instances[canonical] = instance
            return instance
