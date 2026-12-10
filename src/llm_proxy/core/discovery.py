"""Auto-discovery of provider and serializer modules via importlib scanning."""

import importlib
import pkgutil
from collections.abc import Iterable
from pathlib import Path
from types import ModuleType


def discover_packages(
    package_name: str, package_path: str, exclude: Iterable[str] = ()
) -> list[str]:
    """Names of the sub-packages (not modules) found in ``package_path``."""
    path = Path(package_path)
    found = []
    for entry in sorted(path.iterdir()):
        if not entry.name.startswith("_") and entry.is_dir():
            init_file = entry / "__init__.py"
            if init_file.exists() and entry.name not in exclude:
                found.append(entry.name)
    return found


def import_all_from_package(
    package_name: str,
    submodule: str = "adapter",
    exclude: Iterable[str] = ("utils", "__pycache__"),
) -> list[ModuleType]:
    """Import ``{package_name}.{sub_pkg}.{submodule}`` from every sub-package.

    Only the package import itself may fail silently.
    """
    imported = []

    # Only the package import itself is allowed to fail silently.
    try:
        package = importlib.import_module(package_name)
    except Exception:
        return imported

    if not hasattr(package, "__path__"):
        return imported

    for _, name, is_pkg in pkgutil.iter_modules(package.__path__):
        if is_pkg and name not in exclude:
            try:
                mod = importlib.import_module(f"{package_name}.{name}.{submodule}")
                imported.append(mod)
            except ImportError:
                # Two tolerated cases: the submodule does not exist (most
                # providers have no ``serializer.py``), and the
                # serialization↔providers bootstrap cycle, where importing a
                # provider package runs its adapter while ``providers/base.py`` is
                # still partially initialized (the later scan from
                # ``providers/__init__`` completes registration). Any OTHER error
                # (e.g. the capability-mixin MRO check) propagates, so one broken
                # module cannot silently drop every provider after it.
                continue

    return imported


__all__ = ["discover_packages", "import_all_from_package"]
