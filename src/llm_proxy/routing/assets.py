"""Trained-asset deployment for the smart routing engine.

Vendored assets (structural Perceptron weights, Platt calibration params)
ship inside the package and are copied to a writable data dir on first use
so the routing engine can load them by path.
"""

import shutil
from pathlib import Path

import platformdirs

_ASSET_NAMES = (
    "model.json",
    "calibration_params.json",
    "semantic_head.bin",
)


def _package_assets_dir() -> Path:
    return Path(__file__).resolve().parent / "assets"


def _data_dir() -> Path:
    return Path(platformdirs.user_data_dir("llm-proxy", "llm-proxy")) / "routing-assets"


def data_dir() -> Path:
    """The routing-assets data directory (tests patch ``_data_dir``)."""
    return _data_dir()


def ensure_assets_deployed() -> Path:
    """Copy packaged assets to the data dir if missing; return that dir."""
    target = data_dir()
    target.mkdir(parents=True, exist_ok=True)
    src = _package_assets_dir()
    for name in _ASSET_NAMES:
        t = target / name
        src_file = src / name
        if not t.exists() and src_file.exists():
            shutil.copy2(src_file, t)
    return target


def asset_path(name: str) -> Path:
    """Return the deployed path for a named asset, deploying first."""
    return ensure_assets_deployed() / name
