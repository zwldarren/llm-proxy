"""Trained-asset deployment for the smart routing engine.

Vendored assets (structural Perceptron weights, Platt calibration params)
ship inside the package and are copied to a writable data dir on first use
so the routing engine can load them by path.
"""

import os
import shutil
import struct
import tempfile
from pathlib import Path

import platformdirs

_ASSET_NAMES = (
    "model.json",
    "calibration_params.json",
    "semantic_head.bin",
)
_LM2V_MAGIC = b"LM2V"


def _lm2v_header(path: Path) -> tuple[bool, int | None, int | None]:
    """Return ``(is_lm2v, version, k)``; truncated LM2V files return ``(True, None, None)``."""
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            header = fh.read(8)
    except OSError:
        return False, None, None
    if len(header) < 4:
        if size == 0 or (header and _LM2V_MAGIC.startswith(header)):
            return True, None, None
        return False, None, None
    if header[:4] != _LM2V_MAGIC:
        return False, None, None
    if len(header) < 8:
        return True, None, None
    version, k = struct.unpack_from("<HH", header, 4)
    return True, int(version), int(k)


def _lm2v_version(path: Path) -> int | None:
    _is_lm2v, version, _k = _lm2v_header(path)
    return version


def _needs_schema_upgrade(src_file: Path, target_file: Path) -> bool:
    """Upgrade a deployed LM2V asset when its format version or logit width trails the package.

    Preserves operator hot-swaps on the same or newer schema, and repairs
    truncated/empty LM2V files. Non-LM2V custom files are left untouched.
    """
    is_src_lm2v, src_ver, src_k = _lm2v_header(src_file)
    if not is_src_lm2v or src_ver is None or src_k is None:
        return False
    is_lm2v, dst_ver, dst_k = _lm2v_header(target_file)
    if not is_lm2v:
        return False
    if dst_ver is None or dst_k is None:
        return True
    if dst_ver < src_ver:
        return True
    return dst_ver == src_ver and dst_k < src_k


def _atomic_copy(src_file: Path, target: Path) -> None:
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        shutil.copy2(src_file, tmp)
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _package_assets_dir() -> Path:
    return Path(__file__).resolve().parent / "assets"


def _data_dir() -> Path:
    return Path(platformdirs.user_data_dir("llm-proxy", "llm-proxy")) / "routing-assets"


def data_dir() -> Path:
    """The routing-assets data directory (tests patch ``_data_dir``)."""
    return _data_dir()


def ensure_assets_deployed() -> Path:
    """Copy packaged assets to the data dir if missing or format-outdated; return that dir."""
    target = data_dir()
    target.mkdir(parents=True, exist_ok=True)
    src = _package_assets_dir()
    for name in _ASSET_NAMES:
        t = target / name
        src_file = src / name
        if not src_file.exists():
            continue
        if not t.exists() or _needs_schema_upgrade(src_file, t):
            _atomic_copy(src_file, t)
    return target


def asset_path(name: str) -> Path:
    """Return the deployed path for a named asset, deploying first."""
    return ensure_assets_deployed() / name
