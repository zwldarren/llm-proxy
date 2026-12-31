import struct

from llm_proxy.routing import assets

# Capture the real implementation before tests/routing/conftest.py monkeypatches
# ``assets.ensure_assets_deployed`` to return the package directory directly.
_REAL_ENSURE_ASSETS_DEPLOYED = assets.ensure_assets_deployed


def test_packaged_assets_present():
    base = assets._package_assets_dir()
    assert (base / "model.json").is_file()
    assert (base / "calibration_params.json").is_file()


def test_ensure_assets_deployed_copies_to_data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(assets, "_data_dir", lambda: tmp_path)
    deployed = _REAL_ENSURE_ASSETS_DEPLOYED()
    assert deployed == tmp_path
    assert (deployed / "model.json").is_file()
    assert (deployed / "calibration_params.json").is_file()


def test_ensure_assets_deployed_upgrades_older_lm2v_schema_but_keeps_same_version_hotswap(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(assets, "_data_dir", lambda: tmp_path)
    target = tmp_path / "semantic_head.bin"
    # Simulate an older v1 deployed asset.
    target.write_bytes(struct.pack("<4sHHI", b"LM2V", 1, 10, 0))
    _REAL_ENSURE_ASSETS_DEPLOYED()
    pkg = assets._package_assets_dir() / "semantic_head.bin"
    if assets._lm2v_version(pkg) and assets._lm2v_version(pkg) > 1:
        assert target.read_bytes() == pkg.read_bytes()

    # A same-version asset with fewer logits (e.g. 8-task k=12 vs 9-task k=13) upgrades.
    _is_lm2v, pkg_ver, pkg_k = assets._lm2v_header(pkg)
    assert pkg_ver is not None and pkg_k is not None
    if pkg_k > 12:
        target.write_bytes(struct.pack("<4sHHI", b"LM2V", pkg_ver, 12, 0))
        _REAL_ENSURE_ASSETS_DEPLOYED()
        assert target.read_bytes() == pkg.read_bytes()

    # A same-version, same-width (or newer) hot-swapped custom file must not be overwritten.
    custom = struct.pack("<4sHHI", b"LM2V", pkg_ver, pkg_k, 0) + b"custom-marker"
    target.write_bytes(custom)
    _REAL_ENSURE_ASSETS_DEPLOYED()
    assert target.read_bytes() == custom


def test_ensure_assets_deployed_repairs_truncated_lm2v_and_preserves_non_lm2v(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(assets, "_data_dir", lambda: tmp_path)
    pkg = assets._package_assets_dir() / "semantic_head.bin"
    target = tmp_path / "semantic_head.bin"

    for corrupt in (b"", b"LM", b"LM2V", b"LM2V\x03"):
        target.write_bytes(corrupt)
        _REAL_ENSURE_ASSETS_DEPLOYED()
        assert target.read_bytes() == pkg.read_bytes()

    custom_non_lm2v = b"custom-non-lm2v-asset"
    target.write_bytes(custom_non_lm2v)
    _REAL_ENSURE_ASSETS_DEPLOYED()
    assert target.read_bytes() == custom_non_lm2v
