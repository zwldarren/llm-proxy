"""Routing test isolation.

The classifier loader prefers the operator's hot-swap artifact
(``model_online.json`` in the user data dir) over the packaged asset, and
routing assets are deployed to the operator's data dir where a stale copy can
shadow the shipped one. Tests must measure the SHIPPED model: whatever a
developer has installed locally is operator state, not repo behavior. The
autouse fixture points the loaders at paths that never exist, and pins asset
deployment to the packaged directory, so the packaged assets are always the
ones under test.
"""

from pathlib import Path

import platformdirs
import pytest

from llm_proxy.routing import assets


@pytest.fixture(autouse=True)
def _pin_classifier_to_packaged_asset(monkeypatch: pytest.MonkeyPatch):
    # The path is derived from the user data dir but named so it can never
    # exist; the loader then falls back to the packaged asset.
    never = (
        Path(platformdirs.user_data_dir("llm-proxy", "llm-proxy"))
        / "routing-assets"
        / "no-hot-swap-in-tests.json"
    )
    monkeypatch.setattr(
        "llm_proxy.routing.classifier._get_online_model_path",
        lambda: never,
    )
    monkeypatch.setattr(
        "llm_proxy.routing.decision.calibration._get_online_calibration_path",
        lambda: never,
    )
    # A model or calibrator may already be cached in the module global from an
    # earlier test; reset them so the loader re-resolves with the pinned path.
    monkeypatch.setattr("llm_proxy.routing.classifier._model", None)
    monkeypatch.setattr("llm_proxy.routing.classifier._model_load_attempted", False)
    monkeypatch.setattr("llm_proxy.routing.api._calibrator", None)
    # Deploy package assets instead of whatever sits in the user data dir, and
    # drop the semantic signal cache so it reloads from the packaged binary.
    monkeypatch.setattr(
        "llm_proxy.routing.assets.ensure_assets_deployed",
        assets._package_assets_dir,
    )
    monkeypatch.setattr("llm_proxy.routing.semantic_local._default_signal", None)
    monkeypatch.setattr("llm_proxy.routing.semantic_local._default_loaded", False)
