"""Dialect vocabulary and lane-root derivation — no network, no catalog."""

import pytest

from llm_proxy.providers.opencode.dialect import (
    Dialect,
    derive_dialect_roots,
    derive_models_url,
    dialect_from_npm,
)

CONSOLE_BASE = "https://opencode.ai/inference/v1"
ZEN_BASE = "https://opencode.ai/zen/v1"
GO_ZEN_BASE = "https://opencode.ai/zen/go/v1"
GO_CONSOLE_BASE = "https://opencode.ai/inference/go/v1"
V2_CONSOLE_BASE = "https://opencode.ai/inference"
V2_GO_BASE = "https://opencode.ai/inference/go"


class TestDialectFromNpm:
    """The catalog's own ``provider.npm`` marker is the only dialect source."""

    @pytest.mark.parametrize(
        ("npm", "expected"),
        [
            ("@ai-sdk/openai", Dialect.RESPONSES),
            ("@ai-sdk/anthropic", Dialect.ANTHROPIC),
            ("@ai-sdk/google", Dialect.GOOGLE),
            ("@ai-sdk/openai-compatible", Dialect.CHAT),
            ("@ai-sdk/mistral", Dialect.CHAT),
        ],
    )
    def test_known_markers(self, npm: str, expected: Dialect):
        assert dialect_from_npm(npm) is expected

    @pytest.mark.parametrize("npm", [None, "", "@ai-sdk/unknown"])
    def test_unlisted_markers_degrade_to_the_universal_lane(self, npm: str | None):
        """An unlisted marker is not a model guess: it is the lane's universal
        dialect, the one every lane serves for every model."""
        assert dialect_from_npm(npm) is Dialect.CHAT


class TestDeriveDialectRoots:
    """The v2 roots prefix every dialect (chat included); the legacy ones do not."""

    @pytest.mark.parametrize("base", [V2_CONSOLE_BASE, V2_GO_BASE])
    def test_v2_lane_roots(self, base: str):
        roots = derive_dialect_roots(base)
        assert roots[Dialect.CHAT] == f"{base}/openai/v1"
        assert roots[Dialect.RESPONSES] == f"{base}/openai/v1"
        assert roots[Dialect.ANTHROPIC] == f"{base}/anthropic/v1"
        assert roots[Dialect.GOOGLE] == f"{base}/google/v1beta"
        assert roots[Dialect.SYSTEMONE] == f"{base}/systemone/v1"

    def test_v2_lane_trailing_slash(self):
        roots = derive_dialect_roots(f"{V2_GO_BASE}/")
        assert roots[Dialect.ANTHROPIC] == f"{V2_GO_BASE}/anthropic/v1"

    def test_console_lane(self):
        roots = derive_dialect_roots(CONSOLE_BASE)
        assert roots[Dialect.CHAT] == CONSOLE_BASE
        assert roots[Dialect.RESPONSES] == "https://opencode.ai/inference/openai/v1"
        assert roots[Dialect.ANTHROPIC] == "https://opencode.ai/inference/anthropic/v1"
        assert roots[Dialect.GOOGLE] == "https://opencode.ai/inference/google/v1beta"
        assert roots[Dialect.SYSTEMONE] == "https://opencode.ai/inference/systemone/v1"

    @pytest.mark.parametrize("base", [ZEN_BASE, GO_ZEN_BASE, GO_CONSOLE_BASE])
    def test_flat_lanes(self, base: str):
        roots = derive_dialect_roots(base)
        assert set(roots.values()) == {base}

    def test_trailing_slash_still_matches_the_console_lane(self):
        roots = derive_dialect_roots(f"{CONSOLE_BASE}/")
        assert roots[Dialect.ANTHROPIC] == "https://opencode.ai/inference/anthropic/v1"

    def test_a_relay_host_is_flat(self):
        """A mirror host cannot be assumed to mirror the path layout;
        ``endpoint_base_urls`` overrides are the operator's control there."""
        roots = derive_dialect_roots("https://mirror.example.com/inference/v1")
        assert set(roots.values()) == {"https://mirror.example.com/inference/v1"}


class TestDeriveModelsUrl:
    """The model list is versioned under the v2 lane roots, flat elsewhere."""

    @pytest.mark.parametrize("base", [V2_CONSOLE_BASE, V2_GO_BASE])
    def test_v2_lanes(self, base: str):
        assert derive_models_url(base) == f"{base}/v1/models"

    def test_v2_lane_trailing_slash(self):
        assert derive_models_url(f"{V2_GO_BASE}/") == f"{V2_GO_BASE}/v1/models"

    @pytest.mark.parametrize("base", [CONSOLE_BASE, ZEN_BASE, GO_ZEN_BASE, GO_CONSOLE_BASE])
    def test_legacy_lanes(self, base: str):
        assert derive_models_url(base) == f"{base}/models"

    def test_a_relay_host_keeps_the_flat_shape(self):
        assert (
            derive_models_url("https://mirror.example.com/inference/go")
            == "https://mirror.example.com/inference/go/models"
        )
