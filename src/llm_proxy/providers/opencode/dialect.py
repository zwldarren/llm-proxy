"""Upstream wire dialects of the OpenCode gateway, and how to pick one.

The gateway exposes each model family on the wire its upstream speaks natively:
Chat Completions (DeepSeek, GLM, Kimi, MiniMax, Mistral, free models), OpenAI
Responses (GPT, Grok, Muse), Anthropic Messages (Claude, Qwen Plus/Flash), Google
generateContent (Gemini) and System One (Jev). The dialect is per-model data, not
per-family truth (``minimax-m2.7`` is Chat Completions on Console and Anthropic
Messages on Go), so it comes from the models.dev catalog
(:mod:`llm_proxy.providers.opencode.catalog`).

There is deliberately no model-id inference: a wrong guess does not fail loudly,
because the gateway also serves every model on Chat Completions, and a
Responses-native model routed there stalls after a pre-tool commentary turn
(``finish_reason: stop``). The adapter resolves the dialect from the catalog before
the conversion plan runs and reports "unresolved" when the catalog has no answer;
unresolved is not "chat" (see ``OpenCodeGatewayAdapter.native_streaming_veto``).
When nothing is known, :data:`DEFAULT_DIALECT` is the documented universal one.
"""

import re
from enum import StrEnum

#: The v2 lane roots: ``/inference`` (pay-as-you-go) and ``/inference/go``
#: (subscription). Each dialect hangs off its own segment there (``/openai/v1``,
#: ``/anthropic/v1``, ``/google/v1beta``, ``/systemone/v1``) and the model list
#: moves to ``<root>/v1/models``. Chat shares the OpenAI segment with Responses, so
#: unlike the legacy ``/inference/v1`` root it is not served at the base URL.
_V2_LANE_RE = re.compile(r"^(?P<root>https?://(?:[^/@]+\.)?opencode\.ai/inference(?:/go)?)/?$")

#: The legacy Console root prefixes the non-chat dialects into the path
#: (``/inference/<dialect>/<version>/...``) but keeps Chat Completions at the base;
#: the Zen (``/zen/v1``) and legacy Go roots keep every dialect on one flat base.
#: Only these documented shapes trigger derivation; mirrors derive flat paths, and
#: ``endpoint_base_urls`` overrides win over all of it.
_CONSOLE_LANE_RE = re.compile(r"^https?://(?:[^/@]+\.)?opencode\.ai/inference/v1/?$")


class Dialect(StrEnum):
    """The upstream wire dialect a model is served on."""

    CHAT = "chat"
    RESPONSES = "responses"
    ANTHROPIC = "anthropic"
    GOOGLE = "google"
    SYSTEMONE = "systemone"


#: models.dev ``provider.npm`` values mapped to the dialect the gateway serves the
#: model on. ``@ai-sdk/mistral`` maps to Chat Completions because the gateway's own
#: endpoint table lists Mistral there. Anything unlisted degrades to Chat Completions.
NPM_DIALECTS: dict[str, Dialect] = {
    "@ai-sdk/openai": Dialect.RESPONSES,
    "@ai-sdk/anthropic": Dialect.ANTHROPIC,
    "@ai-sdk/google": Dialect.GOOGLE,
    "@ai-sdk/openai-compatible": Dialect.CHAT,
    "@ai-sdk/mistral": Dialect.CHAT,
}

#: Dialects that speak a chat-completion-shaped request. System One is not one of
#: them: a Jev model never takes a chat body, and the adapter rejects such requests
#: with a pointer at the System One endpoint instead of shipping an upstream 400.
CHAT_CAPABLE: frozenset[Dialect] = frozenset(
    {Dialect.CHAT, Dialect.RESPONSES, Dialect.ANTHROPIC, Dialect.GOOGLE}
)

#: The dialect every lane serves for every model, and so the only safe request
#: shape when the catalog has no answer: documented by the gateway's own endpoint
#: table, a property of the lane rather than a guess about the model.
DEFAULT_DIALECT = Dialect.CHAT

#: models.dev provider entries keyed by lane: Console pay-as-you-go and Go.
CATALOG_ENTRY_CONSOLE = "opencode"
CATALOG_ENTRY_GO = "opencode-go"


def dialect_from_npm(npm: str | None) -> Dialect:
    """Map a models.dev ``provider.npm`` marker onto a gateway dialect."""
    if not npm:
        return DEFAULT_DIALECT
    return NPM_DIALECTS.get(npm, DEFAULT_DIALECT)


def _normalize_base(base_url: str | None) -> str:
    """A configured base URL without surrounding space or a trailing slash."""
    return (base_url or "").strip().rstrip("/")


def _v2_root(base: str) -> str | None:
    """The v2 lane root ``base`` names, or None when it names a legacy one."""
    match = _V2_LANE_RE.match(base)
    return match.group("root") if match else None


def derive_dialect_roots(base_url: str | None) -> dict[Dialect, str]:
    """Derive the per-dialect endpoint roots from the configured base URL.

    On the v2 lane roots every dialect hangs off its own segment, Chat Completions
    included (``/openai/v1/chat/completions``). On the legacy Console root the
    non-chat dialects hang off their own segments while Chat Completions rides the
    base URL; on every other lane they all share one flat root.
    """
    base = _normalize_base(base_url)
    if root := _v2_root(base):
        return {
            Dialect.CHAT: f"{root}/openai/v1",
            Dialect.RESPONSES: f"{root}/openai/v1",
            Dialect.ANTHROPIC: f"{root}/anthropic/v1",
            Dialect.GOOGLE: f"{root}/google/v1beta",
            Dialect.SYSTEMONE: f"{root}/systemone/v1",
        }
    if _CONSOLE_LANE_RE.match(base):
        root = base[: -len("/v1")]
        return {
            Dialect.CHAT: base,
            Dialect.RESPONSES: f"{root}/openai/v1",
            Dialect.ANTHROPIC: f"{root}/anthropic/v1",
            Dialect.GOOGLE: f"{root}/google/v1beta",
            Dialect.SYSTEMONE: f"{root}/systemone/v1",
        }
    return {dialect: base for dialect in Dialect}


def derive_models_url(base_url: str | None) -> str:
    """The gateway's model-list URL: the v2 lanes version it under the root
    (``/inference/go/v1/models``), every other root serves it flat.
    """
    base = _normalize_base(base_url)
    if root := _v2_root(base):
        return f"{root}/v1/models"
    return f"{base}/models"


__all__ = [
    "CATALOG_ENTRY_CONSOLE",
    "CATALOG_ENTRY_GO",
    "CHAT_CAPABLE",
    "DEFAULT_DIALECT",
    "Dialect",
    "NPM_DIALECTS",
    "dialect_from_npm",
    "derive_dialect_roots",
    "derive_models_url",
]
