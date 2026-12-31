"""Shared access to the models.dev upstream model catalog.

The payload is several MB, so the parsed catalog is cached in-process for a short
TTL and concurrent callers share a single in-flight request via a lock.
"""

import asyncio
import re
import time
from collections.abc import Iterable
from typing import Any

import httpx2

from llm_proxy.http.client import AsyncSession, fetch_json
from llm_proxy.observability.logger import get_logger

logger = get_logger(__name__)

MODELS_DEV_API_URL = "https://models.dev/api.json"

# models.dev updates roughly daily; one hour keeps pricing/metadata current
# without re-downloading MBs on every admin action.
_CACHE_TTL_SECONDS = 3600.0

# When the upstream is unreachable but a stale copy exists, serve it for a
# short grace period before retrying the network again.
_STALE_GRACE_SECONDS = 300.0

_cache_data: dict[str, Any] | None = None
_cache_expires_at: float = 0.0
_fetch_lock = asyncio.Lock()


def build_model_index(data: dict[str, Any]) -> dict[str, list[tuple[str, dict[str, Any]]]]:
    """Index catalog model entries by model id (plus ``/``-suffix alias).

    models.dev nests entries under provider keys (``data[provider]["models"]``);
    this inverts that to ``model_id -> [(provider_key, entry), ...]``, so a
    configured model name resolves to every catalog entry claiming that id. IDs
    containing ``/`` are also indexed by suffix (``org/gpt-4o`` as ``gpt-4o``),
    mirroring the pricing sync aliasing.
    """
    index: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for provider_key, provider_data in data.items():
        if not isinstance(provider_data, dict):
            continue
        models = provider_data.get("models")
        if not isinstance(models, dict):
            continue
        for model_id, entry in models.items():
            if not isinstance(entry, dict):
                continue
            index.setdefault(model_id, []).append((provider_key, entry))
            if "/" in model_id:
                _, suffix = model_id.rsplit("/", 1)
                index.setdefault(suffix, []).append((provider_key, entry))
    return index


async def fetch_models_dev_data(client: AsyncSession) -> dict[str, Any]:
    """Return the parsed models.dev catalog, using the in-process cache.

    On fetch failure a stale copy is served with a short grace extension so a
    flapping upstream is not hammered; otherwise the exception propagates.
    """
    global _cache_data, _cache_expires_at

    if _cache_data is not None and time.monotonic() < _cache_expires_at:
        return _cache_data

    async with _fetch_lock:
        # Re-check inside the lock: a concurrent caller may have populated it.
        if _cache_data is not None and time.monotonic() < _cache_expires_at:
            return _cache_data

        try:
            data = await fetch_json(client, MODELS_DEV_API_URL)
        except httpx2.HTTPError:
            if _cache_data is not None:
                logger.warning("models.dev fetch failed; serving stale cached catalog")
                _cache_expires_at = time.monotonic() + _STALE_GRACE_SECONDS
                return _cache_data
            raise

        _cache_data = data
        _cache_expires_at = time.monotonic() + _CACHE_TTL_SECONDS
        return data


_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_ENV_SUFFIXES = ("api_key", "key", "token", "secret", "credentials")


def _norm_key(value: str) -> str:
    return _NON_ALNUM.sub("", value.lower())


def _env_stem(env_name: str) -> str:
    lowered = env_name.lower()
    for suffix in _ENV_SUFFIXES:
        if lowered.endswith(f"_{suffix}"):
            lowered = lowered[: -len(suffix) - 1]
            break
    return _norm_key(lowered)


class CatalogSourceProfile:
    """Identity signals derived from a single models.dev provider entry.

    Built purely from catalog metadata (``id``, ``name``, ``npm``, ``env``) so
    aliases like local provider type ``gemini`` -> models.dev ``google`` or
    ``moonshot`` -> ``moonshotai`` resolve without a hand-maintained table.
    """

    def __init__(self, key: str, data: dict[str, Any] | None):
        self.key = key
        pdata = data if isinstance(data, dict) else {}
        self.display_name = str(pdata.get("name") or key)
        self.tokens: set[str] = set()
        self.npm_scopes: set[str] = set()
        self.env_stems: set[str] = set()

        for raw in (key, self.display_name, pdata.get("id")):
            if isinstance(raw, str) and raw:
                self.tokens.add(_norm_key(raw))
                for word in re.split(r"[^a-zA-Z0-9]+", raw):
                    if len(word) >= 3:
                        self.tokens.add(_norm_key(word))

        npm = pdata.get("npm")
        if isinstance(npm, str):
            pkg = npm.strip().lower().lstrip("@")
            scope, _, name = pkg.partition("/")
            if name:
                self.npm_scopes.add(_norm_key(scope))
                tokens_name = name.removeprefix("ai-sdk-").removeprefix("ai-sdk")
                for tok in tokens_name.split("-"):
                    if len(tok) >= 3 and tok not in {"sdk", "provider", "compatible"}:
                        self.tokens.add(_norm_key(tok))
            else:
                self.tokens.add(_norm_key(pkg))

        env_list = pdata.get("env")
        if isinstance(env_list, list):
            for env in env_list:
                if isinstance(env, str):
                    stem = _env_stem(env)
                    if len(stem) >= 3:
                        self.env_stems.add(stem)
                        self.tokens.add(stem)

    def provider_hint_score(self, hint_norm: str) -> int:
        """Score how strongly a proxy provider name/type matches this catalog source."""
        if not hint_norm:
            return 0
        if hint_norm == _norm_key(self.key):
            # Exact key match beats an alias token match (e.g. `openai` adapter
            # type on a `groq` provider still prefers the literal `openai` source).
            return 1000
        if hint_norm in self.tokens or hint_norm in self.env_stems:
            return 700
        # Prefix match handles suffixed provider names like `moonshot-cn` or
        # `google-gemini`, and partial stems like `moonshot` vs `moonshotai`.
        if len(hint_norm) >= 5:
            for token in self.tokens | self.env_stems:
                if len(token) >= 5 and (token.startswith(hint_norm) or hint_norm.startswith(token)):
                    return 400
        # Substring match handles custom provider names like `my-groq` or
        # `prod-openai` when a distinctive source key (len >= 4) is embedded.
        key_norm = _norm_key(self.key)
        if len(key_norm) >= 4 and key_norm in hint_norm:
            return 650
        return 0


def _canonical_votes_for_model(
    model_names: Iterable[str], data: dict[str, Any] | None
) -> dict[str, int]:
    """Count how often upstream entries attribute these model ids to each canonical org."""
    global _last_votes_catalog_ref, _last_catalog_votes
    votes: dict[str, int] = {}
    if not isinstance(data, dict):
        return votes
    if data is not _last_votes_catalog_ref:
        _last_votes_catalog_ref = data
        _last_catalog_votes = {}

    wanted = {n.strip().lower() for n in model_names if isinstance(n, str) and n.strip()}
    if not wanted:
        return votes
    cache_key = "\x00".join(sorted(wanted))
    if cache_key in _last_catalog_votes:
        return dict(_last_catalog_votes[cache_key])

    for provider_data in data.values():
        if not isinstance(provider_data, dict):
            continue
        models = provider_data.get("models")
        if not isinstance(models, dict):
            continue
        for model_id, entry in models.items():
            if not isinstance(entry, dict):
                continue
            model_lower = model_id.lower()
            base = model_lower.rsplit("/", 1)[-1]
            if model_lower not in wanted and base not in wanted:
                continue
            canon = entry.get("canonical_model_id")
            if isinstance(canon, str) and "/" in canon:
                org = _norm_key(canon.split("/", 1)[0])
                if org:
                    votes[org] = votes.get(org, 0) + 1
            elif "/" in model_lower:
                org = _norm_key(model_lower.split("/", 1)[0].rsplit("/", 1)[-1])
                if org:
                    votes[org] = votes.get(org, 0) + 1
    _last_catalog_votes[cache_key] = votes
    return dict(votes)


def _canonical_org_sources(data: dict[str, Any] | None) -> dict[str, str]:
    """Map canonical org slug -> its official top-level source key, learned from the catalog.

    Official sources publish entries whose ``canonical_model_id`` points to
    themselves (``google`` publishes ``google/gemini-...``); resellers point
    mostly at other orgs. Learning this mapping from the catalog handles org
    slugs that differ from the provider key (e.g. org `amazon` vs `amazon-bedrock`).
    """
    if not isinstance(data, dict):
        return {}
    candidates: dict[str, list[tuple[float, str]]] = {}
    for key, pdata in data.items():
        if not isinstance(pdata, dict):
            continue
        models = pdata.get("models")
        if not isinstance(models, dict) or not models:
            continue
        key_norm = _norm_key(key)
        self_count = 0
        total = 0
        for entry in models.values():
            if not isinstance(entry, dict):
                continue
            canon = entry.get("canonical_model_id")
            if isinstance(canon, str) and "/" in canon:
                total += 1
                if _norm_key(canon.split("/", 1)[0]) == key_norm:
                    self_count += 1
        # Trust a provider as the official home of `org` when its own catalog
        # entries are self-canonical (or it has no canonical metadata at all).
        if total == 0 or self_count / total >= 0.8:
            candidates.setdefault(key_norm, []).append((1.0, key))
            # Region-specific mirrors (`moonshotai-cn`, `alibaba-cn`) share the
            # stem; prefer the unsuffixed root when both exist.
            if "-" in key:
                root = _norm_key(key.split("-", 1)[0])
                if len(root) >= 4 and self_count > 0 and key_norm.startswith(root):
                    candidates.setdefault(root, []).append((0.5, key))

    mapping: dict[str, str] = {}
    for org, entries in candidates.items():
        mapping[org] = sorted(entries, key=lambda pair: (-pair[0], len(pair[1]), pair[1]))[0][1]

    # Also learn aliases where a brand env stem (e.g. `amazon` in
    # `AMAZON_BEDROCK_API_KEY`) points at a provider key (`amazon-bedrock`).
    for key, pdata in data.items():
        if not isinstance(pdata, dict):
            continue
        env_list = pdata.get("env")
        if isinstance(env_list, list):
            for env in env_list:
                if isinstance(env, str) and env.endswith("_API_KEY"):
                    parts = env[: -len("_API_KEY")].lower().split("_")
                    if len(parts) >= 2:
                        brand = _norm_key(parts[0])
                        if len(brand) >= 3 and brand not in mapping:
                            mapping[brand] = key
    return mapping


def _source_is_official(key: str, data: dict[str, Any] | None) -> bool:
    """True when a source's canonical attributions point to itself (not a reseller)."""
    if not isinstance(data, dict):
        return True
    pdata = data.get(key)
    if not isinstance(pdata, dict):
        return False
    models = pdata.get("models")
    if not isinstance(models, dict) or not models:
        return True
    key_norm = _norm_key(key)
    total = 0
    self_count = 0
    for entry in models.values():
        if not isinstance(entry, dict):
            continue
        canon = entry.get("canonical_model_id")
        if isinstance(canon, str) and "/" in canon:
            total += 1
            if _norm_key(canon.split("/", 1)[0]) == key_norm:
                self_count += 1
    if total == 0:
        return True
    return self_count / total >= 0.8


# `_canonical_org_sources` scans every provider block in the catalog; models.dev
# responses are cached in-process for an hour and reused by reference, so memoize
# derived lookups for the latest catalog object instead of rescanning per row.
_last_catalog_ref: dict[str, Any] | None = None
_last_catalog_org_map: dict[str, str] = {}
_last_catalog_profiles: dict[str, CatalogSourceProfile] = {}
_last_catalog_official: dict[str, bool] = {}
_last_catalog_votes: dict[str, dict[str, int]] = {}
_last_votes_catalog_ref: dict[str, Any] | None = None


def _catalog_derived(
    catalog_data: dict[str, Any] | None,
) -> tuple[dict[str, str], dict[str, CatalogSourceProfile], dict[str, bool]]:
    global _last_catalog_ref, _last_catalog_org_map, _last_catalog_profiles, _last_catalog_official
    if catalog_data is None:
        return {}, {}, {}
    if catalog_data is not _last_catalog_ref:
        _last_catalog_ref = catalog_data
        _last_catalog_org_map = _canonical_org_sources(catalog_data)
        _last_catalog_profiles = {
            key: CatalogSourceProfile(key, pdata) for key, pdata in catalog_data.items()
        }
        _last_catalog_official = {}
    return _last_catalog_org_map, _last_catalog_profiles, _last_catalog_official


def _is_official_cached(key: str, cache: dict[str, bool], data: dict[str, Any] | None) -> bool:
    if key not in cache:
        cache[key] = _source_is_official(key, data)
    return cache[key]


def rank_sources(
    sources: Iterable[str],
    *,
    provider_hints: Iterable[str] = (),
    model_names: Iterable[str] = (),
    families: Iterable[str] = (),
    preferred_source: str | None = None,
    catalog_data: dict[str, Any] | None = None,
    prefer_official_origin: bool = False,
) -> list[str]:
    """Order models.dev source keys best-first using catalog-derived signals.

    Signal order:
    1. Explicit caller preference.
    2. Provider identity match (local provider name/type vs catalog id, name,
       npm package tokens and API-key env stems — e.g. `gemini` -> `google`).
       For pricing (`prefer_official_origin=False`) a provider match outranks
       model origin, since billing depends on who serves the request. For
       capabilities (`prefer_official_origin=True`) the model's canonical
       origin outranks channel providers, since specs don't vary by reseller.
    3. Model origin consensus: the org named by `canonical_model_id` across
       catalog entries for this model, resolved to that org's official source.
    4. Official source over multi-vendor reseller (`aihubmix`, `302ai`, `openrouter`).
    5. Alphabetical tie-break (deterministic only when nothing else differs).
    """
    unique = sorted(set(sources), key=str.lower)
    if len(unique) <= 1:
        return unique

    hints = [_norm_key(h) for h in provider_hints if isinstance(h, str) and h.strip()]
    names = [n for n in model_names if isinstance(n, str) and n.strip()]
    fams = [f for f in families if isinstance(f, str) and f.strip()]

    canonical_org_map, profile_cache, official_cache = _catalog_derived(catalog_data)
    profiles = {s: profile_cache.get(s) or CatalogSourceProfile(s, None) for s in unique}

    origin_orgs: set[str] = set()
    if catalog_data:
        votes = _canonical_votes_for_model(names, catalog_data)
        if votes:
            top_count = max(votes.values())
            origin_orgs = {org for org, count in votes.items() if count == top_count}
        # Model ids that literally carry `org/model` (e.g. openrouter style) or
        # match a known canonical org prefix give a direct signal too.
        for raw in [*names, *fams]:
            base = raw.strip().lower()
            if "/" in base:
                org_part = base.split("/", 1)[0]
                org_norm = _norm_key(org_part)
                if org_norm in canonical_org_map or org_norm in origin_orgs:
                    origin_orgs.add(org_norm)

    # Map origin org -> candidate source keys present for this model.
    origin_sources: set[str] = set()
    for org in origin_orgs:
        official_key = canonical_org_map.get(org)
        if official_key in unique:
            origin_sources.add(official_key)
        for s in unique:
            if _norm_key(s) == org or profiles[s].env_stems & {org}:
                origin_sources.add(s)

    official_flags = {s: _is_official_cached(s, official_cache, catalog_data) for s in unique}

    def sort_key(source: str) -> tuple[int, int, int, int, int, str]:
        preferred_rank = 1 if preferred_source and source == preferred_source else 0
        profile = profiles[source]
        hint_best = max(
            (
                profile.provider_hint_score(h)
                # `openai` is both a brand and a generic wire protocol: a provider
                # named `my-groq` with type `openai` should not outrank `groq`.
                * (0.35 if h in {"openai", "openaicompatible"} else 1.0)
                for h in hints
            ),
            default=0.0,
        )
        is_origin = 1 if source in origin_sources else 0
        is_official = 1 if official_flags[source] else 0
        is_region_variant = (
            1
            if "-" in source
            and source.lower().endswith(("-cn", "-eu", "-us", "-global", "-apac", "-ams", "-sgp"))
            else 0
        )
        if prefer_official_origin:
            # Specs come from the model maker: origin first, then provider hint.
            return (
                -preferred_rank,
                -is_origin,
                -int(hint_best),
                -is_official,
                is_region_variant,
                source.lower(),
            )
        # Prices come from whoever serves the request: a concrete provider match
        # beats model origin, which beats resellers when no provider matches.
        return (
            -preferred_rank,
            -int(hint_best),
            -is_origin,
            -is_official,
            is_region_variant,
            source.lower(),
        )

    return sorted(unique, key=sort_key)


def provider_hints_for_mapping(mapping: Any) -> list[str]:
    """Collect provider name/type hints off a mapping ORM object safely."""
    provider = getattr(mapping, "provider", None)
    hints: list[str] = []
    for attr in ("name", "type"):
        value = getattr(provider, attr, None) if provider is not None else None
        if isinstance(value, str) and value:
            hints.append(value)
    return hints


def clear_models_dev_cache() -> None:
    """Reset the in-process cache (used by tests)."""
    global _cache_data, _cache_expires_at
    _cache_data = None
    _cache_expires_at = 0.0
