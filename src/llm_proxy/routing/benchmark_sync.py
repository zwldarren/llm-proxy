"""Artificial Analysis benchmark priors synced from OpenRouter's public model list.

Fetches the unauthenticated OpenRouter catalog, matches entries to canonical
local model names, maps ``benchmarks.artificial_analysis`` indices into [0, 1]
priors, and publishes them through a versioned process-level store. The store
is replaced only after a complete fetch and match, so any failure leaves the
previous snapshot intact and pool caches can rebuild on ``version`` changes.
"""

import asyncio
import inspect
import math
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

from llm_proxy.config.types.main import ProxyConfig
from llm_proxy.observability.logger import get_logger
from llm_proxy.routing.types import TASK_TYPES

logger = get_logger(__name__)

DEFAULT_BENCHMARK_URL = "https://openrouter.ai/api/v1/models"
DEFAULT_REFRESH_INTERVAL_S = 21600.0
DEFAULT_FETCH_TIMEOUT_S = 8.0

_AA_KEY = "artificial_analysis"
# Only match plausible calendar dates (YYYY-MM-DD, YYYYMMDD, 20YY[-MM]) or
# MMDD revisions (0101-1231) so numeric model tags like -4096 or -8192 stay intact.
_REVISION_SUFFIX_RE = re.compile(
    r"(?:-(?:\d{4}-\d{2}-\d{2}|20\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])|"
    r"20\d{2}(?:-?(?:0[1-9]|1[0-2]))?|(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])))+$"
)
_MIN_FAILURE_BACKOFF_S = 60.0
_MAX_FAILURE_BACKOFF_S = 3600.0


class _ConfigManagerLike(Protocol):
    async def get_config(self) -> ProxyConfig: ...


def _clamp_unit(value: float) -> float:
    return max(0.0, min(1.0, value))


def _score(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return _clamp_unit(number)


class BenchmarkPriorStore:
    """Thread-safe process-level snapshot of auto-synced AA priors.

    Priors are keyed by canonical local model name (the ``config.models`` key).
    ``version`` increases on every replace/clear so pool caches detect a fresh
    snapshot without needing an external invalidation hook. The last fetched
    OpenRouter catalog is retained so newly added or edited local models can be
    re-matched immediately without waiting for the next scheduled refresh.
    """

    __slots__ = (
        "_capabilities",
        "_last_error",
        "_last_synced_at",
        "_lock",
        "_matched_slugs",
        "_priors",
        "_raw_catalog",
        "_rematch_signature",
        "_version",
    )

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._version = 0
        self._priors: dict[str, float] = {}
        self._capabilities: dict[str, dict[str, float]] = {}
        self._matched_slugs: dict[str, str] = {}
        self._raw_catalog: list[dict[str, Any]] = []
        self._rematch_signature: tuple[tuple[str, tuple[str, ...], str], ...] | None = None
        self._last_synced_at: float | None = None
        self._last_error: str | None = None

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    @property
    def last_synced_at(self) -> float | None:
        with self._lock:
            return self._last_synced_at

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    def replace(
        self,
        priors: Mapping[str, float],
        capabilities: Mapping[str, Mapping[str, float]] | None = None,
        *,
        matched_slugs: Mapping[str, str] | None = None,
        catalog: Sequence[Mapping[str, Any]] | None = None,
        synced_at: float | None = None,
        signature: tuple[tuple[str, tuple[str, ...], str], ...] | None = None,
    ) -> None:
        """Atomically swap in a new snapshot and bump ``version``."""
        clean_priors: dict[str, float] = {}
        for name, value in priors.items():
            score = _score(value)
            if score is not None:
                clean_priors[str(name)] = score

        clean_capabilities: dict[str, dict[str, float]] = {}
        for name, raw_capabilities in (capabilities or {}).items():
            if not isinstance(raw_capabilities, Mapping):
                continue
            tasks: dict[str, float] = {}
            for raw_key, raw_value in raw_capabilities.items():
                key = str(raw_key).strip().lower()
                if key not in TASK_TYPES:
                    continue
                score = _score(raw_value)
                if score is not None:
                    tasks[key] = score
            if tasks:
                clean_capabilities[str(name)] = tasks

        clean_slugs: dict[str, str] = {}
        for name, slug in (matched_slugs or {}).items():
            if isinstance(slug, str) and slug.strip():
                clean_slugs[str(name)] = slug.strip()

        clean_catalog: list[dict[str, Any]] | None = (
            [entry if isinstance(entry, dict) else dict(entry) for entry in catalog]
            if catalog is not None
            else None
        )

        with self._lock:
            self._priors = clean_priors
            self._capabilities = clean_capabilities
            self._matched_slugs = clean_slugs
            if clean_catalog is not None:
                self._raw_catalog = clean_catalog
            self._rematch_signature = signature
            if synced_at is not None:
                self._last_synced_at = float(synced_at)
                self._last_error = None
            self._version += 1

    def record_error(self, error: str) -> None:
        """Record the latest sync error without disturbing existing priors."""
        with self._lock:
            self._last_error = str(error)

    def clear(self) -> None:
        """Empty the store and bump ``version`` so cached pools rebuild."""
        with self._lock:
            self._priors = {}
            self._capabilities = {}
            self._matched_slugs = {}
            self._raw_catalog = []
            self._rematch_signature = None
            self._last_synced_at = None
            self._last_error = None
            self._version += 1

    def prior_map(self) -> dict[str, float]:
        with self._lock:
            return dict(self._priors)

    def capabilities_map(self) -> dict[str, dict[str, float]]:
        with self._lock:
            return {name: dict(capabilities) for name, capabilities in self._capabilities.items()}

    def matched_slugs_map(self) -> dict[str, str]:
        with self._lock:
            return dict(self._matched_slugs)

    def rematch_if_needed(self, local_models: Mapping[str, Any]) -> bool:
        """Re-match ``local_models`` against the cached catalog when models change.

        Avoids waiting up to ``benchmark_refresh_interval_s`` after an operator
        adds or edits a model in the admin UI. Returns ``True`` if priors were
        updated.
        """
        signature = _models_signature(local_models)
        with self._lock:
            if not self._raw_catalog or self._rematch_signature == signature:
                return False
            catalog = list(self._raw_catalog)
        priors, capabilities, slugs = collect_benchmark_priors_with_slugs(local_models, catalog)
        with self._lock:
            if not self._raw_catalog:
                return False
            changed = (
                priors != self._priors
                or capabilities != self._capabilities
                or slugs != self._matched_slugs
            )
            self._priors = priors
            self._capabilities = capabilities
            self._matched_slugs = slugs
            self._rematch_signature = signature
            if changed:
                self._version += 1
            return changed

    def snapshot(self) -> tuple[int, dict[str, float], dict[str, dict[str, float]]]:
        """Return a consistent ``(version, priors, capabilities)`` copy for pool builds."""
        with self._lock:
            return (
                self._version,
                dict(self._priors),
                {name: dict(capabilities) for name, capabilities in self._capabilities.items()},
            )

    def status_snapshot(self) -> dict[str, Any]:
        """Consistent telemetry snapshot for admin status endpoints."""
        with self._lock:
            return {
                "version": self._version,
                "last_synced_at": self._last_synced_at,
                "last_error": self._last_error,
                "catalog_size": len(self._raw_catalog),
                "matched_count": len(self._priors),
                "priors": dict(self._priors),
                "capabilities": {
                    name: dict(capabilities) for name, capabilities in self._capabilities.items()
                },
                "matched_slugs": dict(self._matched_slugs),
            }


_store = BenchmarkPriorStore()


def get_benchmark_store() -> BenchmarkPriorStore:
    """Process-level benchmark-prior store shared by the sync loop and pool builds."""
    return _store


async def fetch_openrouter_models(
    http_client: Any,
    url: str = DEFAULT_BENCHMARK_URL,
    *,
    timeout: float = DEFAULT_FETCH_TIMEOUT_S,
) -> list[dict[str, Any]]:
    """Fetch and validate OpenRouter's public model catalog.

    Transport errors, HTTP failures and undecodable JSON propagate; a decoded
    payload without a ``data`` list raises ``ValueError`` so callers do not
    mistake a malformed response for an empty catalog and erase valid priors.
    """
    response = await http_client.get(url, timeout=timeout)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, Mapping):
        raise ValueError("OpenRouter models payload is not a JSON object")
    entries = payload.get("data")
    if not isinstance(entries, list):
        raise ValueError("OpenRouter models payload has no data list")
    return [entry for entry in entries if isinstance(entry, dict)]


def _field(obj: Any, key: str) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key)
    return getattr(obj, key, None)


def _provider_model_names(model: Any) -> list[str]:
    providers = _field(model, "providers")
    if isinstance(providers, Mapping):
        candidates: Sequence[Any] = list(providers.values())
    elif isinstance(providers, (list, tuple)):
        candidates = providers
    else:
        candidates = ()

    names: list[str] = []
    for provider in candidates:
        if isinstance(provider, str):
            if provider.strip():
                names.append(provider.strip())
            continue
        name = _field(provider, "provider_model_name")
        if isinstance(name, str) and name.strip():
            names.append(name.strip())
    return names


def _local_name_candidates(local_name: str, model: Any) -> list[str]:
    raw_candidates: list[Any] = [*_provider_model_names(model)]
    raw_candidates.extend(
        [
            _field(model, "name"),
            _field(model, "model_name"),
            local_name,
        ]
    )
    candidates: list[str] = []
    seen: set[str] = set()
    for raw in raw_candidates:
        if not isinstance(raw, str) or not raw.strip():
            continue
        candidate = raw.strip()
        key = candidate.casefold()
        if key in seen:
            continue
        seen.add(key)
        candidates.append(candidate)
    return candidates


def _or_id(entry: Mapping[str, Any]) -> str:
    raw = entry.get("id")
    return raw.strip() if isinstance(raw, str) else ""


def _or_canonical_slug(entry: Mapping[str, Any]) -> str:
    raw = entry.get("canonical_slug")
    return raw.strip() if isinstance(raw, str) else ""


def _normalize_basename(value: str) -> str:
    basename = value.strip().casefold().rsplit("/", 1)[-1]
    return basename.replace("_", "-").replace(".", "-")


def _normalize_slug(value: str) -> str:
    return value.strip().casefold().replace("_", "-").replace(".", "-")


def _strip_revision_suffix(normalized_basename: str) -> str:
    stripped = _REVISION_SUFFIX_RE.sub("", normalized_basename)
    return stripped or normalized_basename


def _aa_dict(entry: Mapping[str, Any]) -> Mapping[str, Any] | None:
    benchmarks = entry.get("benchmarks")
    if not isinstance(benchmarks, Mapping):
        return None
    aa = benchmarks.get(_AA_KEY)
    return aa if isinstance(aa, Mapping) else None


def _has_intelligence_index(entry: Mapping[str, Any]) -> bool:
    aa = _aa_dict(entry)
    return aa is not None and _aa_index(aa, "intelligence_index") is not None


def _model_benchmark_override(model: Any) -> str | None:
    raw = _field(model, "routing_benchmark_slug")
    if raw is None:
        metadata = _field(model, "metadata")
        if isinstance(metadata, Mapping):
            raw = metadata.get("routing_benchmark_slug")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


def _models_signature(
    local_models: Mapping[str, Any],
) -> tuple[tuple[str, tuple[str, ...], str], ...]:
    return tuple(
        sorted(
            (
                str(name),
                tuple(_local_name_candidates(str(name), model)),
                _model_benchmark_override(model) or "",
            )
            for name, model in local_models.items()
        )
    )


def _entry_created(entry: Mapping[str, Any]) -> int:
    raw = entry.get("created")
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return -1
    value = float(raw)
    return int(value) if math.isfinite(value) and value > 0 else -1


def _revision_date_tuple(entry: Mapping[str, Any]) -> tuple[int, int, int]:
    """Parse revision/date suffix into ``(year, month, day)`` for tie-breaking."""
    base = _normalize_basename(_or_id(entry))
    suffix = base[len(_strip_revision_suffix(base)) :]
    digits = "".join(ch for ch in suffix if ch.isdigit())
    if len(digits) >= 8:
        tail = digits[-8:]
        return (int(tail[:4]), int(tail[4:6]), int(tail[6:8]))
    if len(digits) == 6:
        return (int(digits[:4]), int(digits[4:6]), 0)
    if len(digits) == 4:
        if digits.startswith("20"):
            return (int(digits), 0, 0)
        return (0, int(digits[:2]), int(digits[2:4]))
    return (-1, -1, -1)


def _best_revision_key(entry: Mapping[str, Any]) -> tuple[int, int, tuple[int, int, int], str]:
    rank = 0 if _has_intelligence_index(entry) else (1 if _aa_dict(entry) is not None else 2)
    created = _entry_created(entry)
    year, month, day = _revision_date_tuple(entry)
    return (rank, -created, (-year, -month, -day), _or_id(entry))


def _has_local_revision(name: str) -> bool:
    return _strip_revision_suffix(_normalize_basename(name)) != _normalize_basename(name)


def _match_tie_key(entry: Mapping[str, Any]) -> tuple[int, str]:
    # Entries with an Intelligence Index are the cleanest prior source.
    if _has_intelligence_index(entry):
        rank = 0
    elif _aa_dict(entry) is not None:
        rank = 1
    else:
        rank = 2
    return (rank, _or_id(entry))


def match_models(
    local_models: Mapping[str, Any],
    or_models: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Pair canonical local model names with their matched OpenRouter entries.

    Match tiers, highest confidence first: exact slug on a provider model name
    or local name, exact normalized basename, basename with a revision/date
    suffix stripped, then a ``-``-bounded prefix alias (``beam`` matches
    ``beam-1.0-...`` but not ``beamish``). Ties prefer entries carrying AA
    benchmarks, then the lexicographic OpenRouter id; unmatched local models
    are omitted.
    """
    by_id: dict[str, dict[str, Any]] = {}
    by_canonical: dict[str, dict[str, Any]] = {}
    by_normalized_slug: dict[str, list[dict[str, Any]]] = {}
    by_basename: dict[str, list[dict[str, Any]]] = {}
    by_stripped: dict[str, list[dict[str, Any]]] = {}
    prefix_index: list[tuple[str, dict[str, Any]]] = []

    for raw_entry in or_models:
        if not isinstance(raw_entry, Mapping):
            continue
        entry = raw_entry if isinstance(raw_entry, dict) else dict(raw_entry)
        or_id = _or_id(entry)
        if not or_id:
            continue
        by_id.setdefault(or_id.casefold(), entry)
        canonical = _or_canonical_slug(entry)
        if canonical:
            by_canonical.setdefault(canonical.casefold(), entry)
        for slug in (or_id, canonical):
            if slug:
                by_normalized_slug.setdefault(_normalize_slug(slug), []).append(entry)
        basename = _normalize_basename(or_id)
        if not basename:
            continue
        by_basename.setdefault(basename, []).append(entry)
        by_stripped.setdefault(_strip_revision_suffix(basename), []).append(entry)
        prefix_index.append((basename, entry))

    def resolve_override(raw: str) -> dict[str, Any] | None:
        key = raw.casefold()
        if (entry := by_id.get(key) or by_canonical.get(key)) is not None:
            return entry
        if hits := by_normalized_slug.get(_normalize_slug(raw)):
            return min(hits, key=_match_tie_key)
        if "/" in raw:
            return None
        basename = _normalize_basename(raw)
        if hits := by_basename.get(basename):
            return min(hits, key=_match_tie_key)
        if hits := by_stripped.get(_strip_revision_suffix(basename)):
            return min(hits, key=_match_tie_key)
        return None

    matched: dict[str, dict[str, Any]] = {}
    for local_name, model in local_models.items():
        override = _model_benchmark_override(model)
        if override is not None:
            chosen = resolve_override(override)
            if chosen is not None:
                matched[local_name] = chosen
            continue
        candidates = _local_name_candidates(str(local_name), model)
        if not candidates:
            continue
        chosen: dict[str, Any] | None = None

        # 1. Exact OpenRouter slug on a configured upstream id or local name.
        # If the matched slug is an unbenchmarked floating alias, fall back to
        # the newest scored revision of the same family (preferring same vendor).
        for candidate in candidates:
            slug = candidate.casefold()
            chosen = by_id.get(slug) or by_canonical.get(slug)
            if chosen is not None:
                if not _has_intelligence_index(chosen):
                    normalized = _normalize_basename(candidate)
                    rev_hits = by_stripped.get(_strip_revision_suffix(normalized)) or []
                    scored = [h for h in rev_hits if _has_intelligence_index(h)]
                    if scored:
                        vendor = slug.split("/", 1)[0] if "/" in slug else ""
                        same_vendor = (
                            [h for h in scored if _or_id(h).casefold().startswith(f"{vendor}/")]
                            if vendor
                            else []
                        )
                        pool_hits = same_vendor or scored
                        key_fn = (
                            _match_tie_key if _has_local_revision(candidate) else _best_revision_key
                        )
                        chosen = min(pool_hits, key=key_fn)
                break

        # 2. Exact provider-agnostic basename; if that slug is an unbenchmarked
        # floating alias, fall back to dated revisions carrying an index.
        if chosen is None:
            for candidate in candidates:
                normalized = _normalize_basename(candidate)
                if normalized and (hits := by_basename.get(normalized)):
                    chosen = min(hits, key=_match_tie_key)
                    if not _has_intelligence_index(chosen):
                        rev_hits = by_stripped.get(_strip_revision_suffix(normalized)) or []
                        scored = [h for h in rev_hits if _has_intelligence_index(h)]
                        if scored:
                            key_fn = (
                                _match_tie_key
                                if _has_local_revision(candidate)
                                else _best_revision_key
                            )
                            chosen = min(scored, key=key_fn)
                    break

        # 3. Basename after stripping date/revision suffixes such as -1214 or -20261214.
        if chosen is None:
            for candidate in candidates:
                normalized = _normalize_basename(candidate)
                if normalized and (hits := by_stripped.get(_strip_revision_suffix(normalized))):
                    key_fn = (
                        _match_tie_key if _has_local_revision(candidate) else _best_revision_key
                    )
                    chosen = min(hits, key=key_fn)
                    break

        # 4. Prefix alias on a hyphen boundary; most specific local candidate wins.
        if chosen is None:
            prefix_candidates = sorted(
                (
                    (_normalize_basename(candidate), priority)
                    for priority, candidate in enumerate(candidates)
                ),
                key=lambda item: (-len(item[0]), item[1]),
            )
            for normalized, _priority in prefix_candidates:
                if len(normalized) < 3:
                    continue
                prefix = normalized + "-"
                hits = [entry for basename, entry in prefix_index if basename.startswith(prefix)]
                if hits:
                    chosen = min(
                        hits,
                        key=lambda entry: (
                            len(_normalize_basename(_or_id(entry))),
                            *_match_tie_key(entry),
                        ),
                    )
                    break

        if chosen is not None:
            matched[local_name] = chosen
    return matched


def _aa_value(raw: Any) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    number = float(raw)
    if not math.isfinite(number):
        return None
    return _clamp_unit(number / 100.0)


def _aa_index(aa: Mapping[str, Any], *names: str) -> float | None:
    for name in names:
        value = _aa_value(aa.get(name))
        if value is not None:
            return value
    return None


def _factual_prior(aa: Mapping[str, Any]) -> float | None:
    direct = _aa_index(aa, "omniscience_index", "factual_qa_index", "factual_index")
    if direct is not None:
        return direct
    for key, raw in aa.items():
        if "omniscience" not in str(key).casefold():
            continue
        value = _aa_value(raw)
        if value is not None:
            return value
    return None


def _fallback_overall(aa: Mapping[str, Any]) -> float | None:
    values: list[float] = []
    for key, raw in aa.items():
        key_text = str(key).casefold()
        if key_text == "intelligence_index" or not key_text.endswith("_index"):
            continue
        value = _aa_value(raw)
        if value is not None:
            values.append(value)
    if not values:
        return None
    return sum(values) / len(values)


def extract_benchmark_prior(
    or_model: Mapping[str, Any],
) -> tuple[float, dict[str, float]] | None:
    """Map one OpenRouter entry's AA indices to overall and task priors in [0, 1].

    ``overall`` is ``intelligence_index / 100`` (falling back to the mean of
    available domain indices when it is missing). ``coding`` blends
    ``coding_agent_index`` at 30% because that index compresses distinct models
    into near-identical scores; ``writing_translation`` prefers
    ``multilingual_index``. The public catalog exposes no separate factual
    index, so ``factual_qa`` uses an Omniscience-like field if one appears and
    otherwise falls back to ``overall``. Entries with no usable index yield
    ``None``.
    """
    aa = _aa_dict(or_model)
    if aa is None:
        return None

    overall = _aa_index(aa, "intelligence_index")
    if overall is None:
        overall = _fallback_overall(aa)
    if overall is None:
        return None

    coding_agent = _aa_index(aa, "coding_agent_index")
    coding = overall if coding_agent is None else 0.7 * overall + 0.3 * coding_agent
    factual = _factual_prior(aa)
    if factual is None:
        factual = overall
    writing = _aa_index(aa, "multilingual_index")
    if writing is None:
        writing = overall

    task_values = {
        "coding": coding,
        "math_reasoning": overall,
        "factual_qa": factual,
        "writing_translation": writing,
        "extraction_format": overall,
        "general": overall,
    }
    capabilities = {task: _clamp_unit(task_values[task]) for task in TASK_TYPES}
    return overall, capabilities


def collect_benchmark_priors_with_slugs(
    local_models: Mapping[str, Any],
    or_models: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, float], dict[str, dict[str, float]], dict[str, str]]:
    """Match local models to OpenRouter entries and extract priors plus matched slugs."""
    matched = match_models(local_models, or_models)
    priors: dict[str, float] = {}
    capabilities: dict[str, dict[str, float]] = {}
    slugs: dict[str, str] = {}
    for local_name, entry in matched.items():
        extracted = extract_benchmark_prior(entry)
        if extracted is None:
            continue
        overall, tasks = extracted
        priors[local_name] = overall
        capabilities[local_name] = tasks
        slug = _or_id(entry)
        if slug:
            slugs[local_name] = slug
    return priors, capabilities, slugs


def collect_benchmark_priors(
    local_models: Mapping[str, Any],
    or_models: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Match local models to OpenRouter entries and extract their priors."""
    priors, capabilities, _slugs = collect_benchmark_priors_with_slugs(local_models, or_models)
    return priors, capabilities


async def sync_benchmark_priors(
    config: ProxyConfig,
    http_client: Any,
    *,
    url: str = DEFAULT_BENCHMARK_URL,
    timeout: float = DEFAULT_FETCH_TIMEOUT_S,
    store: BenchmarkPriorStore | None = None,
) -> int:
    """Fetch, match and atomically publish AA priors; returns the matched model count.

    Raises on fetch or malformed payload before touching the store, so the
    previous snapshot survives any failed refresh.
    """
    target_store = store if store is not None else get_benchmark_store()
    try:
        or_models = await fetch_openrouter_models(http_client, url, timeout=timeout)
    except Exception as exc:
        target_store.record_error(str(exc))
        raise
    priors, capabilities, slugs = collect_benchmark_priors_with_slugs(config.models, or_models)
    target_store.replace(
        priors,
        capabilities,
        matched_slugs=slugs,
        catalog=or_models,
        synced_at=time.time(),
        signature=_models_signature(config.models),
    )
    return len(priors)


async def _resolve_http_client(http_client_factory_or_getter: Any) -> Any:
    client = http_client_factory_or_getter
    if callable(client):
        client = client()
    if inspect.isawaitable(client):
        client = await client
    return client


def _capability_config(config: ProxyConfig) -> Any:
    smart_routing = getattr(config, "smart_routing", None)
    return getattr(smart_routing, "capabilities", None)


def _auto_sync_enabled(capabilities_config: Any) -> bool:
    # Defaults on while the admin config field is absent so sync is zero-config.
    return bool(getattr(capabilities_config, "auto_sync_benchmarks", True))


def _benchmark_url(capabilities_config: Any) -> str:
    raw = getattr(capabilities_config, "benchmark_url", None)
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return DEFAULT_BENCHMARK_URL


def _refresh_interval(capabilities_config: Any) -> float:
    raw = getattr(capabilities_config, "benchmark_refresh_interval_s", None)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return DEFAULT_REFRESH_INTERVAL_S
    interval = float(raw)
    if not math.isfinite(interval) or interval <= 0:
        return DEFAULT_REFRESH_INTERVAL_S
    return max(0.01, interval)


async def _wait_for_stop(stop_event: asyncio.Event, timeout_s: float) -> bool:
    try:
        await asyncio.wait_for(stop_event.wait(), timeout=timeout_s)
    except TimeoutError:
        return False
    return True


def _failure_backoff_s(consecutive_failures: int, interval: float) -> float:
    backoff = _MIN_FAILURE_BACKOFF_S * (2 ** min(max(0, consecutive_failures - 1), 6))
    return min(interval, _MAX_FAILURE_BACKOFF_S, backoff)


async def benchmark_sync_loop(
    config_manager: _ConfigManagerLike,
    http_client_factory_or_getter: Callable[[], Any] | Any,
    stop_event: asyncio.Event,
) -> None:
    """Refresh AA priors on the first tick and every configured interval until stopped.

    The first fetch runs at the start of this task, so lifecycle should launch
    it in the background; the bounded fetch timeout keeps it from hanging. Each
    iteration catches and logs its own failures and retries with bounded
    exponential backoff so a transient startup network blip does not wait six
    hours. Disabling ``auto_sync_benchmarks`` clears any cached priors.
    """
    store = get_benchmark_store()
    consecutive_failures = 0
    while not stop_event.is_set():
        interval = DEFAULT_REFRESH_INTERVAL_S
        wait_s = interval
        try:
            config = await config_manager.get_config()
            capabilities_config = _capability_config(config)
            interval = _refresh_interval(capabilities_config)
            wait_s = interval
            if not _auto_sync_enabled(capabilities_config):
                if store.prior_map() or store.last_synced_at is not None:
                    store.clear()
                consecutive_failures = 0
                logger.debug("Benchmark sync disabled by configuration")
            else:
                client = await _resolve_http_client(http_client_factory_or_getter)
                if client is None:
                    consecutive_failures += 1
                    store.record_error("HTTP client unavailable")
                    wait_s = _failure_backoff_s(consecutive_failures, interval)
                    logger.warning("Benchmark sync skipped: HTTP client unavailable")
                else:
                    matched = await sync_benchmark_priors(
                        config,
                        client,
                        url=_benchmark_url(capabilities_config),
                        timeout=DEFAULT_FETCH_TIMEOUT_S,
                        store=store,
                    )
                    consecutive_failures = 0
                    logger.info(
                        f"Synced benchmark priors for {matched}/{len(config.models)} local models"
                    )
        except Exception as exc:
            consecutive_failures += 1
            store.record_error(str(exc))
            wait_s = _failure_backoff_s(consecutive_failures, interval)
            logger.warning(f"Benchmark sync failed: {exc}")
        if await _wait_for_stop(stop_event, wait_s):
            return
