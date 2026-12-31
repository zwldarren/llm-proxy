"""Multi-source benchmark priors synced from OpenRouter's model and benchmark APIs.

Fetches OpenRouter's public ``/api/v1/models`` catalog (Artificial Analysis and
Design Arena benchmarks) and, when an OpenRouter provider API key is configured,
optionally enriches it with OpenRouter's native ``/api/v1/benchmarks``
evaluations (GPQA Diamond, tau-bench, search, instruction following). All
sources are scale-calibrated onto the ``intelligence_index`` [0, 1] scale and
published atomically through a versioned process-level store.
"""

import asyncio
import inspect
import math
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol
from urllib.parse import urlparse

from llm_proxy.config.types.main import ProxyConfig
from llm_proxy.observability.logger import get_logger
from llm_proxy.routing.types import TASK_TYPES

logger = get_logger(__name__)

DEFAULT_BENCHMARK_URL = "https://openrouter.ai/api/v1/models"
OPENROUTER_NATIVE_BENCHMARKS_URL = "https://openrouter.ai/api/v1/benchmarks?source=openrouter"
DEFAULT_REFRESH_INTERVAL_S = 21600.0
DEFAULT_FETCH_TIMEOUT_S = 8.0

_AA_KEY = "artificial_analysis"
_DESIGN_ARENA_KEY = "design_arena"

#: Allowlisted AA capability indices for overall fallback when
#: ``intelligence_index`` is missing: ``(offset_above_intelligence, weight)``.
#: Excludes non-capability / different-scale / refusal-confounded indices
#: (``openness_index``, ``multilingual_index``, ``cyber_index``, ``decision_index``).
_AA_CAPABILITY_FALLBACK_SPECS: frozendict[str, tuple[float, float]] = frozendict(
    {
        "engineering_index": (0.052, 4.0),
        "economics_index": (0.099, 1.5),
        "healthcare_and_medical_index": (0.056, 1.5),
        "legal_index": (0.073, 1.5),
        "finance_and_accounting_index": (0.108, 1.0),
        "coding_agent_index": (0.033, 1.0),
        "strategy_and_ops_index": (0.136, 0.8),
    }
)
_AA_MULTILINGUAL_DEFAULT_OFFSET = 0.44

#: Design Arena (arena, category) -> ``(logit_slope, logit_intercept, weight)``
#: mapping raw ELO via ``sigmoid(slope * elo + intercept)`` onto the [0, 1]
#: ``intelligence_index`` scale when catalog overlap is too small to refit.
_DESIGN_ARENA_SPECS: frozendict[tuple[str, str], tuple[float, float, float]] = frozendict(
    {
        ("models", "codecategories"): (0.008138, -11.6984, 3.0),
        ("agents", "fullstack"): (0.006501, -9.1868, 2.5),
        ("agents", "pdf"): (0.009755, -12.3439, 2.0),
        ("models", "uicomponent"): (0.008658, -11.8240, 1.5),
        ("agents", "webapps"): (0.008174, -10.6527, 1.5),
        ("models", "dataviz"): (0.009481, -12.7702, 1.2),
        ("models", "website"): (0.010989, -15.2797, 1.0),
        ("models", "3d"): (0.005393, -7.6326, 2.5),
        ("agents", "blender3d"): (0.002206, -2.7396, 2.0),
        ("models", "gamedev"): (0.005395, -7.5463, 1.5),
        ("agents", "spreadsheet"): (0.003380, -4.5839, 0.6),
    }
)
_DESIGN_ARENA_CODING_KEYS: tuple[tuple[str, str], ...] = (
    ("models", "codecategories"),
    ("agents", "fullstack"),
)
_DESIGN_ARENA_FRONTEND_KEYS: tuple[tuple[str, str], ...] = (
    ("models", "uicomponent"),
    ("models", "website"),
    ("agents", "webapps"),
    ("models", "dataviz"),
)
_DESIGN_ARENA_3D_KEYS: tuple[tuple[str, str], ...] = (
    ("models", "3d"),
    ("agents", "blender3d"),
)
_DESIGN_ARENA_GAMEDEV_KEYS: tuple[tuple[str, str], ...] = (("models", "gamedev"),)
_DESIGN_ARENA_AGENTIC_KEYS: tuple[tuple[str, str], ...] = (
    ("agents", "fullstack"),
    ("agents", "webapps"),
)
_DESIGN_ARENA_STRUCTURED_KEYS: tuple[tuple[str, str], ...] = (
    ("agents", "pdf"),
    ("agents", "spreadsheet"),
)

#: OpenRouter native benchmark buckets -> default offset above ``intelligence_index``.
_OR_BENCHMARK_DEFAULT_OFFSETS: frozendict[str, float] = frozendict(
    {
        "gpqa": 0.35,
        "tau_bench": 0.25,
        "search": 0.25,
        "ifbench": 0.25,
    }
)
_CALIBRATED_FLOOR = 0.02
_CALIBRATED_CEIL = 0.98
_MIN_OFFSET_FIT_OVERLAP = 6
_MIN_ELO_FIT_OVERLAP = 8
#: Anchor weight pulling fused task scores gently toward ``overall`` so a single
#: noisy benchmark cannot swing a model wildly while preserving domain spread
#: (selection applies its own ``task_weight`` blend afterwards).
_TASK_FUSION_ANCHOR_WEIGHT = 1.0


@dataclass(frozen=True, slots=True)
class _CatalogCalibration:
    """Scale offsets and ELO affine fits mapping auxiliary indices to ``intelligence_index``."""

    aa_offsets: dict[str, float] = field(default_factory=dict)
    design_arena_fits: dict[tuple[str, str], tuple[float, float]] = field(default_factory=dict)
    or_benchmark_offsets: dict[str, float] = field(default_factory=dict)

    def aa_offset(self, key: str) -> float:
        if key in self.aa_offsets:
            return self.aa_offsets[key]
        if key in _AA_CAPABILITY_FALLBACK_SPECS:
            return _AA_CAPABILITY_FALLBACK_SPECS[key][0]
        if key == "multilingual_index":
            return _AA_MULTILINGUAL_DEFAULT_OFFSET
        return 0.0

    def design_arena_fit(self, key: tuple[str, str]) -> tuple[float, float]:
        if key in self.design_arena_fits:
            return self.design_arena_fits[key]
        slope, intercept, _weight = _DESIGN_ARENA_SPECS[key]
        return slope, intercept

    def or_benchmark_offset(self, bucket: str) -> float:
        if bucket in self.or_benchmark_offsets:
            return self.or_benchmark_offsets[bucket]
        return _OR_BENCHMARK_DEFAULT_OFFSETS.get(bucket, 0.25)


_DEFAULT_CALIBRATION = _CatalogCalibration()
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
    """Thread-safe process-level snapshot of auto-synced benchmark priors.

    Priors are keyed by canonical local model name (the ``config.models`` key).
    ``version`` increases on every replace/clear so pool caches detect a fresh
    snapshot without needing an external invalidation hook. The last fetched
    OpenRouter catalog is retained so newly added or edited local models can be
    re-matched immediately without waiting for the next scheduled refresh.
    """

    __slots__ = (
        "_agentic_priors",
        "_capabilities",
        "_last_error",
        "_last_synced_at",
        "_lock",
        "_matched_slugs",
        "_or_benchmarks",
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
        self._agentic_priors: dict[str, float] = {}
        self._matched_slugs: dict[str, str] = {}
        self._raw_catalog: list[dict[str, Any]] = []
        self._or_benchmarks: dict[str, dict[str, float]] = {}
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
        agentic_priors: Mapping[str, float] | None = None,
        matched_slugs: Mapping[str, str] | None = None,
        catalog: Sequence[Mapping[str, Any]] | None = None,
        or_benchmarks: Mapping[str, Mapping[str, float]] | None = None,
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

        clean_agentic: dict[str, float] = {}
        for name, value in (agentic_priors or {}).items():
            score = _score(value)
            if score is not None:
                clean_agentic[str(name)] = score

        clean_slugs: dict[str, str] = {}
        for name, slug in (matched_slugs or {}).items():
            if isinstance(slug, str) and slug.strip():
                clean_slugs[str(name)] = slug.strip()

        clean_catalog: list[dict[str, Any]] | None = (
            [entry if isinstance(entry, dict) else dict(entry) for entry in catalog]
            if catalog is not None
            else None
        )
        clean_or_benchmarks: dict[str, dict[str, float]] | None = (
            {
                str(model).strip().casefold(): {
                    str(k): float(v)
                    for k, v in metrics.items()
                    if isinstance(v, (int, float))
                    and not isinstance(v, bool)
                    and math.isfinite(float(v))
                }
                for model, metrics in or_benchmarks.items()
                if isinstance(metrics, Mapping) and str(model).strip()
            }
            if or_benchmarks is not None
            else None
        )

        with self._lock:
            self._priors = clean_priors
            self._capabilities = clean_capabilities
            self._agentic_priors = clean_agentic
            self._matched_slugs = clean_slugs
            if clean_catalog is not None:
                self._raw_catalog = clean_catalog
            if clean_or_benchmarks is not None:
                self._or_benchmarks = clean_or_benchmarks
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
            self._agentic_priors = {}
            self._matched_slugs = {}
            self._raw_catalog = []
            self._or_benchmarks = {}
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

    def agentic_priors_map(self) -> dict[str, float]:
        with self._lock:
            return dict(self._agentic_priors)

    def or_benchmarks_map(self) -> dict[str, dict[str, float]]:
        with self._lock:
            return {name: dict(metrics) for name, metrics in self._or_benchmarks.items()}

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
            or_benchmarks = {k: dict(v) for k, v in self._or_benchmarks.items()}
        priors, capabilities, agentic, slugs = _collect_benchmark_bundle(
            local_models,
            catalog,
            or_benchmarks=or_benchmarks,
        )
        with self._lock:
            if not self._raw_catalog:
                return False
            changed = (
                priors != self._priors
                or capabilities != self._capabilities
                or agentic != self._agentic_priors
                or slugs != self._matched_slugs
            )
            self._priors = priors
            self._capabilities = capabilities
            self._agentic_priors = agentic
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

    def full_snapshot(
        self,
    ) -> tuple[int, dict[str, float], dict[str, dict[str, float]], dict[str, float]]:
        """Return ``(version, priors, capabilities, agentic_priors)`` consistently."""
        with self._lock:
            return (
                self._version,
                dict(self._priors),
                {name: dict(capabilities) for name, capabilities in self._capabilities.items()},
                dict(self._agentic_priors),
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
                "agentic_priors": dict(self._agentic_priors),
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


def _design_arena_elos(entry: Mapping[str, Any]) -> dict[tuple[str, str], float]:
    benchmarks = entry.get("benchmarks")
    if not isinstance(benchmarks, Mapping):
        return {}
    raw_da = benchmarks.get(_DESIGN_ARENA_KEY)
    if not isinstance(raw_da, Sequence) or isinstance(raw_da, (str, bytes)):
        return {}
    elos: dict[tuple[str, str], float] = {}
    for item in raw_da:
        if not isinstance(item, Mapping):
            continue
        arena = item.get("arena")
        category = item.get("category")
        elo = item.get("elo")
        if (
            not isinstance(arena, str)
            or not isinstance(category, str)
            or isinstance(elo, bool)
            or not isinstance(elo, (int, float))
        ):
            continue
        val = float(elo)
        if not math.isfinite(val) or val <= 0.0:
            continue
        key = (arena.strip().casefold(), category.strip().casefold())
        if key in _DESIGN_ARENA_SPECS:
            elos[key] = val
    return elos


def _has_intelligence_index(entry: Mapping[str, Any]) -> bool:
    aa = _aa_dict(entry)
    return aa is not None and _aa_index(aa, "intelligence_index") is not None


def _has_aa_capability_index(entry: Mapping[str, Any]) -> bool:
    aa = _aa_dict(entry)
    if aa is None:
        return False
    return any(_aa_index(aa, key) is not None for key in _AA_CAPABILITY_FALLBACK_SPECS)


def _entry_benchmark_rank(entry: Mapping[str, Any]) -> int:
    # Prefer direct Intelligence Index, then allowlisted AA capability indices,
    # then Design Arena ELOs; ignore non-capability fields like openness_index.
    if _has_intelligence_index(entry):
        return 0
    if _has_aa_capability_index(entry):
        return 1
    if _design_arena_elos(entry):
        return 2
    return 3


def _has_usable_benchmark(entry: Mapping[str, Any]) -> bool:
    return _entry_benchmark_rank(entry) < 3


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
    rank = _entry_benchmark_rank(entry)
    created = _entry_created(entry)
    year, month, day = _revision_date_tuple(entry)
    return (rank, -created, (-year, -month, -day), _or_id(entry))


def _has_local_revision(name: str) -> bool:
    return _strip_revision_suffix(_normalize_basename(name)) != _normalize_basename(name)


def _match_tie_key(entry: Mapping[str, Any]) -> tuple[int, str]:
    return (_entry_benchmark_rank(entry), _or_id(entry))


def match_models(
    local_models: Mapping[str, Any],
    or_models: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Pair canonical local model names with their matched OpenRouter entries.

    Match tiers, highest confidence first: exact slug on a provider model name
    or local name, exact normalized basename, basename with a revision/date
    suffix stripped, then a ``-``-bounded prefix alias (``beam`` matches
    ``beam-1.0-...`` but not ``beamish``). Ties prefer entries carrying usable
    benchmark data, then the lexicographic OpenRouter id; unmatched local
    models are omitted.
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
                if not _has_usable_benchmark(chosen):
                    normalized = _normalize_basename(candidate)
                    rev_hits = by_stripped.get(_strip_revision_suffix(normalized)) or []
                    scored = [h for h in rev_hits if _has_usable_benchmark(h)]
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
                    if not _has_usable_benchmark(chosen):
                        rev_hits = by_stripped.get(_strip_revision_suffix(normalized)) or []
                        scored = [h for h in rev_hits if _has_usable_benchmark(h)]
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


def _clamp_calibrated(value: float) -> float:
    return max(_CALIBRATED_FLOOR, min(_CALIBRATED_CEIL, value))


def _logit(prob: float) -> float:
    clamped = _clamp_calibrated(prob)
    return math.log(clamped / (1.0 - clamped))


def _sigmoid(value: float) -> float:
    bounded = max(-30.0, min(30.0, value))
    return 1.0 / (1.0 + math.exp(-bounded))


def _lookup_or_benchmarks(
    or_model: Mapping[str, Any],
    or_benchmarks: Mapping[str, Mapping[str, float]] | None,
) -> Mapping[str, float]:
    if not or_benchmarks:
        return {}
    for slug in (_or_id(or_model), _or_canonical_slug(or_model)):
        if not slug:
            continue
        key = slug.casefold()
        if key in or_benchmarks:
            return or_benchmarks[key]
        base = key.split(":", 1)[0]
        if base in or_benchmarks:
            return or_benchmarks[base]
    return {}


def _fit_variant_key(
    entry: Mapping[str, Any],
    or_benchmarks: Mapping[str, Mapping[str, float]] | None,
) -> tuple[int, int, bool, int, str]:
    aa = _aa_dict(entry)
    coverage = 0
    if aa is not None:
        for key in ("intelligence_index", *_AA_CAPABILITY_FALLBACK_SPECS, "multilingual_index"):
            if _aa_index(aa, key) is not None:
                coverage += 1
    coverage += len(_design_arena_elos(entry))
    coverage += len(_lookup_or_benchmarks(entry, or_benchmarks))
    or_id = _or_id(entry)
    return (
        _entry_benchmark_rank(entry),
        -coverage,
        ":" in or_id,
        -_entry_created(entry),
        or_id.casefold(),
    )


def _fit_catalog_calibration(
    or_models: Sequence[Mapping[str, Any]],
    or_benchmarks: Mapping[str, Mapping[str, float]] | None = None,
) -> _CatalogCalibration:
    """Fit cross-index offsets and logistic ELO mappings from the live catalog.

    Design Arena ELOs are calibrated on the logit scale (``logit(intel) ~ a*elo + b``)
    so predictions remain strictly monotonic across low-ELO generations without
    hitting a flat floor. When ``multilingual_index`` has insufficient direct
    overlap with ``intelligence_index`` (e.g. legacy-only coverage), its offset
    is bridged through calibrated Design Arena / AA fallback estimates.
    """
    aa_diffs: dict[str, list[float]] = {}
    da_pairs: dict[tuple[str, str], list[tuple[float, float]]] = {}
    or_diffs: dict[str, list[float]] = {}
    # Deduplicate :batch/:tee/:free variants so one model never biases the fit,
    # preferring the richest/newest variant regardless of catalog order.
    best_by_base: dict[str, Mapping[str, Any]] = {}
    unkeyed_entries: list[Mapping[str, Any]] = []
    for entry in or_models:
        if not isinstance(entry, Mapping):
            continue
        base_id = _or_id(entry).casefold().split(":", 1)[0]
        if not base_id:
            unkeyed_entries.append(entry)
            continue
        existing = best_by_base.get(base_id)
        if existing is None or _fit_variant_key(entry, or_benchmarks) < _fit_variant_key(
            existing, or_benchmarks
        ):
            best_by_base[base_id] = entry
    deduped_entries = [*best_by_base.values(), *unkeyed_entries]

    for entry in deduped_entries:
        aa = _aa_dict(entry)
        intel = _aa_index(aa, "intelligence_index") if aa is not None else None
        if intel is None:
            continue

        if aa is not None:
            for key in (*_AA_CAPABILITY_FALLBACK_SPECS, "multilingual_index"):
                val = _aa_index(aa, key)
                if val is not None:
                    aa_diffs.setdefault(key, []).append(val - intel)

        for da_key, elo in _design_arena_elos(entry).items():
            da_pairs.setdefault(da_key, []).append((elo, _logit(intel)))

        native = _lookup_or_benchmarks(entry, or_benchmarks)
        for bucket, metric_val in native.items():
            if math.isfinite(metric_val):
                or_diffs.setdefault(bucket, []).append(metric_val - intel)

    aa_offsets = {
        key: sum(diffs) / len(diffs)
        for key, diffs in aa_diffs.items()
        if len(diffs) >= _MIN_OFFSET_FIT_OVERLAP
    }

    design_arena_fits: dict[tuple[str, str], tuple[float, float]] = {}
    for da_key, pairs in da_pairs.items():
        if len(pairs) < _MIN_ELO_FIT_OVERLAP:
            continue
        xs = [p[0] for p in pairs]
        ys = [p[1] for p in pairs]
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        vx = sum((x - mx) ** 2 for x in xs)
        if vx <= 1e-6:
            continue
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / vx
        if slope <= 1e-4:
            continue
        intercept = my - slope * mx
        design_arena_fits[da_key] = (slope, intercept)

    or_benchmark_offsets = {
        bucket: sum(diffs) / len(diffs)
        for bucket, diffs in or_diffs.items()
        if len(diffs) >= _MIN_OFFSET_FIT_OVERLAP
    }

    preliminary = _CatalogCalibration(
        aa_offsets=aa_offsets,
        design_arena_fits=design_arena_fits,
        or_benchmark_offsets=or_benchmark_offsets,
    )
    if "multilingual_index" not in aa_offsets:
        bridged_diffs: list[float] = []
        for entry in deduped_entries:
            aa = _aa_dict(entry)
            multi = _aa_index(aa, "multilingual_index") if aa is not None else None
            if multi is None:
                continue
            elos = _design_arena_elos(entry)
            native = _lookup_or_benchmarks(entry, or_benchmarks)
            est = _fallback_overall(aa, elos, native, preliminary)
            if est is not None:
                bridged_diffs.append(multi - est)
        if len(bridged_diffs) >= _MIN_OFFSET_FIT_OVERLAP:
            aa_offsets = {
                **aa_offsets,
                "multilingual_index": sum(bridged_diffs) / len(bridged_diffs),
            }

    return _CatalogCalibration(
        aa_offsets=aa_offsets,
        design_arena_fits=design_arena_fits,
        or_benchmark_offsets=or_benchmark_offsets,
    )


def _calibrated_aa(
    aa: Mapping[str, Any] | None,
    key: str,
    calibration: _CatalogCalibration,
) -> float | None:
    if aa is None:
        return None
    val = _aa_index(aa, key)
    if val is None:
        return None
    return _clamp_unit(val - calibration.aa_offset(key))


def _calibrated_aa_weighted_mean(
    aa: Mapping[str, Any] | None,
    specs: Sequence[tuple[str, float]],
    calibration: _CatalogCalibration,
) -> float | None:
    if aa is None:
        return None
    weighted_sum = 0.0
    total_weight = 0.0
    for key, weight in specs:
        calibrated = _calibrated_aa(aa, key, calibration)
        if calibrated is not None:
            weighted_sum += calibrated * weight
            total_weight += weight
    if total_weight <= 0.0:
        return None
    return weighted_sum / total_weight


def _calibrated_design_arena(
    elos: Mapping[tuple[str, str], float],
    keys: Sequence[tuple[str, str]],
    calibration: _CatalogCalibration,
) -> float | None:
    weighted_sum = 0.0
    total_weight = 0.0
    for key in keys:
        elo = elos.get(key)
        if elo is None:
            continue
        slope, intercept = calibration.design_arena_fit(key)
        weight = _DESIGN_ARENA_SPECS[key][2]
        weighted_sum += _clamp_calibrated(_sigmoid(slope * elo + intercept)) * weight
        total_weight += weight
    if total_weight <= 0.0:
        return None
    return weighted_sum / total_weight


def _calibrated_or_metric(
    native: Mapping[str, float],
    bucket: str,
    calibration: _CatalogCalibration,
) -> float | None:
    raw = native.get(bucket)
    if raw is None or not math.isfinite(raw):
        return None
    return _clamp_calibrated(raw - calibration.or_benchmark_offset(bucket))


def _fuse_signals(
    overall: float,
    signals: Sequence[tuple[float | None, float]],
    *,
    anchor_weight: float = _TASK_FUSION_ANCHOR_WEIGHT,
) -> float:
    """Weighted fusion of all available calibrated signals with light overall shrinkage."""
    weighted_sum = 0.0
    total_weight = 0.0
    for value, weight in signals:
        if value is None or weight <= 0.0:
            continue
        weighted_sum += value * weight
        total_weight += weight
    if total_weight <= 0.0:
        return overall
    return _clamp_unit((anchor_weight * overall + weighted_sum) / (anchor_weight + total_weight))


def _fallback_overall(
    aa: Mapping[str, Any] | None,
    elos: Mapping[tuple[str, str], float],
    native: Mapping[str, float],
    calibration: _CatalogCalibration,
) -> float | None:
    # 1. Inverse-variance weighted calibrated mean of allowlisted AA capability indices.
    if aa is not None:
        weighted_sum = 0.0
        total_weight = 0.0
        for key, (_default_offset, weight) in _AA_CAPABILITY_FALLBACK_SPECS.items():
            calibrated = _calibrated_aa(aa, key, calibration)
            if calibrated is not None:
                weighted_sum += calibrated * weight
                total_weight += weight
        if total_weight > 0.0:
            return _clamp_unit(weighted_sum / total_weight)

    # 2. Design Arena coding/fullstack/document ELO calibrated onto intelligence_index scale.
    da_est = _calibrated_design_arena(elos, tuple(_DESIGN_ARENA_SPECS), calibration)
    if da_est is not None:
        return da_est

    # 3. OpenRouter native GPQA Diamond accuracy calibrated onto intelligence_index scale.
    return _calibrated_or_metric(native, "gpqa", calibration)


def extract_benchmark_details(
    or_model: Mapping[str, Any],
    *,
    calibration: _CatalogCalibration | None = None,
    or_benchmarks: Mapping[str, Mapping[str, float]] | None = None,
) -> tuple[float, dict[str, float], float | None] | None:
    """Map one OpenRouter model entry to ``(overall, task_capabilities, agentic_prior)``.

    All auxiliary indices are calibrated onto the ``intelligence_index`` [0, 1]
    scale and fused across every available source with light shrinkage toward
    ``overall`` (selection applies ``task_weight`` afterwards, avoiding double
    dilution). Entries carrying only non-capability or uncalibrated fields
    (such as ``openness_index`` or isolated ``multilingual_index``) yield ``None``.
    """
    cal = calibration if calibration is not None else _DEFAULT_CALIBRATION
    aa = _aa_dict(or_model)
    elos = _design_arena_elos(or_model)
    native = _lookup_or_benchmarks(or_model, or_benchmarks)

    overall = _aa_index(aa, "intelligence_index") if aa is not None else None
    if overall is None:
        overall = _fallback_overall(aa, elos, native, cal)
    if overall is None:
        return None

    coding_agent_cal = _calibrated_aa(aa, "coding_agent_index", cal)
    da_coding_cal = _calibrated_design_arena(elos, _DESIGN_ARENA_CODING_KEYS, cal)
    da_frontend_cal = _calibrated_design_arena(elos, _DESIGN_ARENA_FRONTEND_KEYS, cal)
    da_3d_cal = _calibrated_design_arena(elos, _DESIGN_ARENA_3D_KEYS, cal)
    da_gamedev_cal = _calibrated_design_arena(elos, _DESIGN_ARENA_GAMEDEV_KEYS, cal)
    da_agentic_cal = _calibrated_design_arena(elos, _DESIGN_ARENA_AGENTIC_KEYS, cal)
    da_structured_cal = _calibrated_design_arena(elos, _DESIGN_ARENA_STRUCTURED_KEYS, cal)
    tau_cal = _calibrated_or_metric(native, "tau_bench", cal)
    gpqa_cal = _calibrated_or_metric(native, "gpqa", cal)
    search_cal = _calibrated_or_metric(native, "search", cal)
    ifbench_cal = _calibrated_or_metric(native, "ifbench", cal)

    coding = _fuse_signals(
        overall,
        ((coding_agent_cal, 3.0), (da_coding_cal, 1.5), (tau_cal, 1.5)),
    )

    frontend_ui = _fuse_signals(
        overall,
        ((da_frontend_cal, 3.0), (coding_agent_cal, 1.0)),
    )

    graphics_3d = _fuse_signals(
        overall,
        ((da_3d_cal, 3.0), (da_gamedev_cal, 1.0), (coding_agent_cal, 0.75)),
    )

    agentic_signals = ((coding_agent_cal, 2.5), (tau_cal, 2.5), (da_agentic_cal, 1.5))
    agentic_prior = (
        _fuse_signals(overall, agentic_signals)
        if any(val is not None for val, _ in agentic_signals)
        else None
    )

    engineering_cal = _calibrated_aa(aa, "engineering_index", cal)
    finance_cal = _calibrated_aa(aa, "finance_and_accounting_index", cal)
    math_score = _fuse_signals(
        overall,
        ((gpqa_cal, 2.5), (engineering_cal, 1.5), (finance_cal, 1.0)),
    )

    factual_direct = _factual_prior(aa) if aa is not None else None
    knowledge_cal = _calibrated_aa_weighted_mean(
        aa,
        (
            ("healthcare_and_medical_index", 1.0),
            ("legal_index", 1.0),
            ("economics_index", 1.0),
            ("finance_and_accounting_index", 1.0),
        ),
        cal,
    )
    factual = _fuse_signals(
        overall,
        ((factual_direct, 3.0), (search_cal, 2.5), (knowledge_cal, 2.0)),
    )

    multilingual_cal = _calibrated_aa(aa, "multilingual_index", cal)
    prose_cal = _calibrated_aa_weighted_mean(
        aa,
        (
            ("strategy_and_ops_index", 1.5),
            ("legal_index", 1.0),
            ("economics_index", 1.0),
        ),
        cal,
    )
    creative_writing = _fuse_signals(
        overall,
        ((prose_cal, 2.0),),
    )
    translation = _fuse_signals(
        overall,
        ((multilingual_cal, 3.0),),
    )

    extraction = _fuse_signals(
        overall,
        ((ifbench_cal, 3.0), (da_structured_cal, 1.5)),
    )

    strategy_aa_cal = _calibrated_aa_weighted_mean(
        aa,
        (
            ("strategy_and_ops_index", 3.0),
            ("finance_and_accounting_index", 1.5),
            ("economics_index", 1.5),
            ("legal_index", 1.5),
            ("healthcare_and_medical_index", 1.0),
        ),
        cal,
    )
    analysis_strategy = _fuse_signals(
        overall,
        ((strategy_aa_cal, 3.0), (da_structured_cal, 1.0)),
    )

    task_values = {
        "coding": coding,
        "frontend_ui": frontend_ui,
        "graphics_3d": graphics_3d,
        "math_reasoning": math_score,
        "factual_qa": factual,
        "creative_writing": creative_writing,
        "translation": translation,
        "extraction_format": extraction,
        "analysis_strategy": analysis_strategy,
        "general": overall,
    }
    capabilities = {task: _clamp_unit(task_values[task]) for task in TASK_TYPES}
    return overall, capabilities, agentic_prior


def extract_benchmark_prior(
    or_model: Mapping[str, Any],
    *,
    calibration: _CatalogCalibration | None = None,
    or_benchmarks: Mapping[str, Mapping[str, float]] | None = None,
) -> tuple[float, dict[str, float]] | None:
    """Map one OpenRouter entry's benchmarks to overall and task priors in [0, 1]."""
    details = extract_benchmark_details(
        or_model,
        calibration=calibration,
        or_benchmarks=or_benchmarks,
    )
    if details is None:
        return None
    overall, capabilities, _agentic = details
    return overall, capabilities


def _collect_benchmark_bundle(
    local_models: Mapping[str, Any],
    or_models: Sequence[Mapping[str, Any]],
    *,
    or_benchmarks: Mapping[str, Mapping[str, float]] | None = None,
) -> tuple[dict[str, float], dict[str, dict[str, float]], dict[str, float], dict[str, str]]:
    calibration = _fit_catalog_calibration(or_models, or_benchmarks)
    matched = match_models(local_models, or_models)
    priors: dict[str, float] = {}
    capabilities: dict[str, dict[str, float]] = {}
    agentic_priors: dict[str, float] = {}
    slugs: dict[str, str] = {}
    for local_name, entry in matched.items():
        extracted = extract_benchmark_details(
            entry,
            calibration=calibration,
            or_benchmarks=or_benchmarks,
        )
        if extracted is None:
            continue
        overall, tasks, agentic = extracted
        priors[local_name] = overall
        capabilities[local_name] = tasks
        if agentic is not None:
            agentic_priors[local_name] = agentic
        slug = _or_id(entry)
        if slug:
            slugs[local_name] = slug
    return priors, capabilities, agentic_priors, slugs


def collect_benchmark_priors_with_slugs(
    local_models: Mapping[str, Any],
    or_models: Sequence[Mapping[str, Any]],
    *,
    or_benchmarks: Mapping[str, Mapping[str, float]] | None = None,
) -> tuple[dict[str, float], dict[str, dict[str, float]], dict[str, str]]:
    """Match local models to OpenRouter entries and extract priors plus matched slugs."""
    priors, capabilities, _agentic, slugs = _collect_benchmark_bundle(
        local_models,
        or_models,
        or_benchmarks=or_benchmarks,
    )
    return priors, capabilities, slugs


def collect_benchmark_priors(
    local_models: Mapping[str, Any],
    or_models: Sequence[Mapping[str, Any]],
    *,
    or_benchmarks: Mapping[str, Mapping[str, float]] | None = None,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Match local models to OpenRouter entries and extract their priors."""
    priors, capabilities, _agentic, _slugs = _collect_benchmark_bundle(
        local_models,
        or_models,
        or_benchmarks=or_benchmarks,
    )
    return priors, capabilities


def _classify_or_benchmark_type(raw_type: str) -> str | None:
    text = raw_type.strip().casefold()
    if not text:
        return None
    if "gpqa" in text:
        return "gpqa"
    if "tau_bench" in text or "tau-bench" in text or "agentic" in text:
        return "tau_bench"
    if text.startswith("search") or "_search" in text:
        return "search"
    if "ifbench" in text or "instruction" in text:
        return "ifbench"
    return None


def _openrouter_benchmarks_url(models_url: str) -> str | None:
    parsed = urlparse(models_url)
    host = (parsed.hostname or "").casefold()
    if host not in {"openrouter.ai", "www.openrouter.ai"}:
        return None
    return OPENROUTER_NATIVE_BENCHMARKS_URL


def _extract_openrouter_api_key(config: Any) -> str | None:
    providers = getattr(config, "provider_configs", None)
    if not isinstance(providers, Mapping):
        providers = getattr(config, "providers", None)
    if not isinstance(providers, Mapping):
        return None
    ordered = sorted(
        providers.values(),
        key=lambda p: -int(getattr(p, "priority", 0) or 0),
    )
    for provider in ordered:
        if not getattr(provider, "enabled", True):
            continue
        ptype = str(getattr(provider, "type", "") or "").strip().casefold()
        base_url = str(getattr(provider, "base_url", "") or "").strip().casefold()
        if ptype != "openrouter" and "openrouter.ai" not in base_url:
            continue
        api_keys = getattr(provider, "api_keys", None) or ()
        for entry in api_keys:
            if not getattr(entry, "enabled", True):
                continue
            getter = getattr(entry, "get_api_key", None)
            raw = getter() if callable(getter) else getattr(entry, "api_key", "")
            if isinstance(raw, str) and raw.strip():
                return raw.strip()
        getter = getattr(provider, "get_api_key", None)
        raw = getter() if callable(getter) else getattr(provider, "api_key", "")
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return None


async def fetch_openrouter_benchmarks(
    http_client: Any,
    api_key: str,
    url: str = OPENROUTER_NATIVE_BENCHMARKS_URL,
    *,
    timeout: float = DEFAULT_FETCH_TIMEOUT_S,
) -> dict[str, dict[str, float]]:
    """Fetch OpenRouter's native ``/api/v1/benchmarks`` evaluations per model."""
    response = await http_client.get(
        url,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, Mapping):
        raise ValueError("OpenRouter benchmarks payload is not a JSON object")
    rows = payload.get("data")
    if not isinstance(rows, list):
        raise ValueError("OpenRouter benchmarks payload has no data list")

    accum: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        model_raw = row.get("model") or row.get("model_id") or row.get("id")
        if not isinstance(model_raw, str) or not model_raw.strip():
            continue
        bench_type = row.get("benchmark_type") or row.get("task_type") or ""
        if not isinstance(bench_type, str):
            continue
        bucket = _classify_or_benchmark_type(bench_type)
        if bucket is None:
            continue
        raw_score = row.get("accuracy")
        if raw_score is None:
            raw_score = row.get("score")
        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
            continue
        score = float(raw_score)
        if not math.isfinite(score) or score < 0.0:
            continue
        if score > 1.0:
            score /= 100.0
        score = _clamp_unit(score)
        model_key = model_raw.strip().casefold()
        accum.setdefault(model_key, {}).setdefault(bucket, []).append(score)

    return {
        model_key: {bucket: sum(vals) / len(vals) for bucket, vals in buckets.items() if vals}
        for model_key, buckets in accum.items()
    }


async def sync_benchmark_priors(
    config: ProxyConfig,
    http_client: Any,
    *,
    url: str = DEFAULT_BENCHMARK_URL,
    timeout: float = DEFAULT_FETCH_TIMEOUT_S,
    store: BenchmarkPriorStore | None = None,
    openrouter_api_key: str | None = None,
) -> int:
    """Fetch, match and atomically publish benchmark priors; returns matched model count.

    Raises on catalog fetch or malformed payload before touching the store, so
    the previous snapshot survives any failed refresh. Optional native
    ``/api/v1/benchmarks`` enrichment runs when an OpenRouter API key is
    configured and retains the previous native snapshot on errors.
    """
    target_store = store if store is not None else get_benchmark_store()
    try:
        or_models = await fetch_openrouter_models(http_client, url, timeout=timeout)
    except Exception as exc:
        target_store.record_error(str(exc))
        raise

    or_benchmarks: dict[str, dict[str, float]] | None = None
    benchmarks_url = _openrouter_benchmarks_url(url)
    api_key = (
        openrouter_api_key.strip()
        if isinstance(openrouter_api_key, str) and openrouter_api_key.strip()
        else _extract_openrouter_api_key(config)
    )
    if benchmarks_url is not None and api_key:
        try:
            or_benchmarks = await fetch_openrouter_benchmarks(
                http_client,
                api_key,
                benchmarks_url,
                timeout=timeout,
            )
        except Exception as exc:
            # Keep the last good native snapshot on a transient optional outage.
            or_benchmarks = target_store.or_benchmarks_map()
            logger.debug(f"Optional OpenRouter native benchmarks fetch skipped: {exc}")
    if or_benchmarks is None:
        or_benchmarks = {}

    priors, capabilities, agentic_priors, slugs = _collect_benchmark_bundle(
        config.models,
        or_models,
        or_benchmarks=or_benchmarks,
    )
    target_store.replace(
        priors,
        capabilities,
        agentic_priors=agentic_priors,
        matched_slugs=slugs,
        catalog=or_models,
        or_benchmarks=or_benchmarks,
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
    """Refresh benchmark priors on the first tick and every configured interval until stopped.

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
