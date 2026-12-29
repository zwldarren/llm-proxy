"""Script-agnostic complexity classifier over structural scores, Unicode block
proportions and character n-grams.

Supports both the legacy Averaged Perceptron asset format and multinomial
logistic-regression (softmax + L2) weights. N-gram hashing and dot products use
fixed-size dense lists on the hot path instead of per-token string keys.
"""

import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import orjson

FEATURE_DIM_NGRAM = 4096
NGRAM_RANGE = (3, 5)


@lru_cache(maxsize=32768)
def _signed_hash(s: str) -> tuple[int, float]:
    h = 0
    for ch in s:
        h = (h * 31 + ord(ch)) & 0xFFFFFFFF
    sign = 1.0 if (h >> 16) & 1 == 0 else -1.0
    return h % FEATURE_DIM_NGRAM, sign


def _extract_ngram_dense(text: str) -> dict[int, float]:
    """Bucket -> signed count (unweighted, pre-normalization)."""
    text_lower = text.lower().strip()
    length = len(text_lower)
    if length < NGRAM_RANGE[0]:
        return {}
    counts: dict[int, float] = {}
    lo, hi = NGRAM_RANGE
    for n in range(lo, hi + 1):
        limit = length - n + 1
        for i in range(limit):
            gram = text_lower[i : i + n]
            bucket, sign = _signed_hash(gram)
            counts[bucket] = counts.get(bucket, 0.0) + sign
    return counts


@lru_cache(maxsize=2048)
def _cached_ngram_dense(text_lower: str) -> tuple[tuple[int, float], ...]:
    counts: dict[int, float] = {}
    length = len(text_lower)
    if length < NGRAM_RANGE[0]:
        return ()
    # Precompute ord values once and run integer rolling hash for n=3,4,5.
    ords = [ord(ch) for ch in text_lower]
    mod_mask = 0xFFFFFFFF
    for n in range(NGRAM_RANGE[0], NGRAM_RANGE[1] + 1):
        pow31 = 31 ** (n - 1) & mod_mask
        limit = length - n
        h = 0
        for j in range(n):
            h = (h * 31 + ords[j]) & mod_mask
        for i in range(limit + 1):
            idx = h % FEATURE_DIM_NGRAM
            sign = 1.0 if (h >> 16) & 1 == 0 else -1.0
            counts[idx] = counts.get(idx, 0.0) + sign
            if i < limit:
                h = ((h - ords[i] * pow31) * 31 + ords[i + n]) & mod_mask
    norm = math.sqrt(sum(v * v for v in counts.values())) or 1.0
    return tuple((b, (v * 0.5) / norm) for b, v in counts.items())


@lru_cache(maxsize=1024)
def _cached_ngram_features_scaled(text: str) -> dict[str, float]:
    return {k: v * 0.5 for k, v in _extract_ngram_features(text).items()}


def _extract_ngram_features(text: str) -> dict[str, float]:
    """Char n-gram features with 'ngram_' prefix (legacy dict form for training/tests)."""
    text_lower = text.lower().strip()
    counts: dict[int, float] = {}
    for n in range(NGRAM_RANGE[0], NGRAM_RANGE[1] + 1):
        for i in range(len(text_lower) - n + 1):
            b, sign = _signed_hash(text_lower[i : i + n])
            counts[b] = counts.get(b, 0.0) + sign
    norm = math.sqrt(sum(v * v for v in counts.values())) or 1.0
    return {f"ngram_{b}": v / norm for b, v in counts.items()}


def _softmax(scores: dict[str, float]) -> dict[str, float]:
    max_s = max(scores.values())
    exp_scores = {t: math.exp(max(-50.0, min(50.0, s - max_s))) for t, s in scores.items()}
    total = sum(exp_scores.values())
    return {t: e / total for t, e in exp_scores.items()}


class ScriptAgnosticClassifier:
    """Multinomial linear classifier over structural + Unicode + n-gram features.

    Trained artifacts may be softmax logistic regression (``kind`` in
    ``softmax_lr``/``logistic_regression`` or ``kind == "multinomial_lr"``) or
    averaged perceptron; inference is identical (dot product + softmax).
    """

    TIERS = ("SIMPLE", "MEDIUM", "COMPLEX")
    COMPLEXITY_ANCHORS = {"SIMPLE": 0.0, "MEDIUM": 0.40, "COMPLEX": 0.90}

    def __init__(self, use_ngrams: bool = True) -> None:
        self._weights: dict[str, dict[str, float]] = {t: defaultdict(float) for t in self.TIERS}
        self._avg_weights: dict[str, dict[str, float]] = {t: defaultdict(float) for t in self.TIERS}
        self._update_count = 0
        self._trained = False
        self._use_ngrams = use_ngrams
        self._kind = "perceptron"
        self._bias: dict[str, float] = {t: 0.0 for t in self.TIERS}
        # Dense non-ngram weight rows keyed by the exact ``s_*``/``u_*``/``ctx_*`` key.
        self._dense_keys: tuple[str, ...] = ()
        self._dense_rows: tuple[tuple[float, float, float], ...] = ()
        self._ngram_rows: tuple[tuple[float, float, float], ...] = ()

    def _active_weights(self) -> dict[str, dict[str, float]]:
        return self._avg_weights if self._update_count > 0 else self._weights

    def _prepare_dense_tables(self) -> None:
        weights = self._active_weights()
        self._fast_dict_rows = None
        non_ngram: set[str] = set()
        ngram_keys: set[str] = set()
        for tier in self.TIERS:
            for k in weights.get(tier, {}):
                if k.startswith("ngram_"):
                    ngram_keys.add(k)
                else:
                    non_ngram.add(k)
        self._dense_keys = tuple(sorted(non_ngram))
        self._dense_rows = tuple(
            (
                weights.get("SIMPLE", {}).get(k, 0.0),
                weights.get("MEDIUM", {}).get(k, 0.0),
                weights.get("COMPLEX", {}).get(k, 0.0),
            )
            for k in self._dense_keys
        )
        rows: list[tuple[float, float, float]] = []
        for i in range(FEATURE_DIM_NGRAM):
            key = f"ngram_{i}"
            rows.append(
                (
                    weights.get("SIMPLE", {}).get(key, 0.0),
                    weights.get("MEDIUM", {}).get(key, 0.0),
                    weights.get("COMPLEX", {}).get(key, 0.0),
                )
            )
        self._ngram_rows = tuple(rows)
        # Replace per-call dict lookups on non-ngram keys with tuple rows too.
        self._dense_dict_rows = tuple(
            tuple(weights.get(t, {}).get(k, 0.0) for t in self.TIERS) for k in sorted(non_ngram)
        )

    def set_dense_weights(
        self,
        weights: dict[str, dict[str, float]],
        *,
        kind: str = "multinomial_lr",
        update_count: int = 1,
        bias: dict[str, float] | None = None,
    ) -> None:
        self._weights = {t: defaultdict(float, weights.get(t, {})) for t in self.TIERS}
        self._avg_weights = {t: defaultdict(float, weights.get(t, {})) for t in self.TIERS}
        if bias is not None:
            self._bias = {t: float(bias.get(t, 0.0)) for t in self.TIERS}
        self._update_count = update_count
        self._kind = kind
        self._trained = True
        self._prepare_dense_tables()

    def to_payload(self) -> dict[str, object]:
        """The saved ``model.json`` payload (same keys ``load`` reads)."""
        return {
            "avg_weights": {tier: dict(self._avg_weights[tier]) for tier in self.TIERS},
            "weights": {tier: dict(self._weights[tier]) for tier in self.TIERS},
            "update_count": self._update_count,
            "use_ngrams": self._use_ngrams,
            "bias": dict(self._bias),
            "kind": self._kind,
        }

    def _build_features(
        self,
        structural_scores: dict[str, float],
        unicode_blocks: dict[str, float],
        prompt: str = "",
        context_features: dict[str, float] | None = None,
    ) -> dict[str, float]:
        features: dict[str, float] = {}
        for name, score in structural_scores.items():
            features[f"s_{name}"] = score
        for name, proportion in unicode_blocks.items():
            features[f"u_{name}"] = proportion
        if context_features:
            for name, value in context_features.items():
                key = name if name.startswith("ctx_") else f"ctx_{name}"
                features[key] = value
        if self._use_ngrams and prompt:
            features.update(_cached_ngram_features_scaled(prompt))
        return features

    def _row_table(self, use_avg: bool) -> dict[str, tuple[float, float, float]]:
        cache_name = "_rows_avg" if use_avg else "_rows_raw"
        table = getattr(self, cache_name, None)
        expected = sum(
            len(self._avg_weights[t])
            if use_avg and self._update_count > 0
            else len(self._weights[t])
            for t in self.TIERS
        )
        if table is None or getattr(self, "_rows_key_total", -1) != expected:
            weights = self._avg_weights if use_avg and self._update_count > 0 else self._weights
            merged: dict[str, list[float]] = {}
            for idx, tier in enumerate(self.TIERS):
                for k, v in weights.get(tier, {}).items():
                    row = merged.get(k)
                    if row is None:
                        row = [0.0, 0.0, 0.0]
                        merged[k] = row
                    row[idx] = v
            table = {k: (v[0], v[1], v[2]) for k, v in merged.items()}
            setattr(self, cache_name, table)
            self._rows_key_total = expected
        return table

    def _score_raw(self, features: dict[str, float], use_avg: bool = True) -> dict[str, float]:
        rows = self._row_table(use_avg)
        s0 = self._bias.get(self.TIERS[0], 0.0)
        s1 = self._bias.get(self.TIERS[1], 0.0)
        s2 = self._bias.get(self.TIERS[2], 0.0)
        for key, val in features.items():
            row = rows.get(key)
            if row is not None:
                s0 += val * row[0]
                s1 += val * row[1]
                s2 += val * row[2]
        return {self.TIERS[0]: s0, self.TIERS[1]: s1, self.TIERS[2]: s2}

    def predict_from_prepared(
        self,
        structural_scores: dict[str, float],
        unicode_blocks: dict[str, float],
        bounded_prompt: str,
        context_features: dict[str, float] | None = None,
    ) -> tuple[float, str, float]:
        """Fast path avoiding building a 4k-key feature dict per request."""
        if not self._trained:
            return (0.33, "MEDIUM", 0.0)
        s0 = self._bias.get(self.TIERS[0], 0.0)
        s1 = self._bias.get(self.TIERS[1], 0.0)
        s2 = self._bias.get(self.TIERS[2], 0.0)
        # Non-ngram features: few dozen keys, direct tuple lookup via dict cache
        weights = self._active_weights()
        rows_key = (id(weights), sum(len(weights.get(t, {})) for t in self.TIERS))
        wmap = getattr(self, "_fast_dict_rows", None)
        if wmap is None or getattr(self, "_fast_dict_rows_key", None) != rows_key:
            merged: dict[str, tuple[float, float, float]] = {}
            for t_idx, tier in enumerate(self.TIERS):
                for k, v in weights.get(tier, {}).items():
                    if k.startswith("ngram_"):
                        continue
                    row = list(merged.get(k, (0.0, 0.0, 0.0)))
                    row[t_idx] = v
                    merged[k] = (row[0], row[1], row[2])
            self._fast_dict_rows = merged
            self._fast_dict_rows_key = rows_key
            wmap = merged

        for name, score in structural_scores.items():
            row = wmap.get(f"s_{name}")
            if row is not None:
                s0 += score * row[0]
                s1 += score * row[1]
                s2 += score * row[2]
        for name, prop in unicode_blocks.items():
            row = wmap.get(f"u_{name}")
            if row is not None:
                s0 += prop * row[0]
                s1 += prop * row[1]
                s2 += prop * row[2]
        if context_features:
            for name, value in context_features.items():
                key = name if name.startswith("ctx_") else f"ctx_{name}"
                row = wmap.get(key)
                if row is not None:
                    s0 += value * row[0]
                    s1 += value * row[1]
                    s2 += value * row[2]

        if self._use_ngrams and bounded_prompt:
            nrows = self._ngram_rows
            for b, val in _cached_ngram_dense(bounded_prompt.lower().strip()):
                row = nrows[b]
                s0 += val * row[0]
                s1 += val * row[1]
                s2 += val * row[2]

        m = s0 if s0 > s1 else s1
        if s2 > m:
            m = s2
        e0 = math.exp(max(-50.0, min(50.0, s0 - m)))
        e1 = math.exp(max(-50.0, min(50.0, s1 - m)))
        e2 = math.exp(max(-50.0, min(50.0, s2 - m)))
        total = e0 + e1 + e2
        p0, p1, p2 = e0 / total, e1 / total, e2 / total
        complexity = max(0.0, min(1.0, p1 * 0.40 + p2 * 0.90))
        best_idx = 0 if (p0 >= p1 and p0 >= p2) else (1 if p1 >= p2 else 2)
        tier = self.TIERS[best_idx]
        return complexity, tier, (p0, p1, p2)[best_idx]

    def predict_complexity(self, features: dict[str, float]) -> tuple[float, str, float]:
        if not self._trained:
            return (0.33, "MEDIUM", 0.0)
        scores = self._score_raw(features, use_avg=True)
        probs = _softmax(scores)
        complexity = sum(probs[t] * self.COMPLEXITY_ANCHORS[t] for t in self.TIERS)
        complexity = max(0.0, min(1.0, complexity))
        best = max(probs.items(), key=lambda kv: kv[1])[0]
        return (complexity, best, probs[best])

    @classmethod
    def _collapse_loaded_weights(
        cls,
        raw_weights: dict[str, dict[str, float]],
    ) -> dict[str, dict[str, float]]:
        return {tier: dict(raw_weights.get(tier, {})) for tier in cls.TIERS}

    def load(self, path: Path) -> None:
        data = orjson.loads(path.read_text())
        # Logistic regression exports store a single weight matrix.
        lr_weights = data.get("coef") or data.get("lr_weights")
        if isinstance(lr_weights, dict):
            self._avg_weights = {t: defaultdict(float, lr_weights.get(t, {})) for t in self.TIERS}
            self._weights = {t: defaultdict(float, lr_weights.get(t, {})) for t in self.TIERS}
        else:
            avg_weights = self._collapse_loaded_weights(data.get("avg_weights", {}))
            weights = self._collapse_loaded_weights(data.get("weights", {}))
            self._avg_weights = {t: defaultdict(float, avg_weights.get(t, {})) for t in self.TIERS}
            self._weights = {t: defaultdict(float, weights.get(t, {})) for t in self.TIERS}
        raw_bias = data.get("bias") or data.get("intercept") or {}
        if isinstance(raw_bias, dict):
            self._bias = {t: float(raw_bias.get(t, 0.0)) for t in self.TIERS}
        self._rows_key_total = -1
        self._update_count = data.get("update_count", 1)
        self._use_ngrams = data.get("use_ngrams", True)
        self._kind = data.get("kind", "perceptron")
        self._trained = True
        self._prepare_dense_tables()
