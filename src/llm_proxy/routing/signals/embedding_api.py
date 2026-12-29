"""Optional API-backed semantic signal (Signal C) with zero local ML deps.

Replaces the removed local ONNX/BGE dependency (ADR-0027) with an opt-in
upstream/local embedding call over :func:`llm_proxy.core.internal_call.call_embedding`,
an in-memory LRU vector cache, and a pure-Python linear/centroid probe loaded
from a small JSON artifact (``embedding_probe.json``). Fails open to abstention
on timeout, transport error, missing probe, or vector dimension mismatch.
"""

import hashlib
import logging
import math
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import orjson

from llm_proxy.config.types.main import ProxyConfig
from llm_proxy.config.types.smart_routing import RoutingEmbeddingSignalConfig
from llm_proxy.core.internal_call import call_embedding
from llm_proxy.models.embedding import InternalEmbeddingRequest
from llm_proxy.routing.assets import data_dir
from llm_proxy.routing.judge.rubric import truncate_head_tail
from llm_proxy.routing.signal_tuning import extract_closed_form_ask, strip_client_wrapper_blocks
from llm_proxy.routing.signals.structural import extract_last_user_message
from llm_proxy.routing.types import TierVote
from llm_proxy.services import RuntimeServices

logger = logging.getLogger("llm-proxy.routing.embedding_api")

TIERS: tuple[str, ...] = ("SIMPLE", "MEDIUM", "COMPLEX")
_TIER_NAME_TO_ID: frozendict[str, int] = frozendict({"SIMPLE": 0, "MEDIUM": 1, "COMPLEX": 2})

#: Character cap for the embedded ask text so long documents stay fast and cheap.
_EMBED_ASK_CHARS = 4000


def _default_probe_path() -> Path:
    return data_dir() / "embedding_probe.json"


def _l2_normalize(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm <= 0.0:
        return [0.0] * len(vector)
    return [v / norm for v in vector]


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


@dataclass(frozen=True)
class EmbeddingProbe:
    """Pure-Python linear or cosine-centroid tier classifier over embedding vectors."""

    model: str
    dim: int
    weights: dict[str, list[float]]
    bias: dict[str, float] = field(default_factory=lambda: {t: 0.0 for t in TIERS})
    mode: Literal["centroid", "linear"] = "centroid"
    temperature: float = 0.15

    def score(self, vector: Sequence[float], *, min_confidence: float = 0.0) -> TierVote:
        if len(vector) != self.dim or self.dim <= 0:
            return TierVote(tier_id=None, confidence=0.0)
        x = _l2_normalize(vector) if self.mode == "centroid" else list(vector)
        temp = max(0.01, float(self.temperature))
        logits: dict[str, float] = {}
        for tier in TIERS:
            w = self.weights.get(tier)
            if not w or len(w) != self.dim:
                continue
            w_eff = _l2_normalize(w) if self.mode == "centroid" else w
            logits[tier] = (_dot(x, w_eff) + float(self.bias.get(tier, 0.0))) / temp
        if not logits:
            return TierVote(tier_id=None, confidence=0.0)

        max_logit = max(logits.values())
        exps = {t: math.exp(min(50.0, logit - max_logit)) for t, logit in logits.items()}
        total = sum(exps.values())
        probs = {t: val / total for t, val in exps.items()}
        best_tier, best_prob = max(probs.items(), key=lambda kv: kv[1])
        confidence = max(0.0, min(1.0, best_prob))
        if confidence < min_confidence:
            return TierVote(tier_id=None, confidence=0.0)
        return TierVote(tier_id=_TIER_NAME_TO_ID[best_tier], confidence=confidence)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "model": self.model,
            "dim": self.dim,
            "mode": self.mode,
            "temperature": self.temperature,
            "weights": self.weights,
            "bias": self.bias,
        }
        path.write_text(orjson.dumps(payload).decode("utf-8"), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> EmbeddingProbe | None:
        if not path.exists():
            return None
        try:
            data = orjson.loads(path.read_text(encoding="utf-8"))
            dim = int(data["dim"])
            raw_weights = data["weights"]
            weights = {
                tier: [float(v) for v in raw_weights[tier]]
                for tier in TIERS
                if tier in raw_weights and len(raw_weights[tier]) == dim
            }
            if not weights:
                return None
            raw_bias = data.get("bias") or {}
            bias = {tier: float(raw_bias.get(tier, 0.0)) for tier in TIERS}
            mode = "linear" if data.get("mode") == "linear" else "centroid"
            return cls(
                model=str(data.get("model") or ""),
                dim=dim,
                weights=weights,
                bias=bias,
                mode=mode,
                temperature=float(data.get("temperature", 0.15 if mode == "centroid" else 1.0)),
            )
        except Exception:  # noqa: BLE001 - corrupt probe abstains safely
            logger.warning("Failed to load embedding probe from %s", path, exc_info=True)
            return None


def fit_centroid_probe(
    labeled_vectors: Sequence[tuple[str, Sequence[float]]],
    *,
    model: str,
    temperature: float = 0.15,
) -> EmbeddingProbe:
    """Build a cosine-centroid probe in pure Python from labeled ``(tier, vector)`` pairs."""
    buckets: dict[str, list[list[float]]] = {t: [] for t in TIERS}
    dim = 0
    for tier, vec in labeled_vectors:
        norm_tier = tier.strip().upper()
        if norm_tier not in buckets or not vec:
            continue
        if dim == 0:
            dim = len(vec)
        if len(vec) != dim:
            continue
        buckets[norm_tier].append(_l2_normalize(vec))

    if dim == 0:
        raise ValueError("At least one labeled non-empty vector is required")

    weights: dict[str, list[float]] = {}
    for tier, vecs in buckets.items():
        if not vecs:
            continue
        mean = [sum(v[i] for v in vecs) / len(vecs) for i in range(dim)]
        weights[tier] = _l2_normalize(mean)

    return EmbeddingProbe(
        model=model,
        dim=dim,
        weights=weights,
        bias={t: 0.0 for t in TIERS},
        mode="centroid",
        temperature=temperature,
    )


class EmbeddingSignalCache:
    """Bounded process-local LRU cache for prompt embedding vectors."""

    def __init__(self, max_entries: int = 1024) -> None:
        self._max_entries = max(0, max_entries)
        self._store: OrderedDict[tuple[str, str], list[float]] = OrderedDict()
        self._probes: dict[str, tuple[float, EmbeddingProbe | None]] = {}

    def get(self, model: str, text_hash: str) -> list[float] | None:
        key = (model, text_hash)
        vec = self._store.get(key)
        if vec is not None:
            self._store.move_to_end(key)
        return vec

    def put(self, model: str, text_hash: str, vector: list[float], *, max_entries: int) -> None:
        cap = max(0, max_entries)
        if cap == 0:
            return
        key = (model, text_hash)
        self._store[key] = vector
        self._store.move_to_end(key)
        while len(self._store) > cap:
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()
        self._probes.clear()

    def load_probe(self, probe_path: Path) -> EmbeddingProbe | None:
        """Cached probe load keyed by path and file mtime."""
        key = str(probe_path)
        try:
            mtime = probe_path.stat().st_mtime
        except OSError:
            self._probes.pop(key, None)
            return None
        cached = self._probes.get(key)
        if cached is not None and cached[0] == mtime:
            return cached[1]
        probe = EmbeddingProbe.load(probe_path)
        self._probes[key] = (mtime, probe)
        return probe


def _extract_embed_text(messages: list[dict[str, Any]] | None) -> str:
    raw = extract_last_user_message(messages or [])
    if not raw.strip():
        return ""
    stripped = strip_client_wrapper_blocks(raw) or raw
    ask = extract_closed_form_ask(stripped) or stripped
    return truncate_head_tail(ask.strip(), _EMBED_ASK_CHARS)


async def predict_embedding_vote(
    messages: list[dict[str, Any]] | None,
    *,
    signal_config: RoutingEmbeddingSignalConfig,
    config: ProxyConfig,
    services: RuntimeServices,
) -> TierVote:
    """Compute an optional API-embedding TierVote; always fails open to abstain."""
    if not signal_config.is_configured:
        return TierVote(tier_id=None, confidence=0.0)

    cache = services.embedding_signal_cache()
    probe_path = (
        Path(signal_config.probe_path) if signal_config.probe_path else _default_probe_path()
    )
    probe = cache.load_probe(probe_path)
    if probe is None:
        return TierVote(tier_id=None, confidence=0.0)

    text = _extract_embed_text(messages)
    if not text:
        return TierVote(tier_id=None, confidence=0.0)

    model_name = signal_config.model.strip()
    model_config = config.models.get(model_name)
    if model_config is None or not getattr(model_config, "supports_embedding", False):
        logger.warning(
            "Routing embedding signal model %r is missing or not marked supports_embedding; "
            "abstaining.",
            model_name,
        )
        return TierVote(tier_id=None, confidence=0.0)

    text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    vector = cache.get(model_name, text_hash) if signal_config.cache_size > 0 else None
    if vector is None:
        outcome = await call_embedding(
            InternalEmbeddingRequest(model=model_name, input=text),
            model_config=model_config,
            provider_configs=config.provider_configs,
            http_client_manager=services.http_client_or_none(),
            circuit_breaker=services.circuit_breaker(),
            stats_store=services.provider_stats(),
            key_runtime=services.provider_keys_or_none(),
            unknown_fields_policy=config.server_params.unknown_fields_policy,
            unsupported_block_policy=config.server_params.unsupported_block_policy,
            deadline_s=signal_config.deadline_s,
        )
        if not outcome.ok or outcome.response is None or not outcome.response.data:
            return TierVote(tier_id=None, confidence=0.0)
        raw_emb = outcome.response.data[0].embedding
        if not isinstance(raw_emb, list) or not raw_emb:
            return TierVote(tier_id=None, confidence=0.0)
        vector = [float(v) for v in raw_emb]
        if signal_config.cache_size > 0:
            cache.put(model_name, text_hash, vector, max_entries=signal_config.cache_size)

    return probe.score(vector, min_confidence=signal_config.min_confidence)


__all__ = [
    "EmbeddingProbe",
    "EmbeddingSignalCache",
    "fit_centroid_probe",
    "predict_embedding_vote",
]
