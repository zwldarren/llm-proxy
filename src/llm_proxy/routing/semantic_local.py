"""Zero-dependency local semantic signal from a folded Model2Vec linear head.

Because mean pooling is linear, a linear head ``W`` (``K x d``) applied to a
sentence embedding ``mean_t e_t`` equals ``mean_t (W e_t)``. The offline
distillation script precomputes ``y_t = W e_t + b/|T|`` (per-token bias folded
separately) and quantizes rows to int16. Online inference is pure Python:
tokenize, sum the per-token int16 rows in a Python list, and softmax.

Lookup-key segmentation (shared with the offline trainer) keeps whole-token
vocab hits, splits CamelCase/snake_case/kebab identifiers into direct-vocab
parts, and adds in-vocab CJK bigrams beside CJK unigrams. OOV subword-piece
fallback is enabled only when the asset header opts into it (v2 flag), because
pieces filled into a legacy v1 vocabulary were never trained as word substitutes.
"""

import json
import math
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from llm_proxy.routing.types import LEGACY_TASK_TYPE_ALIASES, TASK_TYPES, Tier

# Logit layout: 0..2 = SIMPLE/MEDIUM/COMPLEX, 3 = escalation logit, 4..k-1 = task types.
N_TIER_LOGITS = 3
N_TASK_LOGITS = len(TASK_TYPES)
N_LOGITS = N_TIER_LOGITS + 1 + N_TASK_LOGITS
ESC_LOGIT_IDX = 3
TASK_OFFSET = 4

_MAGIC = b"LM2V"
_ASSET_FORMAT_VERSION = 3
_FLAG_SUBWORD_FALLBACK = 1
_LEGACY_V1_V2_TASK_TYPES: tuple[str, ...] = (
    "coding",
    "math_reasoning",
    "factual_qa",
    "writing_translation",
    "extraction_format",
    "general",
)
# v1: magic(4), version(u16), k(u16), vocab(u32), bias(k*f32), scales(k*f32)
# v2: v1 layout + flags(u8) right after scales (bit0 = subword_fallback)
# v3: v2 layout + (k - TASK_OFFSET) length-prefixed UTF-8 task names before vocab entries


def _is_cjk_cp(cp: int) -> bool:
    return (0x2E80 <= cp <= 0x9FFF) or (0xF900 <= cp <= 0xFAFF) or (0xAC00 <= cp <= 0xD7AF)


@lru_cache(maxsize=32768)
def _folded_piece_keys_cached(unit: str, has_leading_space: bool) -> tuple[str, ...]:
    if len(unit) == 1 and _is_cjk_cp(ord(unit)):
        return (unit,)
    if has_leading_space:
        return (f"\u2581{unit}", unit)
    return (unit, f"\u2581{unit}")


def folded_piece_keys(unit: str, has_leading_space: bool) -> tuple[str, ...]:
    """Candidate vocabulary keys for one lexical unit (SentencePiece spelling)."""
    return _folded_piece_keys_cached(unit, has_leading_space)


_LEX_UNIT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_'-]*|[\u2e80-\u9fff\uf900-\ufaff\uac00-\ud7af]")
_IDENT_SEP_RE = re.compile(r"[_-]+")
_CAMEL_SPLIT_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")

# Subword fallback bounds: OOV latin words are segmented into in-vocab pieces,
# which cuts OOV noise without inventing single-character matches.
_MIN_SUBWORD_WORD_LEN = 4
_MIN_SUBWORD_PIECE = 2
_MIN_SUBWORD_INNER_PIECE = 3
_MAX_SUBWORD_PIECE = 8
_MAX_SUBWORD_PIECES = 6
_MAX_SUBWORD_WORD_LEN = 32


def extract_lexical_units(text: str) -> list[tuple[str, bool]]:
    """Return ``(unit, has_leading_space)`` for latin words and CJK characters."""
    return [(token.lower(), lead) for token, lead, _prev in _scan_units(text)]


@lru_cache(maxsize=512)
def _scan_units(text: str) -> tuple[tuple[str, bool, str], ...]:
    """Lexical units as ``(token, has_leading_space, previous_adjacent_cjk)``.

    Tokens keep their original case (identifier splitting runs before
    lowercasing). ``previous_adjacent_cjk`` is the CJK character directly before
    this one in the source text, for overlapping bigram folding, and is empty
    for every non-CJK unit.
    """
    units: list[tuple[str, bool, str]] = []
    prev_end = -1
    prev_cjk = ""
    for match in _LEX_UNIT_RE.finditer(text):
        token = match.group(0)
        is_cjk = len(token) == 1 and _is_cjk_cp(ord(token))
        # CJK units never carry a leading-space flag; only latin words fold one.
        lead = not is_cjk and (match.start() == 0 or text[match.start() - 1].isspace())
        adjacent = bool(prev_cjk) and match.start() == prev_end
        units.append((token, lead, prev_cjk if adjacent else ""))
        prev_end = match.end()
        prev_cjk = token if is_cjk else ""
    return tuple(units)


class VocabView:
    """Identity-hashable handle over a lookup-key table or set.

    Segmentation caches key off this handle instead of hashing the table, so a
    cached per-word resolution never leaks across vocabularies.
    """

    __slots__ = ("keys", "max_piece_len", "subword_fallback", "subword_suffix")

    def __init__(
        self,
        keys: Mapping[str, object] | set[str] | frozenset[str],
        *,
        subword_fallback: bool = True,
    ) -> None:
        self.keys = keys
        self.max_piece_len = min(_MAX_SUBWORD_PIECE, max((len(k) for k in keys), default=8))
        self.subword_suffix = any(k.startswith("##") for k in keys)
        self.subword_fallback = subword_fallback


def _direct_key(
    keys: Mapping[str, object] | set[str] | frozenset[str],
    token: str,
    lead: bool,
) -> str | None:
    for candidate in _folded_piece_keys_cached(token, lead):
        if candidate in keys:
            return candidate
    return None


def _split_identifier(token: str) -> tuple[str, ...]:
    """Split camelCase / snake_case / kebab-case tokens into lowered parts.

    Tokens carrying other punctuation (``it's``) are left whole: splitting
    around an apostrophe would emit stopword fragments that were never words.
    """
    if any(not (ch.isalnum() or ch in "_-") for ch in token):
        return ()
    parts: list[str] = []
    for chunk in _IDENT_SEP_RE.split(token):
        parts.extend(match.group(0).lower() for match in _CAMEL_SPLIT_RE.finditer(chunk))
    return tuple(parts) if len(parts) > 1 else ()


def _subword_pieces(word: str, lead: bool, vocab: VocabView) -> tuple[str, ...]:
    """Longest-match segmentation of an OOV word into in-vocab pieces.

    Returns an empty tuple unless 2..N pieces cover the whole word, so a failed
    fallback adds no partial matches to the mean-pool denominator.
    """
    n = len(word)
    if n < _MIN_SUBWORD_WORD_LEN or n > _MAX_SUBWORD_WORD_LEN:
        return ()
    keys = vocab.keys
    max_len = vocab.max_piece_len
    # dp[i] is the piece tuple covering word[i:], or None when it cannot be covered.
    dp: list[tuple[str, ...] | None] = [None] * (n + 1)
    dp[n] = ()
    for i in range(n - 1, -1, -1):
        for length in range(min(max_len, n - i), _MIN_SUBWORD_PIECE - 1, -1):
            # Only the trailing piece may be two characters; inner pieces need three.
            if length < _MIN_SUBWORD_INNER_PIECE and i + length != n:
                continue
            piece = word[i : i + length]
            if i == 0:
                candidates = _folded_piece_keys_cached(piece, lead)
            elif vocab.subword_suffix:
                candidates = (f"##{piece}", piece)
            else:
                candidates = (piece,)
            for candidate in candidates:
                if candidate not in keys:
                    continue
                tail = dp[i + length]
                if tail is None or len(tail) >= _MAX_SUBWORD_PIECES:
                    continue
                dp[i] = (candidate, *tail)
                break
            if dp[i] is not None:
                break
    result = dp[0]
    if result is None or len(result) < 2:
        return ()
    return result


@lru_cache(maxsize=16384)
def _resolve_unit(vocab: VocabView, token: str, lead: bool, prev_cjk: str) -> tuple[str, ...]:
    """Lookup keys emitted for one lexical unit (shared by tokenize and predict).

    A whole-token vocab hit wins; otherwise identifiers split into constituent
    parts, and any still-OOV word falls back to subword pieces. CJK characters
    keep their unigram and add the overlapping bigram when the table knows it.
    """
    keys = vocab.keys
    if len(token) == 1 and _is_cjk_cp(ord(token)):
        unigram = (token,) if token in keys else ()
        if prev_cjk and (prev_cjk + token) in keys:
            return (prev_cjk + token, *unigram)
        return unigram
    lowered = token.lower()
    direct = _direct_key(keys, lowered, lead)
    if direct is not None:
        return (direct,)
    if len(lowered) < _MIN_SUBWORD_WORD_LEN:
        return ()
    parts = _split_identifier(token)
    if parts:
        resolved: list[str] = []
        for idx, part in enumerate(parts):
            part_lead = lead and idx == 0
            part_direct = _direct_key(keys, part, part_lead)
            # A continuation part of a WordPiece table is stored as ``##part``.
            if part_direct is None and not part_lead and vocab.subword_suffix:
                continuation = f"##{part}"
                if continuation in keys:
                    part_direct = continuation
            if part_direct is not None:
                resolved.append(part_direct)
            elif vocab.subword_fallback and len(part) >= _MIN_SUBWORD_WORD_LEN:
                resolved.extend(_subword_pieces(part, part_lead, vocab))
        if resolved:
            return tuple(resolved)
    if not vocab.subword_fallback:
        return ()
    return _subword_pieces(lowered, lead, vocab)


def _fold_units(text: str, vocab: VocabView) -> list[tuple[str, ...]]:
    """Resolve text into per-unit vocab key groups; tokenize and predict share it.

    Each emitted key (word, identifier part, subword piece, CJK unigram or
    in-vocab CJK bigram) counts as one unit in the mean pool.
    """
    groups: list[tuple[str, ...]] = []
    append = groups.append
    for token, lead, prev_cjk in _scan_units(text):
        resolved = _resolve_unit(vocab, token, lead, prev_cjk)
        if resolved:
            append(resolved)
    return groups


def lookup_keys(
    text: str,
    vocab: VocabView,
    *,
    max_chars: int | None = None,
) -> list[str]:
    """Fold text into lookup keys with the exact online segmentation rules."""
    sliced = text if max_chars is None else text[:max_chars]
    return [key for group in _fold_units(sliced, vocab) for key in group]


@dataclass(frozen=True, slots=True)
class SemanticLocalPrediction:
    tier: Tier
    tier_id: int
    confidence: float
    complexity: float
    escalation_prob: float
    task_type: str
    task_probs: dict[str, float]
    tier_probs: dict[str, float]


def _infer_task_names(k: int, task_names: Sequence[str] | None = None) -> tuple[str, ...]:
    n_tasks = k - TASK_OFFSET
    if n_tasks < 1:
        raise ValueError(f"Expected at least {TASK_OFFSET + 1} logits, got {k}")
    if task_names is not None:
        names = tuple(task_names)
        if len(names) != n_tasks:
            raise ValueError(f"Expected {n_tasks} task names for k={k}, got {len(names)}")
        return names
    if n_tasks == len(TASK_TYPES):
        return TASK_TYPES
    if n_tasks == len(_LEGACY_V1_V2_TASK_TYPES):
        return _LEGACY_V1_V2_TASK_TYPES
    raise ValueError(f"Cannot infer task names for k={k} (n_tasks={n_tasks})")


def pack_folded_asset(
    vocab: list[str],
    rows: list[list[float]],
    bias: list[float],
    *,
    subword_fallback: bool = True,
    task_names: Sequence[str] | None = None,
) -> bytes:
    """Quantize float per-token logit contributions to int16 and pack binary (v3)."""
    k = len(bias)
    names = _infer_task_names(k, task_names)
    max_abs = [1e-8] * k
    for row in rows:
        for j in range(k):
            v = abs(row[j])
            if v > max_abs[j]:
                max_abs[j] = v
    # Quantize with headroom (32700) so per-token sums do not overflow.
    scales = [m / 32700.0 for m in max_abs]
    out = bytearray()
    out.extend(struct.pack("<4sHHI", _MAGIC, _ASSET_FORMAT_VERSION, k, len(vocab)))
    out.extend(struct.pack(f"<{k}f", *bias))
    out.extend(struct.pack(f"<{k}f", *scales))
    out.extend(struct.pack("<B", _FLAG_SUBWORD_FALLBACK if subword_fallback else 0))
    for name in names:
        raw_name = name.encode("utf-8")
        out.extend(struct.pack("<H", len(raw_name)))
        out.extend(raw_name)
    for token, row in zip(vocab, rows, strict=True):
        raw = token.encode("utf-8")
        out.extend(struct.pack("<H", len(raw)))
        out.extend(raw)
        quantized = [max(-32768, min(32767, int(round(row[j] / scales[j])))) for j in range(k)]
        out.extend(struct.pack(f"<{k}h", *quantized))
    return bytes(out)


def _read_folded_asset(
    data: bytes,
) -> tuple[
    dict[str, tuple[float, ...]],
    tuple[float, ...],
    tuple[float, ...],
    int,
    tuple[str, ...],
]:
    magic, version, k, vocab_size = struct.unpack_from("<4sHHI", data, 0)
    if magic != _MAGIC or version not in (1, 2, 3) or k <= TASK_OFFSET:
        raise ValueError(f"Invalid folded asset header (magic={magic!r}, version={version}, k={k})")
    pos = struct.calcsize("<4sHHI")
    bias = struct.unpack_from(f"<{k}f", data, pos)
    pos += 4 * k
    scales = struct.unpack_from(f"<{k}f", data, pos)
    pos += 4 * k
    flags = 0
    if version >= 2:
        (flags,) = struct.unpack_from("<B", data, pos)
        pos += 1
    if version >= 3:
        n_tasks = k - TASK_OFFSET
        parsed_names: list[str] = []
        for _ in range(n_tasks):
            (nlen,) = struct.unpack_from("<H", data, pos)
            pos += 2
            parsed_names.append(data[pos : pos + nlen].decode("utf-8"))
            pos += nlen
        task_names = tuple(parsed_names)
    else:
        task_names = _infer_task_names(k)
    table: dict[str, tuple[float, ...]] = {}
    row_struct = struct.Struct(f"<{k}h")
    for _ in range(vocab_size):
        (tlen,) = struct.unpack_from("<H", data, pos)
        pos += 2
        tok = data[pos : pos + tlen].decode("utf-8")
        pos += tlen
        row = row_struct.unpack_from(data, pos)
        pos += row_struct.size
        # Fold scales into the int rows once at load time -> plain floats in RAM.
        table[tok] = tuple(row[j] * scales[j] for j in range(k))
    return table, bias, tuple(scales), flags, task_names


def unpack_folded_asset(
    data: bytes,
) -> tuple[dict[str, tuple[float, ...]], tuple[float, ...], tuple[float, ...]]:
    table, bias, scales, _flags, _task_names = _read_folded_asset(data)
    return table, bias, scales


def softmax(values: list[float] | tuple[float, ...]) -> list[float]:
    m = max(values)
    exps = [math.exp(max(-50.0, min(50.0, v - m))) for v in values]
    total = sum(exps)
    return [e / total for e in exps]


class LocalSemanticSignal:
    """Pure-Python folded linear head over static subword embeddings."""

    def __init__(
        self,
        table: dict[str, tuple[float, ...]],
        bias: tuple[float, ...] | list[float],
        *,
        max_chars: int = 16000,
        subword_fallback: bool = True,
        task_names: Sequence[str] | None = None,
    ) -> None:
        self._table = table
        self._bias = tuple(bias)
        self._k = len(self._bias)
        self._task_names = _infer_task_names(self._k, task_names)
        self._max_chars = max_chars
        self._vocab = VocabView(table, subword_fallback=subword_fallback)

    @classmethod
    def from_bytes(cls, data: bytes, *, max_chars: int = 16000) -> LocalSemanticSignal:
        table, bias, _, flags, task_names = _read_folded_asset(data)
        return cls(
            table,
            bias,
            max_chars=max_chars,
            subword_fallback=bool(flags & _FLAG_SUBWORD_FALLBACK),
            task_names=task_names,
        )

    @classmethod
    def from_json_bytes(cls, data: bytes) -> LocalSemanticSignal:
        payload = json.loads(data)
        table = {k: tuple(v) for k, v in payload["table"].items()}
        return cls(
            table,
            tuple(payload["bias"]),
            subword_fallback=bool(payload.get("subword_fallback", False)),
            task_names=payload.get("task_names"),
        )

    @classmethod
    def load_path(cls, path: Path) -> LocalSemanticSignal:
        data = path.read_bytes()
        if path.suffix == ".json":
            return cls.from_json_bytes(data)
        return cls.from_bytes(data)

    def tokenize(self, text: str, *, max_chars: int | None = None) -> list[str]:
        """Fast lookup-key segmentation aligned with the folded vocabulary."""
        limit = self._max_chars if max_chars is None else max_chars
        return [key for group in _fold_units((text or "")[:limit], self._vocab) for key in group]

    def predict(self, text: str, *, max_chars: int | None = None) -> SemanticLocalPrediction | None:
        limit = self._max_chars if max_chars is None else max_chars
        text = (text or "")[:limit]
        if not text or not text.strip():
            return None
        table = self._table
        bias = self._bias
        k = self._k
        count = 0
        # Fast unrolled accumulators for common logit widths (current 14, legacy 13/12/10)
        # keep long-prompt latency under 2 ms in pure Python; other widths fall back
        # to a dynamic accumulator list.
        if k == 14:
            a0 = a1 = a2 = a3 = a4 = a5 = a6 = a7 = a8 = a9 = a10 = a11 = a12 = a13 = 0.0
            for group in _fold_units(text, self._vocab):
                for key in group:
                    row = table[key]
                    count += 1
                    a0 += row[0]
                    a1 += row[1]
                    a2 += row[2]
                    a3 += row[3]
                    a4 += row[4]
                    a5 += row[5]
                    a6 += row[6]
                    a7 += row[7]
                    a8 += row[8]
                    a9 += row[9]
                    a10 += row[10]
                    a11 += row[11]
                    a12 += row[12]
                    a13 += row[13]
            if count == 0:
                return None
            inv = 1.0 / count
            logits = [
                a0 * inv + bias[0],
                a1 * inv + bias[1],
                a2 * inv + bias[2],
                a3 * inv + bias[3],
                a4 * inv + bias[4],
                a5 * inv + bias[5],
                a6 * inv + bias[6],
                a7 * inv + bias[7],
                a8 * inv + bias[8],
                a9 * inv + bias[9],
                a10 * inv + bias[10],
                a11 * inv + bias[11],
                a12 * inv + bias[12],
                a13 * inv + bias[13],
            ]
        elif k == 13:
            a0 = a1 = a2 = a3 = a4 = a5 = a6 = a7 = a8 = a9 = a10 = a11 = a12 = 0.0
            for group in _fold_units(text, self._vocab):
                for key in group:
                    row = table[key]
                    count += 1
                    a0 += row[0]
                    a1 += row[1]
                    a2 += row[2]
                    a3 += row[3]
                    a4 += row[4]
                    a5 += row[5]
                    a6 += row[6]
                    a7 += row[7]
                    a8 += row[8]
                    a9 += row[9]
                    a10 += row[10]
                    a11 += row[11]
                    a12 += row[12]
            if count == 0:
                return None
            inv = 1.0 / count
            logits = [
                a0 * inv + bias[0],
                a1 * inv + bias[1],
                a2 * inv + bias[2],
                a3 * inv + bias[3],
                a4 * inv + bias[4],
                a5 * inv + bias[5],
                a6 * inv + bias[6],
                a7 * inv + bias[7],
                a8 * inv + bias[8],
                a9 * inv + bias[9],
                a10 * inv + bias[10],
                a11 * inv + bias[11],
                a12 * inv + bias[12],
            ]
        elif k == 12:
            a0 = a1 = a2 = a3 = a4 = a5 = a6 = a7 = a8 = a9 = a10 = a11 = 0.0
            for group in _fold_units(text, self._vocab):
                for key in group:
                    row = table[key]
                    count += 1
                    a0 += row[0]
                    a1 += row[1]
                    a2 += row[2]
                    a3 += row[3]
                    a4 += row[4]
                    a5 += row[5]
                    a6 += row[6]
                    a7 += row[7]
                    a8 += row[8]
                    a9 += row[9]
                    a10 += row[10]
                    a11 += row[11]
            if count == 0:
                return None
            inv = 1.0 / count
            logits = [
                a0 * inv + bias[0],
                a1 * inv + bias[1],
                a2 * inv + bias[2],
                a3 * inv + bias[3],
                a4 * inv + bias[4],
                a5 * inv + bias[5],
                a6 * inv + bias[6],
                a7 * inv + bias[7],
                a8 * inv + bias[8],
                a9 * inv + bias[9],
                a10 * inv + bias[10],
                a11 * inv + bias[11],
            ]
        elif k == 10:
            a0 = a1 = a2 = a3 = a4 = a5 = a6 = a7 = a8 = a9 = 0.0
            for group in _fold_units(text, self._vocab):
                for key in group:
                    row = table[key]
                    count += 1
                    a0 += row[0]
                    a1 += row[1]
                    a2 += row[2]
                    a3 += row[3]
                    a4 += row[4]
                    a5 += row[5]
                    a6 += row[6]
                    a7 += row[7]
                    a8 += row[8]
                    a9 += row[9]
            if count == 0:
                return None
            inv = 1.0 / count
            logits = [
                a0 * inv + bias[0],
                a1 * inv + bias[1],
                a2 * inv + bias[2],
                a3 * inv + bias[3],
                a4 * inv + bias[4],
                a5 * inv + bias[5],
                a6 * inv + bias[6],
                a7 * inv + bias[7],
                a8 * inv + bias[8],
                a9 * inv + bias[9],
            ]
        else:
            acc = [0.0] * k
            for group in _fold_units(text, self._vocab):
                for key in group:
                    row = table[key]
                    count += 1
                    for j in range(k):
                        acc[j] += row[j]
            if count == 0:
                return None
            inv = 1.0 / count
            logits = [acc[j] * inv + bias[j] for j in range(k)]

        tier_probs_list = softmax(logits[:N_TIER_LOGITS])
        task_probs_list = softmax(logits[TASK_OFFSET:])
        esc_prob = 1.0 / (1.0 + math.exp(max(-50.0, min(50.0, -logits[ESC_LOGIT_IDX]))))

        tier_names = ("SIMPLE", "MEDIUM", "COMPLEX")
        best_idx = max(range(3), key=lambda i: tier_probs_list[i])
        confidence = tier_probs_list[best_idx]
        tier_probs = {name: tier_probs_list[i] for i, name in enumerate(tier_names)}
        raw_task_probs = {name: task_probs_list[i] for i, name in enumerate(self._task_names)}
        # Expose all canonical TASK_TYPES even when serving a legacy asset
        # (retired labels split mass evenly across their replacements; uncovered
        # newer categories get 0.0 mass while preserving sum == 1.0).
        expanded_probs: dict[str, float] = {}
        for name, prob in raw_task_probs.items():
            targets = LEGACY_TASK_TYPE_ALIASES.get(name)
            if targets is not None and not any(t in raw_task_probs for t in targets):
                share = prob / len(targets)
                for target in targets:
                    expanded_probs[target] = expanded_probs.get(target, 0.0) + share
            else:
                expanded_probs[name] = expanded_probs.get(name, 0.0) + prob
        task_probs = {name: expanded_probs.get(name, 0.0) for name in TASK_TYPES}
        for name, prob in expanded_probs.items():
            if name not in task_probs:
                task_probs[name] = prob
        task_type = max(task_probs, key=lambda k_name: task_probs[k_name])

        complexity = tier_probs_list[1] * 0.40 + tier_probs_list[2] * 0.90
        tier = Tier(tier_names[best_idx])
        if tier is Tier.SIMPLE:
            tier_id = 0
        elif tier is Tier.MEDIUM:
            tier_id = 1
        elif complexity >= 0.80 or tier_probs_list[2] >= 0.55:
            tier_id = 3
        else:
            tier_id = 2
        return SemanticLocalPrediction(
            tier=tier,
            tier_id=tier_id,
            confidence=confidence,
            complexity=max(0.0, min(1.0, complexity)),
            escalation_prob=max(0.0, min(1.0, esc_prob)),
            task_type=task_type,
            task_probs=task_probs,
            tier_probs=tier_probs,
        )


_default_signal: LocalSemanticSignal | None = None
_default_loaded = False


@lru_cache(maxsize=8)
def _load_custom_signal(path_str: str, mtime_ns: int) -> LocalSemanticSignal:
    del mtime_ns
    return LocalSemanticSignal.load_path(Path(path_str))


def get_default_semantic_signal(path: Path | None = None) -> LocalSemanticSignal | None:
    global _default_signal, _default_loaded
    if path is not None:
        try:
            stat = path.stat()
        except OSError:
            return None
        return _load_custom_signal(str(path), stat.st_mtime_ns)
    if _default_loaded:
        return _default_signal
    _default_loaded = True
    from llm_proxy.routing.assets import asset_path

    candidate = asset_path("semantic_head.bin")
    if not candidate.exists():
        candidate = Path(__file__).resolve().parent / "assets" / "semantic_head.bin"
    if not candidate.exists():
        candidate = asset_path("semantic_head.json")
    if not candidate.exists():
        # Fresh data dirs predate semantic_head.bin (it is not in assets._ASSET_NAMES).
        packaged_dir = Path(__file__).resolve().parent / "assets"
        candidate = packaged_dir / "semantic_head.bin"
        if not candidate.exists():
            candidate = packaged_dir / "semantic_head.json"
    if candidate.exists():
        try:
            _default_signal = LocalSemanticSignal.load_path(candidate)
        except Exception:
            _default_signal = None
    return _default_signal
