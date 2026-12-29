"""Language-agnostic structural feature extractors over raw text: Unicode
categories, character-class density, information-theoretic measures and
structural statistics.

Callers on the hot path should build one :class:`RoutingTextContext` (or use
the ``*_with_counts`` helpers) so character counting runs once per excerpt.
"""

import math
import re
import string
import unicodedata
import zlib
from collections import Counter
from functools import lru_cache

from llm_proxy.routing.types import DimensionScore


@lru_cache(maxsize=4096)
def _char_density_class(ch: str) -> str:
    """``Lo`` (logographic/syllabic) is dense at ~1.5 chars/token; other at ~4."""
    return "dense" if unicodedata.category(ch) == "Lo" else "alphabetic"


@lru_cache(maxsize=4096)
def _is_lo_char(ch: str) -> bool:
    return unicodedata.category(ch) == "Lo"


@lru_cache(maxsize=4096)
def _is_sm_char(ch: str) -> bool:
    return unicodedata.category(ch) == "Sm"


@lru_cache(maxsize=4096)
def _char_bucket(ch: str) -> str:
    """Unicode-block bucket for one non-ASCII (or pre-classified) character."""
    cat = unicodedata.category(ch)
    if cat.startswith("N"):
        return "digits"
    if cat.startswith("P"):
        return "punctuation"
    if cat.startswith("S"):
        return "symbols_math"
    if cat.startswith("L"):
        name = unicodedata.name(ch, "")
        return name.split(" ", 1)[0].lower() if name else "other"
    return "other"


def count_dense_chars(counts: Counter[str] | dict[str, int], total: int) -> int:
    return sum(n for ch, n in counts.items() if not ch.isascii() and _is_lo_char(ch))


@lru_cache(maxsize=2048)
def estimate_tokens(text: str) -> int:
    """Script-aware token estimation: ``Lo`` ~1.5 chars/token, other ~4."""
    if not text:
        return 0
    if text.isascii():
        return max(1, math.ceil(len(text) / 4.0))
    dense = count_dense_chars(Counter(text), len(text))
    other = len(text) - dense
    return max(1, math.ceil(dense / 1.5 + other / 4.0))


_ENUM_CHARS = frozenset(",;，；、：:·•–—،؛")
_ENUM_CHARS_NO_COMMA = _ENUM_CHARS - {",", "，"}
_CONCEPT_SPLIT_RE = re.compile(r"[;；、。.!?！？\n]+")
_CONCEPT_SPLIT_COMMA_RE = re.compile(r"[,;，；、。.!?！？\n]+")
_ASCII_SYMBOLS = frozenset("$+<=>^`|~")
_ASCII_PUNCTUATION = frozenset(string.punctuation) - _ASCII_SYMBOLS
_ASCII_MATH = "+<=>|~"
_SENTENCE_ENDERS = frozenset(".。?？!！")
_CODE_CHARS = frozenset("{}[]();")
_OPENING_BRACKETS = frozenset("({[")
_CLOSING_BRACKETS = frozenset(")}]")
_WORD_RE = re.compile(r"\w+")
_CODE_BLOCK = re.compile(r"```[\s\S]*?```")


def _is_single_question(text: str) -> bool:
    stripped = text.strip()
    if not stripped.endswith(("?", "？")):
        return False
    return sum(stripped.count(ch) for ch in _SENTENCE_ENDERS) <= 1


def _enum_score(text: str, enum_chars: frozenset[str]) -> DimensionScore:
    enum_count = sum(text.count(ch) for ch in enum_chars)
    score = min(1.0, (enum_count / len(text)) * 50.0)
    signal = f"enum({enum_count})" if score > 0.2 else None
    return DimensionScore("enumeration_density", score, signal)


def score_enumeration_density(text: str) -> DimensionScore:
    """Enumeration punctuation density. Pure character counting."""
    if len(text) < 5:
        return DimensionScore("enumeration_density", 0.0, None)
    enum_chars = _ENUM_CHARS_NO_COMMA if _is_single_question(text) else _ENUM_CHARS
    return _enum_score(text, enum_chars)


def score_normalized_length(text: str, max_tokens: int = 2000) -> DimensionScore:
    return _normalized_length_from_tokens(estimate_tokens(text), max_tokens)


def _normalized_length_from_tokens(tokens: int, max_tokens: int) -> DimensionScore:
    if tokens <= 0:
        return DimensionScore("normalized_length", -0.5, "empty")
    log_ratio = math.log(tokens + 1) / math.log(max_tokens + 1)
    score = max(-0.8, min(1.0, (log_ratio * 2.0) - 1.0))
    signal = None
    if tokens < 15:
        signal = f"short ({tokens} tok)"
    elif tokens > 200:
        signal = f"long ({tokens} tok)"
    return DimensionScore("normalized_length", score, signal)


def score_sentence_count(text: str) -> DimensionScore:
    count = sum(text.count(ch) for ch in _SENTENCE_ENDERS)
    return _sentence_count_score(count)


def _sentence_count_score(count: int) -> DimensionScore:
    if count <= 1:
        return DimensionScore("sentence_count", 0.0, None)
    if count == 2:
        return DimensionScore("sentence_count", 0.2, f"{count} sentences")
    if count <= 4:
        return DimensionScore("sentence_count", 0.5, f"{count} sentences")
    return DimensionScore("sentence_count", min(1.0, count * 0.12), f"{count} sentences")


def score_code_markers(text: str) -> DimensionScore:
    char_hits = sum(text.count(ch) for ch in _CODE_CHARS)
    return _code_markers_score(char_hits, len(text), text.count("```") >= 2)


def _code_markers_score(char_hits: int, length: int, has_fenced: bool) -> DimensionScore:
    char_density = char_hits / max(length, 1)
    score = min(1.0, char_density * 8.0 + (0.4 if has_fenced else 0.0))
    signal = "code" if score > 0.2 else None
    return DimensionScore("code_markers", score, signal)


def score_math_symbols(text: str) -> DimensionScore:
    math_count = sum(text.count(ch) for ch in _ASCII_MATH)
    if not text.isascii():
        math_count += sum(
            n for ch, n in Counter(text).items() if not ch.isascii() and _is_sm_char(ch)
        )
    return _math_score(math_count)


def _math_score(math_count: int) -> DimensionScore:
    score = min(1.0, math_count * 0.3)
    signal = "math" if score > 0.2 else None
    return DimensionScore("math_symbols", score, signal)


def score_nesting_depth(text: str) -> DimensionScore:
    max_depth = 0
    depth = 0
    opening, closing = _OPENING_BRACKETS, _CLOSING_BRACKETS
    for ch in text:
        if ch in opening:
            depth += 1
            if depth > max_depth:
                max_depth = depth
        elif ch in closing and depth > 0:
            depth -= 1
    return _nesting_score(max_depth)


def _nesting_score(max_depth: int) -> DimensionScore:
    if max_depth <= 1:
        return DimensionScore("nesting_depth", 0.0, None)
    score = min(1.0, (max_depth - 1) * 0.25)
    return DimensionScore("nesting_depth", score, f"depth={max_depth}")


def score_vocabulary_diversity(text: str) -> DimensionScore:
    words = _WORD_RE.findall(text.lower())
    if len(words) < 3:
        return DimensionScore("vocabulary_diversity", 0.0, None)
    score = max(0.0, min(1.0, (len(set(words)) / len(words) - 0.6) / 0.4))
    return DimensionScore("vocabulary_diversity", score, None)


def score_avg_word_length(text: str) -> DimensionScore:
    words = _WORD_RE.findall(text)
    if len(words) < 2:
        return DimensionScore("avg_word_length", 0.0, None)
    avg = sum(len(w) for w in words) / len(words)
    return DimensionScore("avg_word_length", max(0.0, min(1.0, (avg - 3.0) / 6.0)), None)


def score_alphabetic_ratio(text: str) -> DimensionScore:
    if len(text) < 3:
        return DimensionScore("alphabetic_ratio", 0.0, None)
    if text.isascii():
        alpha_count = sum(text.count(ch) for ch in string.ascii_letters)
    else:
        alpha_count = sum(n for ch, n in Counter(text).items() if ch.isalpha())
    return _alpha_ratio_score(alpha_count, len(text))


def _alpha_ratio_score(alpha_count: int, length: int) -> DimensionScore:
    ratio = alpha_count / length
    if ratio < 0.4:
        return DimensionScore("alphabetic_ratio", -0.8, "noise")
    return DimensionScore("alphabetic_ratio", 0.0, None)


def score_functional_intent(text: str) -> DimensionScore:
    stripped = text.strip()
    if stripped.endswith(("?", "？")):
        if _CODE_BLOCK.search(stripped):
            return DimensionScore("functional_intent", -0.6, "code-qa")
        return DimensionScore("functional_intent", -0.4, "question")
    words = stripped.split()
    if 1 <= len(words) <= 8:
        return DimensionScore("functional_intent", 0.2, "short-command")
    return DimensionScore("functional_intent", 0.0, None)


def score_shannon_entropy(text: str) -> DimensionScore:
    if len(text) < 5:
        return DimensionScore("shannon_entropy", 0.0, None)
    freq = Counter(text)
    n = len(text)
    entropy = -sum((c / n) * math.log2(c / n) for c in freq.values())
    return _entropy_score(entropy)


def _entropy_score(entropy: float) -> DimensionScore:
    score = max(0.0, min(1.0, (entropy - 3.0) / 2.0))
    signal = f"high-entropy({entropy:.1f})" if score > 0.6 else None
    return DimensionScore("shannon_entropy", score, signal)


def score_compression_complexity(text: str) -> DimensionScore:
    text_bytes = text.encode("utf-8")
    if len(text_bytes) < 20:
        return DimensionScore("compression_complexity", 0.0, None)
    ratio = len(zlib.compress(text_bytes, level=1)) / len(text_bytes)
    score = max(0.0, min(1.0, (ratio - 0.4) / 0.6))
    return DimensionScore("compression_complexity", score, None)


def score_unique_concept_density(text: str) -> DimensionScore:
    pattern = _CONCEPT_SPLIT_RE if _is_single_question(text) else _CONCEPT_SPLIT_COMMA_RE
    chunks = [chunk.strip() for chunk in pattern.split(text) if len(chunk.strip()) > 3]
    if len(chunks) <= 1:
        return DimensionScore("unique_concept_density", 0.0, None)
    score = min(1.0, (len(chunks) - 1) * 0.18)
    signal = f"concepts({len(chunks)})" if score > 0.3 else None
    return DimensionScore("unique_concept_density", score, signal)


def score_requirement_phrases(text: str) -> DimensionScore:
    pattern = _CONCEPT_SPLIT_RE if _is_single_question(text) else _CONCEPT_SPLIT_COMMA_RE
    meaningful = [chunk.strip() for chunk in pattern.split(text) if len(chunk.strip()) > 8]
    if len(meaningful) <= 1:
        return DimensionScore("requirement_phrases", 0.0, None)
    score = min(1.0, (len(meaningful) - 1) * 0.20)
    signal = f"reqs({len(meaningful)})" if score > 0.2 else None
    return DimensionScore("requirement_phrases", score, signal)


def _unicode_blocks_from_counts(counts: Counter[str]) -> dict[str, float]:
    total = sum(counts.values())
    if total == 0:
        return {"digits": 0.0, "punctuation": 0.0, "symbols_math": 0.0, "other": 0.0}
    bucket_counts: dict[str, int] = {}
    for ch, n in counts.items():
        if ch.isascii():
            if ch.isdigit():
                bucket = "digits"
            elif ch.isalpha():
                bucket = "latin"
            elif ch in _ASCII_PUNCTUATION:
                bucket = "punctuation"
            elif ch in _ASCII_SYMBOLS:
                bucket = "symbols_math"
            else:
                bucket = "other"
        else:
            bucket = _char_bucket(ch)
        bucket_counts[bucket] = bucket_counts.get(bucket, 0) + n
    return {name: count / total for name, count in bucket_counts.items()}


def extract_unicode_block_features(text: str) -> dict[str, float]:
    if len(text) < 2:
        return {"digits": 0.0, "punctuation": 0.0, "symbols_math": 0.0, "other": 0.0}
    return _unicode_blocks_from_counts(Counter(text))


def _structural_features_from_text(
    bounded: str, full_token_estimate: int | None = None
) -> list[DimensionScore]:
    """All 14 dimensions computed with one ``Counter`` and one regex pass."""
    if not bounded:
        return []
    n = len(bounded)
    counts = Counter(bounded)
    tokens = full_token_estimate if full_token_estimate is not None else estimate_tokens(bounded)
    is_single_q = _is_single_question(bounded)
    pattern = _CONCEPT_SPLIT_RE if is_single_q else _CONCEPT_SPLIT_COMMA_RE
    parts = pattern.split(bounded)
    chunks3 = sum(1 for c in parts if len(c.strip()) > 3)
    chunks8 = sum(1 for c in parts if len(c.strip()) > 8)

    math_count = sum(counts[ch] for ch in _ASCII_MATH)
    for ch, cnt in counts.items():
        if not ch.isascii() and _is_sm_char(ch):
            math_count += cnt
    is_ascii = bounded.isascii()
    alpha_count = (
        sum(counts[ch] for ch in string.ascii_letters)
        if is_ascii
        else sum(cnt for ch, cnt in counts.items() if ch.isalpha())
    )
    sent_count = sum(counts[ch] for ch in _SENTENCE_ENDERS)
    code_hits = sum(counts[ch] for ch in _CODE_CHARS)
    enum_count = sum(counts[ch] for ch in (_ENUM_CHARS_NO_COMMA if is_single_q else _ENUM_CHARS))

    nesting_max = 0
    depth = 0
    opening, closing = _OPENING_BRACKETS, _CLOSING_BRACKETS
    for ch in bounded:
        if ch in opening:
            depth += 1
            if depth > nesting_max:
                nesting_max = depth
        elif ch in closing and depth > 0:
            depth -= 1

    orig_words = _WORD_RE.findall(bounded)

    entropy = -sum((c / n) * math.log2(c / n) for c in counts.values())
    text_bytes = bounded.encode("utf-8")
    comp_score = (
        max(0.0, min(1.0, (len(zlib.compress(text_bytes, level=1)) / len(text_bytes) - 0.4) / 0.6))
        if len(text_bytes) >= 20
        else 0.0
    )

    stripped = bounded.strip()
    if stripped.endswith(("?", "？")):
        func_dim = (
            DimensionScore("functional_intent", -0.6, "code-qa")
            if _CODE_BLOCK.search(stripped)
            else DimensionScore("functional_intent", -0.4, "question")
        )
    else:
        ws = stripped.split()
        func_dim = (
            DimensionScore("functional_intent", 0.2, "short-command")
            if 1 <= len(ws) <= 8
            else DimensionScore("functional_intent", 0.0, None)
        )

    vocab_score = (
        max(0.0, min(1.0, (len({w.lower() for w in orig_words}) / len(orig_words) - 0.6) / 0.4))
        if len(orig_words) >= 3
        else 0.0
    )
    avg_word_score = (
        max(0.0, min(1.0, (sum(len(w) for w in orig_words) / len(orig_words) - 3.0) / 6.0))
        if len(orig_words) >= 2
        else 0.0
    )
    ucd_score = min(1.0, (chunks3 - 1) * 0.18) if chunks3 > 1 else 0.0
    rp_score = min(1.0, (chunks8 - 1) * 0.20) if chunks8 > 1 else 0.0

    return [
        _normalized_length_from_tokens(tokens, 2000),
        (
            DimensionScore("enumeration_density", 0.0, None)
            if n < 5
            else _enum_score_from_count(enum_count, n)
        ),
        _sentence_count_score(sent_count),
        _code_markers_score(code_hits, n, bounded.count("```") >= 2),
        _math_score(math_count),
        _nesting_score(nesting_max),
        DimensionScore("vocabulary_diversity", vocab_score, None),
        DimensionScore("avg_word_length", avg_word_score, None),
        (
            _alpha_ratio_score(alpha_count, n)
            if n >= 3
            else DimensionScore("alphabetic_ratio", 0.0, None)
        ),
        func_dim,
        _entropy_score(entropy) if n >= 5 else DimensionScore("shannon_entropy", 0.0, None),
        DimensionScore("compression_complexity", comp_score, None),
        (
            DimensionScore(
                "unique_concept_density",
                ucd_score,
                f"concepts({chunks3})" if ucd_score > 0.3 else None,
            )
            if chunks3 > 1
            else DimensionScore("unique_concept_density", 0.0, None)
        ),
        (
            DimensionScore(
                "requirement_phrases", rp_score, f"reqs({chunks8})" if rp_score > 0.2 else None
            )
            if chunks8 > 1
            else DimensionScore("requirement_phrases", 0.0, None)
        ),
    ]


def _enum_score_from_count(enum_count: int, length: int) -> DimensionScore:
    score = min(1.0, (enum_count / length) * 50.0)
    signal = f"enum({enum_count})" if score > 0.2 else None
    return DimensionScore("enumeration_density", score, signal)


def extract_structural_features(text: str) -> list[DimensionScore]:
    """Extract all structural features from raw text."""
    return _structural_features_from_text(text)


class OutputBudget:
    SHORT = 128
    MEDIUM = 512
    LONG = 2048


def estimate_output_budget(prompt: str, tier: str) -> int:
    tokens = estimate_tokens(prompt)
    if tokens < 10:
        return OutputBudget.SHORT
    code = score_code_markers(prompt)
    enum = score_enumeration_density(prompt)
    if code.score > 0.3 and enum.score > 0.3:
        return OutputBudget.LONG
    if tokens > 200:
        return OutputBudget.LONG
    return {
        "SIMPLE": OutputBudget.SHORT,
        "MEDIUM": OutputBudget.MEDIUM,
        "COMPLEX": OutputBudget.LONG,
    }.get(tier, OutputBudget.MEDIUM)
