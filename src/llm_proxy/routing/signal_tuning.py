"""Shared, configurable routing-signal tuning helpers.

This module keeps prompt escalation heuristics as weighted text-shape scores
instead of domain keyword allowlists. Explicit protocol affordances such as
JSON response formats remain separate because they describe request shape, not
task domain.
"""

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from llm_proxy.routing.structural import (
    DimensionScore,
    estimate_tokens,
    extract_structural_features,
)
from llm_proxy.routing.types import Tier


@dataclass(frozen=True, slots=True)
class RoutingSignalTuning:
    short_medium_substance_score: float = 0.20
    high_substance_score: float = 0.46
    contextual_prior_score: float = 0.18
    contextual_complex_prior_score: float = 0.30
    contextual_latest_medium_score: float = 0.06
    contextual_latest_complex_score: float = 0.24
    contextual_latest_medium_token_floor: int = 12
    contextual_question_medium_token_floor: int = 8
    contextual_latest_complex_token_floor: int = 12
    contextual_short_latest_complex_entropy_score: float = 0.45
    vision_prompt_token_floor: int = 3
    compact_system_prompt_char_limit: int = 1200
    compact_system_prompt_word_limit: int = 180
    #: Messages at or below this length are classified whole — ask extraction
    #: only applies when supplied material dwarfs the operative question.
    closed_form_ask_min_chars: int = 400
    #: A closed-form ask run longer than this is treated as instruction-dense
    #: content, not a terminal selection question.
    closed_form_ask_max_chars: int = 1200
    #: The ask must be far smaller than the message it terminates; otherwise
    #: the volume itself is the instruction set, not reference material.
    closed_form_ask_max_share: float = 0.50
    #: How far back from the end a closed-form anchor may sit.
    closed_form_ask_window_chars: int = 2000
    #: Reference corpora larger than this token count (e.g. LongBench multi-doc
    #: synthesis) keep their context for classification instead of being
    #: reduced to a bare multiple-choice tail.
    closed_form_max_context_tokens: int = 8000
    #: Above this context size a closed-form ask must also carry multi-hop /
    #: synthesis / computation cues before context stripping applies.
    closed_form_strict_context_tokens: int = 2000


DEFAULT_SIGNAL_TUNING = RoutingSignalTuning()

_TOKEN_RE = re.compile(r"[\w]+(?:[-/][\w]+)*", re.UNICODE)
_STRUCTURED_FORMAT_RE = re.compile(
    r"\b(?:json|json_schema|xml|yaml|csv|schema)\b|markdown\s+table",
    re.IGNORECASE,
)
_STRUCTURED_DIRECTIVE_RE = re.compile(
    r"\b(?:respond|output|return|format|structured|valid|matching)\b",
    re.IGNORECASE,
)
_CLIENT_WRAPPER_BLOCK_RE = re.compile(
    r"<(?P<tag>system-reminder|assistant-reminder|user-prompt-submit-hook)>\s*.*?\s*</(?P=tag)>",
    re.IGNORECASE | re.DOTALL,
)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def word_count(text: str) -> int:
    return len(_TOKEN_RE.findall(text or ""))


def strip_client_wrapper_blocks(text: str) -> str:
    """Remove client-injected wrapper blocks from user-visible prompt text."""
    return " ".join(_CLIENT_WRAPPER_BLOCK_RE.sub(" ", str(text or "")).split())


@lru_cache(maxsize=4096)
def _is_punct_char(ch: str) -> bool:
    return unicodedata.category(ch).startswith("P")


def _is_cjk_like(ch: str) -> bool:
    return unicodedata.category(ch) == "Lo"


def _substance_inputs(text: str) -> tuple[int, float, int, int]:
    tokens = _TOKEN_RE.findall(text)
    token_count = max(len(tokens), 1)
    long_token_ratio = sum(1 for token in tokens if len(token) >= 8) / token_count
    compound_count = sum(1 for token in tokens if "-" in token or "/" in token or "_" in token)
    acronym_count = sum(1 for token in tokens if len(token) >= 2 and token.isupper())
    return token_count, long_token_ratio, compound_count, acronym_count


def substance_scores_from_features(
    text: str,
    dims_list: list[DimensionScore],
    token_est: int,
) -> tuple[float, float]:
    text = str(text or "")
    if not text.strip():
        return 0.0, 0.0
    counts = Counter(text)
    token_count, long_token_ratio, compound_count, acronym_count = _substance_inputs(text)
    digit_count = sum(n for ch, n in counts.items() if ch.isdigit())
    punctuation_count = sum(n for ch, n in counts.items() if _is_punct_char(ch))
    punctuation_density = punctuation_count / max(len(text), 1)
    dims = {dim.name: dim.score for dim in dims_list}

    token_score = _clamp01((token_est - 8) / 34)
    long_token_score = _clamp01((long_token_ratio - 0.08) / 0.35)
    compound_score = _clamp01(compound_count / 2)
    acronym_score = _clamp01(acronym_count / 2)
    digit_score = _clamp01(digit_count / 4)
    punctuation_score = _clamp01((punctuation_density - 0.04) / 0.08)

    sub_struct = max(
        dims.get("enumeration_density", 0.0),
        dims.get("requirement_phrases", 0.0),
        dims.get("unique_concept_density", 0.0),
        dims.get("code_markers", 0.0),
        dims.get("math_symbols", 0.0),
        dims.get("nesting_depth", 0.0),
    )
    sub = _clamp01(
        0.28 * token_score
        + 0.25 * long_token_score
        + 0.14 * compound_score
        + 0.08 * acronym_score
        + 0.08 * digit_score
        + 0.07 * punctuation_score
        + 0.10 * sub_struct
    )

    hi_struct = max(
        dims.get("code_markers", 0.0),
        dims.get("math_symbols", 0.0),
        dims.get("nesting_depth", 0.0),
        dims.get("unique_concept_density", 0.0),
        dims.get("requirement_phrases", 0.0),
    )
    base_score = _clamp01(
        0.30 * token_score
        + 0.35 * long_token_score
        + 0.20 * compound_score
        + 0.10 * acronym_score
        + 0.05 * hi_struct
    )
    dense_char_count = sum(n for ch, n in counts.items() if not ch.isascii() and _is_cjk_like(ch))
    dense_script_score = 0.0
    if dense_char_count >= 12:
        dense_script_score = _clamp01(
            0.22 + 0.55 * _clamp01((dense_char_count - 12) / 40) + 0.15 * hi_struct
        )
    return sub, max(base_score, dense_script_score)


@lru_cache(maxsize=2048)
def _cached_substance(text: str) -> tuple[float, float]:
    dims = extract_structural_features(text)
    tok = estimate_tokens(text)
    return substance_scores_from_features(text, dims, tok)


def text_substance_score(text: str) -> float:
    """Language-agnostic prompt-substance score in [0, 1]."""
    return _cached_substance(str(text or ""))[0]


def text_high_substance_score(text: str) -> float:
    """Stricter score for allowing public COMPLEX floors."""
    return _cached_substance(str(text or ""))[1]


def system_prompt_has_structured_output_constraint(system_prompt: str) -> bool:
    """Detect explicit structured-output protocol constraints.

    This is deliberately narrow: it recognizes output serialization protocols
    only when paired with a directive-like system prompt.
    """
    normalized = " ".join(str(system_prompt or "").split())
    if not normalized:
        return False
    if system_prompt_is_title_generation_sidechannel(normalized):
        return False
    if not _STRUCTURED_FORMAT_RE.search(normalized):
        return False
    if _STRUCTURED_DIRECTIVE_RE.search(normalized):
        return True
    return any(ch in normalized for ch in "{}[]<>|")


def system_prompt_is_title_generation_sidechannel(system_prompt: str) -> bool:
    """Detect Claude Code's session-title side-channel request."""
    normalized = " ".join(str(system_prompt or "").lower().split())
    if not normalized:
        return False
    return (
        "generate a concise" in normalized
        and "title" in normalized
        and "return json" in normalized
        and '"title"' in normalized
    )


def compact_structural_system_prompt(
    system_prompt: str | None,
    *,
    tuning: RoutingSignalTuning = DEFAULT_SIGNAL_TUNING,
) -> str | None:
    """Return a compact system prompt that should affect prompt classification."""
    value = str(system_prompt or "").strip()
    if not value:
        return None
    if (
        len(value) > tuning.compact_system_prompt_char_limit
        or len(value.split()) > tuning.compact_system_prompt_word_limit
    ):
        return None
    if not system_prompt_has_structured_output_constraint(value):
        return None
    return value


def contextual_followup_floor_from_text(
    *,
    prior_text: str,
    latest_text: str,
    tuning: RoutingSignalTuning = DEFAULT_SIGNAL_TUNING,
) -> Tier | None:
    """Infer a follow-up floor from prior/latest text-shape scores."""
    prior = strip_client_wrapper_blocks(str(prior_text or "")).strip()
    latest = strip_client_wrapper_blocks(str(latest_text or "")).strip()
    if not prior or not latest:
        return None

    prior_score = text_substance_score(prior)
    latest_score = text_substance_score(latest)
    if (
        prior_score >= tuning.contextual_complex_prior_score
        and latest_score >= tuning.contextual_latest_complex_score
        and _latest_supports_complex_followup_floor(latest, tuning=tuning)
    ):
        return Tier.COMPLEX
    if (
        prior_score >= tuning.contextual_prior_score
        and latest_score >= tuning.contextual_latest_medium_score
        and _latest_supports_medium_followup_floor(latest, tuning=tuning)
    ):
        return Tier.MEDIUM
    return None


def _latest_supports_medium_followup_floor(
    latest_text: str,
    *,
    tuning: RoutingSignalTuning = DEFAULT_SIGNAL_TUNING,
) -> bool:
    """Require enough latest-turn shape before inheriting a MEDIUM floor."""
    token_estimate = estimate_tokens(latest_text)
    if token_estimate >= tuning.contextual_latest_medium_token_floor:
        return True

    dims = {dim.name: dim.score for dim in extract_structural_features(latest_text)}
    return (
        token_estimate >= tuning.contextual_question_medium_token_floor
        and dims.get("functional_intent", 0.0) < 0.0
    )


def _latest_supports_complex_followup_floor(
    latest_text: str,
    *,
    tuning: RoutingSignalTuning = DEFAULT_SIGNAL_TUNING,
) -> bool:
    """Require enough latest-turn shape before inheriting a COMPLEX floor."""
    token_estimate = estimate_tokens(latest_text)
    if token_estimate >= tuning.contextual_latest_complex_token_floor:
        return True
    if token_estimate < 10:
        return False

    dims = {dim.name: dim.score for dim in extract_structural_features(latest_text)}
    return dims.get("shannon_entropy", 0.0) >= tuning.contextual_short_latest_complex_entropy_score


def vision_prompt_needs_medium_floor(
    *,
    has_vision: bool,
    prompt: str,
    tuning: RoutingSignalTuning = DEFAULT_SIGNAL_TUNING,
) -> bool:
    if not has_vision:
        return False
    text = str(prompt or "").strip()
    return estimate_tokens(text) >= tuning.vision_prompt_token_floor


# A closed-form ask constrains the response space: a yes/no directive, a
# lettered multiple-choice run, or a "which of the following" selection.
# Selection over supplied material is a lookup whose difficulty lives in the
# ask, not the volume of the material. The patterns are response-FORMAT
# markers, not domain keywords.

_MC_OPTION_RE = re.compile(r"(?<![A-Za-z])(?P<letter>[A-D])[.)](?=\s)")
_YES_NO_RE = re.compile(
    r"\b(?:answer|respond|reply)\s+(?:only\s+)?(?:with\s+)?(?:yes\s+or\s+no|true\s+or\s+false)\b"
    r"|\byes\s+or\s+no\b|\btrue\s+or\s+false\b",
    re.IGNORECASE,
)
_WHICH_FOLLOWING_RE = re.compile(r"\bwhich\s+of\s+(?:the\s+)?following\b", re.IGNORECASE)
_SENTENCE_END_RE = re.compile(r"[.?!](?=\s)|\n+")


def _sentence_start_before(text: str, pos: int, back: int = 1) -> int:
    """Start position of the sentence unit *back* units before *pos*.

    Sentence units end at ``.``/``?``/``!`` followed by whitespace, or at a
    newline run. Falls back to the text start when there are fewer units.
    """
    ends = [m.end() for m in _SENTENCE_END_RE.finditer(text, 0, pos)]
    if not ends:
        return 0
    return ends[-back] if len(ends) >= back else 0


def _last_mc_option_run(text: str) -> tuple[int, int] | None:
    """Span of the last ascending run of lettered options (``A. ... B. ...``).

    Returns ``(run_start, run_end)`` or ``None``. A run needs at least two
    distinct ascending letters inside a 1200-char neighborhood so a stray
    ``B.`` in a citation cannot anchor an extraction.
    """
    markers = [(m.start(), ord(m.group("letter"))) for m in _MC_OPTION_RE.finditer(text)]
    if len(markers) < 2:
        return None
    # Walk from the last marker backwards collecting an ascending run.
    run: list[tuple[int, int]] = [markers[-1]]
    for start, letter in reversed(markers[:-1]):
        if letter < run[-1][1] and run[-1][0] - start <= 1200:
            run.append((start, letter))
        elif run[-1][0] - start > 1200:
            break
    run.reverse()
    if len({letter for _, letter in run}) < 2:
        return None
    return run[0][0], run[-1][0]


@lru_cache(maxsize=2048)
def is_closed_form_ask(text: str) -> bool:
    """Whether *text* is a bounded selection question.

    True when the text carries a response-FORMAT marker — a yes/no or
    true/false directive, a lettered multiple-choice run, or a "which of the
    following" selection. The response space of such an ask is closed by
    construction, so the material it cites is reference, not difficulty.
    """
    text = str(text or "")
    if not text.strip() or len(text) > 4096:
        return False
    if _YES_NO_RE.search(text) or _WHICH_FOLLOWING_RE.search(text):
        return True
    return _last_mc_option_run(text) is not None


def extract_closed_form_ask(
    text: str,
    *,
    tuning: RoutingSignalTuning = DEFAULT_SIGNAL_TUNING,
) -> str | None:
    return _extract_closed_form_cached(str(text or ""), tuning)


@lru_cache(maxsize=2048)
def _extract_closed_form_cached(text: str, tuning: RoutingSignalTuning) -> str | None:
    return _extract_closed_form_impl(text, tuning)


def _extract_closed_form_impl(text: str, tuning: RoutingSignalTuning) -> str | None:
    """Return the terminal closed-form ask of a long message, else ``None``.

    ``None`` means "classify the message whole" — the short-message case, and
    any long message whose volume is itself the instruction set (a pasted
    spec, a stack trace to fix). Only a message whose bulk is reference
    material and whose tail is a bounded selection question yields an ask.
    """
    text = str(text or "")
    if len(text) <= tuning.closed_form_ask_min_chars:
        return None
    window_start = max(0, len(text) - tuning.closed_form_ask_window_chars)
    window = text[window_start:]

    ask: str | None = None
    mc_run = _last_mc_option_run(window)
    if mc_run is not None:
        # Include the question stem: back up over the sentence holding the
        # first option marker, then one more unit for a stem glued to it.
        absolute = window_start + mc_run[0]
        stem_start = _sentence_start_before(text, absolute, back=2)
        ask = text[stem_start:]
    if ask is None:
        yn = None
        for m in _YES_NO_RE.finditer(window):
            yn = m
        if yn is not None and yn.end() >= len(window) - 600:
            absolute = window_start + yn.start()
            ask = text[_sentence_start_before(text, absolute, back=1) :]
    if ask is None:
        which = None
        for m in _WHICH_FOLLOWING_RE.finditer(window):
            which = m
        if which is not None:
            absolute = window_start + which.start()
            ask = text[_sentence_start_before(text, absolute, back=1) :]

    if ask is None:
        return None
    ask = ask.strip()
    if not ask or len(ask) > tuning.closed_form_ask_max_chars:
        return None
    if len(ask) >= len(text) * tuning.closed_form_ask_max_share:
        return None
    # Huge reference corpora (LongBench multi-doc QA, book-length inputs) often
    # end in ``A. ... B. ...`` for answer-formatting convenience only; stripping
    # 50k tokens of reasoning context down to the options misreads them as BoolQ.
    context_tokens = estimate_tokens(text)
    if context_tokens > tuning.closed_form_max_context_tokens:
        return None
    if context_tokens > tuning.closed_form_strict_context_tokens and not _has_synthesis_cues(
        text[: len(text) - len(ask)]
    ):
        return None
    return ask


_SYNTHESIS_CUES_RE = re.compile(
    r"\b(?:compare|contrast|synthesize|synthesise|multi-hop|multihop|combine|derive|calculate|"
    r"compute|prove|contradict|inconsisten|across (?:the )?documents|all documents|reasoning|"
    r"step-by-step|justify|chain)\b|综合|推理|计算|比较|证明|矛盾|多步|推导",
    re.IGNORECASE,
)


def _has_synthesis_cues(text: str) -> bool:
    return bool(_SYNTHESIS_CUES_RE.search(text))
