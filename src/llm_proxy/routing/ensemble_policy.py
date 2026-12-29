"""Pure policy functions for the v2 routing ensemble.

The signal classes in ``routing/signals`` answer "what tier does this signal
see?"; this module answers "how much should each signal count, when may
structure alone force the top tier, and which non-task asks should be held
down?". Every function is pure over plain data so the router, the eval rig and
tests share one definition of the policy without importing the HTTP stack.
"""

import re
from functools import lru_cache
from typing import Any

from llm_proxy.routing.signal_tuning import (
    is_closed_form_ask,
    system_prompt_is_title_generation_sidechannel,
    word_count,
)
from llm_proxy.routing.types import TierVote

# ---------------------------------------------------------------------------
# Signal weights
# ---------------------------------------------------------------------------

#: Signal A reads message metadata only. Without tool traffic it has seen no
#: text at all, so it must not outweigh the two signals that read the ask.
_METADATA_WEIGHT_NO_TEXT_SHORT = 0.08
_METADATA_WEIGHT_NO_TEXT_LONG = 0.12
_METADATA_WEIGHT_WITH_TOOLS = 0.25

_STRUCTURAL_WEIGHT_BASE = 0.40
_STRUCTURAL_WEIGHT_HIGH = 0.50


def metadata_signal_weight(
    has_tool_calls_or_tool_defs: bool,
    msg_count: int,
    user_turn_count: int = 1,
) -> float:
    """Weight for Signal A (metadata) in the v2 ensemble.

    Without tool traffic MetadataSignal has read no text; its turn-count prior
    is weak on a short conversation and only mildly informative on a long
    multi-turn one. With tool traffic the depth prior is real evidence.
    """
    if has_tool_calls_or_tool_defs:
        return _METADATA_WEIGHT_WITH_TOOLS
    if msg_count >= 8 or user_turn_count >= 4:
        return _METADATA_WEIGHT_NO_TEXT_LONG
    return _METADATA_WEIGHT_NO_TEXT_SHORT


def structural_signal_weight(
    has_tools: bool,
    vote_b_tier: int | None,
    vote_b_conf: float,
) -> float:
    """Weight for Signal B (structural) in the v2 ensemble.

    Structural reads the actual ask, so it carries the largest nominal weight;
    abstained votes get zero (the ensemble skips abstentions anyway). High
    confidence on a non-low tier earns the extra half-step. ``has_tools`` is
    accepted so callers can pass live tool context without a second helper.
    """
    del has_tools  # Reserved: tool-aware damping lives in the cap/floor rules.
    if vote_b_tier is None or vote_b_conf <= 0.0:
        return 0.0
    if vote_b_conf <= 0.55:
        # Short-prompt dampening caps B at 0.50: a low-confidence MEDIUM vote
        # must not override both the metadata prior and semantic signal.
        return 0.16
    if vote_b_conf >= 0.90 and vote_b_tier >= 2:
        return _STRUCTURAL_WEIGHT_HIGH
    return _STRUCTURAL_WEIGHT_BASE


# ---------------------------------------------------------------------------
# Structural-high corroboration cap
# ---------------------------------------------------------------------------


def _as_messages(row_or_ctx: dict[str, Any] | Any) -> list[dict[str, Any]]:
    if isinstance(row_or_ctx, dict):
        messages = row_or_ctx.get("messages", [])
    else:
        messages = getattr(row_or_ctx, "messages", [])
    return messages if isinstance(messages, list) else []


def _row_tool_and_length_counts(row_or_ctx: dict[str, Any] | Any) -> tuple[int, int]:
    if not isinstance(row_or_ctx, dict):
        tool_count = getattr(row_or_ctx, "tool_msg_count", None)
        msg_count = getattr(row_or_ctx, "msg_count", None)
        if tool_count is not None and msg_count is not None:
            return int(tool_count), int(msg_count)
    messages = _as_messages(row_or_ctx)
    tool_count = sum(
        1
        for message in messages
        if isinstance(message, dict)
        and (message.get("role") == "tool" or message.get("tool_calls"))
    )
    return tool_count, len(messages)


def _strongest_non_structural_tier(vote_a: TierVote) -> int | None:
    if not vote_a.abstained and vote_a.tier_id is not None and vote_a.confidence >= 0.65:
        return vote_a.tier_id
    return None


def _extra_vote_corroborates(extra_vote: TierVote | None) -> bool:
    if extra_vote is None or extra_vote.abstained or extra_vote.tier_id is None:
        return False
    if extra_vote.tier_id >= 3 and extra_vote.confidence >= 0.50:
        return True
    return extra_vote.tier_id >= 2 and extra_vote.confidence >= 0.40


def should_cap_structural_high(
    row_or_ctx: dict[str, Any] | Any,
    vote_a: TierVote,
    vote_b: TierVote,
    extra_vote: TierVote | None = None,
    *,
    has_complex_reasoning_shape: bool = False,
    is_closed_form: bool = False,
) -> tuple[TierVote, bool, int | None]:
    """Stop uncorroborated structure alone from forcing the top tier.

    Signal B is a safety floor, but on standalone agent scaffolding ("plan, use
    tools, edit files") it over-reads open plans as highest-tier complexity.
    A high B vote therefore needs corroboration: an agreeing semantic vote
    (``extra_vote``, tier >= 2), a formal reasoning shape (math/proof/multi-step
    arithmetic), or a high Signal A reading. Substance alone is deliberately
    not enough (volume is not reasoning shape), so pure open-plan software asks
    still cap at Signal A's reading.

    Returns ``(effective_vote_b, capped, cap_tier)`` where ``capped`` says
    whether the high reading was held down and ``cap_tier`` names the held
    tier (``None`` when not capped).
    """
    if vote_b.abstained or vote_b.tier_id is None:
        return vote_b, False, None
    if vote_b.tier_id < 3 or vote_b.confidence < 0.95:
        return vote_b, False, None

    if _extra_vote_corroborates(extra_vote):
        return vote_b, False, None
    if (
        extra_vote is not None
        and not extra_vote.abstained
        and extra_vote.tier_id is not None
        and extra_vote.tier_id <= 1
        and extra_vote.confidence >= 0.60
    ):
        # A confident semantic vote below the top tier contradicts a pure
        # structural high reading; hold the high vote one tier above it.
        capped_tier = min(2, max(1, extra_vote.tier_id))
        if vote_b.tier_id > capped_tier:
            return TierVote(capped_tier, vote_b.confidence), True, capped_tier
        return vote_b, False, None
    if has_complex_reasoning_shape and not is_closed_form:
        return vote_b, False, None

    tool_msg_count, _msg_count = _row_tool_and_length_counts(row_or_ctx)
    if tool_msg_count > 0:
        return vote_b, False, None

    support_tier = _strongest_non_structural_tier(vote_a)
    if support_tier is not None and support_tier >= 3:
        return vote_b, False, None

    capped_tier = min(2, max(1, support_tier or 1))
    if vote_b.tier_id <= capped_tier:
        return vote_b, False, None
    return TierVote(capped_tier, vote_b.confidence), True, capped_tier


# ---------------------------------------------------------------------------
# Multi-turn and long-context complexity floors
# ---------------------------------------------------------------------------

_MULTITURN_CUE_RE = re.compile(
    r"\b(?:earlier|above|previously|prior|combine|recall|remember|derive|match|"
    r"maintain|consisten\w*|accommodate|adjust|deadline|reference section|"
    r"all the|from the first|as requested|as agreed|initial|original|"
    r"previously provided|definition it provided|the model|the response|"
    r"did the model|does the model|the assistant|contain the title|"
    r"include a mention)\b|"
    r"分别|之前|综合|规则|约束|上面的|前面|组合|还记得",
    re.IGNORECASE,
)

_ACK_ONLY_RE = re.compile(
    r"^\s*(?:thanks|thank you|thank you!|thx|ok|okay|k|got it|sure|yes|no|"
    r"continue|go on|继续|好的|谢谢|收到|嗯|好)\s*[.!。！]*\s*$",
    re.IGNORECASE,
)

_GREETING_RE = re.compile(
    r"^\s*(?:hi|hello|hey|你好|您好|嗨)(?:\s+(?:there|all|everyone))?\s*[!.,。！]*\s*$",
    re.IGNORECASE,
)


def _latest_is_trivial(latest_text: str) -> bool:
    text = (latest_text or "").strip()
    if not text:
        return True
    return bool(_ACK_ONLY_RE.match(text) or _GREETING_RE.match(text))


def _prior_texts_are_substantive(
    messages: list[dict[str, Any]],
    prior_texts: list[str] | None,
) -> bool:
    texts = list(prior_texts or [])
    if not texts:
        user_texts = [
            str(message.get("content") or "")
            for message in messages
            if isinstance(message, dict) and message.get("role") == "user"
        ]
        texts = user_texts[:-1]
    return any(len(text.strip()) >= 120 for text in texts)


def multiturn_complexity_floor(
    messages: list[dict[str, Any]],
    *,
    latest_text: str,
    user_turn_count: int,
    conversation_tokens: int,
    text_substance: float,
    prior_texts: list[str] | None = None,
    semantic_tier_id: int | None = None,
) -> tuple[int | None, str | None]:
    """Floor tier for long non-tool conversations whose last turn is a follow-up.

    MultiChallenge-style memory/reasoning conversations ask the last turn to
    recall, compare or version-edit constraints stated earlier; neither the
    last-turn structural classifier nor metadata can see that the difficulty
    is cross-turn. Returns ``(floor_tier_id, reason)`` or ``(None, None)`` when
    the conversation is not a substantive multi-turn follow-up. Never fires on
    pure greetings or acknowledgements, and requires at least three user turns
    so a two-message long-document MCQ does not trip it.
    """
    if user_turn_count < 3:
        return None, None
    long_context_turns = user_turn_count >= 5 or conversation_tokens >= 3000
    if not long_context_turns:
        return None, None
    if _latest_is_trivial(latest_text):
        return None, None
    if not _prior_texts_are_substantive(messages, prior_texts):
        return None, None

    has_cue = bool(_MULTITURN_CUE_RE.search(latest_text or ""))
    non_trivial = (
        text_substance >= 0.22
        or has_cue
        or (semantic_tier_id is not None and semantic_tier_id >= 2)
    )
    if not non_trivial:
        return None, None

    if semantic_tier_id is not None and semantic_tier_id >= 2 and user_turn_count >= 5:
        return 2, "multiturn-semantic-floor"
    # Cross-turn memory/constraint verification is the COMPLEX MultiChallenge
    # shape; a long multi-turn recall game (MRC) without the cue stays MEDIUM.
    if user_turn_count >= 8 and conversation_tokens >= 2800 and has_cue:
        return 2, "multiturn-context-floor"
    if conversation_tokens >= 3000 and user_turn_count >= 5 and (has_cue or text_substance >= 0.25):
        return 1, "multiturn-medium-floor"
    if user_turn_count >= 5 and conversation_tokens >= 600 and (has_cue or text_substance >= 0.25):
        return 1, "multiturn-medium-floor"
    return None, None


def long_context_complexity_floor(
    conversation_tokens: int,
    closed_form: bool,
    latest_substance: float,
    semantic_tier_id: int | None,
) -> tuple[int | None, str | None]:
    """Floor tier for huge multi-document contexts (LongBench-v2 shape).

    Length alone cannot separate a hard multi-document synthesis from an easy
    one-step lookup, so a closed-form tail is never lifted without a semantic
    vote. With a semantic vote the floor follows it; without one only a
    non-closed-form ask with high substance earns the single MEDIUM step.
    """
    if conversation_tokens <= 6000:
        return None, None
    if semantic_tier_id is not None:
        if semantic_tier_id >= 2:
            return 2, "long-context-semantic-floor"
        if semantic_tier_id == 1:
            return 1, "long-context-semantic-floor"
        return None, None
    if closed_form:
        return None, None
    if latest_substance >= 0.55:
        return 1, "long-context-floor"
    return None, None


# ---------------------------------------------------------------------------
# Side-channel chores and SimpleQA-shaped lookups
# ---------------------------------------------------------------------------


_CONTINUATION_RELAY_RE = re.compile(
    r"^\s*(?:please\s+)?(?:continue|carry on|proceed|go on|keep going|"
    r"continue the task|continue the task until it is complete|"
    r"continue until (?:it is )?complete|keep working until (?:it is )?done)"
    r"(?:\s+(?:the task|until it is complete|until done|with the next step))?"
    r"\s*[.!。！]*\s*$|^\s*(?:继续|继续吧|继续执行|接着|接着做)[。！!]*\s*$",
    re.IGNORECASE,
)

#: Asks that only relay or reformat an already-produced artifact: no analysis,
#: no design, no tests, no multi-step derivation.
_SIDECHANNEL_USER_GUARD_RE = re.compile(
    r"\b(?:implement|refactor|debug|fix|debugging|traceback|stack trace|"
    r"failing test|test suite|pytest|assert|unit test|prove|derive|solve|"
    r"equation|calculate|compute|analy[sz]e|design|architecture|benchmark|"
    r"optimi[sz]e|multi-step|step by step|migrate|rewrite)\b|"
    r"实现|重构|调试|修复|证明|推导|计算|分析|设计|优化",
    re.IGNORECASE,
)
_COMMIT_MESSAGE_RE = re.compile(
    r"\b(?:commit message|conventional commit|git commit)\b"
    r"|提交信息|提交消息",
    re.IGNORECASE,
)
_DIFF_RE = re.compile(r"(?:^|\n)(?:diff --git|@@ |\+\+\+ |--- )|```diff|git diff", re.IGNORECASE)
_FORMAT_CONVERSION_RE = re.compile(
    r"\b(?:convert|reformat|transform|translate|pretty[- ]print|minify|parse)\b"
    r".{0,160}\b(?:to|into|as|from)\b.{0,60}\b(?:json|yaml|yml|xml|csv|toml|markdown|"
    r"table|english|chinese|spanish|french|german|japanese)\b"
    r"|转(?:换|成).{0,20}(?:json|yaml|xml|csv|markdown|表格)|翻译",
    re.IGNORECASE,
)
_DOCSTRING_ONLY_RE = re.compile(
    r"^\s*(?:please\s+)?(?:add|write|generate|insert)\s+(?:a\s+|the\s+)?docstrings?"
    r"(?:\s+(?:for|to))?\b",
    re.IGNORECASE,
)
_SIMPLE_RELAY_RE = re.compile(
    r"^\s*(?:please\s+)?(?:repeat|echo|just say|just reply|just output|reply|respond)\b"
    r".{0,80}\b(?:back|with|only)\b"
    r"|^\s*(?:just\s+)?(?:say|output|print)\s+[\"'`].{0,60}[\"'`]\s*[.!]?\s*$"
    r"|^\s*(?:repeat|echo)\s+(?:this|that|the following)\s*[.!]?\s*$"
    r"|^\s*(?:原样|重复|输出|回答)\s*.{0,40}$",
    re.IGNORECASE,
)


def is_continuation_relay(text: str) -> bool:
    """Whether *text* is a bare tool-loop continuation prompt.

    "Continue the task until it is complete." carries no ask of its own: its
    complexity is the pending tool chain, which MetadataSignal owns. Structural
    classification of such a turn is meaningless, and side-channel capping
    would wrongly demote a multi-step chain to SIMPLE.
    """
    value = " ".join(str(text or "").split())
    if not value:
        return False
    return bool(_CONTINUATION_RELAY_RE.match(value))


@lru_cache(maxsize=4096)
def is_sidechannel_chore(system_prompt: str | None, user_text: str) -> str | None:
    """Name the side-channel chore a turn performs, or ``None``.

    Chores are bounded requests around an artifact the model already has:
    Claude Code session titles, a commit message over a supplied diff, format
    conversion/translation of a short snippet, docstring-only asks and pure
    relays. Callers may cap these at SIMPLE (tier 0). Deliberately
    conservative: any coding, testing, debugging, math or analysis cue in the
    user ask returns ``None`` so a real implementation turn is never demoted.
    """
    raw_user = str(user_text or "")
    if len(raw_user) > 4000:
        raw_user = raw_user[:2500] + " " + raw_user[-1500:]
    user = " ".join(raw_user.split())
    system = " ".join(str(system_prompt or "").split())
    if not user:
        return None

    if system and system_prompt_is_title_generation_sidechannel(system):
        return "title_generation"

    combined = f"{system}\n{user}".lower()
    if _COMMIT_MESSAGE_RE.search(combined) and _DIFF_RE.search(user):
        return "commit_message"
    if _COMMIT_MESSAGE_RE.search(system) and "diff" in user.lower() and len(user) <= 4000:
        return "commit_message"

    if _SIDECHANNEL_USER_GUARD_RE.search(user):
        return None

    if _SIMPLE_RELAY_RE.match(user):
        return "simple_relay"
    if _DOCSTRING_ONLY_RE.match(user) and len(user) <= 600:
        return "docstring_only"
    if _FORMAT_CONVERSION_RE.search(user) and len(user) <= 1200:
        return "format_conversion"
    if _ACK_ONLY_RE.match(user) or _GREETING_RE.match(user):
        return "simple_relay"
    return None


_CODE_SHAPE_RE = re.compile(
    r"\bdef\s+\w+\s*\(|\bclass\s+\w+\s*[:(]|```|^\s*(?:import|from)\s+\w+|#include\b|"
    r"\bfunction\s+\w+\s*\(|\bSELECT\b.+\bFROM\b",
    re.MULTILINE,
)

_MATH_SHAPE_RE = re.compile(
    r"\$[^$]+\$|\\[a-zA-Z]+|\^|√|≤|≥|≠|∫|π|∈|"
    r"\b(?:equation|polynomial|theorem|lemma|proof|prove|derive|derivative|integral|"
    r"sum of|product of|divisor|factorial|fraction|percentage|probability|"
    r"quadratic|modulus|remainder|coefficient|sine|cosine|logarithm|"
    r"prime\s+(?:number|numbers|factor|factors|integer|integers)|factors?\s+of|"
    r"multiple\s+of|least\s+positive\s+integer|greatest\s+common|"
    r"(?:geometric|arithmetic|power|taylor|infinite)\s+series|"
    r"sequence\s+of|slope\s+of|area\s+of|volume\s+of|radius\s+of|circumference|"
    r"tangent\s+(?:line|to)|triangle\s+[A-Z]{2,}|right\s+triangle)\b|"
    r"方程|证明|推导|概率|面积|体积|余数|质数",
    re.IGNORECASE,
)

_ARITHMETIC_WORD_RE = re.compile(
    r"\d+\s*(?:%|percent\b)|\b(?:in total|altogether|remaining|left over)\b|"
    r"\d+\s*\w*\s*\b(?:per|each)\b|\b(?:per|each)\s+\w+\s*\d",
    re.IGNORECASE,
)

_UNIT_AFTER_DIGIT_RE = re.compile(
    r"\d\s*(?:dollars?|cents?|euros?|kg|km|mph|meters?|miles|hours?|minutes?|"
    r"days?|weeks?|years?|bolts?|cups?|eggs?|books?|items?|acres?)\b",
    re.IGNORECASE,
)

_FRACTION_WORD_RE = re.compile(
    r"\btwice\s+as\s+many\b|"
    r"\bhalf\s*(?:that|as|of\s+(?:what|the remaining|his|her|their|it|them))\b|"
    r"\b(?:a|one)\s+(?:third|quarter)\b",
    re.IGNORECASE,
)

_WORD_PROBLEM_DIGIT_RE = re.compile(r"\d")

_QUESTION_STARTER_RE = re.compile(
    r"^\s*(?:who|whom|whose|what|which|when|where|why|how|in which|on what|"
    r"to whom|by whom|in what|on which|from whom|from which|by what|at what|"
    r"for how many|for how much|what day|what year)\b|"
    r"^\s*(?:谁|什么|哪|何时|哪里|为什么|多少|哪一年)",
    re.IGNORECASE,
)

_MULTI_STEP_LOOKUP_RE = re.compile(
    r"\b(?:step by step|step-by-step|explain why|explain how|compare|contrast|"
    r"difference between|analy[sz]e|evaluate|derive|prove|calculate|compute|"
    r"solve|show your work|work out|if .+ then|how many .+ (?:left|remain)|"
    r"based on the (?:above|following)|list all|rank|summari[sz]e the reasoning)\b|"
    r"分别|比较|计算|证明|推导|为什么|步骤|详细说明",
    re.IGNORECASE,
)


@lru_cache(maxsize=4096)
def has_complex_reasoning_shape(text: str) -> bool:
    """Whether *text* carries formal/math/proof/multi-step reasoning shape.

    This is the corroboration the structural-high cap looks for. It is
    deliberately about reasoning form (LaTeX/math symbols, equations, proofs,
    arithmetic word problems with multiple quantities) rather than software
    vocabulary: "design a distributed rate limiter" is an open plan, not a
    derivation, and must not bypass the cap. Code-shaped asks (HumanEval
    function specs) are implementations, not derivations, so they stay False.
    """
    value = str(text or "")
    if not value.strip():
        return False
    has_latex_math = bool(re.search(r"\$[^$]+\$|\\[a-zA-Z]+", value))
    if _CODE_SHAPE_RE.search(value) and not has_latex_math:
        return False
    if _MATH_SHAPE_RE.search(value):
        return True
    if _WORD_PROBLEM_DIGIT_RE.search(value) and re.search(r"\d\s*=\s*\d", value):
        return True
    digit_count = sum(1 for ch in value if ch.isdigit())
    if digit_count >= 1 and (
        _FRACTION_WORD_RE.search(value) or re.search(r"\d+\s*(?:%|percent)\b", value, re.IGNORECASE)
    ):
        return True
    if digit_count >= 2 and _ARITHMETIC_WORD_RE.search(value):
        return True
    if digit_count >= 3 and _UNIT_AFTER_DIGIT_RE.search(value):
        return True
    lowered = value.lower()
    return bool(
        any(
            marker in lowered
            for marker in (
                "traceback",
                "stack trace",
                "assertionerror",
                "show that",
                "step by step",
                "step-by-step",
                "multi-step",
            )
        )
    )


_QUESTION_TAIL_RE = re.compile(
    r"(?:\bquestion|(?:^|\n)\s*q\b|\bproblem|问题)\s*[:：]\s*", re.IGNORECASE
)
_MC_OPTION_SPLIT_RE = re.compile(r"(?<![A-Za-z])[A-D][.)]\s+")


def _operative_question_text(text: str) -> str:
    """Strip a trailing Question: stem and any lettered option run."""
    value = str(text or "")
    matches = list(_QUESTION_TAIL_RE.finditer(value))
    if matches:
        tail = value[matches[-1].end() :].strip()
        if tail:
            value = tail
    parts = _MC_OPTION_SPLIT_RE.split(value, maxsplit=1)
    if len(parts) == 2 and len(parts[0].strip()) >= 8:
        value = parts[0].strip()
    return value


def complex_reasoning_shape_for_ask(
    latest_text: str,
    classification_text: str,
    is_closed_form: bool,
) -> bool:
    """Reasoning-shape check over the operative ask, not the supplied corpus.

    For a closed-form selection ask the passage is reference material; its
    numbers and units must not make a yes/no lookup look like a derivation.
    A ``Question:`` tail and lettered option runs are stripped first, so a
    passage's dates/percentages never bypass the structural-high cap.
    """
    source = classification_text if is_closed_form else latest_text
    return has_complex_reasoning_shape(_operative_question_text(source))


@lru_cache(maxsize=4096)
def is_simple_factual_lookup(
    user_text: str,
    classification_text: str,
    word_count: int,
) -> bool:
    """Whether an ask is a short single-hop factoid lookup (SimpleQA shape).

    Rare proper nouns and years in such questions inflate the n-gram
    structural classifier; callers may dampen Signal B or cap the tier for
    these turns. Returns ``False`` for any multi-step, comparative, explanatory
    or quantitative reasoning shape, so GSM8K/MATH/AIME derivations are never
    suppressed. A bounded closed-form selection ask also qualifies (lookup over
    supplied material).
    """
    user = str(user_text or "")
    ask_text = str(classification_text or user)
    if len(user) > 600:
        # Factoid lookups are short asks, never multi-paragraph prompts.
        return False
    if not ask_text.strip():
        return False
    closed_form = is_closed_form_ask(ask_text) or is_closed_form_ask(user)
    operative = _operative_question_text(ask_text if closed_form else user)
    shape_source = operative if closed_form else user
    if has_complex_reasoning_shape(shape_source):
        return False
    if _MULTI_STEP_LOOKUP_RE.search(operative):
        return False
    # Questions about the model's own prior response are cross-turn memory
    # checks (MultiChallenge shape), not model-knowledge lookups.
    if re.search(
        r"\b(?:the model|the response|did the model|does the model|the assistant)\b",
        user,
        re.IGNORECASE,
    ):
        return False

    if not closed_form:
        if word_count > 45:
            return False
        if len(user.strip()) > 600:
            return False
        text = operative.strip()
        ends_question = text.endswith(("?", "？"))
        starts_question = bool(_QUESTION_STARTER_RE.match(text))
        if not (ends_question or starts_question):
            return False
        has_question_word = starts_question or bool(
            re.search(
                r"\b(?:who|whom|whose|what|which|when|where|how many|how much|how long)\b",
                text,
                re.IGNORECASE,
            )
        )
        return has_question_word

    # Closed-form: a bounded selection ask is a lookup, but keep the length
    # check on the operative ask so a huge instruction-dense turn is not read
    # as a one-hop factoid.
    return not (len(operative) > 800 or len(ask_text.strip()) > 2000)


def is_lightweight_tool_name(name: str) -> bool:
    """Whether a tool name reads as a direct-fill device/simple lookup call."""
    normalized = str(name or "").strip().lower()
    if not normalized:
        return False
    return bool(
        any(
            marker in normalized
            for marker in (
                "thermostat",
                "temperature",
                "weather",
                "forecast",
                "time",
                "timer",
                "alarm",
                "light",
                "lamp",
                "bulb",
                "volume",
                "brightness",
                "blind",
                "shade",
                "door",
                "lock",
                "plug",
                "outlet",
                "camera",
                "calendar",
                "reminder",
                "schedule",
                "toggle",
                "turn_on",
                "turn_off",
                "set_",
                "get_",
                "open_",
                "close_",
                "control_",
                "activate_",
                "query_",
                "lookup_",
            )
        )
    )


__all__ = [
    "complex_reasoning_shape_for_ask",
    "has_complex_reasoning_shape",
    "is_continuation_relay",
    "is_lightweight_tool_name",
    "is_sidechannel_chore",
    "is_simple_factual_lookup",
    "long_context_complexity_floor",
    "metadata_signal_weight",
    "multiturn_complexity_floor",
    "should_cap_structural_high",
    "structural_signal_weight",
    "word_count",
]
