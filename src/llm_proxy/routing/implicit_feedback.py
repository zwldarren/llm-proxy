"""Implicit quality feedback from the conversation history at routing time.

The tail of a conversation carries a free verdict on the *previous* turn's
model: a resent question, a correction, a cascade of failing tool results, or a
clean verification pass. Detectors are pure functions over the message list so
they can be exercised without process state; the per-conversation memory that
supplies the previous turn's model is a bounded TTL map, and every update goes
to the shared ``ModelExperienceStore`` in memory only — no DB write happens on
the request path.
"""

import re
import time
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

from llm_proxy.core.conversation_key import conversation_key
from llm_proxy.routing.features import (
    SUCCESSFUL_FAILURE_SUMMARY_RE,
    tool_result_is_error,
)
from llm_proxy.routing.message_extract import message_text
from llm_proxy.routing.model_experience import FEEDBACK_QUALITY_REWARDS

#: Per-conversation memory bound and TTL; stale conversations are evicted on touch.
MAX_TRACKED_CONVERSATIONS = 4096
STATE_TTL_SECONDS = 1800

#: A resend inside this window counts as a retry of the same question.
RETRY_WINDOW_SECONDS = 120

#: One penalty per conversation per minute so rapid retries collapse into one.
PENALTY_COOLDOWN_SECONDS = 60

#: Positive rewards are rate-limited per model so a long agent run cannot farm them.
REWARD_COOLDOWN_SECONDS = 300

_SIMILARITY_THRESHOLD = 0.85

#: Length ratio above which a nudge appended to the old question
#: ("… answer again") still reads as the same question.
_CONTAINMENT_RATIO = 0.75

#: Virtual model aliases: a request naming one of these was auto-routed.
_VIRTUAL_ALIASES = frozenset({"auto", "fast", "best"})

_TOKEN_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]")

#: "Switch me to a stronger model" / open hostility — the strongest negative.
_STRONG_UPGRADE_MARKERS = (
    "用更强的模型",
    "换个更强",
    "换个更聪明",
    "switch to a better model",
    "switch to a stronger model",
    "use a stronger model",
    "use a better model",
    "are you dumb",
    "you are useless",
    "太蠢",
    "太笨",
)

#: Explicit correction of the previous answer in EN/ZH.
_CORRECTION_MARKERS = (
    "that's wrong",
    "that is wrong",
    "this is wrong",
    "that's incorrect",
    "wrong answer",
    "incorrect",
    "this doesn't work",
    "doesn't work",
    "didn't work",
    "still failing",
    "still fails",
    "still broken",
    "not working",
    "完全不对",
    "还是报错",
    "还是不行",
    "重新算",
    "不正确",
    "错了",
    "没用",
)

#: Verification-pass phrasing; only checked after ``tool_result_is_error`` is
#: false, so "0 failed" cannot be confused with a failure summary.
_CLEAN_VERIFICATION_RE = re.compile(
    r"(?:"
    r"\b\d+\s+passed\b"
    r"|\ball\s+tests?\s+passed\b"
    r"|\b0\s+(?:failed|failures?|errors?)\b"
    r"|\bno\s+(?:failed|failures?|errors?)\b"
    r"|\bexit\s+code\s+0\b"
    r"|\bbuild\s+succeed(?:ed|s)\b"
    r"|\b(?:checks?|lint|tests?)\s+passed\b"
    r")",
    re.IGNORECASE,
)


class FeedbackEvent(NamedTuple):
    """One (model, signal, reason) update to apply to the experience store."""

    model: str
    signal: str
    reason: str


@dataclass(slots=True)
class ConversationState:
    """What the previous routed turn of one conversation looked like."""

    model: str | None = None
    user_text: str = ""
    user_turns: int = 0
    updated_at: float = 0.0
    was_virtual: bool = False
    tier: str | None = None
    task_type: str | None = None
    last_penalty_at: float = 0.0
    last_penalty_signal: str = ""


class ImplicitFeedbackTracker:
    """Bounded TTL memory of the last routed turn per conversation key.

    A process-lifetime instance is owned by
    ``RuntimeServices.implicit_feedback_tracker()``; tests build their own so
    state never leaks between cases.
    """

    def __init__(
        self,
        *,
        max_entries: int = MAX_TRACKED_CONVERSATIONS,
        ttl_seconds: float = STATE_TTL_SECONDS,
    ) -> None:
        self._entries: OrderedDict[str, ConversationState] = OrderedDict()
        self._reward_at: OrderedDict[str, float] = OrderedDict()
        self._max_entries = max(1, int(max_entries))
        self._ttl_seconds = float(ttl_seconds)

    def get(self, key: str, *, now: float) -> ConversationState | None:
        state = self._entries.get(key)
        if state is None:
            return None
        if self._ttl_seconds > 0 and now - state.updated_at > self._ttl_seconds:
            self._entries.pop(key, None)
            return None
        self._entries.move_to_end(key)
        return state

    def get_or_create(self, key: str, *, now: float) -> ConversationState:
        state = self.get(key, now=now)
        if state is not None:
            return state
        state = ConversationState(updated_at=now)
        self._entries[key] = state
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)
        return state

    def reward_allowed(
        self, model: str, *, now: float, cooldown: float = REWARD_COOLDOWN_SECONDS
    ) -> bool:
        last = self._reward_at.get(model)
        return last is None or now - last >= cooldown

    def mark_reward(self, model: str, *, now: float) -> None:
        self._reward_at[model] = now
        self._reward_at.move_to_end(model)
        while len(self._reward_at) > self._max_entries:
            self._reward_at.popitem(last=False)

    def __len__(self) -> int:
        return len(self._entries)

    def reset(self) -> None:
        self._entries.clear()
        self._reward_at.clear()


def text_similarity(first: str, second: str) -> float:
    """Word/character Jaccard overlap of two user utterances in ``[0, 1]``."""
    first_tokens = set(_TOKEN_RE.findall(first.lower()))
    second_tokens = set(_TOKEN_RE.findall(second.lower()))
    if not first_tokens or not second_tokens:
        return 0.0
    return len(first_tokens & second_tokens) / len(first_tokens | second_tokens)


def is_repeat_question(previous: str, current: str) -> bool:
    """Whether ``current`` resends ``previous``: identical text or near-identical tokens."""
    previous_norm = " ".join(previous.lower().split())
    current_norm = " ".join(current.lower().split())
    if not previous_norm or not current_norm:
        return False
    if previous_norm == current_norm:
        return True
    if len(previous_norm) >= 20 and (
        previous_norm in current_norm or current_norm in previous_norm
    ):
        shorter = min(len(previous_norm), len(current_norm))
        longer = max(len(previous_norm), len(current_norm))
        if shorter / longer >= _CONTAINMENT_RATIO:
            return True
    return text_similarity(previous_norm, current_norm) >= _SIMILARITY_THRESHOLD


def _tool_result_failed(message: dict[str, Any], text: str) -> bool:
    """Whether a tool result reports a failure.

    Successful summaries ("0 failed", "no errors") are stripped before the
    shared classifier runs: its raw marker list counts any ``N failed`` as a
    failure, which would read a passing pytest run as a failed one.
    """
    if not text:
        return False
    if message.get("is_error") or message.get("isError"):
        return True
    stripped = SUCCESSFUL_FAILURE_SUMMARY_RE.sub(" ", text)
    return tool_result_is_error(message, stripped)


def _last_user_index(messages: Sequence[Any]) -> int | None:
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, dict) and message.get("role") == "user":
            return index
    return None


def _previous_user_text(messages: Sequence[Any], before_index: int) -> str | None:
    for index in range(before_index - 1, -1, -1):
        message = messages[index]
        if isinstance(message, dict) and message.get("role") == "user":
            return message_text(message)
    return None


def _has_preceding_assistant(messages: Sequence[Any], before_index: int) -> bool:
    for message in messages[:before_index]:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        if (
            message_text(message).strip()
            or message.get("tool_calls")
            or message.get("function_call")
        ):
            return True
    return False


def _last_user_text(messages: Sequence[Any]) -> str:
    index = _last_user_index(messages)
    if index is None:
        return ""
    message = messages[index]
    return message_text(message) if isinstance(message, dict) else ""


def _user_turn_count(messages: Sequence[Any]) -> int:
    return sum(
        1 for message in messages if isinstance(message, dict) and message.get("role") == "user"
    )


def detect_repeat_retry(
    current_text: str,
    previous_text: str | None,
    *,
    elapsed_seconds: float | None = None,
    window_seconds: float = RETRY_WINDOW_SECONDS,
) -> bool:
    """True when the user resent the previous question inside the retry window."""
    if not previous_text:
        return False
    if elapsed_seconds is not None and not (0.0 <= elapsed_seconds <= window_seconds):
        return False
    return is_repeat_question(previous_text, current_text)


def detect_dissatisfaction(messages: Sequence[Any]) -> tuple[str, str] | None:
    """``(signal, reason)`` when the last user turn rejects or corrects the answer.

    Only a follow-up can correct: without a preceding assistant turn there is
    nothing to reject.
    """
    index = _last_user_index(messages)
    if index is None or not _has_preceding_assistant(messages, index):
        return None
    message = messages[index]
    text = message_text(message) if isinstance(message, dict) else ""
    lowered = text.lower()
    if not lowered.strip():
        return None
    if any(marker in lowered for marker in _STRONG_UPGRADE_MARKERS):
        return ("strong", "manual-model-switch")
    if any(marker in lowered for marker in _CORRECTION_MARKERS):
        return ("weak", "user-correction")
    return None


def count_trailing_tool_failures(messages: Sequence[Any]) -> int:
    """Consecutive failing tool results in the trailing agent steps.

    Walks backwards from the tail: a successful tool result, the assistant's
    final (text-bearing) answer, or the user turn ends the cascade. An assistant
    message with no text (or with tool calls) is an intermediate agent step and
    is skipped rather than ending the run.
    """
    failures = 0
    for message in reversed(messages):
        if not isinstance(message, dict):
            break
        role = message.get("role")
        if role == "assistant":
            if message.get("tool_calls") or message.get("function_call"):
                continue
            if not message_text(message).strip():
                continue
            break
        if role != "tool":
            break
        if _tool_result_failed(message, message_text(message)):
            failures += 1
        else:
            break
    return failures


def detect_tool_failure_cascade(messages: Sequence[Any]) -> str | None:
    """Signal for a cascade of failing tool results: weak at 2, strong at 3+."""
    failures = count_trailing_tool_failures(messages)
    if failures >= 3:
        return "strong"
    if failures >= 2:
        return "weak"
    return None


def _last_tool_message(messages: Sequence[Any]) -> tuple[int, dict[str, Any]] | None:
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, dict) and message.get("role") == "tool":
            return index, message
    return None


def detect_clean_success(messages: Sequence[Any]) -> bool:
    """True when the latest tool result is a clean verification pass."""
    found = _last_tool_message(messages)
    if found is None:
        return False
    _, message = found
    text = message_text(message)
    if not text or _tool_result_failed(message, text):
        return False
    if _CLEAN_VERIFICATION_RE.search(text):
        return True
    return bool(SUCCESSFUL_FAILURE_SUMMARY_RE.search(text))


def _is_virtual_alias(model: str | None) -> bool:
    return model is None or model.strip().lower() in _VIRTUAL_ALIASES


def detect_implicit_feedback(
    messages: Sequence[Any],
    *,
    prev_model: str | None,
    now: float,
    previous_user_text: str | None = None,
    previous_timestamp: float | None = None,
    previous_user_turns: int | None = None,
    requested_model: str | None = None,
    previous_was_virtual: bool = False,
) -> list[FeedbackEvent]:
    """Events for the previous turn's model implied by the conversation tail.

    Pure: no state is read or written. At most one penalty is emitted per call
    (the strongest one), because a single user action must not be charged twice;
    a clean verification reward is emitted only when no penalty fired. Passing
    ``previous_user_turns`` gates the user-message detectors on a *new* user
    turn: an agent tool loop resends the same question on every step and must
    not read as a retry of itself.
    """
    if not prev_model:
        return []

    penalties: list[tuple[int, str, str]] = []
    new_user_turn = previous_user_turns is None or _user_turn_count(messages) > previous_user_turns
    last_user_index = _last_user_index(messages)
    if last_user_index is not None and new_user_turn:
        message = messages[last_user_index]
        current_text = message_text(message) if isinstance(message, dict) else ""
        previous_text = (
            previous_user_text
            if previous_user_text is not None
            else _previous_user_text(messages, last_user_index)
        )
        elapsed = (now - previous_timestamp) if previous_timestamp is not None else None
        if detect_repeat_retry(current_text, previous_text, elapsed_seconds=elapsed):
            penalties.append((1, "weak", "repeat-retry"))
        dissatisfaction = detect_dissatisfaction(messages)
        if dissatisfaction is not None:
            signal, reason = dissatisfaction
            penalties.append((2 if signal == "strong" else 1, signal, reason))

    if (
        previous_was_virtual
        and requested_model is not None
        and not _is_virtual_alias(requested_model)
        and requested_model != prev_model
    ):
        # The operator pinned an explicit model after an auto-routed turn: a
        # soft vote of no confidence in what auto picked.
        penalties.append((1, "weak", "manual-switch-after-auto"))

    cascade = detect_tool_failure_cascade(messages)
    if cascade is not None:
        penalties.append((2 if cascade == "strong" else 1, cascade, "tool-failure-cascade"))

    if penalties:
        _, signal, reason = max(penalties, key=lambda candidate: candidate[0])
        return [FeedbackEvent(prev_model, signal, reason)]
    if detect_clean_success(messages):
        return [FeedbackEvent(prev_model, "ok", "clean-verification")]
    return []


def _apply_event(
    store: Any,
    model: str,
    signal: str,
    *,
    tier: str | None = None,
    task_type: str | None = None,
) -> bool:
    """Deliver one signal to the store's continuous quality channel."""
    quality = FEEDBACK_QUALITY_REWARDS.get(signal, 0.5)
    apply_signal = getattr(store, "apply_implicit_signal", None)
    if not callable(apply_signal):
        return False
    apply_signal(model, quality, tier=tier, task_type=task_type)
    return True


def apply_implicit_feedback(
    experience_store: Any,
    events: Sequence[Sequence[str]],
    *,
    tier: str | None = None,
    task_type: str | None = None,
) -> list[str]:
    """Apply ``events`` to the store; returns the reasons that were applied.

    ``tier``/``task_type`` describe the served turn the feedback is about, so
    the store also updates the matching ``(model, tier)`` / ``(model, task)``
    buckets instead of only the global model row.
    """
    applied: list[str] = []
    for model, signal, reason in events:
        if not model:
            continue
        if _apply_event(experience_store, model, signal, tier=tier, task_type=task_type):
            applied.append(reason)
    return applied


def _decision_tier(decision: Any) -> str | None:
    tier = getattr(decision, "tier", None)
    if tier is None:
        return None
    raw = getattr(tier, "value", tier)
    text = str(raw).strip().lower()
    return text or None


def update_conversation_feedback_state(
    conversation_key: str | None,
    *,
    model: str | None = None,
    tier: str | None = None,
    task_type: str | None = None,
    now: float | None = None,
    tracker: ImplicitFeedbackTracker,
) -> None:
    """Update the tracked previous-turn model/tier/task after a serving swap."""
    if not conversation_key:
        return
    timestamp = time.monotonic() if now is None else float(now)
    state = tracker.get_or_create(conversation_key, now=timestamp)
    if isinstance(model, str) and model:
        state.model = model
    if isinstance(tier, str) and tier:
        state.tier = tier
    if isinstance(task_type, str) and task_type:
        state.task_type = task_type
    state.updated_at = timestamp


def _conversation_key_for(decision: Any, messages: Sequence[Any]) -> str | None:
    key = getattr(decision, "conversation_key", None)
    if isinstance(key, str) and key:
        return key
    return conversation_key(None, list(messages))


def _implicit_feedback_enabled(config: Any) -> bool:
    if config is None:
        return True
    smart = getattr(config, "smart_routing", None)
    value = getattr(smart, "implicit_feedback", True) if smart is not None else True
    if isinstance(value, bool):
        return value
    enabled = getattr(value, "enabled", True)
    return enabled is not False


def _cooldown(
    events: Sequence[FeedbackEvent],
    state: ConversationState | None,
    tracker: ImplicitFeedbackTracker,
    *,
    now: float,
) -> list[FeedbackEvent]:
    """Drop events suppressed by the per-conversation penalty or reward cooldowns."""
    kept: list[FeedbackEvent] = []
    for event in events:
        model, signal, _ = event
        if signal == "ok":
            if tracker.reward_allowed(model, now=now):
                tracker.mark_reward(model, now=now)
                kept.append(event)
            continue
        last_at = state.last_penalty_at if state is not None else 0.0
        last_signal = state.last_penalty_signal if state is not None else ""
        in_cooldown = last_at > 0.0 and (now - last_at) < PENALTY_COOLDOWN_SECONDS
        if in_cooldown and not (signal == "strong" and last_signal != "strong"):
            continue
        kept.append(event)
    return kept


def record_implicit_feedback(
    decision: Any,
    messages: Sequence[Any],
    experience_store: Any,
    *,
    requested_model: str | None = None,
    now: float | None = None,
    config: Any | None = None,
    tracker: ImplicitFeedbackTracker,
) -> list[str]:
    """Detect implicit signals for the previous turn and apply them to the store.

    ``decision`` is the *current* turn's decision: its ``model`` becomes the
    previous model for this conversation's next request, and its
    ``conversation_key`` (or a hash of the first user message) keys the state.
    Returns the reasons whose feedback was applied, for telemetry.
    """
    if experience_store is None or not messages or not _implicit_feedback_enabled(config):
        return []
    timestamp = time.monotonic() if now is None else float(now)
    key = _conversation_key_for(decision, messages)
    if not key:
        return []
    active = tracker
    state = active.get(key, now=timestamp)
    events = detect_implicit_feedback(
        messages,
        prev_model=state.model if state is not None else None,
        now=timestamp,
        previous_user_text=state.user_text if state is not None else None,
        previous_timestamp=(state.updated_at or None) if state is not None else None,
        previous_user_turns=state.user_turns if state is not None else None,
        requested_model=requested_model,
        previous_was_virtual=state.was_virtual if state is not None else False,
    )
    applied_events = _cooldown(events, state, active, now=timestamp)
    reasons = apply_implicit_feedback(
        experience_store,
        applied_events,
        tier=state.tier if state is not None else None,
        task_type=state.task_type if state is not None else None,
    )

    current = active.get_or_create(key, now=timestamp)
    model = getattr(decision, "model", None)
    current.model = model if isinstance(model, str) and model else None
    current.tier = _decision_tier(decision)
    task_type = getattr(decision, "task_type", None)
    current.task_type = task_type if isinstance(task_type, str) and task_type else None
    current.user_text = _last_user_text(messages)
    current.user_turns = _user_turn_count(messages)
    current.updated_at = timestamp
    current.was_virtual = _is_virtual_alias(requested_model)
    if reasons:
        # One event per call (see ``detect_implicit_feedback``); only applied
        # penalties arm the per-conversation cooldown.
        for event in applied_events:
            if event.signal in ("weak", "strong"):
                current.last_penalty_at = timestamp
                current.last_penalty_signal = event.signal
    return reasons


__all__ = [
    "FeedbackEvent",
    "ImplicitFeedbackTracker",
    "apply_implicit_feedback",
    "count_trailing_tool_failures",
    "detect_clean_success",
    "detect_dissatisfaction",
    "detect_implicit_feedback",
    "detect_repeat_retry",
    "detect_tool_failure_cascade",
    "is_repeat_question",
    "record_implicit_feedback",
    "text_similarity",
    "update_conversation_feedback_state",
]
