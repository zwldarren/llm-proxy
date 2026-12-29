"""Prompt sources for the label flywheel.

Two sources feed the same pipeline:

* an eval corpus (authored-tier JSONL) — the bootstrap source while served
  traffic is thin, and the validation set for label quality;
* ``request_logs`` — the production source. The sampler reads the SQLite log
  store read-only and never touches the serving path.
"""

import hashlib
import re
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import orjson

from llm_proxy.routing.message_extract import message_has_image, message_text

_WHITESPACE_RE = re.compile(r"\s+")

#: Prompts above this many characters are skipped: generation cost becomes
#: unbounded and the pairwise comparison below it is dominated by context
#: handling rather than by answer quality.
DEFAULT_MAX_PROMPT_CHARS = 200_000

#: A user turn shorter than this carries nothing to label.
MIN_ASK_CHARS = 15


@dataclass(frozen=True)
class PromptItem:
    """One candidate prompt to label."""

    source: str
    source_id: str
    messages: list[dict[str, Any]]
    authored_tier: str | None = None


def _prompt_is_labelable(messages: list[dict[str, Any]], *, max_chars: int) -> bool:
    """Shared eligibility filter for both sources."""
    if not messages:
        return False
    total = 0
    user_text = ""
    for message in messages:
        if not isinstance(message, dict) or message_has_image(message):
            return False
        text = message_text(message)
        total += len(text)
        if message.get("role") == "user":
            user_text = text
    return not (total > max_chars or len(user_text.strip()) < MIN_ASK_CHARS)


def _dedupe_key(messages: list[dict[str, Any]]) -> str:
    """Hash of the whitespace-normalized user turns — near-duplicate guard."""
    turns = [
        _WHITESPACE_RE.sub(" ", message_text(m).strip().lower())
        for m in messages
        if isinstance(m, dict) and m.get("role") == "user"
    ]
    return hashlib.sha256("\n\u241f\n".join(turns).encode("utf-8")).hexdigest()


def iter_corpus_prompts(path: Path) -> Iterator[PromptItem]:
    """Read an authored-tier eval corpus (``id``/``messages``/``expected_tier``)."""
    with Path(path).open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                case = orjson.loads(line)
            except orjson.JSONDecodeError:
                print(f"[corpus] skipping malformed line {line_no} of {path}")
                continue
            messages = case.get("messages")
            if not isinstance(messages, list) or not _prompt_is_labelable(
                messages, max_chars=DEFAULT_MAX_PROMPT_CHARS
            ):
                continue
            yield PromptItem(
                source=f"corpus:{Path(path).stem}",
                source_id=str(case.get("id", f"line-{line_no}")),
                messages=messages,
                authored_tier=case.get("expected_tier"),
            )


def _messages_have_verification_failure(messages: list[dict[str, Any]]) -> bool:
    from llm_proxy.routing.features import extract_routing_features

    try:
        return bool(extract_routing_features(messages).verification_failed)
    except Exception:  # noqa: BLE001 - priority scoring tolerates malformed rows
        return False


def _active_priority_score(
    messages: list[dict[str, Any]],
    metadata_text: str | None,
) -> float:
    """Prioritize informative hard/boundary traffic for active flywheel sampling.

    High escalation probability, held judge verdicts, COMPLEX decisions, and
    multi-turn/long asks yield far higher COMPLEX label density than random
    chronological sampling (ADR-0036).
    """
    score = 0.0
    if metadata_text:
        try:
            meta = orjson.loads(metadata_text)
        except orjson.JSONDecodeError, TypeError:
            meta = None
        if isinstance(meta, dict):
            routing = meta.get("routing")
            if isinstance(routing, dict):
                tier = str(routing.get("tier") or "").upper()
                if tier == "COMPLEX":
                    score += 3.0
                elif tier == "MEDIUM":
                    score += 1.0
                judge = routing.get("judge")
                if isinstance(judge, dict):
                    judge_held = (
                        judge.get("answered") is True
                        and judge.get("shadow") is not True
                        and judge.get("owns_tier") is not True
                    )
                    if judge_held:
                        score += 2.5
                    esc = judge.get("escalation_probability")
                    if isinstance(esc, (int, float)) and not isinstance(esc, bool):
                        score += 4.0 * max(0.0, min(1.0, float(esc)))
    if _messages_have_verification_failure(messages):
        score += 2.5
    total_chars = sum(len(message_text(m)) for m in messages)
    if total_chars >= 4000:
        score += 1.0
    if len(messages) >= 5:
        score += 0.5
    return score


def iter_request_log_prompts(
    db_path: Path,
    *,
    limit: int = 1000,
    max_prompt_chars: int = DEFAULT_MAX_PROMPT_CHARS,
    since_days: int | None = None,
    prioritize_hard: bool = False,
) -> Iterator[PromptItem]:
    """Sample labelable chat requests from ``request_logs``, newest first.

    Read-only: the connection opens with ``mode=ro`` and never writes. Rows are
    filtered to completed text chat completions with bodies logged (the
    ``log_input_output`` switch replaces bodies with a marker when off), then
    deduplicated on user-turn content so one prompt answered many times labels
    once. With ``prioritize_hard=True``, deduplicated rows are sorted by active
    sampling priority (escalation probability, held verdicts, complex/long asks).
    """
    uri = f"file:{Path(db_path).resolve()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    try:
        since_clause = ""
        params: list[Any] = []
        if since_days is not None:
            since_clause = "AND timestamp >= strftime('%s','now', ?)"
            params.append(f"-{since_days} days")
        fetch_cap = limit * 8 if prioritize_hard else limit * 4
        params.append(fetch_cap)  # overfetch: filters and dedupe drop rows
        has_metadata = any(
            row[1] == "log_metadata"
            for row in connection.execute("PRAGMA table_info(request_logs)").fetchall()
        )
        select_cols = (
            "request_id, request_body, log_metadata"
            if has_metadata
            else "request_id, request_body, NULL"
        )
        rows = connection.execute(
            f"SELECT {select_cols} FROM request_logs "
            "WHERE endpoint = '/v1/chat/completions' "
            "AND status_code BETWEEN 200 AND 299 "
            "AND request_body IS NOT NULL "
            "AND request_body NOT LIKE '%BODIES_DISABLED%' "
            "AND json_type(request_body, '$.messages') = 'array' "
            + since_clause
            + " ORDER BY timestamp DESC LIMIT ?",
            params,
        ).fetchall()
    finally:
        connection.close()

    seen: set[str] = set()
    candidates: list[tuple[float, PromptItem]] = []
    for request_id, body_text, metadata_text in rows:
        if not prioritize_hard and len(candidates) >= limit:
            break
        try:
            body = orjson.loads(body_text)
        except orjson.JSONDecodeError, TypeError:
            continue
        messages = body.get("messages")
        if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
            continue
        if not _prompt_is_labelable(messages, max_chars=max_prompt_chars):
            continue
        key = _dedupe_key(messages)
        if key in seen:
            continue
        seen.add(key)
        item = PromptItem(
            source="request_logs",
            source_id=str(request_id),
            messages=messages,
        )
        priority = _active_priority_score(messages, metadata_text) if prioritize_hard else 0.0
        candidates.append((priority, item))

    if prioritize_hard:
        candidates.sort(key=lambda pair: pair[0], reverse=True)
    for _, item in candidates[:limit]:
        yield item
