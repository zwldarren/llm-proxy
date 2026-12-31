"""Offline batch System One judge soft-labeler for semantic head distillation.

Queries a System One judge endpoint (proxy ``/v1/systemone`` or OpenRouter)
over prompts sampled from a JSONL file, the local distillation cache, or the
SQLite request log store, and writes soft probability distributions
(``tier_probs``, ``task_probs``, ``escalation_prob``) directly consumable by
``distill_semantic --judge-soft-labels``. Offline only; never runs on the
request path.
"""

import argparse
import asyncio
import json
import os
import random
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llm_proxy.routing.eval.judges import (
    OPENROUTER_JUDGE_MODEL,
    OPENROUTER_JUDGE_URL,
    JudgeOutcome,
    JudgeTransport,
    OllamaSystemOneJudge,
    OpenRouterSystemOneJudge,
)
from llm_proxy.routing.features import _message_text
from llm_proxy.routing.flywheel.distill_semantic import (
    CACHE_DIR,
    DATASET_SOURCES,
    EVAL_DIR,
    TIER_NAMES,
    Decontaminator,
    _label_source_row,
    _normalize_prompt,
    fetch_source,
    load_eval_prompts,
)
from llm_proxy.routing.flywheel.sources import iter_request_log_prompts
from llm_proxy.routing.judge.rubric import (
    RUBRIC_VERSION,
    build_judge_questions,
    build_judge_state,
)
from llm_proxy.routing.types import TASK_TYPES

DEFAULT_PROXY_JUDGE_URL = "http://localhost:9911"
DEFAULT_PROXY_JUDGE_MODEL = "jev-latest"


@dataclass(frozen=True, slots=True)
class SoftLabelCandidate:
    """One prompt queued for System One judge soft-labeling."""

    prompt: str
    messages: list[dict[str, Any]]
    source: str


def _messages_to_prompt(messages: Sequence[dict[str, Any]]) -> str:
    parts: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        text = _message_text(msg.get("content")).strip()
        if text:
            parts.append(text)
    return "\n".join(parts)


def load_candidates_from_jsonl(path: Path) -> list[SoftLabelCandidate]:
    """Read prompts from a JSONL file (``prompt``/``text`` or ``messages``)."""
    candidates: list[SoftLabelCandidate] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict):
            continue
        raw_messages = row.get("messages")
        if isinstance(raw_messages, list) and raw_messages:
            messages = [m for m in raw_messages if isinstance(m, dict)]
            prompt = _messages_to_prompt(messages)
        else:
            prompt = str(
                row.get("prompt") or row.get("text") or row.get("instruction") or ""
            ).strip()
            messages = [{"role": "user", "content": prompt}] if prompt else []
        if not prompt or not messages:
            continue
        source = str(row.get("source") or path.stem)
        candidates.append(SoftLabelCandidate(prompt=prompt, messages=messages, source=source))
    return candidates


def sample_candidates_from_distill_cache(
    cache_dir: Path,
    *,
    limit: int,
    seed: int = 20261014,
) -> list[SoftLabelCandidate]:
    """Stratified sample of prompts from cached distillation datasets (no network)."""
    rng = random.Random(seed)
    by_stratum: dict[tuple[int, int], list[SoftLabelCandidate]] = defaultdict(list)
    for source in DATASET_SOURCES:
        rows = fetch_source(source, cache_dir, pages_scale=1.0, no_network=True)
        for row in rows:
            example = _label_source_row(source["name"], row)
            if example is None:
                continue
            by_stratum[(example.task, example.tier)].append(
                SoftLabelCandidate(
                    prompt=example.prompt,
                    messages=[{"role": "user", "content": example.prompt}],
                    source=example.source,
                )
            )
    strata = sorted(by_stratum)
    for key in strata:
        rng.shuffle(by_stratum[key])
    picked: list[SoftLabelCandidate] = []
    # Round-robin across (task, tier) strata so smaller domains and COMPLEX
    # examples stay well represented even at small budgets.
    while len(picked) < limit:
        progressed = False
        for key in strata:
            bucket = by_stratum[key]
            if not bucket:
                continue
            picked.append(bucket.pop())
            progressed = True
            if len(picked) >= limit:
                break
        if not progressed:
            break
    return picked


def load_candidates_from_logs(
    db_path: Path,
    *,
    limit: int = 2000,
    since_days: int | None = None,
    prioritize_hard: bool = False,
) -> list[SoftLabelCandidate]:
    """Sample prompts from the SQLite request_logs store."""
    items = iter_request_log_prompts(
        db_path,
        limit=limit,
        since_days=since_days,
        prioritize_hard=prioritize_hard,
    )
    out: list[SoftLabelCandidate] = []
    for item in items:
        prompt = _messages_to_prompt(item.messages)
        if not prompt:
            continue
        out.append(SoftLabelCandidate(prompt=prompt, messages=item.messages, source=item.source))
    return out


def outcome_to_soft_row(
    candidate: SoftLabelCandidate,
    outcome: JudgeOutcome,
) -> dict[str, Any] | None:
    """Convert one :class:`JudgeOutcome` into a ``distill_semantic`` soft-label row.

    Returns ``None`` on transport/parse failure or when neither tier, task, nor
    escalation probability was returned. When the judge abstains on tier
    (``ambiguous``), ``tier_probs`` is omitted while task and escalation
    probabilities are still preserved.
    """
    verdict = outcome.verdict
    if verdict is None or outcome.error is not None:
        return None

    tier_probs: dict[str, float] | None = None
    tier_label: str | None = None
    if not verdict.abstained and verdict.tier is not None and verdict.abstain_probability < 0.5:
        raw_tiers = {
            name: float(verdict.probabilities.get(name.lower(), 0.0)) for name in TIER_NAMES
        }
        tier_total = sum(raw_tiers.values())
        if tier_total > 0.0:
            tier_probs = {name: round(val / tier_total, 6) for name, val in raw_tiers.items()}
            tier_label = verdict.tier.value

    task_probs: dict[str, float] | None = None
    task_label: str | None = None
    if verdict.task_type_probabilities:
        raw_tasks = {
            name: float(verdict.task_type_probabilities.get(name, 0.0)) for name in TASK_TYPES
        }
        task_total = sum(raw_tasks.values())
        if task_total > 0.0:
            task_probs = {name: round(val / task_total, 6) for name, val in raw_tasks.items()}
            task_label = verdict.task_type or max(task_probs, key=lambda key: task_probs[key])
    elif verdict.task_type in TASK_TYPES:
        task_label = verdict.task_type

    esc = (
        round(float(verdict.escalation_probability), 6)
        if verdict.escalation_probability is not None
        else None
    )

    if tier_probs is None and task_probs is None and task_label is None and esc is None:
        return None

    return {
        "prompt": candidate.prompt,
        "source": candidate.source,
        "tier": tier_label,
        "tier_probs": tier_probs,
        "task_type": task_label,
        "task_probs": task_probs,
        "escalation_prob": esc,
        "abstain_prob": round(float(verdict.abstain_probability), 6),
        "rubric_version": RUBRIC_VERSION,
        "judge_model": outcome.judge_model,
        "input_tokens": outcome.input_tokens,
        "latency_ms": round(outcome.latency_ms, 2),
    }


def _existing_normalized_prompts(path: Path) -> set[str]:
    if not path.exists():
        return set()
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and isinstance(row.get("prompt"), str):
            seen.add(_normalize_prompt(row["prompt"]))
    return seen


async def run_judge_soft_labeling(
    candidates: Sequence[SoftLabelCandidate],
    *,
    judge: JudgeTransport,
    out_path: Path,
    concurrency: int = 8,
    resume: bool = True,
    decontaminate: bool = True,
    rps: float = 0.0,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Run concurrent System One judge calls and append soft-label JSONL rows."""
    started = time.perf_counter()
    eval_norms, _ = load_eval_prompts(EVAL_DIR) if decontaminate else ([], 0)
    decontam = Decontaminator(eval_norms)
    already_done = _existing_normalized_prompts(out_path) if resume else set()

    pending: list[SoftLabelCandidate] = []
    skipped_resumed = 0
    for cand in candidates:
        norm = _normalize_prompt(cand.prompt)
        if norm in already_done:
            skipped_resumed += 1
            continue
        if decontam.accept(cand.prompt) is None:
            continue
        pending.append(cand)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if resume and out_path.exists() else "w"
    questions = build_judge_questions(include_escalation=True, include_task_type=True)
    slots = asyncio.Semaphore(max(1, concurrency))
    pace_lock = asyncio.Lock()
    next_slot_time = 0.0
    min_interval = (1.0 / rps) if rps > 0.0 else 0.0
    write_lock = asyncio.Lock()

    written = 0
    abstained_tier = 0
    errors = 0
    total_input_tokens = 0
    tier_counts: Counter[str] = Counter()
    task_counts: Counter[str] = Counter()

    async def _acquire_pace() -> None:
        nonlocal next_slot_time
        if min_interval <= 0.0:
            return
        async with pace_lock:
            now = time.perf_counter()
            wait = next_slot_time - now
            if wait > 0.0:
                next_slot_time += min_interval
            else:
                next_slot_time = now + min_interval
                wait = 0.0
        if wait > 0.0:
            await asyncio.sleep(wait)

    with out_path.open(mode, encoding="utf-8") as handle:

        async def _worker(cand: SoftLabelCandidate) -> None:
            nonlocal written, abstained_tier, errors, total_input_tokens
            state = build_judge_state(cand.messages)
            outcome: JudgeOutcome | None = None
            for attempt in range(max(0, max_retries) + 1):
                await _acquire_pace()
                async with slots:
                    outcome = await judge.evaluate(state, questions=questions)
                if outcome.error is None:
                    break
                err = outcome.error
                retryable = any(
                    code in err for code in ("429", "500", "502", "503", "504", "Timeout")
                )
                if not retryable or attempt >= max_retries:
                    break
                await asyncio.sleep(min(30.0, 2.0 * (2**attempt)))
            assert outcome is not None
            row = outcome_to_soft_row(cand, outcome)
            async with write_lock:
                if outcome.input_tokens:
                    total_input_tokens += outcome.input_tokens
                if row is None:
                    errors += 1
                    return
                if row["tier"] is None:
                    abstained_tier += 1
                else:
                    tier_counts[row["tier"]] += 1
                if row["task_type"]:
                    task_counts[row["task_type"]] += 1
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                written += 1

        try:
            await asyncio.gather(*(_worker(cand) for cand in pending))
        finally:
            await judge.aclose()

    return {
        "written": written,
        "resumed": skipped_resumed,
        "dropped_overlap": decontam.dropped_overlap,
        "dropped_duplicate": decontam.dropped_duplicate,
        "abstained_tier": abstained_tier,
        "errors": errors,
        "input_tokens": total_input_tokens,
        "tier_counts": dict(sorted(tier_counts.items())),
        "task_counts": dict(sorted(task_counts.items())),
        "elapsed_s": round(time.perf_counter() - started, 2),
        "output": str(out_path),
    }


def _make_judge(args: argparse.Namespace) -> JudgeTransport:
    if args.transport == "openrouter":
        return OpenRouterSystemOneJudge(
            base_url=args.judge_url or OPENROUTER_JUDGE_URL,
            model=args.judge_model or OPENROUTER_JUDGE_MODEL,
            timeout=args.timeout,
            api_key=args.judge_api_key,
        )
    api_key = args.judge_api_key or os.environ.get("LLM_PROXY_API_KEY")
    return OllamaSystemOneJudge(
        base_url=args.judge_url or DEFAULT_PROXY_JUDGE_URL,
        model=args.judge_model or DEFAULT_PROXY_JUDGE_MODEL,
        timeout=args.timeout,
        api_key=api_key,
    )


def add_judge_label_arguments(parser: argparse.ArgumentParser) -> None:
    """Register CLI flags for ``judge-label`` (shared with ``flywheel.__main__``)."""
    parser.add_argument(
        "--prompts",
        type=Path,
        action="append",
        default=None,
        help="Input JSONL file(s) with 'prompt'/'text' or 'messages' (repeatable)",
    )
    parser.add_argument(
        "--from-distill-cache",
        action="store_true",
        help="Stratified-sample prompts from ~/.cache/llm-proxy/routing-distill/raw",
    )
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument(
        "--from-logs",
        action="store_true",
        help="Sample prompts from the SQLite request_logs store",
    )
    parser.add_argument("--db", type=Path, default=None, help="SQLite DB path for --from-logs")
    parser.add_argument("--since-days", type=int, default=None)
    parser.add_argument("--prioritize-hard", action="store_true")
    parser.add_argument("--limit", type=int, default=3000, help="Max prompts to label")
    parser.add_argument("--seed", type=int, default=20261014)
    parser.add_argument(
        "--transport",
        choices=("proxy", "openrouter"),
        default="proxy",
        help="System One transport: proxy/Ollama /v1/systemone or OpenRouter /api/v1/systemone",
    )
    parser.add_argument("--judge-url", default=None, help="Base URL for the System One endpoint")
    parser.add_argument("--judge-model", default=None, help="System One judge model id")
    parser.add_argument(
        "--judge-api-key",
        default=None,
        help="Bearer API key (falls back to LLM_PROXY_API_KEY or OPENROUTER_API_KEY)",
    )
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument(
        "--rps",
        type=float,
        default=0.0,
        help="Optional request-rate cap (requests/sec; 0 = unlimited)",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Retries with exponential backoff on 429/5xx/timeout errors",
    )
    parser.add_argument("--no-resume", action="store_true", help="Overwrite existing output file")
    parser.add_argument(
        "--no-decontaminate",
        action="store_true",
        help="Disable eval-corpus prompt-prefix decontamination",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output soft-labels JSONL path")


def run_from_args(args: argparse.Namespace) -> int:
    """Execute ``judge-label`` from parsed CLI arguments."""
    from llm_proxy.routing.flywheel.__main__ import _default_db_path

    candidates: list[SoftLabelCandidate] = []
    for path in args.prompts or []:
        loaded = load_candidates_from_jsonl(path)
        print(f"[judge-label] loaded {len(loaded)} prompts from {path}")
        candidates.extend(loaded)
    if args.from_logs:
        db_path = args.db if args.db else _default_db_path()
        loaded = load_candidates_from_logs(
            db_path,
            limit=args.limit,
            since_days=args.since_days,
            prioritize_hard=args.prioritize_hard,
        )
        print(f"[judge-label] sampled {len(loaded)} prompts from {db_path}")
        candidates.extend(loaded)
    if args.from_distill_cache:
        remaining = max(0, args.limit - len(candidates)) if args.limit else 3000
        if remaining > 0:
            loaded = sample_candidates_from_distill_cache(
                args.cache_dir, limit=remaining, seed=args.seed
            )
            print(f"[judge-label] stratified-sampled {len(loaded)} prompts from {args.cache_dir}")
            candidates.extend(loaded)

    if not candidates:
        raise SystemExit(
            "No input prompts provided: pass --prompts, --from-distill-cache, or --from-logs."
        )
    if args.limit and len(candidates) > args.limit:
        candidates = candidates[: args.limit]

    judge = _make_judge(args)
    summary = asyncio.run(
        run_judge_soft_labeling(
            candidates,
            judge=judge,
            out_path=args.out,
            concurrency=args.concurrency,
            resume=not args.no_resume,
            decontaminate=not args.no_decontaminate,
            rps=args.rps,
            max_retries=args.max_retries,
        )
    )
    print(
        f"[judge-label] done: written={summary['written']} resumed={summary['resumed']} "
        f"abstained_tier={summary['abstained_tier']} errors={summary['errors']} "
        f"dropped_overlap={summary['dropped_overlap']} input_tokens={summary['input_tokens']} "
        f"({summary['elapsed_s']}s) -> {summary['output']}"
    )
    print(f"  tiers={summary['tier_counts']}")
    print(f"  tasks={summary['task_counts']}")
    print(
        "\nNext step — distill semantic_head.bin with these soft labels:\n"
        "  uv run --with numpy --with model2vec --with scikit-learn \\\n"
        "    python -m llm_proxy.routing.flywheel.distill_semantic \\\n"
        f"    --judge-soft-labels {args.out} --judge-soft-weight 2.5 --heuristic-weight 0.5"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m llm_proxy.routing.flywheel.judge_label",
        description="Batch-label prompts with a System One judge into soft-label JSONL.",
    )
    add_judge_label_arguments(parser)
    return run_from_args(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
