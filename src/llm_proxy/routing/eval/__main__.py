"""Command line entry point for the offline routing evaluation rig.

Development only: not installed as a console script and not part of the
documented product surface (ADR-0018). See ``--help`` for the judge and
gating flags.
"""

import argparse
import asyncio
import random
import sys
from pathlib import Path
from typing import Any

import orjson

from llm_proxy.routing.eval.harness import (
    BOOTSTRAP_REPEATS,
    DEFAULT_CASES_PATH,
    DEFAULT_GATE_THRESHOLD,
    CaseResult,
    judge_state_for,
    load_cases,
    render_report,
    run_ensemble_leg,
    summarize,
)
from llm_proxy.routing.eval.judges import (
    OLLAMA_JUDGE_MODEL,
    OLLAMA_JUDGE_URL,
    OPENROUTER_JUDGE_MODEL,
    OPENROUTER_JUDGE_URL,
    JudgeTransport,
    OllamaSystemOneJudge,
    OpenRouterSystemOneJudge,
)
from llm_proxy.routing.types import RoutingMode


def _positive_int(value: str) -> int:
    """argparse type for a count that must be at least one."""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected an integer, got {value!r}") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {parsed}")
    return parsed


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m llm_proxy.routing.eval",
        description="Measure routing tier accuracy against an authored corpus (ADR-0018).",
        epilog=(
            "Subcommands: `pareto` runs realized cost-quality simulation over a "
            "candidate pool, `offpolicy` evaluates a target policy from bandit "
            "logs (IPS/SNIPS/DR/DM). Each accepts --help."
        ),
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=DEFAULT_CASES_PATH,
        help="JSONL corpus (default: the packaged seed cases)",
    )
    parser.add_argument(
        "--out", type=Path, default=None, help="Directory for metrics.json/report.md"
    )
    parser.add_argument("--mode", default="auto", choices=[m.value for m in RoutingMode])
    parser.add_argument(
        "--repeats", type=int, default=3, help="Seeded repetitions per case (the ADR uses three)"
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=BOOTSTRAP_REPEATS,
        help="Bootstrap resamples per reported interval, over whole cases (0 disables)",
    )
    parser.add_argument("--seed", default="routing-eval", help="Seed for repeats and bandit draws")
    parser.add_argument(
        "--limit", type=_positive_int, default=None, help="Only run the first N cases"
    )
    parser.add_argument(
        "--judge",
        default="none",
        choices=["none", "ollama", "openrouter"],
        help="Judge transport to measure alongside the ensemble; `ollama` is this "
        "transport's historical name — a plain System One HTTP client (the repo's "
        "openrouter transport measures Jev through OpenRouter itself)",
    )
    parser.add_argument(
        "--gate-threshold",
        type=float,
        default=DEFAULT_GATE_THRESHOLD,
        help="Confidence below which the judge gate would fire (must be swept, not assumed)",
    )
    parser.add_argument(
        "--judge-url",
        default=None,
        help="Judge base URL (default per transport: the OpenRouter api; point the "
        "ollama transport at a proxy deployment, e.g. http://127.0.0.1:9911)",
    )
    parser.add_argument(
        "--judge-model",
        default=None,
        help="Upstream model id (default per transport: ~typesafe/jev-latest; through "
        "a proxy deployment use the deployment's own model name, e.g. jev-latest)",
    )
    parser.add_argument(
        "--judge-api-key",
        default=None,
        help="Judge credential; falls back to OPENROUTER_API_KEY for the openrouter transport",
    )
    parser.add_argument("--judge-timeout", type=float, default=3.0)
    parser.add_argument(
        "--apply-min-confidence",
        type=float,
        default=None,
        help="Add a consumption policy obeying verdicts whose own tier-probability "
        "mass reaches this bar (the proxy's apply_min_confidence, ADR-0029)",
    )
    parser.add_argument(
        "--apply-min-escalation",
        type=float,
        default=None,
        help="Add a consumption policy obeying verdicts whose escalation probability "
        "reaches this bar (the proxy's apply_min_escalation, ADR-0029)",
    )
    return parser.parse_args(argv)


def _build_judge(args: argparse.Namespace) -> JudgeTransport | None:
    """The transport ``--judge`` named, with per-transport defaults for url/model."""
    if args.judge == "none":
        return None
    if args.judge == "openrouter":
        return OpenRouterSystemOneJudge(
            base_url=args.judge_url or OPENROUTER_JUDGE_URL,
            model=args.judge_model or OPENROUTER_JUDGE_MODEL,
            timeout=args.judge_timeout,
            api_key=args.judge_api_key,
        )
    # The `ollama` choice is this transport's historical name; it is a plain
    # System One HTTP client with no daemon assumption. Its default URL still
    # points at the loopback Ollama daemon for backwards compatibility.
    return OllamaSystemOneJudge(
        base_url=args.judge_url or OLLAMA_JUDGE_URL,
        model=args.judge_model or OLLAMA_JUDGE_MODEL,
        timeout=args.judge_timeout,
        api_key=args.judge_api_key,
    )


async def run(args: argparse.Namespace) -> dict[str, Any]:
    """Run the corpus and return the metrics document."""
    cases = load_cases(args.cases)
    if args.limit is not None:
        cases = cases[: args.limit]
    judge = _build_judge(args)
    mode = RoutingMode(args.mode)

    results: list[CaseResult] = []
    try:
        for repeat in range(max(1, args.repeats)):
            for case in cases:
                tier, complexity, confidence = run_ensemble_leg(
                    case,
                    mode=mode,
                    rng=random.Random(f"{args.seed}:{case.id}:{repeat}"),
                )
                result = CaseResult(
                    case=case,
                    repeat=repeat,
                    ensemble_tier=tier,
                    ensemble_complexity=complexity,
                    ensemble_confidence=confidence,
                )
                if judge is not None:
                    result.judge_called = True
                    outcome = await judge.evaluate(judge_state_for(case))
                    result.judge_latency_ms = outcome.latency_ms
                    result.judge_error = outcome.error
                    result.judge_escalation = (
                        outcome.verdict.escalation_probability if outcome.verdict else None
                    )
                    if outcome.verdict is not None:
                        result.judge_tier = outcome.verdict.tier
                        result.judge_abstained = outcome.verdict.abstained
                        result.judge_probabilities = dict(outcome.verdict.probabilities)
                results.append(result)
    finally:
        if judge is not None:
            await judge.aclose()

    metrics = summarize(
        results,
        gate_threshold=args.gate_threshold,
        bootstrap=args.bootstrap,
        apply_min_confidence=args.apply_min_confidence,
        apply_min_escalation=args.apply_min_escalation,
    )
    metrics["run"] = {
        "cases": str(args.cases),
        "mode": args.mode,
        "repeats": max(1, args.repeats),
        "bootstrap": args.bootstrap,
        "seed": args.seed,
        "judge": judge.name if judge is not None else None,
        "judge_model": judge.model if judge is not None else None,
        "gate_threshold": args.gate_threshold,
        "apply_min_confidence": args.apply_min_confidence,
        "apply_min_escalation": args.apply_min_escalation,
    }
    return metrics


def _parse_weights(value: str) -> dict[str, float]:
    """Parse ``key=value,key=value`` selection-weight overrides."""
    weights: dict[str, float] = {}
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"weight must be key=value, got {part!r}")
        key, raw = part.split("=", 1)
        try:
            weights[key.strip()] = float(raw)
        except ValueError as exc:
            raise ValueError(f"weight {part!r} is not a number") from exc
    return weights


def _parse_threshold_grid(value: str) -> tuple[float, ...]:
    try:
        return tuple(float(part) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise ValueError(f"threshold grid must be comma-separated numbers, got {value!r}") from exc


def _parse_allowed_models(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def _parse_pareto_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m llm_proxy.routing.eval pareto",
        description=(
            "Realized cost-quality simulation over a concrete candidate pool; runs a "
            "built-in demo when --pool/--cases are omitted."
        ),
    )
    parser.add_argument("--pool", type=Path, default=None, help="Pool JSON: {models: [...]}")
    parser.add_argument("--cases", type=Path, default=None, help="Pool cases JSONL")
    parser.add_argument("--output", type=Path, default=None, help="Write report JSON here")
    parser.add_argument("--mode", default="auto", choices=[m.value for m in RoutingMode])
    parser.add_argument(
        "--cascade",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include the routing+cascade policy variant (default: on)",
    )
    parser.add_argument("--seed", default="routing-eval")
    parser.add_argument(
        "--weights",
        default=None,
        help="Selection-weight overrides, e.g. 'cost=0.3,editorial=0.4'",
    )
    parser.add_argument(
        "--allowed-models",
        default=None,
        help="Comma-separated simulated allowlist (permissions are never relaxed by cascade)",
    )
    parser.add_argument("--max-escalations", type=_positive_int, default=1)
    parser.add_argument("--max-initial-tier", default="MEDIUM", choices=["SIMPLE", "MEDIUM"])
    parser.add_argument(
        "--threshold-grid",
        default=None,
        help="Comma-separated tau values for the two-model threshold sweep",
    )
    parser.add_argument("--limit", type=_positive_int, default=None)
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Force the built-in synthetic pool and cases (ignores --pool/--cases)",
    )
    return parser.parse_args(argv)


def _main_pareto(argv: list[str]) -> int:
    from llm_proxy.routing.eval.pareto import (
        THRESHOLD_GRID,
        demo_cases,
        demo_pool_specs,
        load_pool_cases,
        load_pool_specs,
        render_summary,
        simulate,
    )

    try:
        args = _parse_pareto_args(argv)
        use_demo = args.demo or (args.pool is None and args.cases is None)
        if not use_demo and (args.pool is None or args.cases is None):
            raise ValueError("--pool and --cases must be given together (or omit both for --demo)")
        if use_demo:
            specs = demo_pool_specs()
            cases = demo_cases()
        else:
            specs = load_pool_specs(args.pool)
            cases = load_pool_cases(args.cases)
        if args.limit is not None:
            cases = cases[: args.limit]
        weights = _parse_weights(args.weights) if args.weights else None
        grid = _parse_threshold_grid(args.threshold_grid) if args.threshold_grid else THRESHOLD_GRID
        report = simulate(
            cases,
            specs,
            mode=RoutingMode(args.mode),
            cascade=args.cascade,
            seed=args.seed,
            mode_weights=weights,
            allowed_models=(
                _parse_allowed_models(args.allowed_models) if args.allowed_models else None
            ),
            max_escalations=args.max_escalations,
            max_initial_tier=args.max_initial_tier,
            threshold_grid=grid,
        )
    except (ValueError, OSError) as exc:
        print(f"[routing-eval pareto] {exc}", file=sys.stderr)
        return 2
    print(render_summary(report))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            orjson.dumps(
                report.to_dict(), option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS
            ).decode(),
            encoding="utf-8",
        )
        print(f"[routing-eval pareto] wrote {args.output}")
    return 0


def _load_offpolicy_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        try:
            raw = orjson.loads(line)
        except orjson.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
        if not isinstance(raw, dict):
            raise ValueError(f"{path}:{lineno}: record must be a JSON object")
        records.append(raw)
    if not records:
        raise ValueError(f"{path}: no records found")
    return records


def _demo_offpolicy_records(seed: str, n: int = 4000) -> list[dict[str, Any]]:
    """Synthetic bandit log: 95% weak pulls, target = strong arm."""
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    for _ in range(n):
        chosen = "weak" if rng.random() < 0.95 else "strong"
        propensity = 0.95 if chosen == "weak" else 0.05
        mean = 0.3 if chosen == "weak" else 0.8
        reward = max(0.0, min(1.0, mean + rng.uniform(-0.02, 0.02)))
        records.append(
            {
                "chosen": chosen,
                "propensity": propensity,
                "reward": reward,
                "predicted_rewards": {"weak": 0.3, "strong": 0.8},
            }
        )
    return records


def _parse_offpolicy_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m llm_proxy.routing.eval offpolicy",
        description=(
            "Counterfactual policy evaluation from selected-action-only bandit logs "
            "(IPS, SNIPS, DR, DM); runs a synthetic demo when --logs is omitted."
        ),
    )
    parser.add_argument("--logs", type=Path, default=None, help="Logged decisions JSONL")
    parser.add_argument("--target", default=None, help="Target action for every record")
    parser.add_argument(
        "--target-field",
        default=None,
        help="Record field naming the target action (overrides --target per record)",
    )
    parser.add_argument("--weight-clip", type=float, default=None)
    parser.add_argument("--output", type=Path, default=None, help="Write report JSON here")
    parser.add_argument("--seed", default="offpolicy-demo")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Force the built-in synthetic bandit log (target action: strong)",
    )
    return parser.parse_args(argv)


def _main_offpolicy(argv: list[str]) -> int:
    from llm_proxy.routing.eval.offpolicy import evaluate_estimators

    try:
        args = _parse_offpolicy_args(argv)
        use_demo = args.demo or args.logs is None
        if use_demo:
            records: list[Any] = _demo_offpolicy_records(args.seed)
            target = args.target or "strong"
            target_actions: Any = [target] * len(records)
        else:
            records = _load_offpolicy_records(args.logs)
            if args.target_field:
                target_actions = [str(record[args.target_field]) for record in records]
            elif args.target:
                target_actions = [args.target] * len(records)
            else:
                raise ValueError("provide --target or --target-field (or omit --logs for --demo)")
        metrics = evaluate_estimators(records, target_actions, weight_clip=args.weight_clip)
    except (ValueError, KeyError, OSError) as exc:
        print(f"[routing-eval offpolicy] {exc}", file=sys.stderr)
        return 2
    snips_text = "none" if metrics["snips"] is None else f"{metrics['snips']:.4f}"
    print(
        f"n={metrics['n']}  logged mean={metrics['observed_mean_reward']:.4f}  "
        f"DM={metrics['dm']:.4f}  IPS={metrics['ips']:.4f}  "
        f"SNIPS={snips_text}  DR={metrics['dr']:.4f}"
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            orjson.dumps(metrics, option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS).decode(),
            encoding="utf-8",
        )
        print(f"[routing-eval offpolicy] wrote {args.output}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the rig and print its report."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "pareto":
        return _main_pareto(raw_argv[1:])
    if raw_argv and raw_argv[0] == "offpolicy":
        return _main_offpolicy(raw_argv[1:])
    args = _parse_args(raw_argv)
    try:
        metrics = asyncio.run(run(args))
    except (ValueError, OSError) as exc:
        # A transport that cannot be built (no judge credential) or a corpus path
        # that does not exist is a usage error, not a crash: the rig is a
        # development tool.
        print(f"[routing-eval] {exc}", file=sys.stderr)
        return 2
    report = render_report(metrics)
    print(report)
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "metrics.json").write_text(
            orjson.dumps(metrics, option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS).decode(),
            encoding="utf-8",
        )
        (args.out / "report.md").write_text(report + "\n", encoding="utf-8")
        print(f"[routing-eval] wrote {args.out / 'metrics.json'} and {args.out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
