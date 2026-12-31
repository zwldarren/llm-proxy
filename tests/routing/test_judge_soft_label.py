"""Unit tests for nested judge_shadow soft-label normalization and batch judge_label CLI."""

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from llm_proxy.routing.dataset import judge_shadow_export_row
from llm_proxy.routing.eval.judges import JudgeOutcome
from llm_proxy.routing.flywheel import __main__ as flywheel_cli
from llm_proxy.routing.flywheel import distill_semantic as ds
from llm_proxy.routing.flywheel.judge_label import (
    SoftLabelCandidate,
    load_candidates_from_jsonl,
    outcome_to_soft_row,
    run_judge_soft_labeling,
)
from llm_proxy.routing.judge.rubric import RUBRIC_VERSION, JudgeVerdict
from llm_proxy.routing.types import TASK_TYPES, Tier


class _FakeJudge:
    name = "fake"
    model = "fake-jev"

    def __init__(self, outcomes: dict[str, JudgeOutcome]) -> None:
        self._outcomes = outcomes
        self.calls: list[str] = []
        self.closed = False

    async def evaluate(
        self,
        state: dict[str, Any],
        questions: dict[str, dict[str, Any]] | None = None,
    ) -> JudgeOutcome:
        del questions
        ask = str(state.get("current_request") or "")
        self.calls.append(ask)
        return self._outcomes[ask]

    async def aclose(self) -> None:
        self.closed = True


def test_normalize_soft_label_reads_nested_judge_shadow_export_row():
    exported = judge_shadow_export_row(
        judge_log={
            "log_metadata": {
                "parent_request_id": "req-1",
                "judge": {
                    "tier": "MEDIUM",
                    "probabilities": {
                        "simple": 0.1,
                        "medium": 0.6,
                        "complex": 0.2,
                        "ambiguous": 0.1,
                    },
                    "escalation_probability": 0.44,
                    "task_type": "translation",
                    "task_type_probabilities": {
                        "translation": 0.8,
                        "creative_writing": 0.2,
                    },
                },
            }
        },
        parent_log={
            "request_body": {
                "messages": [{"role": "user", "content": "Translate this into French."}]
            },
            "log_metadata": {"routing": {"tier": "SIMPLE"}},
        },
    )
    assert exported is not None
    label = ds.normalize_soft_label(exported)
    assert label is not None
    assert label.prompt == "Translate this into French."
    assert label.tier_probs_explicit is True
    # Ambiguous mass (0.1) is dropped and remaining tier probs re-normalized.
    assert label.tier_probs == pytest.approx((1 / 9, 6 / 9, 2 / 9), abs=1e-6)
    assert label.escalation_prob == pytest.approx(0.44)
    assert label.task_probs is not None
    assert label.task_probs[TASK_TYPES.index("translation")] == pytest.approx(0.8)
    assert label.task_probs[TASK_TYPES.index("creative_writing")] == pytest.approx(0.2)


def test_normalize_soft_label_skips_abstained_tier_and_expands_legacy_writing_translation():
    row = {
        "prompt": "Polish this bilingual memo.",
        "judge": {
            "tier": None,
            "probabilities": {
                "simple": 0.1,
                "medium": 0.2,
                "complex": 0.1,
                "ambiguous": 0.6,
            },
            "escalation_probability": 0.35,
            "task_type_probabilities": {
                "writing_translation": 0.8,
                "general": 0.2,
            },
        },
    }
    label = ds.normalize_soft_label(row)
    assert label is not None
    # Tier abstained -> not explicit, falls back to escalation-derived smooth distribution.
    assert label.tier_probs_explicit is False
    assert label.escalation_prob == pytest.approx(0.35)
    assert label.task_probs is not None
    assert label.task_probs[TASK_TYPES.index("creative_writing")] == pytest.approx(0.4)
    assert label.task_probs[TASK_TYPES.index("translation")] == pytest.approx(0.4)
    assert label.task_probs[TASK_TYPES.index("general")] == pytest.approx(0.2)


def test_outcome_to_soft_row_handles_verdict_abstention_and_error():
    cand = SoftLabelCandidate(
        prompt="Explain quicksort.",
        messages=[{"role": "user", "content": "Explain quicksort."}],
        source="unit",
    )
    ok = JudgeOutcome(
        verdict=JudgeVerdict(
            tier=Tier.MEDIUM,
            probabilities={"simple": 0.1, "medium": 0.7, "complex": 0.1, "ambiguous": 0.1},
            escalation_probability=0.3,
            task_type="coding",
            task_type_probabilities={"coding": 0.9, "general": 0.1},
        ),
        latency_ms=42.5,
        judge_model="jev-latest",
        input_tokens=120,
    )
    row = outcome_to_soft_row(cand, ok)
    assert row is not None
    assert row["tier"] == "MEDIUM"
    assert row["tier_probs"] == pytest.approx(
        {"SIMPLE": 1 / 9, "MEDIUM": 7 / 9, "COMPLEX": 1 / 9}, abs=1e-5
    )
    assert row["task_type"] == "coding"
    assert row["task_probs"]["coding"] == pytest.approx(0.9)
    assert row["escalation_prob"] == pytest.approx(0.3)
    assert row["rubric_version"] == RUBRIC_VERSION

    abstained = JudgeOutcome(
        verdict=JudgeVerdict(
            tier=None,
            probabilities={"simple": 0.1, "medium": 0.2, "complex": 0.1, "ambiguous": 0.6},
            escalation_probability=0.5,
            task_type="general",
            task_type_probabilities={"general": 1.0},
        ),
        latency_ms=30.0,
        judge_model="jev-latest",
    )
    abstained_row = outcome_to_soft_row(cand, abstained)
    assert abstained_row is not None
    assert abstained_row["tier"] is None
    assert abstained_row["tier_probs"] is None
    assert abstained_row["task_type"] == "general"

    failed = JudgeOutcome(error="TimeoutError: deadline", judge_model="jev-latest")
    assert outcome_to_soft_row(cand, failed) is None


def test_run_judge_soft_labeling_roundtrips_into_distill_and_resumes(tmp_path: Path):
    prompts_file = tmp_path / "prompts.jsonl"
    prompts_file.write_text(
        "\n".join(
            [
                json.dumps({"prompt": "Translate hello to Japanese.", "source": "s1"}),
                json.dumps(
                    {
                        "messages": [{"role": "user", "content": "Write a haiku about rain."}],
                        "source": "s2",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    candidates = load_candidates_from_jsonl(prompts_file)
    assert len(candidates) == 2

    outcomes = {
        "Translate hello to Japanese.": JudgeOutcome(
            verdict=JudgeVerdict(
                tier=Tier.SIMPLE,
                probabilities={"simple": 0.9, "medium": 0.08, "complex": 0.02, "ambiguous": 0.0},
                escalation_probability=0.05,
                task_type="translation",
                task_type_probabilities={"translation": 0.95, "general": 0.05},
            ),
            judge_model="fake-jev",
            input_tokens=60,
            latency_ms=25.0,
        ),
        "Write a haiku about rain.": JudgeOutcome(
            verdict=JudgeVerdict(
                tier=Tier.SIMPLE,
                probabilities={"simple": 0.8, "medium": 0.2, "complex": 0.0, "ambiguous": 0.0},
                escalation_probability=0.1,
                task_type="creative_writing",
                task_type_probabilities={"creative_writing": 0.92, "general": 0.08},
            ),
            judge_model="fake-jev",
            input_tokens=55,
            latency_ms=22.0,
        ),
    }

    out_path = tmp_path / "judge_soft.jsonl"
    judge1 = _FakeJudge(outcomes)
    summary1 = asyncio.run(
        run_judge_soft_labeling(
            candidates, judge=judge1, out_path=out_path, concurrency=2, decontaminate=False
        )
    )
    assert judge1.closed is True
    assert summary1["written"] == 2
    assert summary1["resumed"] == 0
    assert summary1["errors"] == 0
    assert summary1["input_tokens"] == 115

    # Resuming on the same output skips already-labeled prompts without calling the judge.
    judge2 = _FakeJudge(outcomes)
    summary2 = asyncio.run(
        run_judge_soft_labeling(
            candidates, judge=judge2, out_path=out_path, concurrency=2, decontaminate=False
        )
    )
    assert summary2["written"] == 0
    assert summary2["resumed"] == 2
    assert judge2.calls == []

    # Output feeds directly into distill_semantic.load_soft_examples.
    loaded = ds.load_soft_examples(
        [out_path], ds.Decontaminator([]), source="judge_soft", weight=2.0
    )
    assert len(loaded) == 2
    by_prompt = {ex.prompt: ex for ex in loaded}
    tr = by_prompt["Translate hello to Japanese."]
    assert tr.task_probs is not None
    assert tr.task_probs[TASK_TYPES.index("translation")] == pytest.approx(0.95)
    assert tr.escalation_prob == pytest.approx(0.05)


def test_flywheel_cli_registers_judge_label_subcommand():
    parser = flywheel_cli.build_parser()
    args = parser.parse_args(
        [
            "judge-label",
            "--from-distill-cache",
            "--limit",
            "500",
            "--transport",
            "openrouter",
            "--out",
            "judge_soft.jsonl",
        ]
    )
    assert args.command == "judge-label"
    assert args.from_distill_cache is True
    assert args.limit == 500
    assert args.transport == "openrouter"
    assert args.out == Path("judge_soft.jsonl")
