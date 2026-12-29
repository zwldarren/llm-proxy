"""Offline tests for external distillation sources (normalizing + decontamination).

These run with plain ``uv run pytest``: nothing here imports numpy, sklearn or
model2vec, so the normalizer and the eval-overlap filter stay covered on a dev
install that has no offline training dependencies.
"""

import json
from pathlib import Path

import pytest

from llm_proxy.routing.flywheel import distill_semantic as ds
from llm_proxy.routing.types import TASK_TYPES


def _write_jsonl(path: Path, records: list[dict[str, object]]) -> Path:
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")
    return path


def test_tier_distribution_from_escalation_is_smooth_and_monotone():
    simple = ds.tier_distribution_from_escalation(0.0)
    middle = ds.tier_distribution_from_escalation(0.5)
    complex_ = ds.tier_distribution_from_escalation(1.0)
    for dist in (simple, middle, complex_):
        assert sum(dist) == pytest.approx(1.0, abs=1e-9)
        assert all(0.0 <= value <= 1.0 for value in dist)
    assert simple[0] > 0.95
    assert middle[1] > 0.9
    assert complex_[2] > 0.95

    # Monotone: COMPLEX mass never decreases as escalation probability rises,
    # and no probability is collapsed to a hard one-hot.
    probabilities = [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]
    complex_mass = [ds.tier_distribution_from_escalation(p)[2] for p in probabilities]
    assert complex_mass == sorted(complex_mass)
    assert 0.0 < ds.tier_distribution_from_escalation(0.5)[0] < 0.5
    assert 0.0 < ds.tier_distribution_from_escalation(0.5)[2] < 0.5


def test_model_capability_hints():
    assert ds._model_capability("claude-opus-4") == 2
    assert ds._model_capability("claude-3-5-sonnet") == 1
    assert ds._model_capability("claude-3-haiku") == 0
    assert ds._model_capability("gpt-4o-mini") == 0
    assert ds._model_capability("gpt-4o") == 1
    assert ds._model_capability("gpt-5") == 2
    assert ds._model_capability("llama-3.1-8b-instruct") == 0
    assert ds._model_capability("llama-3.1-70b-instruct") == 1
    assert ds._model_capability("qwen2.5-72b") == 1
    assert ds._model_capability("mystery-model") is None


def test_normalize_explicit_probability_and_judge_soft_labels():
    explicit = ds.normalize_soft_label({"prompt": "Explain quicksort.", "strong_win_prob": 0.8})
    assert explicit is not None
    assert explicit.escalation_prob == pytest.approx(0.8)
    assert explicit.tier_probs == pytest.approx(ds.tier_distribution_from_escalation(0.8))
    assert explicit.task_probs is None

    judge = ds.normalize_soft_label(
        {
            "text": "Write a Python LRU cache.",
            "tier_probs": {"SIMPLE": 1, "MEDIUM": 3, "COMPLEX": 6},
            "task_type": "coding",
            "escalation_prob": 0.7,
        }
    )
    assert judge is not None
    assert judge.tier_probs == pytest.approx((0.1, 0.3, 0.6))
    assert judge.task_probs is not None
    assert judge.task_probs[TASK_TYPES.index("coding")] == 1.0
    assert sum(judge.task_probs) == pytest.approx(1.0)
    assert judge.escalation_prob == pytest.approx(0.7)

    # No escalation field: P(COMPLEX) + 0.5 * P(MEDIUM).
    derived = ds.normalize_soft_label(
        {"prompt": "Derive the bound.", "tier_probs": [0.1, 0.3, 0.6]}
    )
    assert derived is not None
    assert derived.escalation_prob == pytest.approx(0.75)
    assert derived.tier_probs == pytest.approx((0.1, 0.3, 0.6))

    hard_tier = ds.normalize_soft_label({"prompt": "Summarize.", "tier": "MEDIUM"})
    assert hard_tier is not None
    assert hard_tier.tier_probs == (0.0, 1.0, 0.0)
    assert hard_tier.escalation_prob == pytest.approx(0.5)

    assert ds.normalize_soft_label({"prompt": "   "}) is None
    assert ds.normalize_soft_label({"prompt": "Nothing usable here"}) is None
    assert ds.normalize_soft_label({"prompt": "Bad probs", "tier_probs": [0.2, 0.2]}) is None


def test_normalize_pairwise_model_outcomes():
    # Winner model is the weaker one -> strong_win_prob 0.
    weaker_won = ds.normalize_soft_label(
        {
            "text": "Tiny ask",
            "winner_model": "gpt-4o-mini",
            "loser_model": "claude-opus-4",
        }
    )
    assert weaker_won is not None
    assert weaker_won.escalation_prob == pytest.approx(0.0)

    # A wins and A is the stronger model -> 1.0.
    stronger_won = ds.normalize_soft_label(
        {
            "instruction": "Hard ask",
            "model_a": "claude-3-5-sonnet",
            "model_b": "llama-3.1-8b",
            "winner": "A",
        }
    )
    assert stronger_won is not None
    assert stronger_won.escalation_prob == pytest.approx(1.0)

    # Winner named by model name, oriented by capability.
    by_name = ds.normalize_soft_label(
        {
            "prompt": "Name the stronger",
            "model_a": "llama-3.1-8b",
            "model_b": "gpt-4o",
            "winner": "gpt-4o",
        }
    )
    assert by_name is not None
    assert by_name.escalation_prob == pytest.approx(1.0)

    tie = ds.normalize_soft_label(
        {
            "prompt": "Tie ask",
            "model_a": "gpt-4o",
            "model_b": "gpt-4o-mini",
            "winner": "tie",
        }
    )
    assert tie is not None
    assert tie.escalation_prob == pytest.approx(0.5)

    # Scores give a fractional preference: 8 / (8 + 2) = 0.8 for the strong side.
    by_score = ds.normalize_soft_label(
        {
            "prompt": "Scored ask",
            "model_a": "gpt-4o",
            "model_b": "gpt-4o-mini",
            "score_a": 8,
            "score_b": 2,
        }
    )
    assert by_score is not None
    assert by_score.escalation_prob == pytest.approx(0.8)

    # Same capability tier, or unknown models, cannot orient a pair -> skipped.
    assert (
        ds.normalize_soft_label(
            {"prompt": "Equal tier", "model_a": "gpt-4o", "model_b": "claude-3-5-sonnet"}
        )
        is None
    )
    assert (
        ds.normalize_soft_label(
            {"prompt": "Unknown models", "model_a": "mystery-a", "model_b": "mystery-b"}
        )
        is None
    )


def test_load_soft_examples_averages_per_prompt_and_decontaminates(tmp_path: Path):
    eval_prompt = "What is the capital of France, and how far is it from Paris?"
    decontam = ds.Decontaminator([ds._normalize_prompt(eval_prompt)])
    records = [
        # Overlaps the eval prompt by prefix -> dropped.
        {"prompt": eval_prompt + " Give details.", "strong_win_prob": 0.9},
        # Exact eval prompt -> dropped as overlap.
        {"prompt": eval_prompt, "strong_win_prob": 0.1},
        # Two records for the same prompt are averaged, not double-counted.
        {"prompt": "Design a lock-free ring buffer.", "strong_win_prob": 0.9},
        {"text": "Design a lock-free ring buffer.", "strong_win_prob": 0.5},
        {"prompt": "Write a haiku about snow.", "tier": "SIMPLE"},
        # Explicit tier distributions are averaged element-wise instead of re-derived.
        {"prompt": "Rank these algorithms.", "tier_probs": [1.0, 0.0, 0.0]},
        {"prompt": "Rank these algorithms.", "tier_probs": [0.0, 1.0, 0.0]},
    ]
    path = _write_jsonl(tmp_path / "pairwise.jsonl", records)
    examples = ds.load_soft_examples([path], decontam, source="pairwise", weight=0.5)
    assert decontam.dropped_overlap == 2
    by_prompt = {example.prompt: example for example in examples}
    assert set(by_prompt) == {
        "Design a lock-free ring buffer.",
        "Write a haiku about snow.",
        "Rank these algorithms.",
    }
    averaged = by_prompt["Design a lock-free ring buffer."]
    assert averaged.escalation_prob == pytest.approx(0.7)
    assert averaged.tier_probs == pytest.approx(ds.tier_distribution_from_escalation(0.7))
    assert averaged.weight == 0.5
    assert averaged.source == "pairwise"
    simple = by_prompt["Write a haiku about snow."]
    assert simple.tier_probs == (1.0, 0.0, 0.0)
    ranked = by_prompt["Rank these algorithms."]
    assert ranked.tier_probs == pytest.approx((0.5, 0.5, 0.0))
    assert ranked.escalation_prob == pytest.approx(0.25)


def test_csv_and_malformed_inputs(tmp_path: Path):
    csv_path = tmp_path / "judge.csv"
    csv_path.write_text(
        "prompt,tier_probs,task_probs,escalation_prob\n"
        '"Explain merge sort","{""SIMPLE"":0.2,""MEDIUM"":0.8,""COMPLEX"":0.0}",'
        '"{""coding"":0.7,""general"":0.3}",0.45\n'
        '"Broken row","not json","",\n',
        encoding="utf-8",
    )
    decontam = ds.Decontaminator([])
    examples = ds.load_soft_examples([csv_path], decontam, source="judge_soft", weight=0.25)
    assert len(examples) == 1
    example = examples[0]
    assert example.prompt == "Explain merge sort"
    assert example.tier_probs == pytest.approx((0.2, 0.8, 0.0))
    assert example.task_probs is not None
    assert example.task_probs[TASK_TYPES.index("coding")] == pytest.approx(0.7)
    assert example.escalation_prob == pytest.approx(0.45)
    assert example.weight == 0.25

    # Malformed JSONL lines and missing paths are skipped without raising.
    jsonl_path = tmp_path / "mixed.jsonl"
    jsonl_path.write_text(
        "not json\n[1, 2, 3]\n"
        + json.dumps({"prompt": "Valid one", "strong_win_prob": 0.3})
        + "\n",
        encoding="utf-8",
    )
    examples = ds.load_soft_examples(
        [jsonl_path, tmp_path / "missing.jsonl"],
        ds.Decontaminator([]),
        source="pairwise",
        weight=1.0,
    )
    assert [example.prompt for example in examples] == ["Valid one"]


def test_cli_exposes_external_supervision_flags(capsys: pytest.CaptureFixture[str]):
    with pytest.raises(SystemExit):
        ds.main(["--help"])
    help_text = capsys.readouterr().out
    for flag in (
        "--pairwise-data",
        "--pairwise-weight",
        "--judge-soft-labels",
        "--judge-soft-weight",
        "--heuristic-weight",
    ):
        assert flag in help_text
