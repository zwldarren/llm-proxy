"""Pure-Python tests for the zero-dependency folded semantic signal.

These tests must run with plain ``uv run pytest`` (no numpy/model2vec): the
synthetic folded asset is built with ``pack_folded_asset`` and all inference
checks use the stdlib-only ``LocalSemanticSignal``.
"""

import math
import struct
import time
from pathlib import Path

import pytest

from llm_proxy.routing import semantic_local
from llm_proxy.routing.semantic_local import (
    ESC_LOGIT_IDX,
    N_LOGITS,
    TASK_OFFSET,
    LocalSemanticSignal,
    VocabView,
    extract_lexical_units,
    folded_piece_keys,
    get_default_semantic_signal,
    lookup_keys,
    pack_folded_asset,
    softmax,
    unpack_folded_asset,
)
from llm_proxy.routing.types import TASK_TYPES, Tier


def _synthetic_signal() -> tuple[LocalSemanticSignal, dict[str, tuple[float, ...]], list[float]]:
    vocab = ["▁alpha", "beta", "▁beta", "你"]
    embeddings = {
        "▁alpha": [1.0, 0.0, 0.0],
        "beta": [0.5, 0.5, 0.0],
        "▁beta": [0.0, 1.0, 0.0],
        "你": [0.0, 0.0, 1.0],
    }
    # W: N_LOGITS x 3, chosen so each logit sees a distinct linear feature.
    W = [
        [1.2, -0.7, 0.1],
        [0.4, 0.9, -0.2],
        [-0.6, 0.3, 1.1],
        [0.8, 0.5, -0.4],
        [1.0, 0.2, 0.0],
        [0.6, -0.3, 0.7],
        [0.1, 1.0, 0.2],
        [0.3, 0.1, 1.0],
        [0.7, -0.5, 0.4],
        [-0.2, 0.6, 0.8],
        [-0.4, 0.8, 0.3],
        [0.9, -0.2, 0.6],
        [-0.3, 0.4, 0.9],
        [0.5, 0.5, 0.5],
    ]
    bias = [
        0.11,
        -0.22,
        0.33,
        -0.44,
        0.55,
        0.28,
        0.19,
        -0.66,
        0.77,
        -0.88,
        0.42,
        0.99,
        -0.31,
        -0.15,
    ]
    rows = {
        key: [sum(W[j][d] * embedding for d, embedding in enumerate(vec)) for j in range(N_LOGITS)]
        for key, vec in embeddings.items()
    }
    asset = pack_folded_asset(vocab, [rows[key] for key in vocab], bias)
    signal = LocalSemanticSignal.from_bytes(asset)
    return signal, rows, bias


def test_folded_piece_keys_and_lexical_units():
    assert folded_piece_keys("hello", True) == ("▁hello", "hello")
    assert folded_piece_keys("hello", False) == ("hello", "▁hello")
    assert folded_piece_keys("中", False) == ("中",)
    assert extract_lexical_units("Hello, 世界! It's OK") == [
        ("hello", True),
        ("世", False),
        ("界", False),
        ("it's", True),
        ("ok", True),
    ]


def test_pack_unpack_roundtrip():
    signal, rows, bias = _synthetic_signal()
    assert isinstance(signal, LocalSemanticSignal)
    asset = pack_folded_asset(
        ["▁alpha", "beta", "▁beta", "你"],
        [rows[key] for key in ("▁alpha", "beta", "▁beta", "你")],
        bias,
    )
    magic, version, k, vocab_size = struct.unpack_from("<4sHHI", asset, 0)
    assert (magic, version, k, vocab_size) == (b"LM2V", 3, N_LOGITS, 4)
    assert LocalSemanticSignal.from_bytes(asset)._vocab.subword_fallback is True
    table, unpacked_bias, scales = unpack_folded_asset(asset)
    assert set(table) == {"▁alpha", "beta", "▁beta", "你"}
    assert len(unpacked_bias) == N_LOGITS
    assert len(scales) == N_LOGITS
    for j in range(N_LOGITS):
        assert unpacked_bias[j] == pytest.approx(bias[j], abs=1e-6)
        for key in table:
            assert table[key][j] == pytest.approx(rows[key][j], abs=max(scales[j] * 1.5, 1e-5))


def test_legacy_v1_v2_and_custom_k_assets_load_cleanly():
    legacy_k = 10
    vocab = ["▁hello"]
    bias = [0.1 * j for j in range(legacy_k)]
    scales = [0.001] * legacy_k
    row_q = [100 * (j + 1) for j in range(legacy_k)]

    def _build_legacy(version: int, flags: int | None = None) -> bytes:
        out = bytearray(struct.pack("<4sHHI", b"LM2V", version, legacy_k, len(vocab)))
        out.extend(struct.pack(f"<{legacy_k}f", *bias))
        out.extend(struct.pack(f"<{legacy_k}f", *scales))
        if flags is not None:
            out.extend(struct.pack("<B", flags))
        raw = vocab[0].encode("utf-8")
        out.extend(struct.pack("<H", len(raw)))
        out.extend(raw)
        out.extend(struct.pack(f"<{legacy_k}h", *row_q))
        return bytes(out)

    for raw_bytes, expected_fallback in (
        (_build_legacy(1), False),
        (_build_legacy(2, 1), True),
    ):
        sig = LocalSemanticSignal.from_bytes(raw_bytes)
        assert sig._vocab.subword_fallback is expected_fallback
        pred = sig.predict("hello")
        assert pred is not None
        assert set(pred.task_probs) == set(TASK_TYPES)
        assert sum(pred.task_probs.values()) == pytest.approx(1.0, abs=1e-6)
        assert pred.task_probs["frontend_ui"] == 0.0
        assert pred.task_probs["graphics_3d"] == 0.0
        assert pred.task_probs["analysis_strategy"] == 0.0
        assert pred.task_probs["creative_writing"] == pytest.approx(
            pred.task_probs["translation"], abs=1e-6
        )
        assert pred.task_probs["creative_writing"] > 0.0

    # Custom width (k = 9 -> 5 tasks) exercises the dynamic accumulator path.
    custom_tasks = ("coding", "frontend_ui", "math_reasoning", "analysis_strategy", "general")
    custom_k = TASK_OFFSET + len(custom_tasks)
    custom_asset = pack_folded_asset(
        ["▁hello"],
        [[0.2 * (j + 1) for j in range(custom_k)]],
        [0.0] * custom_k,
        task_names=custom_tasks,
    )
    custom_sig = LocalSemanticSignal.from_bytes(custom_asset)
    custom_pred = custom_sig.predict("hello")
    assert custom_pred is not None
    assert set(custom_pred.task_probs) == set(TASK_TYPES)
    assert sum(custom_pred.task_probs.values()) == pytest.approx(1.0, abs=1e-6)
    assert custom_pred.task_probs["factual_qa"] == 0.0
    assert custom_pred.task_probs["general"] > custom_pred.task_probs["coding"]


def test_tokenize_resolution_and_max_chars():
    signal, _, _ = _synthetic_signal()
    # Leading "Alpha" resolves to ▁alpha; "(beta)" is non-leading and resolves
    # to the unprefixed "beta" key; CJK maps to the character itself.
    assert signal.tokenize("Alpha (beta) 你") == ["▁alpha", "beta", "你"]
    # Leading "Beta" prefers ▁beta; a table with only the bare key falls back.
    assert signal.tokenize("Beta") == ["▁beta"]
    bare_only = LocalSemanticSignal({"beta": signal._table["beta"]}, signal._bias)
    assert bare_only.tokenize("Beta") == ["beta"]
    tight = LocalSemanticSignal(signal._table, signal._bias, max_chars=5)
    assert tight.tokenize("Alpha beta 你") == ["▁alpha"]


def test_predict_matches_exact_linear_forward_pass():
    signal, rows, bias = _synthetic_signal()
    text = "Alpha (beta) 你"
    keys = signal.tokenize(text)
    assert keys == ["▁alpha", "beta", "你"]
    expected_logits = [
        sum(rows[key][j] for key in keys) / len(keys) + bias[j] for j in range(N_LOGITS)
    ]
    prediction = signal.predict(text)
    assert prediction is not None
    expected_tier = softmax(expected_logits[:3])
    expected_task = softmax(expected_logits[TASK_OFFSET:])
    expected_esc = 1.0 / (1.0 + math.exp(-expected_logits[ESC_LOGIT_IDX]))
    for idx, name in enumerate(("SIMPLE", "MEDIUM", "COMPLEX")):
        assert prediction.tier_probs[name] == pytest.approx(expected_tier[idx], abs=2e-4)
    for idx, name in enumerate(TASK_TYPES):
        assert prediction.task_probs[name] == pytest.approx(expected_task[idx], abs=2e-4)
    assert prediction.escalation_prob == pytest.approx(expected_esc, abs=2e-4)
    assert prediction.confidence == pytest.approx(max(expected_tier), abs=2e-4)
    assert prediction.task_type in TASK_TYPES
    assert 0.0 <= prediction.complexity <= 1.0
    assert isinstance(prediction.tier, Tier)
    # tier_id is 0 for SIMPLE, 1 for MEDIUM, 2/3 for COMPLEX.
    assert prediction.tier_id in {0, 1, 2, 3}

    # Reversed key order has the same mean-pooled logits.
    reversed_signal, _, _ = _synthetic_signal()
    assert reversed_signal.predict(text).tier == prediction.tier


def test_predict_returns_none_for_empty_whitespace_and_unmatched():
    signal, _, _ = _synthetic_signal()
    assert signal.predict("") is None
    assert signal.predict("   \n\t  ") is None
    assert signal.predict("!!! ???") is None
    assert signal.predict("completely-unmatched-token") is None
    empty = LocalSemanticSignal({}, [0.0] * N_LOGITS)
    assert empty.predict("hello world") is None
    assert LocalSemanticSignal({}, [0.0] * N_LOGITS).tokenize("hello") == []


def test_default_signal_loads_shipped_asset_and_smoke_predictions():
    packaged = Path(semantic_local.__file__).resolve().parent / "assets" / "semantic_head.bin"
    assert packaged.is_file()
    assert 100_000 < packaged.stat().st_size < 2_000_000

    signal = get_default_semantic_signal()
    assert signal is not None

    factual = signal.predict("What year was the Eiffel Tower built?")
    assert factual is not None
    assert factual.task_type == "factual_qa"
    assert factual.tier is Tier.SIMPLE

    proof = signal.predict("Prove that sqrt(2) is irrational.")
    assert proof is not None
    assert proof.task_type == "math_reasoning"
    assert proof.tier is not Tier.SIMPLE

    code = signal.predict(
        "Implement a thread-safe LRU cache with TTL in Python and write unit tests."
    )
    assert code is not None
    assert code.task_type == "coding"

    frontend = signal.predict(
        "Build a responsive pricing table component in React and Tailwind CSS with dark mode."
    )
    assert frontend is not None
    assert frontend.task_type == "frontend_ui"

    blender_3d = signal.predict(
        "Create an interactive 3D solar system scene in Three.js with orbit controls "
        "and custom GLSL shaders."
    )
    assert blender_3d is not None
    assert blender_3d.task_type == "graphics_3d"
    assert blender_3d.tier is not Tier.SIMPLE

    zh_blender_3d = signal.predict(
        "如何在 Blender 中给角色模型做干净的拓扑重布线（retopology）和 UV 展开？"
    )
    assert zh_blender_3d is not None
    assert zh_blender_3d.task_type == "graphics_3d"
    assert zh_blender_3d.tier is not Tier.SIMPLE

    strategy = signal.predict(
        "Conduct a SWOT and financial sensitivity analysis for a B2B SaaS pricing strategy."
    )
    assert strategy is not None
    assert strategy.task_type == "analysis_strategy"

    translation = signal.predict(
        "Translate this paragraph from English into natural Japanese: "
        "Good morning, welcome to our team."
    )
    assert translation is not None
    assert translation.task_type == "translation"

    creative = signal.predict(
        "Write a vivid short story about a lighthouse keeper who hears footsteps in the fog."
    )
    assert creative is not None
    assert creative.task_type == "creative_writing"

    zh_factual = signal.predict("法国的首都是哪里？")
    assert zh_factual is not None
    assert zh_factual.tier in {Tier.SIMPLE, Tier.MEDIUM}

    zh_math = signal.predict("证明根号 2 是无理数。")
    assert zh_math is not None
    assert zh_math.task_type == "math_reasoning"
    assert zh_math.tier is not Tier.SIMPLE

    for prediction in (
        factual,
        proof,
        code,
        frontend,
        blender_3d,
        zh_blender_3d,
        strategy,
        translation,
        creative,
        zh_factual,
        zh_math,
    ):
        assert all(0.0 <= p <= 1.0 for p in prediction.tier_probs.values())
        assert all(0.0 <= p <= 1.0 for p in prediction.task_probs.values())
        assert sum(prediction.tier_probs.values()) == pytest.approx(1.0, abs=1e-6)
        assert sum(prediction.task_probs.values()) == pytest.approx(1.0, abs=1e-6)
        assert set(prediction.task_probs) == set(TASK_TYPES)


def test_latency_budget_short_and_long_prompts():
    signal = get_default_semantic_signal()
    assert signal is not None
    short_prompts = [
        "What is the capital of France?",
        "Write a Python function that merges two sorted lists.",
        "Summarize this paragraph in two sentences.",
        "计算 24 乘以 17 等于多少？",
        "Prove that sqrt(2) is irrational.",
        "Extract names and dates from the message below.",
    ] * 20
    for prompt in short_prompts[:10]:
        signal.predict(prompt)
    short_times = []
    for prompt in short_prompts:
        start = time.perf_counter()
        signal.predict(prompt)
        short_times.append((time.perf_counter() - start) * 1000.0)
    short_times.sort()
    short_p50 = short_times[len(short_times) // 2]
    assert short_p50 < 0.3

    long_text = ("Implement a concurrent job scheduler with retries. 证明该级数收敛。 " * 160)[
        :8000
    ]
    for _ in range(3):
        signal.predict(long_text)
    long_times = []
    for _ in range(10):
        start = time.perf_counter()
        signal.predict(long_text)
        long_times.append((time.perf_counter() - start) * 1000.0)
    long_times.sort()
    long_p50 = long_times[len(long_times) // 2]
    assert long_p50 < 2.0


def _key_table(keys: list[str]) -> dict[str, tuple[float, ...]]:
    """Distinct row per key so a mean-pool forward pass is checkable by hand."""
    return {
        key: tuple(float((idx + j) % 7) * 0.1 for j in range(N_LOGITS))
        for idx, key in enumerate(keys)
    }


def test_identifier_splitting_and_whole_token_priority():
    split_keys = [
        "▁circuit",
        "breaker",
        "store",
        "▁http",
        "server",
        "▁model",
        "experience",
        "buckets",
    ]
    signal = LocalSemanticSignal(_key_table(split_keys), [0.0] * N_LOGITS)
    assert signal.tokenize("CircuitBreakerStore") == ["▁circuit", "breaker", "store"]
    assert signal.tokenize("HTTPServer") == ["▁http", "server"]
    assert signal.tokenize("model_experience_buckets") == [
        "▁model",
        "experience",
        "buckets",
    ]
    assert signal.tokenize("model-experience-buckets") == [
        "▁model",
        "experience",
        "buckets",
    ]
    assert signal.tokenize("http") == ["▁http"]

    # A whole-token vocab hit still wins over splitting.
    whole = LocalSemanticSignal(_key_table([*split_keys, "▁circuitbreakerstore"]), [0.0] * N_LOGITS)
    assert whole.tokenize("CircuitBreakerStore") == ["▁circuitbreakerstore"]
    assert whole.tokenize("circuitbreakerstore") == ["▁circuitbreakerstore"]


def test_subword_fallback_sentencepiece_and_wordpiece():
    sentencepiece = LocalSemanticSignal(
        _key_table(["▁circuit", "breaker", "store"]), [0.0] * N_LOGITS
    )
    assert sentencepiece.tokenize("circuitbreakerstore") == [
        "▁circuit",
        "breaker",
        "store",
    ]

    wordpiece = LocalSemanticSignal(
        _key_table(["circuit", "##breaker", "##store"]), [0.0] * N_LOGITS
    )
    assert wordpiece.tokenize("circuitbreakerstore") == ["circuit", "##breaker", "##store"]
    # CamelCase parts that miss the table fall back to subword pieces too.
    assert wordpiece.tokenize("CircuitBreakerStore") == ["circuit", "##breaker", "##store"]

    # No single-character matches and no partial coverage of an OOV word.
    tiny = LocalSemanticSignal(_key_table(["▁circuit", "c", "i", "r", "u", "t"]), [0.0] * N_LOGITS)
    assert tiny.tokenize("cxyzw") == []
    assert tiny.tokenize("circuitzzz") == []

    # Words past the scan cap are skipped; words at the cap still segment.
    long_signal = LocalSemanticSignal(
        _key_table([f"▁{'a' * 8}", "b" * 8, "c" * 8]), [0.0] * N_LOGITS
    )
    assert long_signal.tokenize("a" * 8 + "b" * 8 + "c" * 8) == [
        f"▁{'a' * 8}",
        "b" * 8,
        "c" * 8,
    ]
    assert long_signal.tokenize("a" * 8 + "b" * 8 + "c" * 8 + "d" * 8 + "e" * 8) == []


def test_cjk_bigrams_are_emitted_only_when_in_vocab():
    with_bigrams = LocalSemanticSignal(
        _key_table(["微", "服", "务", "微服", "服务"]), [0.0] * N_LOGITS
    )
    assert with_bigrams.tokenize("微服务") == ["微", "微服", "服", "服务", "务"]
    # Bigrams need adjacent CJK characters in the source text.
    assert with_bigrams.tokenize("微 服务") == ["微", "服", "服务", "务"]

    unigrams_only = LocalSemanticSignal(_key_table(["微", "服", "务"]), [0.0] * N_LOGITS)
    assert unigrams_only.tokenize("微服务") == ["微", "服", "务"]

    partial = LocalSemanticSignal(_key_table(["微", "服", "务", "服务"]), [0.0] * N_LOGITS)
    assert partial.tokenize("微服务") == ["微", "服", "服务", "务"]


def test_tokenize_keys_align_with_predict_count_and_logits():
    table = _key_table(
        ["▁circuit", "breaker", "store", "▁http", "server", "微", "微服", "服", "▁model"]
    )
    bias = [0.05 * (j + 1) for j in range(N_LOGITS)]
    signal = LocalSemanticSignal(table, bias)
    text = "CircuitBreakerStore HTTPServer 微服 model_els"
    tokens = signal.tokenize(text)
    assert tokens == [
        "▁circuit",
        "breaker",
        "store",
        "▁http",
        "server",
        "微",
        "微服",
        "服",
        "▁model",
    ]
    # predict() must mean-pool exactly the keys tokenize() reports.
    expected = [
        sum(table[key][j] for key in tokens) / len(tokens) + bias[j] for j in range(N_LOGITS)
    ]
    prediction = signal.predict(text)
    assert prediction is not None
    for idx, name in enumerate(("SIMPLE", "MEDIUM", "COMPLEX")):
        assert prediction.tier_probs[name] == pytest.approx(softmax(expected[:3])[idx], abs=1e-9)
    for idx, name in enumerate(TASK_TYPES):
        assert prediction.task_probs[name] == pytest.approx(
            softmax(expected[TASK_OFFSET:])[idx], abs=1e-9
        )
    assert prediction.escalation_prob == pytest.approx(
        1.0 / (1.0 + math.exp(-expected[ESC_LOGIT_IDX])), abs=1e-9
    )

    empty = LocalSemanticSignal({}, [0.0] * N_LOGITS)
    assert empty.tokenize(text) == []
    assert empty.predict(text) is None


def test_lookup_keys_matches_signal_tokenize_with_set_vocab():
    table = _key_table(["▁circuit", "breaker", "微", "微服", "务"])
    signal = LocalSemanticSignal(table, [0.0] * N_LOGITS)
    view = VocabView(set(table))
    text = "CircuitBreaker 微服务"
    assert lookup_keys(text, view) == signal.tokenize(text)
    assert lookup_keys(text[:5], view, max_chars=5) == signal.tokenize(text, max_chars=5)


def test_long_text_tokenizer_latency_smoke():
    pieces = [f"▁tok{i}" for i in range(400)]
    pieces += [f"piece{i}" for i in range(400)]
    pieces += ["微", "服", "务", "微服", "服务"]
    signal = LocalSemanticSignal(_key_table(pieces), [0.0] * N_LOGITS)
    texts = [
        ("Implement CircuitBreakerStore for model_experience_buckets. " * 140)[:8000],
        ("Implement a concurrent job scheduler with retries. 证明该级数收敛。 " * 160)[:8000],
    ]
    for text in texts:
        assert len(text) == 8000
        signal.tokenize(text)
        signal.predict(text)
        times_ms = []
        for _ in range(10):
            start = time.perf_counter()
            signal.tokenize(text)
            signal.predict(text)
            times_ms.append((time.perf_counter() - start) * 1000.0)
        times_ms.sort()
        assert times_ms[len(times_ms) // 2] < 50.0


def test_asset_header_controls_subword_fallback(tmp_path: Path):
    pieces = ["▁contra", "dic", "tion", "breaker"]
    rows = [[0.1] * N_LOGITS for _ in pieces]

    off_asset = pack_folded_asset(pieces, rows, [0.0] * N_LOGITS, subword_fallback=False)
    off = LocalSemanticSignal.from_bytes(off_asset)
    assert off.tokenize("contradiction") == []
    assert off.tokenize("CircuitBreaker") == ["breaker"]

    on_asset = pack_folded_asset(pieces, rows, [0.0] * N_LOGITS, subword_fallback=True)
    on = LocalSemanticSignal.from_bytes(on_asset)
    assert len(on.tokenize("contradiction")) >= 2

    # Legacy v1 header has no flags byte or task-name table and must default
    # to subword fallback off.
    pos = struct.calcsize("<4sHHI") + 8 * N_LOGITS
    task_names_end = pos + 1
    for _ in range(N_LOGITS - TASK_OFFSET):
        (nlen,) = struct.unpack_from("<H", on_asset, task_names_end)
        task_names_end += 2 + nlen
    v1_bytes = bytearray(on_asset[:pos])
    struct.pack_into("<H", v1_bytes, 4, 1)
    v1_bytes.extend(on_asset[task_names_end:])
    legacy = LocalSemanticSignal.from_bytes(bytes(v1_bytes))
    assert legacy.tokenize("contradiction") == []
    assert legacy.tokenize("CircuitBreaker") == ["breaker"]

    custom = tmp_path / "custom.bin"
    custom.write_bytes(on_asset)
    first = get_default_semantic_signal(custom)
    second = get_default_semantic_signal(custom)
    assert first is not None and first is second


def test_bundled_asset_keeps_proof_prompt_in_complex_band():
    from llm_proxy.routing.api import classify

    signal = get_default_semantic_signal()
    assert signal is not None
    pred = classify(
        [{"role": "user", "content": "Prove that sqrt(2) is irrational using contradiction."}]
    )
    assert pred.v2.complexity > 0.67
