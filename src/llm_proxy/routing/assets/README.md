# Smart-routing trained assets

Vendored weight assets used by the smart-routing engine. These files ship
inside the package and are copied to a writable per-user data directory on
first use (see `llm_proxy.routing.assets`) so the routing engine can load them
by path.

## Provenance

These assets were **vendored from the external UncommonRoute project** in commit
`f358966f` ("feat(routing): vendor UncommonRoute trained assets and add ML
deps"). The training pipelines and source datasets that produced them live
**outside this repository**; they are not regenerated here. Treat the files in
this directory as build artifacts: committed for reproducibility and offline
operation, not edited by hand.

## Asset inventory

| File | Size | Format | Purpose |
|------|------|--------|---------|
| `model.json` | ~824 KB | JSON | Perceptron weights for the script-agnostic structural classifier |
| `calibration_params.json` | 35 B | JSON | Ensemble sampling-temperature calibration |
| `semantic_head.bin` | ~1.6 MB | binary `LM2V` v3 (int16) | Folded Model2Vec linear head: local semantic Signal C (`semantic_local.py`), ADR-0074 |

The old ONNX/XGBoost embedding-signal assets were removed (ADR-0027). Signal C
returns in ADR-0074 as `semantic_head.bin`: a pure-Python static-vector linear
head with no ONNX, numpy or model-download dependency at runtime.

The embedding-signal assets (`seed_embeddings.npy`, `seed_labels.json`,
`embedding_classifier.ubj`, `meta_scaler.pkl`) were removed together with the
embedding signal itself (Signal C) and its heavy ML stack
(ONNX Runtime, transformers, XGBoost, scikit-learn).

## Per-asset detail

### `model.json` — structural Perceptron weights

- **Producer (in-repo):** `llm_proxy.routing.learned.ScriptAgnosticClassifier`
  via `ScriptAgnosticClassifier.train(...)` then `.save(path)`.
- **Loader:** `llm_proxy.routing.classifier._ensure_model_loaded()` loads it
  through `ScriptAgnosticClassifier.load(path)` (falling back to an online
  model path when present).
- **Schema:** `{ "avg_weights": {tier: {feature: weight}}, "weights": {tier:
  {feature: weight}}, "update_count": int, "use_ngrams": bool }` where `tier`
  is one of `SIMPLE` / `MEDIUM` / `COMPLEX` and weights below `1e-6` are pruned
  on save. Features are normalized structural/n-gram signals
  (`s_normalized_length`, `s_code_markers`, `s_nesting_depth`, …).

### `calibration_params.json` — ensemble calibration

- **Schema:** `{ "temperature": float, "version": int }` (currently
  `{"temperature": 0.75, "version": 1}`). Used to temperature-scale the
  ensemble's tier sampling. (Phase-2 Platt calibration was removed; the
  ensemble confidence is used directly — see `routing/api.py`.)

## Deployment

`llm_proxy.routing.assets.ensure_assets_deployed()` copies every name in
`_ASSET_NAMES` from this package directory to
`platformdirs.user_data_dir("llm-proxy", "llm-proxy") / "routing-assets"` on
first use, and `asset_path(name)` returns that deployed path. Copies are
written atomically (temp file + replace). Deployed `LM2V` assets are upgraded
when their format version trails the packaged asset and truncated/empty `LM2V`
files are repaired; a same- or newer-version file in the data dir is kept, so
hot-swapping a compatible custom `semantic_head.bin` there still works. A
legacy v1/v2 custom asset in the data dir is replaced once by the packaged v3
asset; point `smart_routing.semantic_signal.asset_path` at a custom legacy file
if you need to keep serving it.

## Regeneration

The full training pipeline is **not** in this repository (it lives in the
upstream UncommonRoute project). What the in-repo code does provide:

- **`model.json`** can be retrained end-to-end from labeled feature sets using
  `ScriptAgnosticClassifier.train(feature_sets, epochs=...)` followed by
  `.save(path)`. The labeled training examples themselves are produced
  upstream and are not checked in here.

To inspect/verify the committed artifacts without regenerating them, load each
asset directly (e.g. ``orjson.loads``) and check its schema — useful for
confirming an asset is not corrupted after a checkout or vendor bump.

### `semantic_head.bin` — folded Model2Vec linear head (in-repo distillation)

- **Producer (in-repo, offline only):**
  `llm_proxy.routing.flywheel.distill_semantic`. Run offline with heavy packages
  injected ad hoc (never add them to `pyproject.toml` runtime dependencies):

  ```bash
  uv run --with numpy --with model2vec --with scikit-learn \
    python -m llm_proxy.routing.flywheel.distill_semantic
  ```

  Training text rows are fetched from the HuggingFace datasets-server `/rows` API
  and cached under the user cache dir (`--cache-dir` overrides); `--no-network`
  retrains from cache only. Every eval dataset/split used by the eval corpora is
  excluded and normalized prompt-prefix overlap is filtered out. `numpy`,
  `model2vec` and `scikit-learn` are imported inside functions only.
- **Format:** header `<4sHHI` (`LM2V`, version `3`, `k=14`, `vocab_size`), then
  `k` float32 bias values, `k` float32 int16 scales, `u8` flags (`bit0` =
  subword fallback), `(k - 4)` length-prefixed UTF-8 task names, then `(u16 len,
  utf-8 token, k × int16 row)` per vocabulary key. Each row is `W @ e_t` (bias
  stored once in the header; linearity of mean pooling means online inference
  averages the stored rows and adds the bias). v1/v2 (`k=10`) and older v3
  (`k=12`/`k=13`) legacy assets remain readable, splitting retired
  `writing_translation` probability evenly across `creative_writing` and
  `translation`.
- **Logits layout:** `[tier_simple, tier_medium, tier_complex, escalation_logit,
  task_coding, task_frontend_ui, task_graphics_3d, task_math, task_factual_qa,
  task_creative_writing, task_translation, task_extraction,
  task_analysis_strategy, task_general]`.
- **Loader:** `llm_proxy.routing.semantic_local.get_default_semantic_signal()`.
  Operators can hot-swap by placing a custom file at `asset_path("semantic_head.bin")`
  or pointing `smart_routing.semantic_signal.asset_path` at a custom file.

## Git LFS

`model.json` is ~824 KB of data committed directly to Git — small enough not to
need [Git LFS](https://git-lfs.com/). If smart-routing assets ever begin
updating regularly or grow again, track large binaries under
`routing/assets/` with LFS (add a `.gitattributes` entry and
`git lfs migrate import`) and add a CI guard that fails when a committed
binary asset exceeds a size threshold and is not LFS-tracked.
