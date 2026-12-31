# 0074 — Semantic folded Signal C, per-task selection, and adaptive routing

## Status

Accepted (2026-12). Amends ADR-0027 (Signal C removal), ADR-0029 (structural
corroboration cap and discrete ensemble anchors), and supersedes the unimplemented
LLM-scorer `smart_routing.cascade` proposal in ADR-0033 with a rule-based cascade
that makes no scoring call. Implementation notes below record the concrete policy
rules, opt-in switches, and configuration surface that accompany the decision.

## Context

Profiling and corpus measurements on `RoutingMode.AUTO` without a judge exposed
four coupled problems:

- **COMPLEX recall was 0% (0/48)** across `open-source-103` (14) and
  `complex-situations-98` (34). Without tools, metadata Signal A voted
  `tier_id=0` at confidence 0.75 with nominal weight 0.50 against Signal B's
  0.10. Under `w = c² · W` Signal A outweighed the only signal that read text
  by roughly 3:1. `_cap_uncorroborated_structural_high` then capped B's `tier_id=3`
  votes using only Signal A's blind `0` vote (the `extra_vote` passed by callers
  was never consulted), and every substance floor also skipped `len(messages) > 3`.
- **Closed-form extraction over-stripped huge corpora.** LongBench-v2 multi-document
  questions ending in `A. ... B. ...` had 50k tokens of reasoning context stripped
  down to a bare multiple-choice tail and routed as `SIMPLE`.
- **Hot-path CPU cost was synchronous and repetitive.** `estimate_tokens` walked
  every character calling `ch.isascii()` and was called ~10 times per `route()`;
  the perceptron built 4,096 `f"ngram_{bucket}"` strings and ran 3 dict lookups per
  feature per request. Classification ran synchronously on the asyncio event loop
  at ~8.5 ms p95 on long corpora.
- **Single-node deployments lost state, and execution lost feedback.**
  Conversation continuity required Redis; `ModelExperienceStore` opened and
  committed one SQLite session per completed request, tracked no per-tier/task
  experience, mixed HTTP success into quality `reward_mean`, and scored latency
  from total wall time even for streams. Selection ignored task domain, ignored
  reasoning-effort cost differences, used a flat stickiness constant regardless
  of context length, and read constant `0.5` quality priors; `embedding_signal`
  (when enabled) paid a remote HTTP call on every prompt including `"hello"`.
- **Keyword labels, format-only fallbacks, and tier-only metrics left gaps.**
  Purely heuristic labels bake surface bias into a distilled head, and whole-word
  lookup drops code identifiers and CJK compounds. A cascade limited to malformed
  JSON misses truncation, degeneration loops, and low-confidence output. Routing
  sensitive prompts to cloud models for quality alone is unacceptable for
  compliance-sensitive operators, and offline classification match rate does not
  show realized cost-quality trade-offs on a real candidate pool.

ADR-0027 removed BGE/ONNX Signal C because its dependency and RSS footprint broke
the Python 3.15 install and its errors sat on the judge's band. That ruling rejected
heavy runtime ML dependencies, not local semantics itself.

## Decision

- **Folded Model2Vec linear head (local Signal C, zero runtime dependencies).**
  A static embedding table (e.g. `minishlab/potion-multilingual-128M`) is combined
  with L2-regularized linear heads for tier (3 logits), continuous escalation
  logit (1 logit), and `task_type` (6 logits over `TASK_TYPES`). Because mean
  pooling is linear, `W · mean_t(e_t) + b == mean_t(W · e_t) + b`. Offline we store
  each token's `W · e_t` quantized to `int16` in `assets/semantic_head.bin`; online
  `routing/semantic_local.py` sums token contribution rows and applies
  softmax/sigmoid in pure Python. No ONNX, torch, numpy, or model download runs
  in the server process. ADR-0027's dependency rejection stands; Signal C is
  reinstated as a pure-Python folded table under `smart_routing.semantic_signal`
  (`enabled: true` by default, `weight: 0.08` for its gated tier vote; abstains
  cleanly if the asset is missing). `min_confidence` gates the discrete tier vote
  while `task_type` and `escalation_prob` remain available, and `max_chars` bounds
  tokenized input.
  - **Shared segmentation and asset-gated subword fallback.** Offline
    `lookup_keys` and online `tokenize()`/`predict()` use one segmentation path:
    whole-token vocabulary hits first, CamelCase/snake_case/kebab splitting into
    direct vocabulary parts, and overlapping CJK bigrams only when present in the
    table. Asset format v2 appends a flags byte after the scales: bit 0 enables
    OOV subword-piece fallback. v1 assets (including the bundled asset) default
    to subword fallback off, because filler pieces selected into a legacy 28k
    vocabulary were not trained as substitutes for missing whole words (folding
    `contradiction` into `▁contra` + `dic` + `tion` dropped a proof prompt's
    complexity from 0.96 to 0.62). v2 assets packed by the piece-aware trainer
    enable it by default. Custom `asset_path` files are cached by mtime.
  - **Offline distillation supervision.** `routing/flywheel/distill_semantic.py`
    runs offline via `uv run --with ...`. By default it uses heuristic labels and
    the original sklearn path; optionally `--pairwise-data` /
    `--pairwise-weight` (pairwise model win rates) and `--judge-soft-labels` /
    `--judge-soft-weight` (Judge v4 probability distributions, blended with
    `--heuristic-weight`) train an L2-regularized softmax/sigmoid linear head on
    soft targets (Gaussian tier smoothing from strong-win probability, sigmoid
    cross-entropy for escalation, Adam in numpy). Every external source passes
    the same eval-corpus prompt-prefix decontamination filter. The offline script
    fetches training rows from the HuggingFace datasets-server and resolves the
    static model name remotely by default; pass `--no-network` / `--model-dir` to
    run fully offline. The server process downloads nothing and carries no
    dataset-download path.

- **Rebalanced ensemble and uncapped semantic corroboration.**
  - Signal A weight without tool usage drops to a weak prior (~0.08–0.12) and
    Signal B weight rises (~0.40); `MetadataSignal` also distinguishes one-shot
    parameter-fill tool calls (e.g. thermostat/weather lookup) from multi-step
    debugging/tool loops so simple tool asks are not auto-promoted to `MEDIUM`.
  - `_cap_uncorroborated_structural_high` consults `extra_vote` (local semantic or
    API embedding Signal C) and keeps short open-form software scaffolding capped
    (preserving ADR-0029's volume-scaffolding cap) while allowing math/formal
    reasoning and Signal C-corroborated high votes through. Signal C joins the
    vote cast (`vote_c`) and contributes continuous complexity, `task_type`, and
    `escalation_prob`.
  - Floors are no longer gated on `len(messages) <= 3`: long multi-turn
    non-tool conversations (`user_turn_count >= 5` or long context tokens) with
    substantive prior constraints and non-trivial latest turns get a multi-turn
    floor.
  - `extract_closed_form_ask` refuses to strip context above
    `closed_form_max_context_tokens` (8000 tokens) and, above 2000 tokens, only
    strips reference bulk when it does not carry cross-document synthesis cues.
  - Side-channel chores (session title generation, commit-message-only, trivial
    format conversion) and simple factoid lookups are recognized explicitly by
    `routing/ensemble_policy.py`. The policy module also owns continuation-relay
    abstention, multi-turn and long-context floors, formal-reasoning-shape
    detection, lightweight tool-name classification, and metadata/structural
    signal weights. Signal B's classifier itself remains keyword-free; the
    corroboration-cap and floor policy around it is explicit and reviewable.
  - **Judge follow-ups and rubric v4.** The judge is consulted on human turns
    (turn one and follow-ups when `judge_followups` is on, the default; set it to
    `false` for first-turn only). Tool-loop steps, assistant-trailing turns and
    background requests are never judged. `RUBRIC_VERSION` bumps to 4 to add a
    parallel `task_type` question for zero extra token cost on System One.
  - **Tool capability field.** Models may set `supports_tools` (`null` treats as
    tool-capable, `false` excludes them from requests carrying `tools`); the
    selector applies it as a hard pool filter and a resolver/privacy subset
    cannot relax it.
  - **Allowlist enforcement in the resolver.** A request's `allowed_models`
    allowlist is enforced before signal/judge/embedding I/O and raises
    `ALLOWLIST_EXHAUSTED` when no pool model matches, so routing never spends I/O
    on an eventually-403 model; privacy subsets intersect the same constraint.

- **Request-scoped `RoutingTextContext` and linear classifier fast paths.**
  `routing/text_context.py` extracts message metadata, latest user text, bounded
  head+tail excerpt, `Counter` character counts, structural dimensions, Unicode
  proportions and substance scores once per `classify()`. `_v2_ensemble` keeps
  the Platt calibrator wired (`_get_calibrator()`); `calibration_params_online.json`
  in the user data directory overrides the vendored temperature when present and
  is read without creating directories. `estimate_tokens`
  uses O(1) `text.isascii()` plus `lru_cache` and `Counter` for non-ASCII text;
  Shannon entropy, math-symbol, alphabetic and Unicode-block statistics share a
  single character counter. `ScriptAgnosticClassifier` caches dense `(w_s, w_m, w_c)`
  tuple rows per feature key, pre-expands `ngram_0..4095` into fixed rows, and
  caches normalized n-gram buckets so scoring never constructs `ngram_*` strings
  at request time. The `StructuralSignal` fast path reuses the same 0.5 n-gram
  scaling as full feature extraction, so precomputed and on-demand scoring agree.

- **System I/O off the critical path, and separate transport vs quality channels.**
  - Conversation continuity keeps a process-local bounded TTL LRU table
    (4096 entries, 30 min TTL) so single-node deployments without Redis still
    benefit from prompt-cache stickiness. Redis `setex` writes run as tracked
    background tasks so they never delay TTFT.
  - `build_candidate_pool` caches static model pool entries and provider mapping
    groups by `config.models` identity and only re-filters live circuit-breaker
    availability per request.
  - Remote `embedding_signal` (config key reintroduced with new semantics under
    `smart_routing.embedding_signal`: `enabled`, `model`, `deadline_s`, `weight`,
    `min_confidence`, `cache_size`, `probe_path`) runs only for non-trivial,
    non-confident requests, concurrently with any judge consultation. It loads a
    pure-Python centroid/linear JSON probe (`embedding_probe.json`, built by
    `fit_centroid_probe`) with an in-memory LRU vector cache and fails open to
    abstention. Returned embedding votes merge via
    `RoutingClassification.with_extra_vote` without re-running feature
    extraction, Signal B, or local semantic inference.
  - `ModelExperienceStore` updates memory immediately and marks entries dirty;
    a background task flushes dirty rows in one batched transaction every 5
    seconds and on shutdown. Explicit `session=` calls still persist immediately.
    Requests without a quality signal update only transport `samples`,
    `reliability`, latency, and `cache_affinity`, never `reward_mean` or
    `quality_reward`. Quality EWMAs and separate `quality_samples` counters
    (persisted on `model_experience` and `model_experience_buckets`; table created
    by migration `c9e4f1a2b3d5`, counters added by `e4f1a7c2b9d6`) change only for
    explicit feedback, implicit quality signals, or cascade penalties. Model and
    bucket shrinkage and Thompson concentration use `quality_samples`. Existing
    rows migrate with `quality_samples = 0` so old request counts cannot dilute
    priors or wash out new penalties.

- **Domain-aware, TTFT-aware, and joint `(model, reasoning_effort)` selection.**
  `CandidatePool` carries per-model `routing_capabilities` (per-`task_type`
  priors in `[0, 1]`, stored in `model_metadata` and editable in **Models → Routing**
  and via the Admin API) and canonical `provider_mapping_keys`. `select_from_pool`
  blends task-specific priors with general quality priors for `task_type` using
  `smart_routing.capabilities.task_weight` (default `0.55`). A model's
  `routing_capabilities` may include an `overall` key and metadata may carry a
  `quality_prior` value as a general-prior fallback (explicit `overall` wins),
  and the model mapper reads both. It blends
  `ModelExperienceStore` tier/task-bucketed experience with `quality_samples`
  shrinkage, reads `ProviderStatsStore` `LatencyKind.TTFT` (streaming) or `TOTAL`
  (non-streaming) latency, and interpolates selection weights smoothly with
  `escalation_prob` when `capabilities.use_escalation_prob` is enabled. Non-shadow
  judge verdicts pass their `task_type` (`general` does not clobber a specific
  local classification) and `escalation_probability` into selection.
  - **Joint effort arms (`capabilities.joint_effort`, default true).** Models
    whose `routing_effort_by_tier` declares at least two distinct effort values
    expand after hard constraint filtering into `(model, effort)` arms. Each arm
    adds a bounded `effort_quality_lifts` bonus and scales expected output-token
    cost by `effort_cost_multipliers` (input and cache pricing unchanged);
    `decision.model` stays the base model and `decision.reasoning_effort` records
    the chosen effort. Models with fewer than two configured efforts keep a
    single baseline arm. Parameter injection precedence is explicit client
    thinking/reasoning parameter, explicit parameter overrides, the joint winner,
    then the `routing_effort_by_tier` fallback. All `smart_routing` blocks are
    preserved by frontend settings normalization and exposed in Settings where
    they have primary switches.
  - **Prompt-cache economics and anti-flapping (`smart_routing.cache_stickiness`).**
    Incumbency bonus follows
    `base_stickiness + span_stickiness * (1 - exp(-tokens / scale_tokens))` capped at
    `max_stickiness` (defaults `0.06` + `0.14`, scale `24,000` tokens, cap `0.20`;
    `enabled: false` restores flat `0.06`). Switching away from a warm cached model
    to a model publishing cache-read pricing factors a bounded cache-write
    premium (`cache_write_premium_ratio` default `1.25`, clamped to `[1.0, 2.0]`).
    Above `ratchet_min_tokens` (default `32,000`) with a warm incumbent, an upward
    ratchet keeps incumbent-or-higher served-quality lanes drawn from the
    hard-feasible pool. It overrides simple-turn quality guards only, never
    allowlists or `max_cost` (budget-infeasible ratcheted sets fall back with a
    `cache-ratchet-skipped=budget(...)` note), and never makes routing infeasible.

- **Softmax logistic regression flywheel option.** `flywheel/train.py` gains an
  L2-regularized softmax logistic regression trainer with label smoothing and
  asymmetric under-tier loss weighting, and gates on holdout APGR plus
  asymmetric tier error rather than raw accuracy alone. Flywheel pairs also
  record `prob_margin` and `CHOICE_BOTH_WRONG` tie-breaks, and `sources.py`
  prioritizes active-sampling candidates (`prioritize_hard` / active priority
  score) for re-labeling.

- **Deterministic response cascade (supersedes ADR-0033's scorer design for rule
  checks).** `smart_routing.cascade` is opt-in (`enabled: false` by default,
  because each escalation re-serves the turn and bills another upstream call)
  and makes no LLM scoring call. It checks for:
  empty responses, malformed tool-call argument JSON, `response_format`
  JSON Schema violations (pure-Python subset validator), truncation on
  `finish_reason` `length`/`max_tokens` for structured output and incomplete tool
  calls (`on_truncation`; plain text length gated by `escalate_on_plain_text_length`),
  n-gram repetition loops once output exceeds `min_repetition_tokens`
  (`on_repetition`), opt-in template refusals (`on_refusal`, default false), and
  opt-in mean negative log-likelihood over logprobs already returned by upstream
  (`max_mean_nll`, never requested extra). All triggers run
  under `max_escalations` (default 1), `max_initial_tier`, and never relax
  allowlists (`can_cascade` refuses allowlist-restricted turns).
  - **Expected-cost direct strong (`expected_cost_gate`, default true).** Before
    the first eligible cascade attempt, the proxy compares `C_strong` with
    `C_weak + p_fail * C_strong` (`p_fail` = `decision.escalation_prob`, priced
    with fresh and cached input rates plus expected output cost). When
    `C_weak + p_fail * C_strong - C_strong > expected_cost_min_savings` (default
    `0.0`, ties prefer weak-first), it serves directly on the stronger target via
    the cascade swap path without counting a source failure.
  - **Split Conformal risk gating (`conformal_alpha`, opt-in).** Given
    `conformal_calibration_scores` (`p_under` nonconformity values), truncation,
    repetition, and low-confidence triggers fire only when `escalation_prob`
    reaches the quantile at rank `k = ceil((n+1)(1-alpha))`. When `k > n` (or the
    decision lacks a usable `escalation_prob`), the threshold blocks risk
    escalations rather than disabling the gate. Deterministic format defects
    bypass the conformal gate. The math lives
    in `routing/conformal.py` alongside Clopper-Pearson and risk-control helpers.
  - **Streaming safety and state synchronization.** Streaming checks run only in
    the existing prefetch window and never touch `stream_prefetch.py`'s stop
    rules. Only an escalation that actually closed the original stream
    (`attempted_escalation`) may yield `502` after all targets fail; when no
    stronger model is eligible, the original prefetched stream passes through
    intact with its buffered chunks. After a non-streaming or streaming
    escalation, session model continuity (process cache and Redis), the
    implicit-feedback conversation tracker, and `decision.model` all point to the
    final serving model, and the source model's penalty flows through
    `apply_implicit_signal` into its quality EWMAs, `quality_samples`, and
    tier/task buckets.

- **Implicit quality feedback.** `routing/implicit_feedback.py` detects
  high-signal conversation-level outcomes (rapid duplicate retries, explicit
  correction/negative follow-ups, consecutive tool verification failures, clean
  verification passes, and explicit strong-upgrade requests labelled
  `manual-model-switch`) and feeds them into the experience store's quality reward
  channel through
  `apply_implicit_signal` (model and tier/task buckets) with per-conversation
  cooldowns.
  Controlled by `smart_routing.implicit_feedback.enabled`
  (`RoutingImplicitFeedbackConfig`, accepting legacy boolean rows) and a Settings
  switch.

- **Privacy-constrained routing (`smart_routing.privacy`, opt-in).** Pure stdlib
  detectors cover email, phone (CN mobile and `+` international), CN ID card
  (valid calendar birth date), common API-key prefixes, PEM private-key headers
  and high-entropy Bearer tokens (`api_key`), RFC1918 and IPv6 ULA addresses
  (`private_ip`), Luhn-valid credit cards, and up to 32 custom regexes bounded in
  count and length and validated at config load. Scan text is bounded by
  `max_scan_chars` and only rule IDs are returned or logged. On a match, the
  resolver intersects `private_providers` (`ollama`, `vllm`, `sglang` by default)
  and `private_models` with any API-key allowlist before judge or remote
  embedding I/O. An empty intersection raises `ALLOWLIST_EXHAUSTED` (HTTP 403)
  even with `graceful_degradation`. Restricted decisions carry `constraints` (an
  explicit optional field on `RoutingDecision` set whenever non-empty constraints
  apply) with `model-subset` notes, so neither degradation nor cascade can move
  the request outside its allowed subset.

- **Offline policy-level evaluation.** `routing.eval pareto` runs real `route()`
  and `plan_target_model` calls against per-case measured model qualities, defect
  flags, token/cache pricing, and session-continuity cache hits, reporting
  realized cost-quality Pareto frontiers against fixed-model, two-model threshold,
  and max-quality oracle baselines. `routing.eval offpolicy` evaluates target
  policies from chosen-arm-only bandit logs using IPS (with optional clipping on
  `1/p`), SNIPS, doubly robust (DR), and direct-method (DM) estimators, requiring
  propensities in `(0, 1]`.

## Measured results

Same-machine benchmark, `RoutingMode.AUTO`, judge disabled, identical pools and
seeded evaluation protocol (`llm_proxy.routing.eval`). Tier numbers below were
measured on the bundled v1 folded asset; joint-effort arms only activate on models
configured with multi-effort maps and do not change this pool.

| Metric                  | `open-source-103` before | after               | `complex-situations-98` before | after              |
| ----------------------- | ------------------------ | ------------------- | ------------------------------ | ------------------ |
| Match rate              | 74.76% (77/103)          | **79.61%** (82/103) | 41.84% (41/98)                 | **71.43%** (70/98) |
| Under-tier share        | 14.56% (15)              | **7.77%** (8)       | 38.78% (38)                    | **16.33%** (16)    |
| Over-tier share         | 10.68% (11)              | 12.62% (13)         | 19.39% (19)                    | **12.24%** (12)    |
| `COMPLEX` recall        | 0/14 (0%)                | **14/14 (100%)**    | 0/34 (0%)                      | **21/34 (61.8%)**  |
| APGR (random = 0)       | 0.590                    | **0.904**           | 0.042                          | **0.603**          |
| CPT(50%) (random = 50%) | — (discrete anchors)     | **24.3%**           | — (discrete anchors)           | **37.8%**          |
| CPT(80%) (random = 80%) | —                        | **46.6%**           | —                              | **69.4%**          |

Combined `COMPLEX` recall rose from **0/48 (0%) to 35/48 (72.9%)** and combined
match rate from 58.71% to 75.62%. The 26 remaining `complex-situations-98` misses
concentrate on intentionally hard `boundary` tiers (MATH-500 Lv3/Lv4 vs Lv5
rubrics, LongBench-v2 easy-vs-hard MC stems and SimpleQA multi-hop flags).

Latency (`route()` including selection, pinned core, warm process, 10 passes):

- `open-source-103`: p95 **1.68 ms -> ~1.2 ms**.
- `complex-situations-98` (up to 120k-char inputs): p95 **11.7 ms -> ~4.2 ms**,
  mean **2.17 ms -> ~1.1 ms**.
- Bundled `LocalSemanticSignal.predict` standalone p50 is **0.015 ms** on short
  asks and **0.03 ms** on medium asks. With identifier splitting and CJK bigrams
  on the v1 asset, 8k-character mixed latin/CJK `predict` p50 is **~0.44 ms**
  (~2.2 ms cold on a worst-case 8k string of distinct OOV identifiers, ~0.2 ms
  warm), with zero ML imports or network calls.

The bundled folded head achieves **72.6% holdout tier accuracy**, **76.8% task-type
accuracy** and **92.6% simple-vs-complex escalation accuracy** on its untouched
decontaminated split, with max float-vs-int16 probability parity diff of `0.00018`.
It is deliberately conservative as a discrete tier voter: external validation
showed its tier argmax over-calls `COMPLEX` on mid-band MATH Lv3/Lv4 prompts, so
it casts tier votes only at extreme confidence and instead contributes
`task_type`, continuous `escalation_prob` and vote corroboration. Re-running
distillation with the new piece-aware v2 tokenizer or external supervision
produces a separate v2 asset to evaluate before replacing the bundled one.

## Consequences

- Local semantic Signal C restores cross-lingual (EN/ZH) semantics and produces a
  `task_type` estimate with no ML packages and no model downloads in production.
  `numpy`, `model2vec` and `scikit-learn` remain offline-only (`uv run --with`).
- HTTP traffic volume can no longer fabricate quality evidence, and routine
  HTTP 200s cannot wash out a negative signal. Existing `model_experience` rows
  start quality shrinkage from priors until real quality signals arrive.
- Complexity is no longer confined to `{0.0, 0.40, 0.68, 0.90}` when continuous
  semantic/logistic scores are present, so APGR/CPT sweeps on the evaluation rig
  measure a real curve.
- Cascade re-serves are billable upstream calls. `expected_cost_gate` (on by
  default when cascade is enabled) can skip a weak first call and its double TTFT
  when strong-first expected cost is lower; operators wanting post-response
  escalation only set `cascade.expected_cost_gate: false`. `on_truncation` and
  `on_repetition` are on by default within `max_escalations` bounds; `on_refusal`,
  logprob NLL, conformal gating, and privacy routing are opt-in. `cascade.enabled`
  itself defaults to false. ADR-0033's LLM-scored `fast`
  cascade proposal remains unimplemented and superseded for the `cascade` config
  key by this rule-based design.
- Explicit API-key allowlists and privacy-restricted subsets disable cascade
  escalation, so those requests never cascade outside their allowed models.
  Online LinUCB over continuous context vectors and automated UniRoute-style
  probe clustering into `cluster_profile` metadata remain future work; the
  off-policy estimators and soft-label distillation pipeline are their offline
  building blocks.

## Amendments

- **Expanded task domains and asset format v3.** `TASK_TYPES` grew from six to
  eight domains by adding `frontend_ui` and `analysis_strategy`; the judge rubric
  is v5 with the matching eight-way `task_type` question, and `LM2V` v3 stores
  the ordered task names and subword-fallback flag in the binary header so
  assets remain self-describing while v1/v2 (`k=10`) files stay readable. The
  deployed-asset upgrade compares format versions, repairs truncated/empty
  `LM2V` files, and preserves same/newer custom hot-swaps.
- **Soft task probabilities drive capability priors.** The local semantic head
  and non-shadow judge expose their full task distribution; selection blends
  expected capability `sum_t P(t) * cap(m, t)` into the base prior, reducing to
  the previous hard lookup for one-hot distributions.
- **Agentic capability prior.** Benchmark sync derives a separate
  `agentic_prior` from AA `coding_agent_index`, Design Arena fullstack/webapps
  ELOs, and OpenRouter `tau-bench`; on agentic/tool-loop coding or general
  turns it substitutes for synced task priors, while explicit operator
  `routing_capabilities` overrides remain authoritative and synced capabilities
  no longer suppress marginal-gain lifts.
- **Multi-source benchmark sync.** The catalog sync calibrates AA capability
  indices and Design Arena ELOs onto the `intelligence_index` [0, 1] scale
  (excluding non-capability indices such as `openness_index`), optionally
  enriches with OpenRouter's native `/api/v1/benchmarks` when an OpenRouter API
  key is configured, and fuses all usable signals per task. Native enrichment
  failures keep the previous native snapshot instead of clearing it.
- **Split `writing_translation` into `creative_writing` and `translation`.**
  `TASK_TYPES` now has nine canonical domains (`creative_writing` and
  `translation` replace `writing_translation`); judge rubric bumps to v6,
  `benchmark_sync` maps `multilingual_index` directly to `translation` while
  keeping prose indices on `creative_writing`, `LM2V` v3 packs `k=13` logits
  (`k=13` logits), and legacy `writing_translation` keys in configs or older
  assets expand cleanly into both replacement domains.
- **Add `graphics_3d` as the tenth canonical domain.** `TASK_TYPES` adds
  `graphics_3d` (Blender/bpy, Geometry Nodes, Three.js/WebGL, CAD/OpenSCAD,
  GLSL/HLSL shaders); judge rubric bumps to v7, `benchmark_sync` calibrates and
  fuses OpenRouter Design Arena `models/3d`, `agents/blender3d`, and
  `models/gamedev` ELOs onto `graphics_3d`, and `LM2V` v3 packs `k=14` logits
  with automatic `(version, k)` deployed-asset upgrades.
