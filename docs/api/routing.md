---
pageClass: api-reference kicker-advanced
aside: false
title: "Virtual Models & Smart Routing"
description: Route requests automatically with auto, fast, and best virtual models, local complexity classification, cascade mode, and shadow routing judge.
---

# Virtual Models & Routing

When smart routing is enabled, three virtual model names become available. The proxy
classifies each request and routes it to a configured model. When the
[routing judge](#routing-judge) is enabled, an ambiguous first turn may also make one
short call to a judge model. The judge is off by default and starts in shadow mode.

| Virtual model | Intent                                       |
| ------------- | -------------------------------------------- |
| `fast`        | Cheapest capable model; strong cost pressure |
| `auto`        | Balanced (default bias)                      |
| `best`        | Quality first; cost secondary                |

Names are case-insensitive. `GET /v1/models` lists them with `"provider": "routing"`.

## Enabling

Two settings are required:

1. Enable smart routing under **Settings → Smart Routing** (`server_config.smart_routing`).
2. Mark at least one model with **`auto_eligible: true`** so it enters the candidate pool.

Configure the candidate pool with these model fields:

| Field                    | Effect                                                                                                                                                                                                                                                                                         |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `auto_eligible`          | Includes the model in the routing pool (default `false`)                                                                                                                                                                                                                                       |
| `quality_tier`           | Optional explicit lane override (`economy`, `balanced`, or `premium`). Unset (`null`, default) or unrecognized values infer a lane from benchmark overall scores, then price bands in the `auto_eligible` pool; explicit values also drive `fast`/`best` lane guards and escalation ranking    |
| `context_length`         | Excludes the model if estimated input + max output does not fit                                                                                                                                                                                                                                |
| `supports_images`        | Required for requests containing image content, including parts nested in a tool result                                                                                                                                                                                                        |
| `supports_audio_input`   | Required for requests containing audio content (`input_audio`, `audio`, `audio_url`), including parts nested in a tool result                                                                                                                                                                  |
| `supports_video_input`   | Required for requests containing video content (`input_video`, `input_video_reference`, `video_url`, `video`), including parts nested in a tool result                                                                                                                                         |
| `supports_tools`         | Optional tool-calling override; `false` excludes the model from requests carrying `tools` (`null` treats the model as tool-capable)                                                                                                                                                            |
| `routing_assignments`    | Restricts a model to specific modes (e.g. `["fast", "auto"]`); unset allows all modes                                                                                                                                                                                                          |
| `routing_effort_by_tier` | Optional per-tier `reasoning_effort` map (`simple`, `medium`, `complex` → `none`/`minimal`/`low`/`medium`/`high`/`xhigh`/`max`), injected when the client did not specify thinking/reasoning parameters; two or more distinct values also enable joint `(model, reasoning_effort)` competition |
| `routing_capabilities`   | Optional manual per-domain priors in `[0, 1]` (`coding`, `frontend_ui`, `graphics_3d`, `math_reasoning`, `factual_qa`, `creative_writing`, `translation`, `extraction_format`, `analysis_strategy`, `general`, `overall`), set under **Advanced routing overrides** in the model form's **Routing** tab; per-key values override auto-synced priors (legacy `writing_translation` keys expand into `creative_writing` and `translation`) |
| `routing_benchmark_slug` | Optional OpenRouter model id or canonical slug whose synced benchmark scores apply to this model (for example `deepseek/deepseek-v4.1-flash-1214`). When set, it replaces automatic matching exclusively; an unresolvable target yields no synced prior instead of falling back                                                                                          |
| Pricing                  | Predicted cost is a primary scoring signal                                                                                                                                                                                                                                                     |

If smart routing is enabled with no eligible models, requests to `auto`, `fast`, or
`best` fail with a configuration error.

## Request classification

Each request is classified by a fast local ensemble with no network calls:

- **Signal A (metadata)**: tool usage depth, message/turn counts, and tool complexity
  (single parameter-fill tool calls are treated as lightweight, unlike multi-step
  debugging loops). On requests without tools it votes only as a weak prior.
- **Signal B (structural)**: structural dimensions, Unicode script proportions, and
  character n-grams over the current user ask (or its terminal closed-form ask when
  reference text precedes a short selection question; context above 8,000 tokens is
  never stripped). Proper-noun factoid lookups and side-channel chores such as title
  or commit-message generation are damped.
- **Local semantic Signal C (Model2Vec folded linear head)**: a bundled static-vector
  linear classifier (`assets/semantic_head.bin`, pure Python, zero runtime ML
  dependencies, <0.1 ms on typical prompts) predicts tier, a continuous escalation
  probability, and a `task_type` (`coding`, `frontend_ui`, `graphics_3d`, `math_reasoning`,
  `factual_qa`, `creative_writing`, `translation`, `extraction_format`, `analysis_strategy`,
  `general`). Configure under
  `smart_routing.semantic_signal` (enabled by default; set `asset_path` to use a
  custom distilled asset). `min_confidence` gates the discrete tier vote while
  `task_type` and `escalation_prob` remain available, and `max_chars` bounds how
  much prompt text is tokenized. Segmentation keeps whole-word hits first, splits
  CamelCase/snake_case/kebab identifiers into direct vocabulary parts, and folds
  adjacent CJK bigrams only when the bigram exists in the vocabulary. Format v3
  stores the task-label list and OOV subword-piece fallback flag in the binary
  header while remaining backward-compatible with v1/v2 custom assets. Offline distillation in
  `routing/flywheel/distill_semantic.py` also accepts external pairwise win-rate
  files (`--pairwise-data` / `--pairwise-weight`) and Judge v4–v7 soft labels
  (`--judge-soft-labels` / `--judge-soft-weight`, blended with
  `--heuristic-weight`) using L2-regularized cross-entropy on soft targets, with
  eval-corpus decontamination applied to every external source.
- **Optional API embedding Signal C**: when `smart_routing.embedding_signal` is
  enabled, remote embedding votes run only on non-trivial requests that local signals
  leave uncertain, concurrently with any judge call.

Multi-turn non-tool conversations (5+ user turns or large accumulated context) and
high-substance reasoning asks can lift the tier even when Signal A is low. The result
is a continuous complexity score and a public tier: **SIMPLE** (below 0.33), **MEDIUM**
(below 0.67), or **COMPLEX**. Decisions record `task_type`, `escalation_prob`, and
`signal_votes` (`metadata`, `structural`, `semantic_local`, optional `embedding_api`)
alongside `routing_complexity`, `routing_confidence`, `routing_reasoning`,
`routing_cost_estimate`, `routing_savings`, `routing_tier`, and `resolved_model`.

Measured locally without the judge (`RoutingMode.AUTO`):

| Metric            | `open-source-103` before / after | `complex-situations-98` before / after |
| ----------------- | -------------------------------- | -------------------------------------- |
| Match rate        | 74.76% → **79.61%**              | 41.84% → **71.43%**                    |
| Under-tier share  | 14.56% → **7.77%**               | 38.78% → **16.33%**                    |
| `COMPLEX` recall  | 0% → **100%** (14/14)            | 0% → **61.8%** (21/34)                 |
| APGR (random = 0) | 0.590 → **0.904**                | 0.042 → **0.603**                      |

On long-input routing (`complex-situations-98`), local routing p95 latency
dropped from 11.7 ms to about 4.2 ms, and the semantic head itself runs in
0.015–0.03 ms median on typical prompts.

## Routing judge

Optional and off by default. A **routing judge** is a [System One](systemone.md)
decision model consulted when the built-in classifier is uncertain. When the judge
returns a verdict, that verdict sets the tier for the request.

Operational behavior:

- Consulted on human turns (first turn and multi-turn human follow-ups when
  `judge_followups` is enabled, the default; set `judge_followups: false` for first turn
  only). Tool-loop steps, assistant-trailing turns, and background requests
  (`background: true` on `/v1/responses`) are never judged. The judge sees the current
  user prompt, a configured number of earlier user turns, and capability flags, never
  assistant or tool output.
- Alongside tier and escalation probability, the judge records a parallel `task_type`
  classification (`coding`, `frontend_ui`, `graphics_3d`, `math_reasoning`, `factual_qa`,
  `creative_writing`, `translation`, `extraction_format`, `analysis_strategy`, `general`) in
  `routing.judge.task_type` at no extra token cost on
  System One. Applied (non-shadow) verdicts pass their `task_type` (unless it is
  `general` while local classification found a specific domain) and
  `escalation_probability` into model selection.
- By default, only `auto` and `best` consult the judge. `fast` is excluded to avoid
  extra latency and cost.
- A configurable gate controls which first turns call the judge: a confidence threshold,
  a half-open complexity band, and `not_low_anchor` (skip turns already placed at
  complexity `0.0`). All gate predicates are off by default so shadow mode can collect
  data before enabling live overrides.
- Optional consumption thresholds (`apply_min_confidence` and `apply_min_escalation`)
  control which verdicts are applied. When set, verdicts that clear neither threshold
  are logged in full while the built-in tier stands (`judge-held=` in routing reasoning).
  When both are unset (default), every non-abstaining verdict is applied.
- Capability floors (vision, structured output, final verification) and routine caps
  still apply after the judge sets the tier.
- Any failure (timeout, HTTP error, unparseable response, `ambiguous` verdict, or open
  circuit breaker) falls back to the built-in classifier.
- Shadow mode (the default when enabled) records what the judge would have chosen
  without changing the routed model. It also samples a small share of turns that did not
  trigger the gate.
- Each judged turn makes one upstream call billed as input tokens on the judge model.
  `deadline_s` defaults to `2.0s` and must cover the judge model's response time,
  including cold start for local models. Timeouts fall back to the built-in classifier
  and record the reason in `routing.judge.error`.
- Each judge call is logged as its own row under the `judge` log type, attributed to the
  triggering request and API key budget. It appears under the **Judge Calls** tab in
  **Logs** and does not increment client request counts. The triggering request stores
  the verdict under `routing.judge`.

Configure the judge under **Settings → Smart Routing → Routing Judge**
(`server_config.smart_routing.judge`). The picker lists models marked
**`supports_systemone`**.

## Optional API-backed embedding signal

Optional and off by default (`server_config.smart_routing.embedding_signal`). When
enabled with a `supports_embedding` model and a trained JSON probe
(`embedding_probe.json` in the routing assets directory), the router embeds the bounded
ask under a tight deadline (default `0.25s`), caches vectors in an in-memory LRU cache,
and scores them in pure Python as a third ensemble signal (`signal_votes.embedding_api`).
Any error, timeout, missing probe, or vector-dimension mismatch fails open to abstention.
Simple or already-confident requests skip the remote embedding call entirely.

## Training data export

Export routing feedback and judge shadow verdicts as JSONL via the admin API:

```http
GET /api/routing/export/dataset?format=feedback|judge_shadow|all
```

- `feedback`: explicit user feedback labels with the routed prompt and tier decision.
- `judge_shadow`: recorded judge verdicts with the built-in decision, verdict
  distribution, and user feedback when present.

Responses stream in ascending time order. Paginate large exports by passing `since` with
the newest timestamp seen and `limit` up to 50,000 rows per corpus.

## Model selection

Candidates must pass hard gates first: key/user allowlist, context length, image
capability, and budget. Remaining candidates are scored by:

- Predicted cost from the model's effective pricing.
- Model lanes: an explicit `quality_tier` wins. Otherwise an untagged model is ranked
  within the `auto_eligible` pool by its overall prior: a manual
  `routing_capabilities.overall` (or model metadata `quality_prior`) when present, else
  the synced benchmark overall prior (Artificial Analysis Intelligence Index when
  present, otherwise the calibrated fallback estimate). Models without a prior are
  imputed from their price rank among untagged peers, and when no model in the pool has
  an overall prior, lanes follow price bands (one untagged model `economy`; two
  `economy`/`premium`; three or more `economy`/`balanced`/`premium` thirds). An
  explicit `quality_tier` overrides the inferred lane and still drives `fast`/`best`
  lane guards, the cascade upgrade ladder (`served_qualities`), and escalation ranking.
- Quality alignment with the request's target lane. In `auto` mode,
  `smart_routing.capabilities.soft_lanes` (default `true`) keeps models from all lanes
  eligible and treats lane alignment as a soft scoring preference; disable it to
  restore hard lane filtering. `fast` and `best` keep hard lane guards. Per-mode quality
  weights (`fast` 0.35, `auto` 0.65, `best` 1.0; configurable) control the
  quality-vs-cost tradeoff. A relative quality gate excludes candidates below 50%
  (`fast`), 60% (`auto`), or 85% (`best`) of the best available quality.
- Marginal-gain prior in `auto` with soft lanes: short, context-free prompts (which
  often rely on model knowledge) give higher-lane models a prior lift, while long,
  self-contained prompts with code blocks or multi-line specs reduce that lift (a
  cheaper model can solve them directly). CJK character density is weighted when
  estimating length, and short multi-turn follow-ups are damped so ongoing chats do
  not escalate unnecessarily. Configure via `smart_routing.capabilities.marginal_gain_prior`
  (default `true`) and `marginal_gain_scale` (default `1.7`), or pass
  `marginal_gain_prior=False` on `route()` / `select_from_pool()`.
- Task-specialized quality priors: when `smart_routing.capabilities.enabled` is on
  (default), `routing_capabilities` blend with general quality priors using the
  classifier's soft `task_probs` distribution (or non-shadow judge
  `task_type_probabilities`), falling back to hard `task_type` lookup when no
  distribution is present. `smart_routing.capabilities.task_weight` (default `0.55`) sets
  the blend weight between task-specific and general priors. A coding-strong economy model
  can win `coding` turns over a pricier generalist while `math_reasoning` stays on a
  math-strong model, and mixed-domain prompts score smoothly across domains.
- Benchmark prior sync: `smart_routing.capabilities.auto_sync_benchmarks` (default
  `true`) runs a background job that fetches public benchmark scores from OpenRouter's
  `/api/v1/models` catalog (`benchmark_url`, default
  `https://openrouter.ai/api/v1/models`; refresh interval `benchmark_refresh_interval_s`,
  default `21600` s, range `60`–`604800`), fusing Artificial Analysis capability
  indices with logistic-calibrated Design Arena ELOs (coding, UI/web, data visualization,
  fullstack, and PDF/spreadsheet) onto the `intelligence_index` scale while excluding
  non-capability indices such as `openness_index`. When an enabled `openrouter` provider
  API key is configured and `benchmark_url` points to `openrouter.ai`, the sync also
  fetches OpenRouter's native `/api/v1/benchmarks?source=openrouter` evaluations
  (`gpqa_diamond`, `tau_bench`, `search`, `ifbench`) to enrich `math_reasoning`, agentic
  tool-loop coding, `factual_qa`, and `extraction_format`; errors on the optional native
  endpoint fail open. No Artificial Analysis API key is required, but the instance needs
  outbound HTTPS access to OpenRouter. Fetch or parse failures on the model catalog are
  non-fatal, keep the previous snapshot, and leave manual priors and price-based
  inference in effect. Set `routing_benchmark_slug` on a model when automatic name
  matching would select the wrong OpenRouter entry; a set target is matched exclusively
  and a missing target produces no synced prior rather than a silent fallback.
- Prior precedence: manual per-model `routing_capabilities` values and `quality_tier`
  override auto-synced benchmark priors, which take precedence over the built-in
  prompt-structure marginal-gain prior and price-based lane inference. Online
  task-bucket experience from implicit and explicit feedback blends into scoring once
  enough samples accumulate (the `quality_samples` gate described under historical
  performance).
- Joint model and reasoning-effort competition: when `smart_routing.capabilities.joint_effort`
  is on (default) and a model's `routing_effort_by_tier` declares two or more distinct
  effort levels, the selector competes `(model, reasoning_effort)` arms together after
  hard filtering. Each arm adds a bounded `effort_quality_lifts` bonus to quality prior
  and scales expected output-token cost by `effort_cost_multipliers` (input and cache
  pricing unchanged). `RoutingDecision.reasoning_effort` carries the winning arm's
  effort; injection precedence is explicit client thinking/reasoning parameter, then
  explicit parameter overrides, then the joint winner, then the tier-based
  `routing_effort_by_tier` fallback. Models with fewer than two configured efforts keep
  a single baseline arm.
- Historical performance: observed HTTP `reliability` (kept separate from output
  `quality_reward`), per-tier and per-task experience buckets, latency, and explicit
  user feedback. Ordinary HTTP completions update only `reliability`, latency, and
  cache affinity, never `reward_mean` or `quality_reward`. Quality priors shrink
  toward benchmark/capability priors using `quality_samples`, which counts only
  explicit feedback, implicit quality signals, and cascade outcomes; routine HTTP 200
  responses cannot wash out a quality penalty or override capability priors. The same
  `quality_samples` gate applies to tier and task buckets. Streaming requests read
  `ProviderStatsStore` TTFT (time to first token) while non-streaming requests read
  total latency, so long-output streams are not penalized by total wall time. Implicit
  negative feedback (rapid repeat retries, explicit correction follow-ups,
  consecutive tool verification failures) also updates model and bucket quality
  estimates; disable it with `smart_routing.implicit_feedback.enabled: false` or in
  **Settings → Smart Routing**.
- Conversation continuity: prefers the model used in earlier turns of the same
  conversation (30-minute window). A process-local bounded LRU cache keeps continuity
  working without Redis; with Redis enabled, continuity persists to Redis via
  non-blocking background writes. When the incumbent model has observed prompt-cache
  affinity and meets the current turn's capability floor, it stays in the candidate
  pool across tier downgrades so cache-discounted pricing can compete directly against
  switching. Under `smart_routing.cache_stickiness` (`enabled: true` by default), the
  incumbent bonus scales with conversation context tokens as
  `base_stickiness + span_stickiness * (1 - exp(-tokens / scale_tokens))` capped at
  `max_stickiness` (defaults `0.06` + `0.14`, scale `24,000` tokens, cap `0.20`; set
  `enabled: false` for the flat `0.06` bonus). Switching away from a warm cached model
  to a model with published cache-read pricing also prices a cache-write premium
  (`cache_write_premium_ratio`, default `1.25`, bounded to `[1.0, 2.0]`). Above
  `ratchet_min_tokens` (`32,000` tokens by default; `ratchet_enabled: false` or
  `ratchet_min_tokens: 0` disables it) and only when the incumbent has observed cache
  hits (`cache_affinity` with transport samples), an upward-only ratchet keeps models
  in the incumbent's served-quality lane or higher even when the latest turn looks
  simple. The ratchet draws from the hard-feasible pool, never overrides allowlists
  or `max_cost` budget (if the ratcheted pool exceeds budget it falls back and records
  `cache-ratchet-skipped=budget(...)`), and never makes routing infeasible.
- New or under-sampled models receive occasional traffic so the router can measure their
  performance; this is disabled during tool/agent steps.

If no model qualifies, the request fails with a structured 4xx error:

- `400 no_available_models`: no image-capable or context-feasible model.
- `403 allowlist_exhausted`: no model permitted by the key's allowlist.
- `400 routing_constraints_unmet`: other routing constraints could not be met.
- `429 budget_exceeded` (`insufficient_quota`): exceeds the configured `max_cost` cap.

With **Graceful Degradation** (`smart_routing.graceful_degradation`) enabled, two
preferences relax instead of failing the request (recorded as `degraded=...` in routing
reasoning): a `routing_assignments` filter that empties the pool is ignored, and if no
model fits input plus output, a model that fits input tokens alone is used. Image
capability, allowlists, and budget caps are never relaxed.

## Deterministic cascade

Optional execution-time safety net configured under `smart_routing.cascade` (and in
**Settings → Smart Routing**). It is disabled by default (`cascade.enabled: false`),
because each escalation re-serves the turn and bills a second upstream call. When an
`auto` or `fast` request returns an empty answer (no text and no tool calls), malformed
JSON tool-call arguments, or a response that violates the requested JSON Schema, the
proxy automatically re-serves the request once on a stronger served-quality model
(`max_escalations`, default 1). Eligibility uses the current model's served-quality
lane when pool lane metadata is available: a model in an ECONOMY or BALANCED lane can
escalate even when `decision.tier` is COMPLEX. Without lane metadata, or for a PREMIUM
lane, the decision tier must not exceed `max_initial_tier` (default `MEDIUM`). Cascade
events are recorded in the routing decision's
`guardrail_notes` (`cascade=...`). Allowlist constraints are never relaxed. For
streaming requests, cascade checks run only inside the existing prefetch window
(`cascade.streaming`) before any token reaches the client. When no higher-quality
eligible model is available (for example under an allowlist or after reaching
`max_escalations`), a streaming response that has already started passes through
unchanged rather than returning a spurious 502. After an escalation, session model
continuity (process cache and Redis) and the implicit-feedback conversation tracker
point to the model that served the final answer, and the failed model's quality
penalty is recorded through the experience store's quality channel. Unlike a
judge-based scorer, deterministic cascade never makes a separate scoring API call.

Additional zero-call triggers on `RoutingCascadeConfig`:

- Truncation (`on_truncation`, default `true`): `finish_reason` `length`/`max_tokens`
  escalates for structured outputs and incomplete tool-call arguments. Plain text cut
  off at the token limit also escalates when the ending looks unfinished, such as an
  unclosed code fence, unclosed `$` math, unbalanced brackets, or a mid-token ending.
  Setting `escalate_on_plain_text_length` to `true` forces escalation for every
  plain-text length truncation.
- Repetition (`on_repetition`, default `true`): once output exceeds
  `min_repetition_tokens` (120 words), an n-gram distinct ratio below
  `repetition_distinct_ratio` (`0.55`) or a block repeated `repetition_loop_count` times
  (8) triggers `repetition_loop`.
- Template refusals (`on_refusal`, off by default): short boilerplate refusal responses
  can escalate when enabled.
- Logprob confidence (`max_mean_nll`, unset by default): when set, responses or
  prefetched chunks that already carry logprobs escalate when their token count reaches
  `min_logprob_tokens` (16) and mean negative log-likelihood exceeds `max_mean_nll`.
  Cascade never asks the upstream for logprobs.
- Expected-cost direct strong (`expected_cost_gate`, default `false`): opt-in gate
  that compares `C_strong` with `C_weak + p_fail * C_strong` using
  `decision.escalation_prob` as `p_fail` before the first attempt in eligible cascade
  requests. Enable it only after calibrating `escalation_prob` for your pool; it serves
  directly on the stronger model when `C_weak + p_fail * C_strong - C_strong` exceeds
  `expected_cost_min_savings` (ties prefer weak-first). `expected_cost_min_savings`
  defaults to `0.0`.
- Split Conformal risk budget (`conformal_alpha`, unset by default): supply calibration
  nonconformity scores (`p_under` values) in `conformal_calibration_scores`. Truncation,
  repetition and low-confidence triggers then fire only when `escalation_prob` reaches
  the split-conformal threshold `ceil((n+1)(1-alpha))/n`, bounding false-trigger risk
  on exchangeable traffic at `alpha`. If the calibration set is too small for the
  requested `alpha` (rank `k > n`), the threshold is `+inf` and these risk triggers do
  not fire (a missing `escalation_prob` also blocks risk triggers); deterministic
  defects (empty output, malformed tool JSON, schema failure) are not gated by
  conformal.

## Feedback

Rate a smart-routed decision via `POST /api/me/feedback` or from the log detail view:

| Signal   | Meaning                   |
| -------- | ------------------------- |
| `ok`     | Right model               |
| `weak`   | Too weak for this request |
| `strong` | Stronger than necessary   |

Feedback applies only to smart-routed requests: `422` if the request was not routed,
`409` if feedback was already recorded (one rating per request), and `404` for
non-admins rating a request that is not their own.

## Offline cost-quality and off-policy evaluation

Classification match rate and APGR do not measure billed cost on a real model pool.
The offline evaluation CLI provides two additional modes (stdlib-only, no upstream
calls):

```bash
# End-to-end Realized Cost-Quality Pareto over a real router on simulated model outcomes
uv run python -m llm_proxy.routing.eval pareto --demo --output pareto.json
uv run python -m llm_proxy.routing.eval pareto --pool pool.json --cases cases.jsonl \
  --output pareto.json --mode auto --cascade

# Counterfactual policy value from bandit logs (chosen arm only)
uv run python -m llm_proxy.routing.eval offpolicy --demo --output offpolicy.json
uv run python -m llm_proxy.routing.eval offpolicy --logs logs.jsonl --target large
```

- `pareto` runs `route()` against each case's per-model measured quality (`quality`)
  and simulated defect flag (`fails_check`), billing input, output, cached-read or
  cache-write tokens per model. With `--cascade`, defective responses bill the
  initial weak attempt plus an escalation chosen by `plan_target_model`; sessions
  sharing `session_id` get a cache-read discount only when they stay on the session's
  previous final model. It compares the router (`routing:auto`, with and without
  cascade), every single fixed model, a two-model `escalation_prob` threshold sweep,
  and a max-quality-at-minimum-cost `oracle` envelope. The report marks non-dominated
  `(mean_cost, mean_quality)` points and includes `pareto_frontier`,
  `quality_at_cost_budget`, and `cost_at_quality_target` helpers. See
  `src/llm_proxy/routing/eval/README.md` for JSON/JSONL schemas.
- `offpolicy` estimates a target policy's reward from logs that only contain the
  chosen arm, its logging `propensity`, observed `reward`, and per-arm
  `predicted_rewards` baselines. It reports IPS (with optional `--weight-clip` on
  importance weights), self-normalized IPS (SNIPS), doubly robust (DR), direct
  method (DM), and the raw logging mean. Propensities must be in `(0, 1]`; IPS
  corrects the selection bias of a logging policy that rarely tries the better arm.

## Diagnostics

Enable **Routing Diagnostics** in **Settings → Smart Routing** to include
candidate scorecards, signal details, weights used, and guardrail notes in request logs.
Every smart-routed request includes the `routing` block, and `routing.judge` (gate,
shadow flag, verdict, distribution, latency, input tokens, cost, error) is always
recorded when the judge runs, even with diagnostics off. See
[Judge Calls](../admin/observability.md).

## Operational notes

- Virtual models are **chat-only**: embeddings, images, and audio endpoints reject them.
- Allowlists are checked against the resolved concrete model, so a key restricted to
  specific models can still use `auto` within its allowlist.
- Optional privacy-constrained routing (`smart_routing.privacy`, `enabled: false` by
  default, also toggleable in **Settings → Smart Routing**) scans user-turn text
  (bounded by `max_scan_chars`, default 20,000) for `email`, `phone` (CN mobile and
  `+` international), `cn_id_card` (valid calendar birth date), `api_key` (known
  prefixes, PEM private-key headers, high-entropy Bearer tokens), `private_ip`
  (RFC1918 and IPv6 ULA), and Luhn-valid `credit_card`, plus up to 32
  `custom_patterns` regexes (each <= 200 chars, compiled and validated at config
  load). Rule IDs are logged (`privacy=restricted(...)`) but matched text is never
  returned or logged. On a match, routing intersects `private_providers` (default
  `ollama`, `vllm`, `sglang`) plus `private_models` with any API-key allowlist before
  judge or remote-embedding calls. If nothing compliant remains, the request fails
  closed with `403 allowlist_exhausted` (rule IDs only in the message), even when
  `graceful_degradation` is enabled. Restricted decisions also carry
  `constraints.allowed_models` and a `model-subset` guardrail, so cascade escalation
  never sends the request outside that subset (cascade refuses allowlist-restricted
  turns). Individual detectors can be toggled with `detect_email`, `detect_phone`,
  `detect_cn_id_card`, `detect_api_key`, `detect_private_ip`, `detect_credit_card`,
  and `scan_all_user_turns` controls whether only the latest or all user turns are
  scanned. Regex rules are heuristics, not a formal data-loss-prevention guarantee.
- Sticky-provider state requires Redis, but conversation-level model continuity
  (`previous_model`) works with or without Redis via a process-local 30-minute LRU
  cache. `ModelExperienceStore` batches dirty EWMA updates to the database every
  5 seconds and on shutdown instead of committing once per request.
