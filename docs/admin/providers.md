---
description: "Add and test OpenAI, Anthropic, Gemini, DeepSeek, Ollama, vLLM, OpenRouter, and OpenAI-compatible upstream providers with live database reload."
---

# Providers

A provider is one upstream endpoint plus its credentials. Providers are independent
of the model names clients see, so you can add several providers serving the same
model and let fallback and priority decide who answers.

![Providers screen](../screenshots/providers.png)

## Adding a provider

**Providers → Add Provider**. Fields:

| Field | Notes |
| --- | --- |
| **Name** | Unique identifier referenced by model mappings (for example `openai-prod`) |
| **Type** | One of the built-in provider types (table below) |
| **API keys** | One or more upstream keys, each with an optional label, weight and enabled flag. Required for most types; `ollama`, `vllm`, and `sglang` need none |
| **Base URL** | Pre-filled per type. **Required** for `openai-compatible`. Trailing slashes are trimmed |
| **Icon URL** | Optional logo shown next to the provider in the console. Must be a public `http:` or `https:` URL; private and loopback addresses are rejected |
| **Gemini Interactions** | `gemini` type only: use Google's Interactions API instead of `generateContent`. The provider list shows an **Interactions** badge |
| **Gemini model family overrides** | `gemini` type only (set via API `metadata.model_family_overrides`): maps an exact model ID to a Gemini family version (for example `{"gemini-flash-latest": "4.0"}`) for `generateContent`. Use this when a model ID has no `gemini-X.Y` segment (Google aliases or aggregator nicknames). Without it, the proxy emits `thinkingLevel` for thinking and falls back to legacy-safe shapes for schemas, signatures, and sampling parameters. Values must be versions such as `"4.0"` or `"3.8"`. No-op on the Interactions API |
| **Custom headers** | Extra headers sent upstream (for example tenant or organization headers). These override any other source for the same header name |
| **App Attribution** | `openrouter` type only: application URL (`HTTP-Referer`), name, marketplace categories, and ranking visibility. Unset values credit the LLM Proxy project |
| **Endpoint base URLs** | Per-endpoint overrides; the URL is used as-is without appending the endpoint path |
| **Native web search** | Enable when the upstream provides its own web-search tool so the proxy passes `web_search` tools through instead of intercepting them |

Provider API keys are masked in the console; the edit dialog shows each key's
masked value and can reveal or rotate it. To read one key back, call the audited
`POST /api/config/providers/{name}/keys/{key_id}/reveal` endpoint; the legacy
`POST /api/config/providers/{name}/api-key/reveal` returns the first key. Keys are
encrypted at rest using `ENCRYPTION_KEY`; rotating that environment variable makes
stored keys undecryptable.

## Multiple keys per provider

A provider can hold several upstream keys, configured in the provider dialog or
through `api_keys` on the provider create/update API. Each entry has an optional
**label** (used in logs and the console), the key value, a **weight** (default `1`,
`0` means last-resort only), and an **enabled** switch. Disabled keys are never
selected. The legacy single `api_key` field is still accepted; send either
`api_key` or `api_keys` in one request, not both. Updating sends the full desired
key list: entries with an `id` keep their stored secret unless a new value is
supplied, omitted ids are deleted, and entries without an id require a secret.
Labels are display-only and need not be unique.

Keys only split the traffic of the provider mapping they belong to. Mapping
`priority`, mapping `weight` and the cross-provider fallback order are unchanged.
Within a provider:

- **Conversation affinity.** When the request has a conversation key (the same
  session affinity key used by the `session_sticky` strategy), keys are ordered by
  weighted rendezvous hashing. The conversation keeps one key while it is healthy
  and weights split traffic across conversations. This needs no Redis round trip.
- **Round-robin.** Requests without a conversation key rotate the head key with a
  process-local smooth weighted round-robin counter, so the split follows the key
  weights over time.
- **Key-level failures.** `401`/`403` cool the key for 900 seconds, `402` for 300
  seconds, and `429` for the upstream `Retry-After` (capped at 1800 seconds) or 60
  seconds by default; default durations carry ±10% jitter. A cooled key is skipped
  and the request retries another key of the same provider before using provider
  fallback. These key attempts do not consume `max_fallback_attempts` and do not
  add to `fallback_count`; they are recorded as `key_attempts` in log metadata.
- **Provider and request failures.** Network errors, timeouts, `5xx` responses and
  stream failures fall back to the next provider mapping without cooling keys.
  Request errors such as `400` or `422` do not rotate keys. A stream never changes
  key after the first byte reaches the client.
- **State is process-local.** Cooldowns and round-robin counters live in each
  worker and reset on restart. A config reload keeps cooldowns for unchanged keys
  and prunes deleted ones; replacing a key's secret clears that key's cooldown.
  Provider details show the current worker's cooldown state, and
  `POST /api/config/providers/{name}/keys/{key_id}/reset` clears one key's
  cooldown.

Request logs and usage rows record `provider_key_id` and `provider_key_label` for
the key that served the request; plaintext keys are never logged. Batches bind the
key selected at submission and reuse it for polling and results. Internal calls
(judge, System One, token counting) and model discovery follow the same key ring
and cooldown rules. `openai-chatgpt` OAuth providers do not use API keys. Web
search uses its own separate credentials and is not part of the provider key ring.

## Provider types

| Type | Upstream wire protocol | Default base URL |
| --- | --- | --- |
| `openai` | Chat Completions + Responses | `https://api.openai.com/v1` |
| `openai-chatgpt` | OpenAI Responses (OAuth, ChatGPT plan) | `https://api.openai.com/v1` |
| `anthropic` | Anthropic Messages (`x-api-key`, `anthropic-version: 2023-06-01`) | `https://api.anthropic.com` |
| `openai-compatible` | Chat Completions (generic; **base URL required**) | — |
| `gemini` | Google `generateContent` (`x-goog-api-key`) | `https://generativelanguage.googleapis.com/v1beta` |
| `ollama` | Native Ollama (`/api/chat`, `/api/tags`) + OpenAI-compatible speech (`/v1/audio/speech`) | `http://localhost:11434` |
| `ollama-cloud` | Native Ollama (`/api/chat`, `/api/tags`) + OpenAI-compatible speech (`/v1/audio/speech`), direct cloud API (API key required) | `https://ollama.com` |
| `vllm` | Chat Completions | `http://localhost:8000/v1` |
| `sglang` | Chat Completions | `http://localhost:30000/v1` |
| `deepseek` | Chat Completions + native Anthropic/Responses | `https://api.deepseek.com/v1` |
| `xai` | Chat Completions + native Responses | `https://api.x.ai/v1` |
| `zai` | Chat Completions (GLM layout) | `https://api.z.ai/api/paas/v4` |
| `zai-coding` | Chat Completions + native Anthropic/Responses | `https://api.z.ai/api/coding/paas/v4` |
| `zhipu` | Chat Completions + native Anthropic | `https://open.bigmodel.cn/api/paas/v4` |
| `zhipu-coding` | Chat Completions + native Anthropic/Responses | `https://open.bigmodel.cn/api/coding/paas/v4` |
| `moonshot` | Chat Completions + native Anthropic | `https://api.moonshot.ai/v1` |
| `kimi-code` | Chat Completions + native Anthropic | `https://api.kimi.com/coding/v1` |
| `minimax` | Chat Completions + native Anthropic/Responses | `https://api.minimax.io/v1` |
| `qwen` | Chat Completions + native Anthropic/Responses | `https://dashscope.aliyuncs.com/compatible-mode/v1` |
| `qwen-intl` | Same as `qwen` (international keys are region-bound) | `https://dashscope-intl.aliyuncs.com/compatible-mode/v1` |
| `openrouter` | Chat Completions + native Responses | `https://openrouter.ai/api/v1` |
| `chutes` | Chat Completions | `https://llm.chutes.ai/v1` |
| `mistral` | Chat Completions | `https://api.mistral.ai/v1` |
| `cohere` | Native Cohere v2 (`/v2/chat`, `/v2/embed`, `/v2/rerank`, `/v2/audio/transcriptions`) | `https://api.cohere.com` |
| `nanogpt` | Chat Completions | `https://api.nano-gpt.com/api/v1` |
| `opencode-zen` | Per-model dialect: Chat Completions / Anthropic / Responses / Google / System One (see below) | `https://opencode.ai/inference` |
| `opencode-go` | Same gateway, subscription lane (own model catalog) | `https://opencode.ai/inference/go` |
| `command-code` | Per-model dialect: Chat Completions / Anthropic / Responses / System One (see below) | `https://api.commandcode.ai/provider/v1` |
| `open-design` | Chat Completions + native Anthropic/Responses | `https://amr-link.open-design.ai/v1` |

**Native protocol** means the proxy forwards a request verbatim to that upstream
when the client speaks the same protocol (Anthropic clients hitting a native-Anthropic
provider, Responses clients hitting a native-Responses provider), preserving fields
the translation layer would otherwise normalize. `vllm` and `sglang` opt in per
provider via provider metadata `native_passthrough: true`.

### Reasoning admission

A vendor's own endpoints are the ones its provider type describes, so the proxy
keys the rules for replaying thinking signatures, encrypted reasoning blobs and
thought signatures on the provider type: real Anthropic validates its signatures,
DeepSeek/Kimi's Anthropic-compatible endpoints require the block and ignore the
value, and DeepSeek's `/responses` reads plaintext only. A credential minted
elsewhere is dropped instead of being replayed (see
[Reasoning](../api/tools.md#reasoning)).

If you point a provider type at a different implementation (an `anthropic`
provider against a third-party Anthropic-compatible endpoint, for example), say
which rule applies in provider metadata:

```json
{ "reasoning_admission": "tolerant" }
```

- `tolerant`: keep the thinking block on a tool turn, strip a signature the
  endpoint did not mint. Use it for an Anthropic-compatible endpoint that does not
  validate signatures.
- `strict`: replay a thinking block only with a signature that endpoint minted,
  drop the block otherwise. Use it for an endpoint that validates them under a
  provider type that defaults to tolerant.

Cost reporting: `openrouter` and `nanogpt` return their own cost figures, which the
proxy records instead of computing them from token prices.

### OpenAI (ChatGPT OAuth) (`openai-chatgpt`)

Use `openai-chatgpt` to authenticate via OpenAI's **Sign in with ChatGPT** OAuth
2.0 / OIDC flow (`chatgpt.tokens.use.direct`) and consume an eligible ChatGPT
subscription (Plus, Pro, or Business) instead of a platform API key.

- Dynamic client registration: by default, the first sign-in runs OpenAI's dynamic
  registration flow and stores the issued `client_id` per provider for future
  refreshes and re-authorizations. You can optionally supply a static `client_id`
  (and `client_secret`) under **OAuth options**.
- Localhost vs remote callback: when accessing the console from `localhost` or
  `127.0.0.1`, the popup completes sign-in automatically. On remote servers, use a
  loopback redirect URI such as `http://127.0.0.1:1455/auth/callback` and paste the
  final redirected URL into the **Callback URL** field in the provider dialog.
- Direct plan-usage requirements: upstream requests target `POST /v1/responses` with
  `stream: true` and `store: false`. Non-streaming client requests aggregate the
  upstream stream back into a JSON response.
- Responses compatibility repair: the proxy removes fields this route rejects,
  including `max_output_tokens`, `temperature`, `top_p`, `metadata`,
  `previous_response_id`, and `conversation`. Output length and sampling therefore
  follow upstream defaults. It also promotes `system` input messages to `developer`,
  converts or removes unsupported Responses items and tools, and removes tool choices
  that reference tools dropped by this repair.
- Token lifecycle: access tokens (~1 hour) and rotated refresh tokens (~30 days) are
  encrypted at rest and refreshed automatically before expiry or on a `401` response.
- Model listing: fetching models queries `GET /v1/models` with the OAuth access
  token and returns the models visible to the signed-in account.

### Quota and balance on the Providers and Usage pages

Provider types that expose quota or balance upstream (`command-code`, `kimi-code`,
`opencode-go`, `openai-chatgpt`, `deepseek`, `openrouter`, and `ollama-cloud`) are shown in two
places for admins:

- **Providers** (`/config/providers`) shows the full **Plans & quota** section above
the provider list, with per-window progress bars, balances, estimated spend and
per-card details. It only queries providers that expose quota or balance, and
upstream windows follow their own reset schedules rather than any dashboard date
filter. Each window shows its remaining percentage above the progress bar and
places the reset countdown (or reset cadence) below it next to the projected
exhaustion time once enough usage data exists, with per-model allowance estimates
behind a toggle and usage estimates pinned in a shared footer band on each card.
Account balances appear once ahead of windows, and a key limit reported both as
a window and as a balance is shown only once. The **Refresh** button bypasses the 60-second
cache for every listed provider at once; the chevron button collapses or expands
the section.
- **Usage** (`/`) shows a compact **Plans & quota** summary strip below the provider
corridor row so quota health stays visible without pushing the usage charts off
the first screen. Each provider appears as a short chip with its remaining window
percentage or balance (or a plain unavailable label when upstream rejects the
credential). Clicking a chip or **Details** opens the full panel on **Providers**.
The summary strip is hidden when none of the configured providers support quota.

| Provider type | Upstream source | What the console shows |
| --- | --- | --- |
| `opencode-go` | `GET <base>/v1/usage` (for example `https://opencode.ai/inference/go/v1/usage`) with the provider API key | `rolling` (5h), `weekly`, and `monthly` usage windows with percent used and reset time. Returns a "no subscription" state on HTTP `403`. |
| `command-code` | `GET /alpha/billing/credits` and `GET /alpha/billing/subscriptions` on `api.commandcode.ai` | Monthly and extra credits, plan name, and 5-hour / weekly spend windows. If the subscription endpoint fails or is slow, credits and windows still render. |
| `kimi-code` | `GET <base>/usages` (default `https://api.kimi.com/coding/v1/usages`) with the provider API key | 5-hour and weekly or monthly subscription windows (depending on the plan). Ratio payloads (`usages.limit_5h`, `limit_7d`, `limit_month_total`) determine the rows; legacy counted payloads (`usage` plus `limits[]`) are supported as a fallback. The `limit_month_code` share, the non-window `totalQuota` counter, and the pay-as-you-go booster wallet are not displayed. |
| `deepseek` | `GET /user/balance` (derived from `base_url` without a trailing `/v1`) | Remaining balance per currency (`CNY`, `USD`), granted vs. topped-up split, and whether the balance is sufficient for API calls. |
| `openrouter` | `GET /api/v1/credits` and `GET /api/v1/key` | Account credits (`total_credits - total_usage`) when the key is allowed to read them, plus the per-key credit limit and remaining spend cap. Standard inference keys often get `403` on `/credits`; the console then labels account balance as unavailable and shows key-limit figures only when a per-key limit or budget is set. Use a management key or org-admin key for account totals. |
| `openai-chatgpt` | `GET /backend-api/wham/usage` (via Codex companion bearer after matching the registration in `/chatpass/apps`) | Plan windows via an optional Codex companion login, or a link to ChatGPT Settings → Usage. Reset times fall back to `reset_after_seconds` when `reset_at` is omitted, and credit balances are shown in OpenAI credit points (`credits`, not dollars). |
| `ollama-cloud` | `GET /api/balance` | New plans show monthly credits (`balance_usd` remaining within `allowance_usd`, reset at the period end) plus purchased credits. Legacy plans show session and weekly remaining-percent windows plus purchased credits. |

::: warning OpenAI (Sign in with ChatGPT) quota
OpenAI does not let Sign in with ChatGPT (`chatgpt.tokens.use.direct`) tokens read
remaining plan quota. Requests with that token to `chatgpt.com/backend-api/wham/usage`
return `401`, and `/v1/responses` responses do not carry plan-limit headers.
OpenAI enforces this restriction on Sign in with ChatGPT tokens.
:::

Without extra setup, the console explains this limitation and links directly to
[ChatGPT Settings → Usage](https://chatgpt.com/settings/usage).

To show shared ChatGPT plan windows (5-hour and weekly, plus credits when present)
inside the console, you can optionally link a **Codex login for quota reading** in
that provider's card in **Plans & quota** on the **Providers** page:

1. Click **Link Codex login** and sign in to **the same ChatGPT account and
   workspace** used for the provider's ChatGPT sign-in.
2. After authorization, the browser redirects to `http://localhost:1455/auth/callback`.
   The page may fail to load; copy the full URL from the browser's address bar.
3. Paste the URL into the callback field and click **Link**.

How the proxy keeps the numbers honest:

- The Codex companion token is used only for read-only `GET` calls to
  `chatgpt.com/backend-api/wham/usage/chatpass/apps` and `/wham/usage`. Inference
  continues to use your Sign in with ChatGPT token on `api.openai.com`, and that
  token is never sent to `chatgpt.com`.
- Before reporting numbers, the proxy checks `/chatpass/apps` for exactly one
  registration matching this provider's issued `client_id`. If there is no match,
  more than one (for example, you linked a Codex login from a different ChatGPT
  account), or a paginated app list prevents full verification, the console
  refuses to show another account's quota and explains why (expand **Details** for
  the upstream reason). HTTP `401` or `403` from the usage endpoints triggers one
  forced token refresh and retry first.
- The Codex companion tokens are encrypted at rest and refreshed automatically.
  Clicking **Unlink** deletes them. App-specific limits configured per client in
  ChatGPT settings are separate from shared plan windows and can still only be
  edited in ChatGPT settings.

### Usage-derived quota estimates

Provider plans that expose only percentages (for example Ollama Cloud legacy
session/weekly limits or ChatGPT plan windows) do not report a dollar allowance.
The proxy values the usage it already records in `usage_records` at configured
API model prices and attaches an `estimate` to every quota response:

- Recorded equivalent API cost, requests and tokens for the last 24 hours, 7 days
  and 30 days, plus the 7-day (or 24-hour) burn rate and a projected 30-day cost.
- A per-model allowance model for percentage windows. Subscription plans can
  consume quota at different rates per model, so one window can be worth different
  API-equivalent dollars: for example $1000 on model A and $1500 on model B. Each
  fresh quota read stores the window percentage and the per-model usage recorded
  since the previous read in `provider_quota_observations`. The proxy fits each
  model's quota-per-dollar weight from observed percentage changes with a
  non-negative ridge regression against the API-price prior, then exposes a
  `models` entry per model with its full-window equivalent allowance, remaining
  equivalent value, weight and whether the weight came from calibration.
- Window-level implied allowance and remaining value at the current model mix,
  weighted quota-percent burn, and projected exhaustion time compared with the
  window reset time. Projections use the model-weighted percentage burn rather
  than raw API dollars, because switching models changes how fast a percent is
  consumed.
- For explicit USD balances with a matching window limit, depletion is projected
  from the calibrated credit burn; otherwise it falls back to the recent API-cost
  burn rate and the matching window reset time when known.

Estimates appear on each provider's card in **Plans & quota** on the Providers page
even when the provider reports no numeric quota at all. The dollar figures for a window (remaining value
and full-window equivalent) are shown next to the window's equivalent readout
with their derivation in a tooltip rather than technical badges. Until observations identify different
per-model weights,
windows use a low-confidence blended prior (`basis` is `blended_mix` rather than
`model_calibrated`, and `calibration_pairs` reports how many intervals were used).
They depend on configured model pricing: usage rows without a resolvable price are
counted in `unpriced_requests` and contribute token totals but no dollar value.

Admin endpoints (all require the admin role):

- `GET /api/config/providers/{name}/quota` (add `?force=true` to bypass the cache)
- `POST /api/config/providers/{name}/quota/refresh`
- `GET` / `POST` `/api/config/providers/{name}/quota/companion/status` / `start` / `complete`, and `DELETE .../quota/companion` for the OpenAI Codex companion login.

### OpenCode (`opencode-zen` / `opencode-go`)

Use the dedicated `opencode-zen` or `opencode-go` provider types for this gateway.
A generic `openai-compatible` provider pointed at `opencode.ai` does not send the
gateway's identity and session headers.

The OpenCode gateway fronts model families whose upstreams speak different wire
protocols. The dialect is per-model data from the models.dev catalog (cached for
6 hours) — the catalog's own `provider.npm` marker, never a guess from the model
name. The proxy resolves it before it decides how to translate a request, so a
Chat Completions client asking for a Responses-native model is translated onto
the Responses wire instead of riding the gateway's Chat Completions bridge.
Claude models use Anthropic Messages, GPT/Grok/Muse use OpenAI Responses, Gemini
uses `generateContent`, Jev uses System One (`/v1/systemone` only; chat requests
for Jev models are rejected), and everything else uses Chat Completions — the
one dialect every lane serves for every model, and therefore the fallback when
the catalog has no entry for a model.

- Lanes: `opencode-zen` is the Console pay-as-you-go lane
  (`https://opencode.ai/inference`), and `opencode-go` is the subscription lane
  (`https://opencode.ai/inference/go`). The two lanes serve different model catalogs.
  Each lane root hangs each dialect off its own path segment (`/openai/v1`,
  `/anthropic/v1`, `/google/v1beta`, `/systemone/v1`, with models at
  `<root>/v1/models`). Legacy flat roots (`https://opencode.ai/zen/v1`,
  `https://opencode.ai/zen/go/v1`) and the older Console root
  (`https://opencode.ai/inference/v1`) remain selectable via **Base URL**.
- Headers: `Authorization: Bearer` is sent everywhere, plus the dialect's auth header
  where required (`x-api-key` for Anthropic, `x-goog-api-key` for Google). Identity
  headers (`x-opencode-client`, `x-opencode-project`, conversation-scoped
  `x-opencode-session`, and per-request `x-opencode-request`) are sent by default.
  The Zen lane keeps `User-Agent: opencode/...` for free-tier eligibility; the Go
  lane sends `User-Agent: llm-proxy/<version>`. Any of these can be overridden via
  **Custom headers**, including with an empty value.
- Session affinity: `x-opencode-session` identifies a conversation so OpenCode can
  pin it to one backend and reuse its prompt cache. The proxy derives it from the
  client's session header (`x-opencode-session`, `x-claude-code-session-id`, Codex
  `session_id` / `thread-id`, `x-session-affinity`, `x-deepseek-harness-session-id`,
  `agent-session-id`, or `x-amp-thread-id`), then body-level `session_id` /
  `conversation_id` / `thread_id`, then Anthropic `metadata.user_id` or
  `prompt_cache_key`, then a deterministic fingerprint of the first user message
  (with Copilot-style `<environment_info>` / `<context>` blocks stripped). Set
  `x-opencode-session` in **Custom headers** to pin a fixed ID and disable
  per-conversation affinity.
- Self-healing: if the gateway rejects a model with a model-related 400 or 404, the
  proxy retries on the remaining dialects (Chat Completions first) for that
  request. Nothing is remembered: the catalog stays the only source of truth, so
  a corrected catalog entry takes effect on the next request.
- Model list: `/v1/models` returns bare IDs; display names, context windows, and
  pricing come from the models.dev catalog. Set provider metadata
  `opencode_catalog_url` to a mirror URL to pin the catalog, or to an empty value to
  disable it.

### Command Code (`command-code`)

Use `command-code` for Command Code's Provider API
(`https://api.commandcode.ai/provider/v1`). One root serves Chat Completions
(`/chat/completions`), OpenAI Responses (`/responses`), Anthropic Messages
(`/messages`), System One (`/systemone`) and `/models`. API access is a paid-plan
feature: the Go plan is CLI-only, while GOAT, Pro and Max include the Provider API.

Each `/models` entry carries `supported_endpoints`, which the proxy caches for 6
hours and uses as the per-model wire authority: Claude models answer `/messages`
only, GLM-5.3 Flash answers Chat and Messages, and most open and GPT models
answer Chat and Responses. The client protocol picks among the supported wires
(an Anthropic client rides Messages when the model speaks it, an OpenResponses
client Responses, an OpenAI Chat client Chat); when the client's protocol is not
served, the request is translated onto the most universal supported wire. A
model-related 400 or 404 rejection retries the remaining supported dialects for
that request only, without remembering anything. `typesafe/jev` models live on
System One: send them to `/v1/systemone` or `/v1/decisions`, and chat requests
for them are rejected with a pointer.

Chat, Responses and Messages require a conversation-scoped
`CommandCode-Session-Id` header. The proxy resolves it from the client's session
header (`commandcode-session-id`, `x-claude-code-session-id`, Codex `session_id` /
`thread-id`, `x-session-affinity`, `agent-session-id`, `x-session-id`), then
request metadata (`session_id`, `conversation_id`, `thread_id`, Anthropic
`metadata.user_id`, `prompt_cache_key`), then a deterministic fingerprint of the
first user message. Pin a fixed ID through **Custom headers** to disable
per-conversation affinity. An empty value, one longer than 256 characters,
a non-ASCII value, or the literal `null` / `undefined` is ignored and replaced by
a derived ID, so the upstream never rejects the request with `session_id_required`.
Auth is `Authorization: Bearer` everywhere;
Anthropic-dialect requests add `anthropic-version: 2023-06-01` unless overridden.

### OpenDesign Router (`open-design`)

Use `open-design` for the OpenDesign Cloud API
(`https://amr-link.open-design.ai/v1`, Bearer auth). It serves Chat Completions at
`/chat/completions`, OpenAI Responses at `/responses` and Anthropic Messages at
`/messages`; the Claude Code base URL `https://amr-link.open-design.ai` reaches the
same Messages route through the Anthropic SDK's `/v1/messages` suffix. Anthropic
and OpenResponses clients are forwarded verbatim; other protocols use Chat
Completions. The API has no System One or Google route. `/models` lists the models
available to the workspace key, and prompt caching passes through upstream.

### OpenRouter specifics

OpenRouter routes across multiple upstreams, so the proxy preserves its request
shapes:

- Responses and Messages passthrough: `/v1/responses` and `/v1/messages` clients are
  forwarded verbatim, keeping `reasoning.mode`, `reasoning.context`, `thinking`
  budgets, `context_management`, `provider` routing preferences, `plugins`, `models`
  fallbacks, and `usage` accounting intact. Set provider metadata
  `native_passthrough: false` to fall back to Chat Completions translation.
- Unified `reasoning` object: the proxy sends `reasoning: {effort, mode, context,
  summary, max_tokens, exclude, enabled}` instead of a bare `reasoning_effort` so
  Responses-only fields such as `mode: "pro"` survive. OpenRouter honors
  `mode: "pro"` only when routing to OpenAI or Azure on GPT-5.6 and newer.
- App attribution: **App Attribution** in the provider dialog sets `HTTP-Referer`,
  `X-OpenRouter-Title`, marketplace categories (at most two), and public listing.
  Unset fields credit LLM Proxy; **Custom Headers** override both. Values must be
  printable ASCII and the URL must be an absolute `http(s)` URL.
- Forwarded client headers: `X-OpenRouter-Metadata`, `X-OpenRouter-Cache`,
  `X-OpenRouter-Cache-TTL`, `X-OpenRouter-Cache-Clear`, `x-session-id`, and
  `x-anthropic-beta` (needed for Claude beta opt-ins such as
  `structured-outputs-2025-11-13`) are forwarded. Client Codex and Claude Code
  fingerprint headers are stripped.
- Per-endpoint passthrough fields: chat preserves `provider`, `models`, `plugins`,
  `session_id`, `trace`, `preset`, `structured_outputs`, `cache_control`, `min_p`,
  `top_k`, `top_a`, `repetition_penalty`, plus legacy `route`, `transforms`, `usage`,
  and `include_reasoning`. Embeddings preserve `input_type`, `session_id`, `trace`,
  `provider`, and `user`. Images preserve `resolution`, `aspect_ratio`, `seed`,
  `input_references`, and `provider` (normalized to `output_format`, `background`,
  `output_compression`). TTS preserves `input_references` and `provider`; STT
  preserves `provider`.
- Response metadata: `X-Generation-Id` and `X-OpenRouter-Cache-*` headers are
  forwarded to the client; `cost`, `cost_details`, and `is_byok` from `usage` feed
  the cost record.
- Model picker: the catalog is fetched with `output_modalities=all` so image, video,
  audio, and embedding models appear alongside text models with their context length,
  modalities, supported parameters, and pricing.
- Audio: speech (`mp3`/`pcm`) and transcription (`json`/`verbose_json`) formats are
  validated locally. `/v1/audio/translations` is rejected locally because OpenRouter
  has no audio translation endpoint.
- Model variants: `:free`, `:nitro`, `:floor`, `:online`, `:thinking`, and `*-pro`
  variants pass through as plain model strings. Because model lookup is an exact
  match, register each variant as its own model or route to it with an alias.

### Qwen (Model Studio / DashScope) specifics

Two provider types cover the region-bound DashScope domains: `qwen` (Beijing,
`dashscope.aliyuncs.com`) and `qwen-intl` (Singapore, `dashscope-intl.aliyuncs.com`).
API keys are region-bound, so an international key only works with `qwen-intl` and
vice versa. Business-space dedicated domains
(`https://{WorkspaceId}.cn-beijing.maas.aliyuncs.com/…`) work through **Base URL**.

- Native protocols: Anthropic Messages (`{host}/apps/anthropic/v1/messages`) and
  OpenAI Responses (`{base_url}/responses`) are forwarded verbatim. The Anthropic
  endpoint exposes only `/v1/messages`, so `/v1/models` returns 404.
- Chat vendor fields: unrecognized chat fields pass through to DashScope, so
  `enable_thinking`, `thinking_budget`, `enable_search`, `search_options`,
  `tool_stream`, and `enable_code_interpreter` work via `extra_body`.
- Images: Wan and Qwen-Image run through the DashScope async task API. Extension
  fields (`image`, `negative_prompt`, `seed`, `prompt_extend`, `prompt_extend_mode`,
  `enable_thinking`, `watermark`, and on edits `bbox_list`, `color_palette`,
  `enable_sequential`, `thinking_mode`) are forwarded flat on the body. DashScope has
  no mask concept; pass `bbox_list` instead.
- Embeddings: `text-embedding-v1..v4` and `qwen3.7-text-embedding` use
  `{base_url}/embeddings`. `dimensions` and per-request row caps (20 for
  `qwen3.7-text-embedding`, 10 for v3/v4, 25 for v1/v2) are validated at the proxy.
- No audio: `/v1/audio/*` against a `qwen` provider returns `400`. Speech synthesis
  uses DashScope's native multimodal endpoint, and ASR (`qwen3-asr-flash`) uses
  `/chat/completions` with `input_audio` content parts.
- Web search: set `native_web_search: true` to pass `web_search` tools to DashScope's
  Responses API (`web_search`, `web_extractor`, `code_interpreter`). On Chat
  Completions the proxy emits `enable_search: true` with DashScope's default
  `search_options`. On the Anthropic-compatible endpoint, DashScope runs
  `web_search_20250305` only when the request includes its billing header in a
  `system` block (`x-anthropic-billing-header: cc_entrypoint=cli;`).

### DeepSeek specifics

DeepSeek serves three wire protocols from one host: Chat Completions
(`https://api.deepseek.com/v1`), Anthropic Messages
(`https://api.deepseek.com/anthropic/v1/messages`), and OpenAI Responses
(`https://api.deepseek.com/responses`).

- Native web search: on `deepseek-v4-pro`, DeepSeek executes `{"type": "web_search"}`
  or `{"type": "web_search_2025_08_26"}` server-side on the Responses endpoint when
  **Native web search** (`native_web_search: true`) is enabled. On `deepseek-flash`
  (V4.1), DeepSeek exposes `deepseek_web_search` and `deepseek_read_url` across Chat
  Completions, Responses, and Anthropic Messages (all forwarded when declared);
  Chat Completions returns `annotations` (`url_citation`) and `server_tool_calls`.
  Generic `web_search` without a dialect falls back to proxy-side search on Chat
  Completions.
- Anthropic endpoint: `server_tool_use`, `web_search_tool_result`, and
  `web_fetch_tool_result` blocks survive replay. Declare `{"type": "deepseek_web_search",
  "name": "deepseek_web_search"}` and `{"type": "deepseek_read_url", "name": "deepseek_read_url"}`
  for DeepSeek's native web tools; `web_search_20250305` is not executed natively by
  DeepSeek.
- Stateless Responses: DeepSeek has no `previous_response_id`. The proxy materializes
  stored turns into `input` items and falls back to Chat Completions translation for
  that turn, so materialized continuations cannot use server-side `web_search`.

### MiniMax specifics

MiniMax serves Chat Completions (`https://api.minimax.io/v1/chat/completions`),
Anthropic Messages (`https://api.minimax.io/anthropic/v1/messages`), and OpenAI
Responses (`https://api.minimax.io/v1/responses`). The two native endpoints are
forwarded verbatim.

- Thinking parameters: on native Messages and Responses passthrough, `thinking`,
  `output_config`, `reasoning_effort`, and `reasoning` pass through untouched
  (`MiniMax-M3.1-Flash` rejects disabled thinking directly upstream). On Chat
  Completions, translated thinking fields and `reasoning_split` are forwarded as-is.
- `reasoning_split`: with it off, thinking content stays inside `content` wrapped in
  `<think>` tags instead of moving to `reasoning_content`.
- Video input: M-series models accept image and video (`video_url` on Chat
  Completions, `video` blocks on Messages).
- Service tier: MiniMax uses `standard` and `priority` (1.5× cost; unsupported on
  `MiniMax-M3.1-Flash`). Client values `standard_only` and `default` map to
  `standard`, `priority` stays `priority`, and unsupported values (`auto`, `flex`)
  are dropped.
- In-body errors: Chat Completions returns HTTP 200 with failures in
  `base_resp.status_code` (1002 rate limit, 1004 auth, 1008 balance, 1026/1027
  sensitive content, 2013 invalid params). The proxy converts these to standard HTTP
  status codes (429/401/402/400).
- Token counting: `POST /v1/messages/count_tokens` and
  `POST /v1/responses/input_tokens` are forwarded to MiniMax's own counters rather
  than estimated locally.

### Cohere specifics

The `cohere` type uses Cohere's native v2 API (`https://api.cohere.com`):
`POST /v2/chat`, `/v2/embed`, `/v2/rerank`, and `/v2/audio/transcriptions`. Every
request is translated because Cohere has no Anthropic Messages or OpenAI Responses
endpoint.

- Chat messages: all system and developer turns are folded into the single leading
  system message. Tool outputs become `role: "tool"` messages keyed by
  `tool_call_id`.
- Sampling: `top_p` maps to `p`, `stop` maps to `stop_sequences` (at most 5), and
  `temperature`, `max_tokens`, `frequency_penalty`, `presence_penalty`, and `seed`
  map one-to-one. `n > 1` is rejected to avoid multiplying billed requests.
- Structured output: `response_format` with `json_schema` maps to
  `{"type": "json_object", "json_schema": <schema>}` (no strict flag). v2 cannot
  combine `response_format` with `documents` or `tools`.
- Thinking: maps to `{"type": "enabled"|"disabled", "token_budget": N}`. Reasoning is
  on by default for supported models; `disabled` or `none` sends the off spelling,
  and `token_budget` is only set when explicitly provided.
- Tools: function tools require `parameters` (defaulting to `{}`). `tool_choice`
  maps to `REQUIRED` or `NONE` (named choices become `REQUIRED`; `auto` omits the
  field). Hosted tools are dropped with a warning.
- Cohere-only fields: `documents`, `citation_options`, `safety_mode`, `strict_tools`,
  `priority`, `k`, and `logprobs` pass through `extra`. RAG citations attach to the
  text block they cite.
- Embeddings: v2 requires `input_type` (`search_document` by default; pass
  `extra.input_type` for `search_query`, `classification`, `clustering`, or `image`).
  `dimensions` maps to `output_dimension` and `encoding_format: "base64"` maps to
  `embedding_types: ["base64"]`. Batches over 96 inputs are rejected.
- Rerank: v2 returns indexes and scores without echoing documents, so the proxy
  re-attaches the request's documents unless the client asked for indexes and scores
  only. Image-only documents are rejected. `max_tokens_per_doc`, `relevant_spans`,
  and `priority` pass through `extra`.
- Audio: `/v2/audio/transcriptions` requires `language` (ISO-639-1). `prompt`,
  `response_format`, timestamp granularities, and `include` are dropped upstream, and
  the proxy formats the response as requested. Streaming transcription, TTS, and
  audio translation are unsupported.
- Model list: uses `GET /v1/models`.

### Gemini specifics

The `gemini` type uses `generateContent`, or the Interactions API when **Gemini
Interactions** is enabled. Request shapes depend on the model version (see the
family-override row above).

- Dropped parameters: `n > 1` and `logprobs` / `top_logprobs` are omitted (and
  logged) because current Gemini models reject them with 400.
- Structured output: `response_format: {"type": "json_schema", …}` maps to
  `generationConfig.responseFormat.text` with full JSON Schema on Gemini 3+, and to
  sanitized `responseMimeType` + `responseSchema` on earlier versions.
- Gemini-native fields: inject `generationConfig`, `cachedContent`, `safetySettings`,
  and similar fields through a model mapping's `parameter_overrides`. An injected
  `generationConfig` replaces the one the proxy builds, so include every field the
  request needs.
- Batch mode: `models/{model}:batchGenerateContent` is proxied through the
  OpenAI-compatible batch surface (see [Batch mode](../api/batch.md)). Requests are
  sent inline (20 MB Gemini limit), and batch mode is refused when Interactions API
  is enabled. For the same 50% discount on live requests, use `service_tier: "flex"`.

## Web search: native or proxy-side

Two systems can answer a `web_search` tool, and one runs per request:

- Proxy-side (default): with a search provider configured under **Settings → Web Search**, the proxy rewrites the hosted tool into a function tool, executes the
  searches itself, and injects the results. This works for every provider, including
  Chat-Completions-only upstreams. The optional providers are listed under
  [Web search](settings.md#web-search).
- Native (per provider): enable **Use Native Web Search** on the provider to let the
  upstream execute the tool. The proxy forwards the tool declaration in that
  upstream's format (`enable_search` on Qwen, `web_search` body object on NanoGPT,
  `web_search.search_engine` on Z.ai) and relays the results.

If both are configured, the provider's **Use Native Web Search** flag decides.

When an upstream has no documented server-side search on its protocol, the proxy
drops the tool and logs a warning rather than returning an unexpected function call
to the client. For a custom `openai-compatible` endpoint with no known dialect, the
proxy keeps the function-tool fallback on Chat Completions and forwards verbatim on
Responses.

### Which upstreams actually search

| Provider | Native server-side search | Reaches the upstream through |
| --- | --- | --- |
| `openai` | Responses `web_search`; Chat `web_search_options` (search models) | any client protocol (translated) |
| `anthropic` | `web_search_20260318` / `20260209` / `20250305` server tool | Messages (verbatim), Chat `web_search_options`, or any client declaring `web_search` |
| `gemini` | `google_search` grounding (`url_context` / `google_maps` are separate tools) | any client protocol |
| `deepseek` | Responses `web_search` (`deepseek-v4-pro`); `deepseek_web_search` / `deepseek_read_url` across Chat, Responses, and Messages (`deepseek-flash`) | Responses (verbatim); Chat and Messages when declared as `deepseek_web_search` / `deepseek_read_url` |
| `xai` | Responses `web_search` (`filters.allowed_domains` / `filters.excluded_domains`) and `x_search` | Responses (verbatim) |
| `qwen`, `qwen-intl` | Responses `web_search` / `web_extractor`; Chat `enable_search` + `search_options`; Anthropic server tool | Responses and Anthropic (verbatim), Chat if the client sends `enable_search` |
| `openrouter` | server tool `openrouter:web_search` (`parameters.*`); Responses hoists plain `web_search` into it | Responses and Messages (verbatim), Chat if the client sends the server-tool type or legacy `plugins: [{"id": "web"}]` |
| `zai`, `zai-coding` | Chat `{"type": "web_search", "web_search": {"search_engine": ...}}` (`search_pro_jina`) | Chat Completions (verbatim) |
| `zhipu`, `zhipu-coding` | same Chat shape (`search_std` / `search_pro` / `search_pro_sogou` / `search_pro_quark`); Responses `{"type": "web_search"}` | Chat (verbatim) |
| `minimax` | Responses `{"type": "web_search"}`; Anthropic `{"type": "web_search_20250305", "name": "web_search"}` | Responses and Messages (verbatim); Chat has no server tools |
| `nanogpt` | Responses `web_search`; Chat body `web_search: {"enabled": true, ...}` | Responses (verbatim), Chat body field |
| `moonshot` | Responses `{"type": "web_search"}`; Chat `$web_search` (`type: "builtin_function"`, deprecated — retires 2026-10-20) | Chat (`$web_search`, legacy); Messages accepts only client tools |
| `mistral` | none on Chat Completions | proxy-side only |
| `vllm`, `sglang`, `ollama`, `ollama-cloud`, `chutes`, `cohere`, `opencode-zen`, `opencode-go`, `command-code`, `open-design` | none | proxy-side only |

The proxy normalizes Anthropic's `web_search_20250305` family, OpenAI's `web_search`
/ `web_search_preview`, dated variants (`web_search_2025_08_26`), and Chat
Completions `web_search_options` into the selected provider's format. A declared
`web_search` function tool always takes precedence over `web_search_options`.

Provider-specific hosted tools pass through to the protocol that supports them and
are dropped with a warning everywhere else:

### Hosted tools {#hosted-tools}

| Declaration | Forwarded to | Dropped (with warning) everywhere else |
| --- | --- | --- |
| `google_search` / `google_search_retrieval` | Gemini (`{"google_search": {...}}`; search types and filters are forwarded, and `search_types`/`searchTypes` is normalized per wire) | yes |
| `url_context`, `google_maps` | Gemini (bare tool keys) | yes |
| `code_execution` (Anthropic) / `code_interpreter` (OpenAI) | Gemini (`{"code_execution": {}}`); native Responses wires | yes |
| `computer_use`, `file_search` (Gemini) | Gemini (`computer_use` defaults to `ENVIRONMENT_BROWSER`; `file_search` requires `fileSearchStoreNames`) | yes |
| `x_search` (+ `allowed_x_handles`, date range, image/video flags) | xAI Responses (verbatim) | yes |
| `web_extractor` | Qwen Responses (verbatim; requires `web_search` alongside) | yes |
| `deepseek_web_search`, `deepseek_read_url` | DeepSeek Chat Completions, Responses, and Messages (verbatim) | yes |
| `retrieval` (`knowledge_id`) | Z.ai / BigModel Chat Completions | yes |
| `$web_search` (`type: "builtin_function"`) | Kimi Chat Completions (deprecated upstream, retires 2026-10-20) | yes |
| `file_search` (OpenAI, `vector_store_ids`) | native Responses wires that support it | yes |
| unknown tool types | Responses or Gemini wires, verbatim | dropped on chat wires |

On Gemini 3+ models, mixing a built-in tool with function declarations automatically
enables `toolConfig.includeServerSideToolInvocations` so built-in tool calls and
results are shared with the conversation.

## Verifying a provider

- Click the refresh button (↻) in the provider-model picker inside the model editor
  (or call `GET /api/config/providers/{name}/models`) to fetch the upstream model
  list and verify connectivity. `ollama`, `vllm`, and `sglang` need no API key for
  this; other types do, and discovery tries the next key on a `401`/`429`.
- Once a model mapping exists, send a test request from the **Chat playground** or
  with `curl`, then confirm the row in [Logs](../admin/observability.md).

## Known limitations

- Upstream calls use a fixed 600 s read timeout (10 s connect). Rate limiting is
  global or per-key, not per provider; multi-key rotation reacts to `429` cooldowns
  rather than enforcing proactive per-key RPM or concurrency limits.
- Fallback order is set on each model → provider mapping, not on the provider itself
  (see [Models & Pricing](models.md#provider-priority-and-fallback)).
- To take a provider out of rotation, remove its model mappings or raise another
  provider's mapping priority.
- Gemini has no Vertex, region, or project fields. Upstreams that require client
  fingerprint headers work via native passthrough only.
- There are no per-provider health checks; the circuit breaker is the only automatic
  protection.

## Related

- [Models & Pricing](models.md): map client-facing names onto this provider
- [Server Settings](settings.md#retry-fallback): retries, fallback, circuit breaker
