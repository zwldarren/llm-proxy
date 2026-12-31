---
pageClass: api-reference kicker-overview
aside: false
title: "Endpoint Index & Provider Capability Matrix"
description: "Complete index of LLM Proxy /v1/*, /servers/*, and /api/* endpoints plus the upstream provider protocol and modality capability matrix."
---

# Endpoint Index

Every route the proxy serves. `X` in the auth column means "API key
(`Authorization: Bearer sk-…` or `x-api-key: sk-…`)"; `J` means console JWT
(`Authorization: Bearer <jwt>`); `—` means public.

## LLM endpoints

| Method | Path | Auth | Protocol | Notes |
| --- | --- | --- | --- | --- |
| POST | `/v1/chat/completions` | X | OpenAI | Chat Completions |
| POST | `/v1/responses` | X | Responses | JSON or SSE; `background: true` requires Redis. `background_options` is accepted but its `completion_window` is not honored: the proxy runs background requests itself, so the upstream 2h/8h discounted windows do not apply |
| POST | `/v1/responses/compact` | X | Responses | Native Responses passthrough; non-native providers return 400 `compaction_not_supported` |
| POST | `/v1/responses/input_tokens` | X | Responses | Estimate the prompt size without invoking the model; native upstream count when available, otherwise a local o200k_base estimate |
| GET | `/v1/responses/{response_id}` | X | Responses | Retrieve a stored response (24 h TTL) |
| DELETE | `/v1/responses/{response_id}` | X | Responses | Delete a stored response |
| POST | `/v1/responses/{id}/cancel` | X | Responses | Cancel a background response (409 if not cancellable) |
| GET | `/v1/responses/{id}/input_items` | X | Responses | `limit` 1–100 (default 20), `order` asc/desc, `after` cursor |
| POST | `/v1/messages` | X | Anthropic | Anthropic Messages |
| POST | `/v1/messages/count_tokens` | X | Anthropic | Native upstream count when available, otherwise a local o200k_base estimate |
| POST | `/v1/embeddings` | X | OpenAI | Embeddings |
| POST | `/v1/rerank` | X | Cohere-compatible | Rerank documents against a query. The named model must carry the `supports_rerank` flag, otherwise `400 invalid_request_error` |
| POST | `/v1/files` | X | OpenAI | Multipart batch JSONL upload (`purpose=batch`) |
| GET | `/v1/files` | X | OpenAI | List stored files (`limit` 1–100, `after` cursor, `purpose` filter) |
| GET | `/v1/files/{file_id}` | X | OpenAI | File metadata |
| GET | `/v1/files/{file_id}/content` | X | OpenAI | Download the file's JSONL |
| DELETE | `/v1/files/{file_id}` | X | OpenAI | Delete a file |
| POST | `/v1/batches` | X | OpenAI | Create a batch from an uploaded JSONL; `/v1/chat/completions` lines only, one model per batch |
| GET | `/v1/batches` | X | OpenAI | List batches in their last observed state (no upstream polling) |
| GET | `/v1/batches/{batch_id}` | X | OpenAI | Poll a batch; the first terminal read materializes `output_file_id`/`error_file_id` |
| POST | `/v1/batches/{batch_id}/cancel` | X | OpenAI | Cancel; `400 batch_cancel_unsupported` where the upstream has no cancel |
| POST | `/v1/systemone` | X | System One | TypeSafe Jev evaluation (also via OpenRouter, local Ollama models and Gemini's Decisions route, which speaks this question vocabulary). The named model must carry the `supports_systemone` flag, otherwise `400 invalid_request_error` |
| POST | `/v1/decisions` | X | Decisions | OpenAI's Decisions endpoint (`gpt-6-luna`), also served by System One models through the proxy's bridge. Gated by the same `supports_systemone` flag |
| POST | `/v1/images/generations` | X | OpenAI | JSON body |
| POST | `/v1/images/edits` | X | OpenAI | JSON or multipart (`image`, `image[]`, `mask`) |
| POST | `/v1/audio/speech` | X | OpenAI | Binary audio response |
| POST | `/v1/audio/transcriptions` | X | OpenAI | Multipart; requires `model` and `file` |
| POST | `/v1/audio/translations` | X | OpenAI | Multipart; requires `model` and `file` |
| GET | `/v1/models` | — | — | Model list; public by default. Enable **Require API Key for /v1/models** under Security Policy to require `X` and filter by the key's allowlist |
| POST | `/v1/alpha/search` | X | Codex | Codex standalone web search (`web.run`): `search_query`, `open`, `find`, `click`. Also aliased at `/alpha/search`, `/v1/v1/alpha/search`, and `/codex/v1/alpha/search`; failures are reported in `output` with HTTP 200 |
| GET | `/v1/protocols` | X | — | Registered protocols with base paths |

::: note Path aliases
Protocol routes also answer on trailing-slash variants and on the alias forms used
by different SDK versions — e.g. `POST /chat/completions` and
`POST /v1/v1/chat/completions` reach the same handler as the canonical path.
:::

## Capability matrix

Provider support varies by capability — the table summarizes who can serve what.

| Capability | Providers |
| --- | --- |
| Chat | All types |
| Embeddings | `openai`, the `openai-compatible` family (including DeepSeek, Kimi, MiniMax, Moonshot, Qwen, xAI, vLLM, SGLang, Chutes, Mistral, NanoGPT, OpenRouter), `gemini`, `ollama`, `cohere` |
| Rerank | `cohere` (native `/v2/rerank`), `openrouter` (`/api/v1/rerank`, e.g. `cohere/rerank-v3.5`), the `openai-compatible` family whose upstream serves `/rerank` (vLLM, SGLang, Jina). Gated by the `supports_rerank` flag |
| Batch (chat) | `openai` (Files + Batches), `openrouter` (inline `/batches`), `gemini` (`models/{model}:batchGenerateContent`). Only `/v1/chat/completions` lines, one model per batch |
| Images (generation + edits) | `openai`, the `openai-compatible` family, `gemini`, `qwen` |
| Audio (speech, STT) | `openai`, the `openai-compatible` family **except `qwen`/`qwen-intl`** (DashScope serves speech only on its native endpoints — see below), `gemini` (speech only; audio input is a chat content part), `ollama` (speech only, v0.40.8+ — WAV/PCM), `openrouter` (STT), `cohere` (STT only — v2 has no speech synthesis) |
| Audio (translation) | `openai`, the `openai-compatible` family **except `qwen`/`qwen-intl`**. `gemini`, `openrouter`, `cohere` and `qwen`/`qwen-intl` have no upstream endpoint and reject the request with a `400` |
| System One (evaluation) | `typesafe` (Jev, direct), `openrouter` (TypeSafe Jev resold, plus its other decision models), `ollama` (local and cloud models, v0.35+), `gemini` (Gemini Decision 1 on its `/decisions` route, which takes this question vocabulary), the `opencode-zen`/`opencode-go` gateway lanes (per-model dialect), `command-code` (`typesafe/jev` on `/systemone`). Chat and embeddings against `ollama` keep using the native `/api/*` surface |
| Decisions (evaluation) | `openai` (native `/v1/decisions`), plus every System One provider above, which the proxy bridges onto a System One route. Images reach an upstream through the channel it documents (`assets`, `state` parts, `images`, or Gemini's content blocks); a hosted image URL is downloaded and inlined first |

The dedicated `anthropic` provider type is chat-only. The `typesafe` provider
type is System One-only — assign it to models that serve `/v1/systemone`, and
note that chat requests against such a model are rejected with a `400`.

`qwen`/`qwen-intl` serve no `/audio/*` route: DashScope has no OpenAI-compatible
audio surface. Speech synthesis (Qwen-TTS, CosyVoice) uses the native
`/api/v1/services/aigc/multimodal-generation/generation` endpoint, and
OpenAI-compatible speech recognition (`qwen3-asr-flash`) is called through
`/chat/completions` with `input_audio` content parts. Audio requests against a
qwen model are rejected with a `400` `invalid_request_error` naming the
limitation.

Capability flags are additive: `supports_rerank` marks a model as a reranker —
without it, `/v1/rerank` naming that model is rejected with a `400
invalid_request_error`, and it does not restrict the model's chat service.
`supports_systemone` marks a model as a decision
model, which gates both `/v1/systemone` and `/v1/decisions` — they are two
envelopes over the same evaluation primitives, and the provider translates
between them (see [Decisions](decisions.md#one-endpoint-two-envelopes)). Every
provider that serves `/v1/systemone` also serves `/v1/decisions`. The flag
does not restrict the model's chat service, so a model can serve both when its
providers support both. A request to either evaluation endpoint naming a model
without the flag is rejected with a `400 invalid_request_error` before any
provider is called. The flag also gates being selected as the
[Routing Judge](routing.md#routing-judge).

## WebSocket endpoints

| Path | Auth | Notes |
| --- | --- | --- |
| `WS /v1/responses` | X | Same events as the SSE stream; send `{"type":"response.create", …}` |
| `WS /v1/realtime` | X | OpenAI Realtime relay; `?model=` must resolve to a `supports_realtime` model on an `openai`/`openai-compatible` provider |

## MCP

| Method | Path | Auth | Notes |
| --- | --- | --- | --- |
| POST | `/servers/{server_name}/mcp` | X | Streamable-HTTP MCP endpoint for one configured server (all MCP methods) |

## Health

| Path | Auth | Notes |
| --- | --- | --- |
| GET | `/api/health` | — | Database + Redis snapshot plus the rate-limit posture, always 200 |
| GET | `/api/health/ready` | — | 503 until dependencies are ready |
| GET | `/api/health/live` | — | Liveness only |

## Admin API

All under `/api`, all requiring a JWT unless noted. Groups:

| Prefix | Contents |
| --- | --- |
| `/api/auth/*` | `setup-status`, `capabilities`, `session`, `setup`, `login`, 2FA verify/recover, step-up, passkey login, OAuth, invitation acceptance, password reset (forgot/confirm), `logout` |
| `/api/api-keys*` | Key CRUD, budget reset, per-key usage, spend summary |
| `/api/config/providers*` | Provider CRUD, provider types, key reveal, upstream model list |
| `/api/config/models*` | Model CRUD, pricing/metadata sync endpoints, model names |
| `/api/config/server/*` | All server settings sections (logging, web search, smart routing, provider selection, request policy, resilience, security, keepalive, rate limits, CORS, MCP security) |
| `/api/config/circuit-breaker*` | Breaker state and resets |
| `/api/logs*` | Log query/detail/stats, usage stats, audit verification, cleanup |
| `/api/routing/*` | Training-data export: feedback labels and judge verdicts as JSONL (`/api/routing/export/dataset`) |
| `/api/mcp/*` | MCP server CRUD, status, capabilities |
| `/api/team/members*` | Member CRUD, roles, model allowlists, account budgets, account rate limits, password resets, email |
| `/api/team/invitations*` | Create/list/revoke/resend single-use email invitations |
| `/api/me/*` | Profile, budget, password, username, email verification, 2FA, passkeys, linked OIDC identities, tracing, feedback |
| `/api/catalog/models` | Display catalog (any authenticated user) |
| `/api/system/info` | Version and update check (admin) |

## Static frontend

When the admin UI is bundled, `/assets/*` serves static assets and any other GET path
that is not `/api/*`, `/v1/*`, or `/servers/*` falls back to `index.html`. When the UI
is not bundled, those paths return 404 and only the API is served.

## Not available

- Runtime OpenAPI / Swagger / ReDoc: `/docs`, `/redoc`, and `/openapi.json` are not
  mounted. A GET to those paths follows the [Static frontend](#static-frontend) fallback
  (`index.html` with 200 when the UI is bundled, 404 otherwise). The `/v1` contract is
  published on the [OpenAPI Specification](openapi.md) page instead.
- Log export endpoints: query `GET /api/logs` with pagination instead.

## Related

- [Authentication](authentication.md): headers and credentials
- [Errors & Rate Limits](errors.md): failure shapes
