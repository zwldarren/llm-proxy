---
home: true
layout: home
title: Self-Hosted LLM API Gateway (OpenAI, Anthropic, MCP)
titleTemplate: false
description: Self-hosted LLM API gateway with 4x higher throughput than LiteLLM. Supports OpenAI, Anthropic, and Cohere protocol translation, Claude Code & Codex, MCP hosting, USD budgets, and a Vue 3 admin console.
hero:
  name: LLM Proxy
  tagline: A self-hosted LLM gateway with 4x the throughput of LiteLLM. OpenAI, Anthropic, and Cohere endpoints, Claude Code & Codex routing, MCP hosting, budgets, and a Vue 3 console.
  actions:
    - text: Get started
      link: /getting-started/installation
      type: primary
    - text: vs LiteLLM
      link: /guides/litellm-alternative
      type: secondary
    - text: API reference
      link: /api/
      type: secondary
features:
  - title: One base URL
    details: Keep your OpenAI or Anthropic SDK and change the base URL. The proxy translates the request to the upstream format and translates the response back.
  - title: Automatic retry and fallback
    details: Model mappings are ranked by priority. Failures retry on the same provider, then move down the chain, and a circuit breaker skips providers that keep failing.
  - title: Local virtual models
    details: The auto, fast, and best models classify each request locally without calling an LLM, then pick a configured model by complexity, cost, and capability.
  - title: Budgets and usage analytics
    details: Prices cover input, output, cached, audio, and image tokens. Usage analytics show where the money goes, and USD budgets stop requests before the invoice arrives.
  - title: Console-managed configuration
    details: Providers, models, pricing, keys, MCP servers, tracing, and policy are stored in the database and reloaded when changed. No restart or config file is needed.
  - title: MCP hosting and web search
    details: Expose MCP servers at /servers/<name>/mcp for every client in your team, and answer web_search calls through SearXNG, Ollama, or a hosted search API.
footer: MIT licensed · LLM Proxy
---

LLM Proxy is a self-hosted gateway for LLM APIs. Point an existing OpenAI or Anthropic
SDK at it, or a Cohere SDK at the rerank endpoint. The proxy sends each request to the
upstream that serves the requested model and translates the response back. Fallback,
cost-aware routing, budgets, request logging, and the admin console are built in, and
configuration changes do not require a restart.

![Usage dashboard](./screenshots/usage.png)

## How it works

```text
Client                     LLM Proxy                                Upstream
OpenAI / Anthropic /  ──▶  authenticate, check allowlists & budgets
Cohere rerank              route: mapping, retries, fallback,   ──▶ provider API
                           circuit breaker
                      ◀──  translate back to the client's protocol
```

A request can enter as OpenAI Chat Completions and leave as Anthropic Messages, or be
forwarded unchanged when both sides use the same protocol.
[Core Concepts](getting-started/concepts.md) explains the terms.

## Protocol translation

| Protocol | Endpoint |
| --- | --- |
| **OpenAI Chat Completions** | `POST /v1/chat/completions` |
| **OpenAI Responses** | `POST /v1/responses` (retrieve, delete, cancel, input items, compact, SSE and WebSocket) |
| **Anthropic Messages** | `POST /v1/messages` (+ `POST /v1/messages/count_tokens`) |
| **Cohere-compatible rerank** | `POST /v1/rerank` (alias `POST /v2/rerank`) |
| **Evaluation** | `POST /v1/systemone` · `POST /v1/decisions` |
| **OpenAI-compatible utilities** | `/v1/embeddings` · `/v1/images/generations` · `/v1/images/edits` · `/v1/audio/speech` · `/v1/audio/transcriptions` · `/v1/audio/translations` · `/v1/models` |

The full route list, auth column, and provider capability matrix are in the
[Endpoint Index](api/endpoints.md).

## Smart routing and resilience

- Send `auto`, `fast`, or `best` to let the proxy pick a configured model locally
  (without calling an LLM) based on complexity, cost, and capability. An optional
  routing judge handles ambiguous first turns.
- Cost-aware selection uses the `ECONOMY`, `BALANCED`, and `PREMIUM` tiers and adapts
  based on real request outcomes.
- Failed requests retry on the same provider, then fall back to the next provider in the
  chain. A circuit breaker skips providers that keep failing.
- Keepalive heartbeats keep slow non-streaming requests alive behind CDNs. Requests
  abandoned by the client are cancelled and logged as 499.

## MCP and web search

- Attach stdio or HTTP MCP servers once, and every MCP client can reach them at
  `/servers/<name>/mcp` with the same API keys, budgets, rate limits, and logs as model
  traffic. Per-key allowlists and a deny-by-default policy limit process execution and
  outbound requests.
- `web_search` calls from any client are answered through SearXNG, Ollama, or a hosted
  search API and returned in the client's format, including Anthropic. The provider list
  and its settings fields are in [Web search](./admin/settings.md#web-search).

## Cost control and billing

- Set prices per model for input, output, cached input, audio, and image tokens, or sync
  them with one click from [models.dev](https://models.dev). Import an upstream
  provider's model list in bulk and edit the imported records in batches.
- Configure daily, weekly, or monthly USD budgets per API key, plus an account budget
  that covers all keys owned by a member.
- Token usage tracks input, output, and cache hits, and the dashboard estimates savings
  from cached reads.

## Observability

- Request logs record TTFT, duration, tokens, cost, status, retries, and fallbacks.
- Usage analytics show trends, provider and model breakdowns, cache efficiency, average
  latency, and throughput.
- Audit events are hash-chained, and the console can verify their integrity.
- Tracing supports Langfuse, any OTLP collector (Tempo, Jaeger, Phoenix, Grafana), or
  LangSmith, configured per account.

## Security

- Teams use `admin` and `viewer` roles. Users can have model allowlists, account budgets,
  and rate limits. Invitations, passkeys, TOTP two-factor, and OIDC are supported.
- API keys can carry model allowlists, MCP allowlists, requests-per-minute limits, an
  expiry date, and spend tracking.
- Abuse protection includes sliding-window rate limiting (memory or Redis), login
  lockout, HSTS, request-size limits, and trusted-proxy-aware client IP resolution.
- The JWT secret and API-key encryption key are generated and stored on first run.

## Documentation map

| Section | What is inside |
| --- | --- |
| [Getting Started](getting-started/installation.md) | Install, first-run setup, connect an SDK or coding agent, concepts |
| [Deployment](deployment/docker.md) | Docker Compose, databases, reverse proxy, upgrades |
| [Admin Console](admin/overview.md) | Every dashboard screen and server setting, explained |
| [API Reference](api/index.md) | Endpoints, auth, streaming, tools, routing, errors, OpenAPI |
| [Guides](guides/cost-control.md) | Cost control, monitoring, security hardening, benchmarks, [vs LiteLLM](guides/litellm-alternative.md) |
| [Reference](reference/environment.md) | Environment variables, FAQ |

## License

MIT. See [LICENSE](https://github.com/zwldarren/llm-proxy/blob/main/LICENSE).
