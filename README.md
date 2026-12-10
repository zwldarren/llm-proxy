<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/public/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/public/logo.svg">
    <img src="docs/public/logo.svg" alt="LLM Proxy logo" width="88">
  </picture>

  <h1>LLM Proxy</h1>

  <p><strong>A self-hosted LLM API gateway — 4x higher throughput and 75% lower memory than LiteLLM.</strong></p>

  <p>
    Drop-in replacement for OpenAI, Anthropic, and Cohere clients, plus Claude Code, Codex, and OpenCode.<br>
    Includes protocol translation, failover, USD budgets, MCP server hosting, and a live Vue 3 console.<br>
    Starts in 30 seconds with Docker Compose (no local Python setup required).
  </p>

  <p>
    <a href="https://zwldarren.github.io/llm-proxy/">Documentation</a> ·
    <a href="#quick-start">Quick Start</a> ·
    <a href="https://zwldarren.github.io/llm-proxy/guides/litellm-alternative.html">vs LiteLLM</a> ·
    <a href="https://github.com/zwldarren/llm-proxy/issues">Report Issue</a> ·
    <a href="CONTRIBUTING.md">Contribute</a>
  </p>

  <p>
    <a href="https://zwldarren.github.io/llm-proxy/">English</a> ·
    <a href="https://zwldarren.github.io/llm-proxy/zh/">简体中文</a>
  </p>

  <p>
    <a href="https://github.com/zwldarren/llm-proxy/stargazers"><img src="https://img.shields.io/github/stars/zwldarren/llm-proxy?color=333" alt="GitHub Stars"></a>
    <a href="https://github.com/zwldarren/llm-proxy/actions/workflows/ci.yml"><img src="https://github.com/zwldarren/llm-proxy/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
    <a href="https://github.com/zwldarren/llm-proxy/releases"><img src="https://img.shields.io/github/v/release/zwldarren/llm-proxy?display_name=tag&amp;sort=semver&amp;color=333" alt="Release"></a>
    <a href="https://github.com/zwldarren/llm-proxy/pkgs/container/llm-proxy"><img src="https://img.shields.io/badge/docker-ghcr.io-333.svg" alt="Docker"></a>
    <a href="https://python.org"><img src="https://img.shields.io/badge/python-3.15+-333.svg" alt="Python 3.15+"></a>
    <a href="https://zwldarren.github.io/llm-proxy/"><img src="https://img.shields.io/badge/docs-zwldarren.github.io-333.svg" alt="Documentation"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-333.svg" alt="MIT license"></a>
  </p>
</div>

![LLM Proxy usage dashboard showing request volume, cost, tokens, latency, providers, and models](docs/screenshots/usage.png)

## Why LLM Proxy

| Capability | What is built in |
| --- | --- |
| Client compatibility | OpenAI, Anthropic, and Cohere-compatible APIs. Keep your SDK and change the base URL. |
| Routing and resilience | Named model mappings, `auto` / `fast` / `best` virtual models, retries, fallback, and circuit breaking. |
| Cost and access control | Usage accounting, input/output/cached/audio/image pricing, API key and user budgets, and rate limits. |
| Observability | Request logs, usage dashboards, and configurable tracing. |
| MCP and tools | Hosted MCP servers with the same keys, budgets, and logs as model traffic, plus `web_search` interception through SearXNG, Ollama, or a hosted search API. |
| Live administration | Database-backed providers, models, pricing, keys, MCP servers, per-account tracing, and policy without a restart. Import models from an upstream provider in bulk and edit them in batches. |

LLM Proxy runs in your infrastructure. Credentials, request logs, and provider configuration stay under your control.

## How it works

```text
Client                     LLM Proxy                                  Upstream
OpenAI / Anthropic /  ──▶  parse to InternalRequest                   provider API
Cohere rerank wire         route: mapping, allowlists, budgets,   ──▶  (built-in
                           retries, fallback, circuit breaker           adapters)
                      ◀──  translate back to the client's protocol
```

The proxy parses each client request into an internal request model. A protocol serializer handles the client side, and a provider serializer builds the upstream body. A request can arrive as OpenAI Chat Completions and leave as Anthropic Messages, or be forwarded unchanged when both sides use the same protocol.

## Performance

Gateway overhead, measured on 2026-11-24 against LiteLLM 1.108.15 (LTS). Each gateway ran alone with 8 CPUs, 8 workers and the same Postgres, Redis and zero-latency fake upstream. Locust drove the same OpenAI Chat Completions mix (non-stream and stream) for 60 s per level, two runs per level.

| Concurrent users | LLM Proxy | LiteLLM 1.108.15 LTS |
| --- | --- | --- |
| 400 | 527 req/s, p50 5.8 ms | 303 req/s, p50 360 ms |
| 800 | 1029 req/s, p50 18.2 ms | 313 req/s, p50 1100 ms |
| 1200 | 1251 req/s, p50 159 ms | 295 req/s, p50 1475 ms |

LLM Proxy used 3.3–3.8 ms of CPU per request and 1.2 GiB of memory; LiteLLM used 24.6–27.2 ms and 5.0–5.6 GiB. Neither gateway failed a request in the 18 runs. Up to about 800 concurrent users the proxy stays within 3% of the upstream itself; at 1200 it serves 80%. A zero-latency upstream isolates gateway cost; real provider latency dominates end-to-end time and shrinks the relative gap.

[Method, percentiles and reproduction steps](https://zwldarren.github.io/llm-proxy/guides/performance.html) · [LLM Proxy vs LiteLLM](https://zwldarren.github.io/llm-proxy/guides/litellm-alternative.html) · [Load-test harness](loadtest/README.md)

## What it supports

| Client protocol | Endpoint |
| --- | --- |
| OpenAI Chat Completions | `POST /v1/chat/completions` |
| OpenAI Responses | `POST /v1/responses` (+ retrieve, delete, cancel, input items, compact, SSE and WebSocket) |
| Anthropic Messages | `POST /v1/messages` (+ `POST /v1/messages/count_tokens`) |
| Cohere-compatible rerank | `POST /v1/rerank` (alias `POST /v2/rerank`) |
| Evaluation | `POST /v1/systemone` · `POST /v1/decisions` |
| OpenAI-compatible utilities | `/v1/embeddings` · `/v1/images/generations` · `/v1/images/edits` · `/v1/audio/speech` · `/v1/audio/transcriptions` · `/v1/audio/translations` · `/v1/models` |

Built-in adapters cover OpenAI, Anthropic, Gemini, DeepSeek, xAI, Qwen, Moonshot, MiniMax, Z.ai, Mistral, Cohere, OpenRouter, Chutes, NanoGPT, Ollama, vLLM, SGLang, the OpenCode Zen/Go lanes, the System One (`typesafe`) evaluation provider, and a generic `openai-compatible` type. Native passthrough forwards Anthropic or Responses requests verbatim when the upstream speaks the same protocol. See the [capability matrix](https://zwldarren.github.io/llm-proxy/api/endpoints.html#capability-matrix) for which provider serves which modality.

The proxy also hosts MCP servers at `/servers/<name>/mcp` with the same keys, budgets, and logs as model traffic, and intercepts `web_search` tool calls through SearXNG, Ollama, or a hosted search API.

## Quick start

### Prerequisites

| Installation path | Requirements |
| --- | --- |
| Docker Compose (recommended) | Docker Engine 24+ with Compose v2 (no local Python required) |
| From source | Python **3.15+**, [uv](https://docs.astral.sh/uv/), and [bun](https://bun.sh) to build the admin UI |

### Docker Compose

```bash
git clone https://github.com/zwldarren/llm-proxy.git
cd llm-proxy
echo "POSTGRES_PASSWORD=$(openssl rand -hex 16)" > .env
docker compose up -d
```

This starts the proxy with PostgreSQL 18 and Redis 8. You can replace the generated password with your own `POSTGRES_PASSWORD` in `.env`; Postgres applies it when it initializes the volume. Without `.env`, the development default is `llmproxy`.

Confirm the proxy is ready before opening the console:

```bash
curl -fsS http://localhost:8080/api/health/ready
# {"status":"ready","timestamp":"..."}
```

### From source

```bash
uv sync
uv run llm-proxy --build-frontend
```

The server listens on `http://localhost:8080`; change it with `--host` and `--port`. SQLite is used by default. Set `DATABASE_URL` for PostgreSQL. All CLI flags are listed in the [installation guide](https://zwldarren.github.io/llm-proxy/getting-started/installation.html#server-options).

### First run

Open **http://localhost:8080** and create the first admin account. Then add a provider, check its model mappings and pricing, and create an API key under **Access → API Keys**. Clients authenticate with that key; console logins do not work on `/v1/*`.

Until the proxy answers its first request, the Usage page shows a four-step checklist
for that chain (provider, model, API key, test request) and ends with a copyable curl
for the model you mapped.

[First setup](https://zwldarren.github.io/llm-proxy/getting-started/first-setup.html) · [Providers](https://zwldarren.github.io/llm-proxy/admin/providers.html) · [Models & pricing](https://zwldarren.github.io/llm-proxy/admin/models.html)

## Use it from code

Point an existing SDK at the proxy and authenticate with your proxy API key:

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer sk-your-proxy-key" \
  -H "Content-Type: application/json" \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "Hello!"}]}'
```

```python
# OpenAI SDK
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="sk-your-proxy-key")
response = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)
```

```python
# Anthropic SDK
from anthropic import Anthropic

client = Anthropic(base_url="http://localhost:8080", api_key="sk-your-proxy-key")
message = client.messages.create(
    model="auto",
    max_tokens=1024,
    messages=[{"role": "user", "content": "Hello!"}],
)
print(message.content)
```

`model="auto"` (or `fast` / `best`) enables smart routing. A concrete model name goes to its configured provider, with fallback.

Claude Code, OpenAI Codex, OpenCode, Pi, OMP, and Hermes Agent work through the proxy with a base URL and an API key. Copy-paste configs are in [Connect an AI Agent](https://zwldarren.github.io/llm-proxy/getting-started/connect-an-agent.html).

## Configuration

The admin console stores providers, models, pricing, logging, rate limits, CORS, web search, smart routing, resilience, per-account tracing, MCP security, and console sign-in policy in the database. Changes apply immediately.

Environment variables are read once at startup. They cover database and Redis connections, the HTTP client pool, worker count, `LOG_LEVEL`, `TRUSTED_PROXIES`, batch-writer tuning, and optional `JWT_SECRET` / `ENCRYPTION_KEY` overrides. When unset, both secrets are generated and stored in the database on first run.

See the [environment reference](https://zwldarren.github.io/llm-proxy/reference/environment.html) for the complete variable list. [`.env.example`](.env.example) lists the same keys with defaults.

## Operations

Rate-limit windows, account lockout, and circuit-breaker state are per-process. Auto worker selection scales past one process only on PostgreSQL, and the shipped Compose file enables Redis so limits are shared. With Redis rate limiting off, set `UVICORN_WORKERS=1`.

HSTS is on by default. Set `TRUSTED_PROXIES` to your actual proxy networks; it replaces the default RFC1918 ranges rather than extending them.

The database holds the JWT secret and the encrypted provider keys. Losing it means losing both. Migrations run on startup.

See [Reverse proxy & TLS](https://zwldarren.github.io/llm-proxy/deployment/reverse-proxy.html) and [Upgrades & backups](https://zwldarren.github.io/llm-proxy/deployment/upgrades.html).

## Documentation

The [documentation site](https://zwldarren.github.io/llm-proxy/) is available in [English](https://zwldarren.github.io/llm-proxy/) and [Simplified Chinese](https://zwldarren.github.io/llm-proxy/zh/). The admin console also ships in English and 中文.

| Section | Contents |
| --- | --- |
| [Getting started](https://zwldarren.github.io/llm-proxy/getting-started/installation.html) | Installation, first-run setup, client and coding-agent connections, core concepts |
| [Deployment](https://zwldarren.github.io/llm-proxy/deployment/docker.html) | Docker Compose, PostgreSQL and Redis, reverse proxy, upgrades, troubleshooting |
| [Admin console](https://zwldarren.github.io/llm-proxy/admin/overview.html) | Usage and logs, providers, models and pricing (including bulk import), API keys, users, MCP, server settings |
| [API reference](https://zwldarren.github.io/llm-proxy/api/) | Authentication, endpoints, streaming, tools and web search, OpenAPI, errors |
| [Guides](https://zwldarren.github.io/llm-proxy/guides/cost-control.html) | Cost control, monitoring and alerting, security hardening, performance benchmarks |
| [Reference](https://zwldarren.github.io/llm-proxy/reference/environment.html) | Environment variables and FAQ |

Release history: [CHANGELOG.md](CHANGELOG.md).

## More screenshots

| | |
| --- | --- |
| ![Request logs](docs/screenshots/logs.png) | ![Providers](docs/screenshots/providers.png) |
| ![Models & pricing](docs/screenshots/models.png) | ![API keys](docs/screenshots/api-keys.png) |
| ![Chat playground](docs/screenshots/chat.png) | ![MCP servers](docs/screenshots/mcp-servers.png) |

## Development

```bash
uv sync
uv run llm-proxy-dev        # backend :9911 + Vite :5173 (requires bun)
```

Verification, in this order:

```bash
uv run ruff check --fix && uv run ruff format && uv run ty check && uv run pytest
```

Documentation site:

```bash
cd docs && bun install
bun run docs:dev            # http://localhost:9912/llm-proxy/
bun run docs:build
```

The repo ships a `.pre-commit-config.yaml` that runs the same ruff and ty checks before each commit (`pre-commit install`). Architecture notes and ADRs live in [`docs/adr/`](docs/adr/); the public site excludes them.

Stack: Python 3.15, FastAPI, SQLAlchemy + Alembic, Redis (optional), httpx2, Vue 3, Vite, TypeScript, Tailwind CSS v4, shadcn-vue, Pinia, and vue-i18n.

## Contributing

Issues and pull requests are welcome. Start with an issue describing the behavior you want to change, then follow the development and verification steps above. Keep docs in sync with behavior: user docs live in `docs/`, and every runtime default you touch should also appear in `docs/reference/environment.md` or the matching admin page.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full workflow.

## Security

Do not open a public issue for a vulnerability. Report it privately through [GitHub Security Advisories](https://github.com/zwldarren/llm-proxy/security/advisories/new); see [SECURITY.md](SECURITY.md) for scope and response expectations.

## License

MIT. See [LICENSE](LICENSE).
