---
title: LLM Proxy vs LiteLLM
description: Compare LLM Proxy and LiteLLM on throughput, latency, memory footprint, live database configuration, MCP hosting, and coding-agent compatibility, plus how to switch.
---

# LLM Proxy vs LiteLLM

Both LLM Proxy and LiteLLM solve the same core problem: putting a unified gateway in front of multiple LLM providers with API keys, budgets, retries, and fallback. They make different tradeoffs in runtime architecture, configuration management, and throughput per core.

This page compares the two projects directly and shows how to switch an existing client or coding agent from LiteLLM to LLM Proxy.

## Quick comparison

| Dimension | LLM Proxy | LiteLLM |
| --- | --- | --- |
| Primary shape | Dedicated self-hosted gateway + Vue 3 admin console | Python SDK (`litellm.completion`) + proxy server |
| Gateway throughput (8 cores, 1200 users) | 1251 req/s, p50 159 ms | 295 req/s, p50 1475 ms |
| Peak memory (8 workers) | 1.2 GiB | 5.0–5.6 GiB |
| CPU per request | 3.3–3.8 ms | 24.6–27.2 ms |
| Configuration workflow | Database-backed, edited live in the admin console without restart | YAML config file (`config.yaml`) and/or DB |
| Client protocols | OpenAI Chat Completions, OpenAI Responses (SSE + WebSocket), Anthropic Messages, Cohere rerank | OpenAI-compatible + pass-through endpoints |
| Local smart routing | Built-in `auto` / `fast` / `best` local classifier (no LLM call) | External / semantic router setup |
| MCP hosting | Built-in stdio/HTTP MCP proxy at `/servers/<name>/mcp` with shared keys and budgets | Separate / gateway MCP config |
| Coding agent presets | Documented configs for Claude Code, Codex, OpenCode, Pi, OMP, Hermes Agent | Generic base URL setup |
| License | MIT | MIT (with enterprise-gated features) |

## Performance and resource usage

In a reproducible load test measured on 2026-11-24 against `LiteLLM 1.108.15 LTS` (8 CPUs, 8 workers, shared PostgreSQL 18 and Redis 8, zero-latency fake upstream, equal mix of streaming and non-streaming `/v1/chat/completions`):

| Concurrent users | LLM Proxy | LiteLLM 1.108.15 LTS |
| --- | --- | --- |
| 400 | 527 req/s · p50 5.8 ms · 1.2 GiB | 303 req/s · p50 360 ms · 5.0 GiB |
| 800 | 1029 req/s · p50 18.2 ms · 1.2 GiB | 313 req/s · p50 1100 ms · 5.5 GiB |
| 1200 | 1251 req/s · p50 159 ms · 1.2 GiB | 295 req/s · p50 1475 ms · 5.6 GiB |

LiteLLM saturates 8 CPU cores around 300 req/s (~25 ms CPU per request), turning extra concurrency into queue latency. LLM Proxy stays around 3.3–3.8 ms CPU per request and keeps memory flat at 1.2 GiB across all three concurrency levels.

Real provider latency dominates end-to-end response time when upstream models take seconds to answer, so gateway latency matters most under high concurrency, fast local models (vLLM / SGLang / Ollama), or strict memory budgets. See [Performance & Benchmarks](./performance.md) for the full methodology and reproduction commands.

## When to choose LLM Proxy

- **You want a lighter self-hosted gateway.** Running 8 workers in ~1.2 GiB instead of 5+ GiB leaves room for other workloads on the same host.
- **You manage models, keys, and budgets in a UI.** Providers, priority-ranked model mappings, bulk model imports, `models.dev` price sync, USD budgets, and per-account tracing live in the database and take effect immediately.
- **You run AI coding agents across mixed upstreams.** Claude Code (`/v1/messages`), OpenAI Codex (`/v1/responses`), and OpenCode (`/v1/chat/completions`) work side by side against Anthropic, OpenAI, Gemini, DeepSeek, Qwen, Ollama, or vLLM.
- **You host internal MCP servers.** Expose stdio or HTTP MCP servers at `/servers/<name>/mcp` under the same API keys, allowlists, rate limits, and logs as model requests.

## When LiteLLM fits better

- **You need an in-process Python library.** LLM Proxy runs as a standalone HTTP/WebSocket gateway service, not an in-process SDK wrapper like `litellm.completion()`.
- **You depend on a provider or callback LiteLLM already wraps.** LiteLLM supports a wider long tail of niche providers and third-party callback integrations out of the box.

## Switching from LiteLLM

1. **Start LLM Proxy with Docker Compose:**

   ```bash
   git clone https://github.com/zwldarren/llm-proxy.git
   cd llm-proxy
   echo "POSTGRES_PASSWORD=$(openssl rand -hex 16)" > .env
   docker compose up -d
   ```

2. **Add providers and models in the console:** Open `http://localhost:8080`, create your admin account, add upstream providers under **Providers**, and import or map your model names under **Models**.
3. **Create API keys and point clients at port `8080`:** Replace your LiteLLM base URL (`http://your-host:4000/v1`) and virtual key with `http://your-host:8080/v1` (or `http://your-host:8080` for Anthropic-wire clients like Claude Code) and a key from **Access → API Keys**.

See [Connect a Client](../getting-started/connect-a-client.md) and [Connect an AI Agent](../getting-started/connect-an-agent.md) for SDK and coding-agent snippets.
