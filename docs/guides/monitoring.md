---
description: "Monitor LLM Proxy health, readiness probes, provider stats, circuit breaker status, and cursor-paginated logs for alerts and dashboards."
---

# Monitoring & Alerting

LLM Proxy exposes health and traffic data through its API so you can build dashboards and alerts on top of them.

## Health

| Endpoint | Use |
| --- | --- |
| `GET /api/health` | Full snapshot of database and Redis status; always returns HTTP 200 |
| `GET /api/health/ready` | Returns **503** when not ready; use for load balancer and orchestrator readiness probes |
| `GET /api/health/live` | Always returns 200; use for liveness probes |

```bash
curl -s http://localhost:8080/api/health/ready | jq .
```

## Traffic and reliability

| Signal | Where |
| --- | --- |
| Requests, cost, tokens, success rate | `GET /api/logs/usage-stats` or the **Usage** dashboard |
| Average response time, average TTFT, tokens/second, cache savings | Same response (`summary`) |
| Provider/model breakdown, daily series | `by_provider`, `by_model`, `daily_usage` |
| Error rate by status | `GET /api/logs?status_code=…` or `status_code_from`/`status_code_to` |
| Retries and fallbacks | Log metadata: `retry_count`, `fallback_count`, `fallback_providers` |
| Circuit breaker state | `GET /api/config/circuit-breaker` (admin), with reset endpoints |
| Latest log timestamp, existence, and optional total count | `GET /api/logs/stats` (`include_count=false` omits `total`; `exists_only=true` runs a `LIMIT 1` probe returning `has_logs` with `latest_timestamp` and `total` as `null`) |
| Client disconnects | Logs with status **499**; counted in `summary.cancelled_requests` and excluded from the success rate |

`GET /api/logs` accepts `include_count=false` to skip `COUNT(*)` and return `total: null` for adjacent-page prefetches. Its `search` parameter matches metadata columns (`model`, `provider`, `endpoint`, `request_id`, `trace_id`, `user_identity`, `api_key_name`, `error_message`) and does not scan `request_body` or `response_body`.

Usage buckets default to UTC days and hours regardless of server timezone: a `start_date` without an offset selects a UTC day, and `daily_usage` keys are UTC dates. The Usage dashboard passes local wall-clock ISO bounds (with UTC offsets) together with `tz_offset_minutes`, so its presets and buckets follow the browser's local time. API clients can pass `tz_offset_minutes` (offset in minutes, `-840` to `840`) with full ISO `start_date`/`end_date` values to get buckets aligned to a local timezone; omitting it or passing `0` keeps UTC buckets. Hourly buckets also return `bucket_start`, the exact UTC instant when that hour begins.

`summary` also includes `fallback_requests` (endpoint requests in the window with `fallback_count > 0`) and `recorded_requests` (endpoint request count recorded in `usage_records`). On the Usage dashboard, provider and model breakdowns come from `usage_records`, so `total_requests` from `request_logs` can be slightly higher when failed requests were not recorded as usage.

The success rate excludes 499 client disconnects (`summary.cancelled_requests`). It is `null` when every request in the range was cancelled.

::: note Averages, not percentiles
Latency and throughput are reported as averages; there are no p50/p95/p99 endpoints. To compute percentiles, export request logs (`GET /api/logs`, cursor pagination, up to 200 per page) into your own store.
:::

## What to alert on

| Condition | Why |
| --- | --- |
| `/api/health/ready` != 200 | Database is down, or Redis is enabled and unhealthy |
| Status 5xx trending up | Provider failures, timeouts, or configuration errors (502 = upstream/parse error, 504 = timeout) |
| `fallback_count > 0` repeatedly | A preferred provider is degraded |
| Circuit breaker trips | Provider outage; the proxy is already routing around it |
| 499s trending up | Clients or CDNs are timing out; check keepalive settings and CDN timeouts |
| 429 `budget_exceeded` | A client hit its cap (expected limit or runaway loop) |
| 429 `too_many_auth_failures` | Bad key deployed, or probing traffic |
| Audit chain verification fails | Tampering or corruption; investigate immediately |

```bash
# 5xx in the last hour
curl -s "http://localhost:8080/api/logs?status_code_from=500&status_code_to=599&page_size=200" \
  -H "Authorization: Bearer $ADMIN_JWT" | jq '.items | length'

# Audit integrity (admin)
curl -s "http://localhost:8080/api/logs/audit/verify-integrity" \
  -H "Authorization: Bearer $ADMIN_JWT" | jq '{valid, verified_count, errors}'
```

## External systems

| System | Integration |
| --- | --- |
| **Langfuse** | Per-user tracing (Account → Preferences → Tracing). One observation per request with type-specific input/output (chat messages, embeddings, rerank queries/rankings, image prompts/URLs, audio inputs/outputs), plus usage, cost, and user/session IDs |
| **OpenTelemetry (OTLP)** | Per-user tracing to any OTLP collector over HTTP/protobuf or gRPC. One `CLIENT` span per request with GenAI semantic convention attributes, input/output payloads, and `llm_proxy.*` metadata. See [Logs, Usage & Tracing](../admin/observability.md#tracing) |
| **LangSmith** | Per-user tracing to LangSmith's OTLP/HTTP gateway. Same span structure, plus `gen_ai.system`, flattened message attributes, and `langsmith.*` run correlation |
| **Log aggregation** | The proxy does not push logs to external sinks (Redis log shipping is not implemented). Pull from `GET /api/logs` or collect application stdout |
| **Application logs** | `LOG_LEVEL` (startup), `--log-file`, container stdout |

To correlate traces, send `x-langfuse-trace-id` (or `x-trace-id`) on a request so Langfuse uses it as the trace ID. Responses return a trace ID header, and both headers are CORS-exposed for browser clients.

## Operational hygiene

- Request logs and usage records default to 30 days. Audit logs use a separate **Audit Retention Days** setting (empty inherits the log window; `0` keeps them forever), and batch files/jobs use **Batch Retention Period** (default 30 days). Adjust retention in [Settings → Log Management](../admin/settings.md#log-management), or clean up manually with `DELETE /api/logs/cleanup?older_than_days=N` (admin-only; omitting the parameter applies the configured retention window, and request logs, audit rows, and usage records older than the cutoff are pruned together). Add `delete_all=true` to wipe request logs (including audit rows) and usage records regardless of age. Batch files and job rows are not affected by manual log cleanup.
- Keep `sampling_rate` at `1.0` while investigating issues; lower it to reduce storage without losing metadata.
- Usage and logs are stored in the database; see [Upgrades & Backups](../deployment/upgrades.md#backups).
- If you see dropped-record warnings in application logs, increase `LOG_WRITE_QUEUE_SIZE` or `USAGE_WRITE_QUEUE_SIZE` and restart.
