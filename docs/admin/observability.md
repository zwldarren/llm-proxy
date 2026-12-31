---
description: "Inspect request logs, token/cost usage charts, audit trails, and per-account tracing to Langfuse, OpenTelemetry, or LangSmith."
---

# Logs, Usage & Tracing

Every request through the proxy produces a log row and a usage record.
Administrative and security events also produce a tamper-evident audit entry.

![Request logs](../screenshots/logs.png)

## Proxy Logs

**Logs → Proxy Logs** lists one row per request with timestamp, key/user, model,
provider, status, TTFT, duration, tokens, and cost. The list refreshes while it is
open; **Pause auto-refresh** stops it.

- `/` focuses the search box, `j` / `k` (or `↓` / `↑` once a row is focused) move
  through the rows, and `Enter` opens one.
- The **4xx/5xx** and **Fallback** quick filters preselect those rows, and the trace
  badge narrows the list to one trace.

### The log detail sheet {#log-detail}

The sheet opens over the list and keeps the current filtered set, so you can step
through requests during an incident without closing it:

![Log detail sheet](../screenshots/log-detail.png)

| Control | What it does |
| --- | --- |
| **Previous / Next** | Move to the neighbouring row. `k` / `j` or `[` / `]` do the same |
| **Expand panel** | Widen the sheet to 1440 px; the choice is remembered in this browser |
| **Request/Response layout** | Side-by-side or stacked, also remembered |
| **Formatted / Raw** | Parsed view (messages, tool calls, images, audio) or the exact JSON |
| **Filters** | Narrow conversation messages or output items on a long request |
| **Request / Response headers** | Collapsed rows; expand them to inspect the wire headers |
| **Copy** | Copy the request ID, the trace ID, or any text block |
| **Rate this routing** | Feedback on a smart-routed decision: good, too weak, or overkill |

The sheet heading names the subject (model, audit action, MCP server, or search
query) and the header carries the request and trace IDs with their copy buttons. The
body shows request and response payloads, retry and fallback attempts, and the routing
decision for smart-routed requests.

### Row fields {#log-fields}

| Field | Notes |
| --- | --- |
| `status_code` | Upstream or proxy status. `499` means the client disconnected mid-request and the upstream call was cancelled |
| `trace_id` | Correlation ID sent to the tracing backend (32-character hex ID). Clicking the trace badge in a row filters the list to all rows in that trace |
| `ttft_ms` | Time to first token (streaming) |
| `response_time_ms` | Total duration |
| Token counts | Prompt, completion, total; cache creation/read; cached prompt; audio in/out |
| `cost_usd` / `cache_savings_usd` | Billed cost and net cache saving (reads saved minus write premiums) |
| `fallback_count` | Number of provider switches before a provider answered (`0` = none) |
| `log_metadata` | Fallback/retry attempts, routing details, `provider_model_name`, and the terminal `finish_reason` / `native_finish_reason` (see below) |
| `client_ip`, `user_agent`, `auth_method` | Client attribution |
| Bodies | JSON, or `{"$binary": true, "size": N}` for binary payloads. Streaming responses are reassembled into non-streaming JSON unless **Log Raw Stream** is on |

Reported `0` values are kept distinct from unreported values: `0` means the provider
reported zero (such as a fully cached prompt or free request), while unreported
values display as `-` with a "Not reported" tooltip.

### Terminal finish reason

`log_metadata` records how the turn ended. `finish_reason` is the reason the
client saw (`stop`, `length`, `tool_calls`, an Anthropic `max_tokens`, a
Responses `incomplete`), and `native_finish_reason` carries the upstream's own
reason when it reports one (`MALFORMED_RESPONSE`, `max_output_tokens`). The value
is taken from whichever tier served the request, so a truncated or filtered turn
stays distinguishable from one the model finished even with bodies turned off.

You can filter logs by search text, date range, status code or range, model,
provider, user, API key, endpoint, log type, `had_fallback`, and `trace_id` (via the
trace badge or `/logs?trace_id=<id>`). Non-admins only see their own rows.

### Privacy controls

Configured in [Settings → Log Management](settings.md#log-management):

- **Log Input/Output** (default **off**): master switch for storing request/response
  bodies. When off, rows still record status, tokens, cost, routing, headers, and
  diagnostic error reasons (including per-attempt fallback/retry errors), while
  request/response bodies, upstream error bodies, MCP arguments/results, and
  web-search queries/results are stored as `{"_bodies_disabled": true}`.
  `x-log-full: true` cannot override this switch.
- **Body Sampling Rate** (default `1.0`): fraction of requests whose bodies are
  stored when **Log Input/Output** is on. Sampled-out bodies are stored as
  `{"_sampled_out": true}` while metadata is still recorded. `x-log-full: true`
  forces capture for one request.
- **Log Raw Stream** (default **off**): when off, streaming responses (including
  native-passthrough streams) are reassembled into non-streaming JSON, which is much
  smaller, masked, and searchable. Generic image streams keep raw frames. When on
  (or with `x-log-full: true`), raw SSE frames are stored verbatim and are not
  key-masked (only bounded by **Max Logged Body Bytes**).
- **Max Logged Body Bytes** (default 1 MiB; `0` = unlimited): bodies larger than the
  cap are stored as `{"_truncated": true, "size": N}`. Applies even with
  `x-log-full: true`.
- **Mask Sensitive Data** (default **on**): masks credentials in headers, bodies,
  and MCP/tool arguments (`***` for values ≤ 8 chars; first 3 and last 4 chars for
  longer values). Add custom field names via **Extra Sensitive Keys**. Admin audit
  payloads are always masked.
- **Log Retention Period** (default 30 days; `0` = forever): deletes expired request
  logs and usage records; audit rows use **Audit Retention Days** when set. The sweep
  runs at startup and daily, and changing the window sweeps immediately. Manual
  **Cleanup Logs** prunes request logs (including audit rows) and usage records by age,
  and **Delete all history** wipes both tables regardless of age. Audit retention and
  **Batch Retention Period** (default 30 days) can be configured separately.

### Rejected requests

Requests rejected before reaching a provider still appear in Logs:

- Invalid API keys and IP lockouts are recorded in **Audit Logs**.
- Per-key rate limits (429), budget caps (429/503), and model restrictions (403) are
  recorded with status, headers, and reason, without request bodies. Repeated
  rejections for the same key and status within a short window are collapsed into
  one row with a `suppressed_since_last` count in metadata.

## Usage analytics

The **Usage** dashboard shows four main figures (requests, cost, tokens, success
rate), a second row for latency and TTFT, throughput, token split, and cache
efficiency (including estimated savings), then the provider corridor chips, a
compact plans & quota summary strip for admins, the token and trend charts, and
the per-provider and per-model tables. Full subscription quota and balance details
live in **Plans & quota** on **Providers**.

- Until the proxy has answered its first request, the page shows a four-step checklist
  (provider, model, API key, test request) with the count for each step. The last step
  gives you a copyable `curl` for the model you mapped. The first request replaces the
  checklist with the dashboard; **View dashboard anyway** switches earlier. An empty
  range shows the selected range name with actions to widen the range or clear the
  model filter, and never means the instance is unconfigured.
- Presets and custom date ranges use the browser's local timezone: **Last 24 hours**
  is a rolling 24-hour window, and **Last 7/30/90 days** run from local midnight to
  now. Hourly buckets are used up to a 36-hour span and daily buckets beyond that.
  The selected range and model filter are kept in the URL so reloading or sharing
  the link keeps them.
- The trends chart switches between **Area** and **Bar**, plots requests, cost, or
  tokens, and caps the model series with **Top N**. Token breakdown separates cached
  input, cache writes, uncached input, and output.
- Clicking a model row in **By model** (or picking one in the header selector) filters
  the whole dashboard to that model; an inline chip above the KPIs clears the filter.
- The provider chips above the charts and **Fallback logs** (which shows the fallback
  count) open **Logs** filtered to that provider or to fallback requests, keeping
  the current date range and model filter. Clicking the success-rate card's **View
  errors** opens **Logs** filtered to 4xx/5xx responses for the same range.

Every figure reflects the selected range, with breakdowns by provider, model, and day.

- Usage records share the **Log Retention Period** window and are deleted at the same
  cutoff when you run manual **Cleanup Logs**.
- Completed batch jobs and routing-judge calls are included in spend, budgets, and
  per-key model breakdowns, while request counts and success rate count only direct
  client requests.
- Client disconnects are logged as **499** and counted as cancelled requests. They stay
  in the request total but are excluded from the success rate and its health tier, so a
  range containing only cancellations shows **N/A**.
- Latency and throughput metrics are averages. Cache savings require
  `cached_read_cost_per_1m` on the model and report net savings (read savings minus
  write premiums), which can be negative on write-heavy turns.

## Audit Logs

Administrative and security events (logins, member and key management, provider key
reveals, and admin configuration changes) are written to a hash-chained audit log so
tampering or deletions are detectable.

The list and the detail sheet take an event's label from the backend's classification
(action category, resource type, outcome), so the same event reads the same in both
places. Rows written before that classification fall back to the HTTP method's verb
and the endpoint's resource segment.

Click **Verify Integrity** in **Logs → Audit Logs** (admin only) to recompute the
chain and check for any errors. Audit rows are admin-only.

## MCP Calls, Web Search and Judge Calls tabs

| Tab | Contents |
| --- | --- |
| **MCP Calls** | One row per MCP operation: server, operation, resource type/name, masked arguments/result summary, status, duration |
| **Web Search** | One row per intercepted search: query, provider, status, result count, max uses vs. current use |
| **Judge Calls** | One row per routing-judge call: judge model, provider, resolved upstream model, tokens, cost, status, duration, and verdict metadata, linked to `parent_request_id` |

Judge rows are written before the parent request finishes, so they are still
accounted for if the parent fails. They do not store request bodies.

## Tracing {#tracing}

Tracing is **per user** (**Account → Preferences → Tracing**). Each user configures
their own backends, which only receive that user's requests. Three backends are
built in:

| Provider | Sends traces to | Transport | Credentials |
| --- | --- | --- | --- |
| `langfuse` | Langfuse cloud or self-hosted instance | Langfuse SDK | public + secret key |
| `otel` | Any OTLP collector (Tempo, Jaeger, Phoenix, Grafana, etc.) | OTLP/HTTP or gRPC | optional `Authorization` header / gRPC metadata |
| `langsmith` | LangSmith's OTLP gateway | OTLP/HTTP | API key, optional project and workspace ID |

Each backend has a **sample rate** (0.0–1.0) and a **send content** policy:

- `full` (default): exports prompt and completion content.
- `inherit`: follows **Log Input/Output** and **Mask Sensitive Data** (no content
  when bodies are off; masked content when masking is on).
- `none`: never exports prompt or completion content (usage, cost, model, timing,
  and metadata are still exported).

Secrets are masked after saving; re-saving the form keeps stored secrets. Non-admin
users cannot point a collector at private addresses unless the host is in
`HTTP_ALLOWED_HOSTS` (see [Security](../guides/security.md)).

### What is exported

- **Chat** (OpenAI, Anthropic, Responses): messages/tools as input, assistant
  message and tool calls as output, plus a tool observation per tool call.
- **Embeddings**: input texts and response summary (`count`, `dimensions`, `model`,
  and a preview of the first vectors).
- **Rerank**: query and documents (up to 20 documents, 2000 chars each) and ranked
  results.
- **Images & Audio**: prompts/parameters or file metadata as input; result URLs,
  media type/size, or transcripts as output. Binary payloads are never exported.
- **System One / Decisions**: evaluation state/input and questions as input; answers
  as output.
- **Usage & metadata**: token breakdowns (including cache, audio, and reasoning),
  cost, latency, TTFT, provider, endpoint, and fallback/retry counts.
- **OTLP & LangSmith**: exports OpenTelemetry GenAI attributes (`gen_ai.*`),
  OpenInference `input.value`/`output.value`, and `llm_proxy.*` attributes.
  LangSmith uses HTTP only and exports each request as its own root run.

To correlate a trace with a request, send `x-langfuse-trace-id` or `x-trace-id` (32
hex chars). The proxy echoes the trace ID on responses and stores it on the log row
as `trace_id`.

### When a backend rejects a batch

Rejected trace batches are summarized in the proxy log at most once every five
minutes:

- `401`: invalid credentials. Check the Langfuse public/secret key pair or the OTLP
  `Authorization` header.
- `403`: credential not valid for this host. Check regional `base_url` for Langfuse,
  or workspace/organization headers (`X-Tenant-Id` for LangSmith).
- `404`: OTLP/HTTP endpoints must include the full traces path (`…/v1/traces` or
  `…/otel/v1/traces`).
- `413`: batch exceeded the collector's request-size limit.
- Connection error or timeout: the collector is unreachable from the proxy.

## Related

- [Settings](settings.md#log-management): retention, masking, sampling
- [Cost Control](../guides/cost-control.md): turning usage data into budgets
