# 0073 — Provider key ring

## Status

Accepted (2026-12).

## Context

A provider held one encrypted `api_key`, and every adapter captured it when the
adapter was constructed for a request. Operators commonly have several keys for
the same upstream — separate accounts with their own quotas, or a secondary key
to rotate in while the primary is rate-limited or out of credit. The mapping
already has `priority` and `weight` (ADR-0054, ADR-0061), and the selection
strategies already spread traffic across mappings; putting each account under a
separate provider would fragment mappings, duplicate model configuration and
change the priority/weight topology.

Key rotation also has to share the request's conversation affinity: multi-turn
agent traffic pays for a cold prompt cache when a turn lands on a different key,
while non-conversation traffic should spread evenly across keys. A key failure is
usually credential-specific (`401`, `402`, `403`, `429`), unlike a provider outage
(`5xx`, transport errors), so a bad key should not open the mapping's circuit
breaker or consume the provider fallback budget.

## Decision

- **Storage and API.** `provider_api_keys` stores one row per key with a stable
  `id`, `provider_id`, optional `label`, encrypted `api_key`, `weight` (default
  `1`, `0` = last resort) and `enabled`. Rows seed from the legacy
  `providers.api_key` on migration; `providers.api_key` mirrors the first key for
  older readers. `ProviderConfig` carries the same list, falling back to the
  singular field only when no rows exist. Create/update accept either `api_key`
  or `api_keys` (both in one request is a validation error). Updating sends the
  full desired list: an existing `id` keeps its stored secret unless a new value
  is supplied, omitted ids are deleted, and new entries require a secret.
- **Selection lives inside the chosen provider.** Mapping priority, mapping weight
  and cross-provider fallback order are unchanged. After a mapping is selected and
  before its adapter is built, the provider's key ring is ordered:
  - conversation-keyed requests use deterministic weighted rendezvous hashing
    (`-ln(u) / w`), so a conversation stays on one key and weights split traffic
    across conversations with no Redis round trip;
  - requests without a conversation key rotate the head with a process-local
    smooth weighted round-robin counter.
  Disabled keys are excluded; zero-weight keys are tried only after positive-weight
  keys. The selected key (and its id/label) travels on `ProviderSelectionResult`
  and into `build_provider_adapter`, so every adapter and outbound path uses the
  same resolver.
- **Failover and cooldown.** Key-level errors (`401`/`403` 900 s, `402` 300 s,
  `429` with upstream `Retry-After` capped at 1800 s or 60 s default; defaults get
  ±10% jitter) cool that key in a process-local store keyed `provider:key_id`.
  `plan_fallback` gains `RETRY_NEXT_KEY`: the request cools the key, takes the
  next key of the same mapping, builds a new adapter and retries without rebuilding
  the request. Key retries are recorded in `key_attempts`, do not consume
  `max_fallback_attempts`, do not add to `fallback_count`, and never open the
  mapping breaker. Provider-wide failures (`5xx`, transport, stream interruption)
  go straight to provider fallback. Request errors do not rotate keys. A stream
  never switches key after the first byte reaches the client.
- **State lifecycle.** Cooldown and rotation state are process-local, like the
  breaker and latency stores, and pruned on config reload for removed keys or
  providers. Rotation state resets when a ring's membership or weights change.
  Replacing a key's secret clears that key's cooldown. Provider details expose each
  key's current-worker cooldown and a reset endpoint clears it.
- **Edge paths.** Realtime rotates keys while establishing the upstream
  connection, then stays on the selected key. Batch binds the key chosen at
  submission and reuses it for polling/results; the job row stores
  `provider_key_id` / `provider_key_label` so a later poll never switches
  accounts. Key-level submit failures before the upstream job exists rotate keys,
  afterward the job fails rather than resubmitting under another account.
  Internal calls (judge, System One, token counting) and model discovery use the
  same ring and record key cooldowns while keeping their read-only breaker
  semantics. `openai-chatgpt` OAuth providers do not use API keys; web search has
  its own credential configuration and is out of scope.
- **Observability.** `request_logs` and `usage_records` gain nullable
  `provider_key_id` and `provider_key_label` columns; logs also carry
  `key_attempts` metadata. `batch_jobs` carries the same two columns to persist
  the submission key binding. Labels are display-only and plaintext keys are never
  logged.

## Alternatives considered

- **Make every key a separate provider mapping.** Reuses existing weight and
  fallback, but changes mapping identities, multiplies configuration, and forces
  operators to duplicate pricing/model rows. Keys belong to one credential set.
- **Rotate per request inside the adapter.** Simpler for outbound coverage, but
  spreads selection, cooldown and budget accounting across adapters and cannot
  coordinate with provider fallback classification or log attribution.
- **Redis-shared cooldowns and global counters.** Consistent across workers at the
  cost of a network round trip on every request and a new failure dependency. The
  breaker and stats already make the process-local trade-off; cooldowns match it.
- **Proactive per-key RPM or concurrency limits.** Would avoid some upstream 429s
  but needs accurate cross-worker accounting and per-key quota semantics. This
  change reacts to upstream 429s and leaves a selection filter seam for later.

## Consequences

- Existing single-key providers keep working; migration copies their key into the
  ring and the legacy reveal endpoint still returns the first key.
- Long agent conversations keep one key per conversation, so prompt caching is
  preserved; load spreads across conversations and across workers statistically.
  Non-conversation traffic rotates strictly by weight per worker.
- Key-level failures rotate within the provider without exhausting fallback
  attempts; all keys cooling makes the mapping unavailable for the request and
  falls through to the next provider.
- Logs and usage rows can be attributed to a key by id and label; historical rows
  before this change have null key columns.
