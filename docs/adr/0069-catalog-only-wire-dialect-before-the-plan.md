# The gateway's per-model dialect is resolved before the plan, from data only

## Status

Accepted (2026-12). Supersedes the resolution order (learned correction →
catalog → model-id heuristics) and the "remember the fallback's winner" rule
of [ADR-0037](0037-opencode-per-model-dialect.md); the route-by-model decision,
the lane split, the header and session rules stand.

## Context

ADR-0037 made the OpenCode gateway's wire dialect a per-request decision and
gave it a three-step resolution: a process-wide learned correction, then the
models.dev catalog, then model-id prefix heuristics compiled from a snapshot of
that catalog. The heuristics existed for "the catalog-unavailable window".

Three things went wrong with that arrangement, and they compound.

**A wrong guess is silent, not loud.** The gateway serves every model on Chat
Completions — that is what makes it a universal fallback — so guessing "chat"
for a model that is really Responses does not fail. It succeeds on the wrong
wire. Muse Ember 1.1 (`muse-ember-1.1-free`) is such a model: Responses-native,
and on the gateway's Chat Completions bridge its multi-turn tool sessions end
after a pre-tool commentary turn with `finish_reason: stop`, zero tool calls and
sometimes garbled text. The symptom is indistinguishable from a model that
simply ended its turn, which is exactly what the proxy reported for weeks.

**The heuristics were incomplete by construction.** The compiled rule table
carried `muse[-_.]spark` but not `muse[-_.]ember`, because it was written before
that model existed. That is the design, not a bug in the table: a name pattern
is a snapshot of the catalog, and the catalog grows weekly.

**The sync/async split made the degraded path permanent.** The streaming plan
(`plan_conversion`, including the adapter's `native_streaming_veto`) is
synchronous and runs before the adapter's async entry points. It could only
read a warm cache. But the cache was warmed *by those async entry points* —
which a chat client never reached, because the chat fast path forwards the
client's raw body natively and skips them. The first request of a process
therefore resolved from heuristics, and every later request did too: the
catalog was never fetched at all. The learned correction made this worse when
it fired, pinning the wrong wire for the process lifetime.

## Decision

**The catalog is the only dialect authority.** The model-id prefix table is
deleted, along with the learned-correction table. `provider.npm` → dialect
mapping in the catalog module stays, because it is models.dev's own data rather
than a pattern of ours.

**Resolution happens before any plan, in the pipeline.** A new per-provider
stage, `ProviderWireStage`, leads
`create_per_provider_stages()`. It awaits a new adapter hook,
`BaseAdapter.resolve_provider_wire(request)`, which the gateway adapter
implements as "load the catalog (single flight, TTL-cached), look the model up,
record the answer". The answer is stored as a request fact
(`InternalRequest.provider_dialect`) because a provider fallback re-runs the
stage against the new provider, and the re-run must overwrite it.

**"Unresolved" is a state, not a dialect.** A catalog miss (no entry, or the
catalog is unreachable) leaves `provider_dialect` unset. The native-stream veto
treats that as "not chat" — the turn takes the converted path, which re-resolves
and can still fall back — instead of forwarding it onto the universal wire.
Building a body still needs *some* dialect, and there
`DEFAULT_DIALECT = CHAT` applies: it is a documented property of the lane
("every text model also works through the other APIs"), not a guess about the
model.

**A rejected dialect is retried, not remembered.** A model-flavored 400/404
still walks the fallback chain for that request only. Persisting the winner was
a second source of truth that could outlive a catalog correction, which is the
failure this ADR removes.

**The terminal finish reason is recorded on the row.** A turn's token counts
cannot say whether the model finished or the gateway cut it, and the stored
stream body cannot either (a truncated turn simply stops). `EventContext` gains
`record_finish_reason()`, written by every tier — converted streams from the
transformer, native streams from the terminal frame, non-streaming responses
from the response object — and lands in `log_metadata` as `finish_reason`, with
the upstream's own reason as `native_finish_reason` when it reports one
(OpenRouter's `native_finish_reason`, a Responses
`incomplete_details.reason`).

## Consequences

- A model added to models.dev today routes correctly with no code change, and
  a model *removed* from the catalog degrades to the universal wire explicitly
  rather than to a stale pattern.
- The catalog fetch is on the request path for gateway provider types. It is
  process-wide cached (6h positive, 5m negative) and single-flight, so this is
  one fetch per worker per window; a failure degrades to "unresolved", never to
  an error.
- A chat client on a Responses-native model now takes the converted path — an
  extra translation, and the behavior upstream projects fixed by pinning the
  model to Responses.
- Diagnostics no longer require response-body capture: `finish_reason` and
  `native_finish_reason` are on the row.
- The request fact is provider-scoped, so it must never be read as "the model's
  dialect" outside the attempt that resolved it.
