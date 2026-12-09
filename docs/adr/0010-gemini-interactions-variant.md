# Gemini Interactions API variant (config-switch coexistence)

## Status

Accepted (2026-08).

## Context

Google has promoted the Interactions API to GA and recommends it for all new
projects; `generateContent` is now considered legacy but remains fully
supported with no forced migration deadline. The Interactions API is a
different wire dialect: single `POST {base}/interactions` endpoint (streaming
via a body flag), a `steps[]` typed execution timeline instead of
`candidates[].content.parts[]`, a new usage vocabulary
(`total_input_tokens` / `total_output_tokens` / `total_thought_tokens` /
`total_cached_tokens` / `total_tool_use_tokens`), snake_case
`generation_config`, top-level polymorphic `response_format`, and typed
`tools`.

The proxy's two-layer architecture (protocol serializers for the client wire
format, provider serializers for the upstream dialect) makes this a
provider-side change: client protocols (openai / anthropic / openresponses)
and the internal models stay untouched. The Gemini adapter is the only
consumer of the dialect.

## Decision

Adopt a **configuration-switch coexistence** strategy: a new provider
serializer (`serialization/gemini_interactions/`, registered as
`"gemini-interactions"`) implements the same `ProviderSerializer` interface as
the legacy `GeminiProviderSerializer`. The Gemini adapter selects the dialect
per provider instance via `metadata.api_variant`:

```json
{
  "type": "gemini",
  "metadata": { "api_variant": "interactions" }
}
```

- Default (`"generate_content"`, or key absent): current behavior, unchanged.
- `"interactions"`: chat (streaming + non-streaming), TTS (streaming +
  non-streaming), image generation/editing go through the Interactions API.
- Embeddings (`embedContent` / `batchEmbedContents`) and the models list are
  unaffected — they were never part of `generateContent`.

The switch is per provider instance, so operators can grayscale one provider
at a time and roll back instantly by flipping the metadata key. No DB
migration and no admin schema change (`metadata` is a free-form dict); the
admin UI exposes the selector in the provider dialog (advanced tab, Gemini
providers only) and shows an "Interactions" badge on the provider list.

### Stateless mode (`store=false`)

Interactions stores requests by default (`store=true`, 55-day retention on
paid tiers). The proxy defaults the variant to **`store=false`** (stateless,
privacy-friendly). Multi-turn history is replayed as a Step array through
`input`:

- user turns → `user_input` steps
- assistant turns → `model_output` steps
- thoughts → `thought` steps (signature included — stateless replay REQUIRES
  resending thought blocks exactly as received; verified against the live API:
  a `model_output` step in a turn that ends with a tool call must be preceded
  by a `thought` step carrying the signature, so the builder reconstructs one
  from the tool call's cached signature when the client stripped the thought)
- tool calls → `function_call` steps — **the thought signature is REQUIRED on
  this step type too** (verified against the live API 2026-08: the API rejects
  `function_call` steps without it with "Function call is missing a
  thought_signature"). The signature is accepted as a `signature` field on the
  step itself (the OpenAPI spec does not document it; `thought_signature` /
  `thoughtSignature` are rejected as unknown parameters). The response parser
  and streaming converter attach the preceding `thought` step's signature to
  the parsed `ToolUseBlock` (`extra.thought_signature`), and the adapter's
  existing class-level thought-signature cache (keyed by tool call id, shared
  with the legacy dialect) re-attaches it on the next request — the legacy
  cache IS needed here, contrary to the original draft of this ADR.

  When the signature cannot be recovered (clients like codex strip thoughts
  and regenerate call ids on resume/rewind, so the cache misses), the
  conversation builder degrades the trailing unsigned tool turn to a
  `user_input` text step so the request still succeeds — the model loses the
  structured tool-call history but keeps the information. The API validates
  only the current turn (the steps after the last `user_input`) and only its
  FIRST `function_call`, so the check targets that step and the whole turn is
  degraded together (parallel calls included). The fallback is gated on
  Gemini 3 series models: the thought-signatures docs mark the signature
  optional for 2.5, so 2.5 replays keep their structured history (open item:
  verify 2.5 behavior against the live Interactions API).
- tool results → `function_result` steps

`request.extra` may explicitly override `store` (and pass
`previous_interaction_id`, `background`, `labels`, `service_tier`,
`continuation_token`, `webhook_config`) through the existing extra mechanism.
The extra passthrough is a **whitelist** for this variant — Interactions rejects
unknown top-level fields, unlike generateContent. Because the API disables
`previous_interaction_id` and `background` in stateless mode, either extra turns
`store` back on unless the caller explicitly set `store=false` (which then logs
a warning).

### Feature gaps (warn-and-drop, interactions variant only)

The following generateContent features have no Interactions equivalent; they
are logged with a warning and ignored under the new variant (operators that
need them stay on the default variant):

- `params.gemini.cached_content` (explicit caching; the new API has implicit
  caching only)
- `top_k`, `frequency_penalty`, `presence_penalty`, `n>1` (candidateCount)
- `generationConfig.mediaResolution` (resolution is a per-content
  `image/video/document.resolution` field in this dialect, not a
  `generation_config` one)
- `video_metadata` (never used by the proxy; documented only)

`safety_settings` **is** supported by the Interactions API (the create
reference lists `SafetySetting {type, threshold}` with the lowercase
`HarmCategory` vocabulary, and the SDK's `Interaction` carries the field). The
serializer maps the legacy generateContent shape onto it and drops only the
entries with no counterpart (e.g. `HARM_CATEGORY_CIVIC_INTEGRITY`) with a
warning. This supersedes the 2026-08 note that the endpoint had no custom
safety settings.

Structured-output schemas are passed through untouched as standard JSON
Schema (lowercase `type`); the generateContent `sanitize_gemini_schema`
uppercase-subset cleaning is NOT applied.

### Status → finish reason

`interaction.status` maps to the OpenAI finish reason: `completed` → `stop`,
`requires_action` → `tool_calls`, `incomplete` / `budget_exceeded` → `length`,
`requires_continuation` → `length` (Long Decode needs a follow-up request with
`continuation_token`, which the proxy does not chain; the truncation is logged),
`failed` / `cancelled` propagate as errors (ProviderError).

**Override:** the live API reports `requires_action` for function_call
responses in non-streaming mode but `completed` in streaming mode. Both the
response parser and the streaming converter therefore derive the finish
reason from the accumulated output: whenever tool calls are present, the
finish reason is `tool_calls` regardless of the reported status, so the two
modes map consistently. The truncation statuses above win over that override.

### Billing

The new usage vocabulary maps onto the canonical `Usage` record with the same
heuristics as the legacy mapping:

- input = `total_input_tokens` + `total_tool_use_tokens`, EXCEPT when Google
  Search grounding ran (`grounding_tool_count` contains `google_search`) —
  search-grounded tool-use tokens are billed via the per-request search fee;
- output = `total_output_tokens` + `total_thought_tokens` (thinking bills at
  the output rate);
- `total_cached_tokens` → `cache_read_input_tokens`;
- web search requests counted from `google_search_call` steps / the
  `grounding_tool_count` array.

## Amendments (2026-12 doc sync)

A pass against the then-current create-interaction reference, streaming, TTS and
tool-combination pages, plus the generated `interactions` model files, changed
the following:

- **Built-in tool step replay.** Gemini 3+ tool context circulation returns
  built-in calls/results as steps that stateless clients must resend verbatim
  (`google_search_*`, `url_context_*`, `code_execution_*`,
  `mcp_server_tool_*`, `file_search_*`, `google_maps_*`, `tool_search_*`,
  `retrieval_*`, `processing_*`). The parser and streaming converter now cache
  them on the following `function_call` (`extra.gemini_tool_parts`, the same
  cache key the legacy dialect uses for its `toolCall`/`toolResponse` parts)
  and the conversation builder emits them before that call. Response-only
  fields (`status`, `error`, …) are stripped before replay.
- **`tool_choice: validated`.** Combining a built-in tool with a custom
  function enables tool context circulation, whose documented default is
  `validated` and which does not support `auto`; the builder defaults to it
  and coerces an explicit `auto`.
- **`stream_function_call_arguments`.** Streaming chat requests set it to
  `true`, so tool arguments arrive as incremental `arguments_delta` pieces
  (the converter already assembled both the fragment and cumulative shapes).
- **`system_input`.** Mid-conversation system/developer messages replay as the
  native `system_input` step instead of a `<system-prompt>`-wrapped
  `user_input` turn.
- **TTS style.** OpenAI `instructions` map onto a `speech_metadata` annotation
  (`style`), the documented turn-level styling mechanism, instead of being
  prepended to the transcript where the model could read them aloud.
- **`speech_config` naming.** The create reference calls the field
  `structured_speech_config` while the speech guide and SDKs use
  `speech_config`; both spellings are accepted in the escape hatch and emitted
  as `speech_config` (what the guide and server follow).
- **Citations.** `file_citation` and `place_citation` annotations are
  converted (flat OpenAI-Responses shape) in addition to `url_citation`;
  byte offsets are converted to character offsets.
- **Streaming media.** `document` / `video` deltas surface as readable
  placeholders, `image` deltas also accept a `uri`, and audio deltas stamp the
  inline MIME type on the logged `AudioBlock`. Streaming usage now records
  `reasoning_tokens` and nulls rather than zeroing an unreported cache count,
  matching the non-streaming parser.
- **Legacy MCP.** The shared hosted-tool table now renders `mcp_server` as
  generateContent's `mcpServers` array (name + streamable HTTP transport),
  not as a bare `mcp_server` key.

## Verification

- New serializer unit tests (`tests/unit/serialization/test_gemini_interactions_*`)
  and adapter tests (`tests/providers/test_gemini_interactions_adapter.py`)
  cover: non-streaming/streaming chat, stateless multi-turn replay, built-in
  tool step replay, function calling with incremental argument streaming,
  structured output, safety settings, TTS (pcm/wav, `speech_metadata`),
  image generation/editing, usage mapping, finish-reason mapping,
  warn-and-drop, and `store` defaulting/override.
- All existing `tests/**/test_gemini_*` remain green (legacy path regression
  guarantee).

## Open items (verified against live API at migration time, non-blocking)

1. Endpoint path `v1beta` vs `v1beta2` (the docs migration guide shows
   `v1beta2/interactions`; the API reference serves the beta under
   `/v1beta/`). The adapter appends `/interactions` to the configured base
   URL, so the version segment follows the operator's base URL.
2. Precise `status=incomplete` semantics vs `max_output_tokens` truncation.
3. Exact shape of streaming audio/image step deltas for TTS / image models.
   Resolved by the streaming docs and the generated delta models: audio/image
   deltas carry `data` + `mime_type`, `thought_summary` carries a `content`
   object, and built-in deltas carry typed `arguments`/`result` fields.
4. `response_format.schema` acceptance of full JSON Schema.
5. Whether `total_thought_tokens` / `total_tool_use_tokens` overlap with the
   totals (calibrates the billing heuristic). The streaming example
   (`11 + 90 + 245 = 346`) confirms thoughts are outside
   `total_output_tokens`, so folding them into output is correct.
6. `function_call.signature` is accepted but not in the create reference's
   field list; the tool-combination page documents signatures on function_call
   steps for Gemini 3+. Keep replaying it, but re-verify on a live call when
   the reference is next regenerated.
7. The current reference no longer lists `temperature` / `top_p` under
   `GenerationConfig` (the SDK still carries them, marked deprecated). They are
   still sent because explicit caller parameters pass through verbatim
   (ADR-0063); drop the mapping if a future revision starts rejecting them.

## Out of scope (this iteration)

- `previous_interaction_id` server-side state chaining (equivalent of the
  Responses API `previous_response_id`).
- agents (Deep Research etc.), `background`/webhook execution,
  `interactions.get`/`delete` management endpoints.
- the eventual flip of the default variant.
