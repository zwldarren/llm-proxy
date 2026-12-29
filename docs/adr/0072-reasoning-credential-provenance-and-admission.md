# Reasoning credentials carry their issuer, and the outbound seam admits them per dialect

## Status

Accepted (2026-12).

## Context

Every vendor mints opaque reasoning credentials and validates them on replay: an
Anthropic thinking `signature`, an OpenAI Responses `encrypted_content` blob, a
Gemini `thoughtSignature`, a redacted-thinking payload, a compaction blob. Each
one is only replayable to the vendor that minted it. The proxy forwards client
histories between vendors, and for every one of these values the internal model
could only say *what* the payload was, never *who issued it*:

- `SignatureOrigin` was `Literal["gemini", "openai"]`, so a DeepSeek or Kimi
  signature had no way to be represented, and `None` silently meant "assume
  Anthropic" at the Anthropic serializer;
- `RedactedThinkingBlock` and `ToolUseBlock.extra["thought_signature"]` had no
  origin field at all;
- streaming accumulation dropped the origin that the non-streaming parser set,
  and the chat converter and Anthropic emitter read `signature`/`data`/`details`
  regardless of who minted them.

On the target side there was no admission check on **any** of the three request
tiers. Native passthrough ran only structural repairs, wire reuse forwarded the
client body field for field, and the rebuilt builders each did something
different by accident. The results were a 400 from real Anthropic (a foreign or
unsigned thinking block), a 422 from DeepSeek's Anthropic-compatible endpoint
(`redacted_thinking`), silent reasoning loss on DeepSeek's Responses endpoint
(plaintext `reasoning_text` only), and ciphertext reaching a model as reasoning
text (a redacted payload sent as `reasoning_content`).

Two facts make a single rule impossible to state per wire format:

- **The same Anthropic-shaped wire has opposite rules per vendor.** Real
  Anthropic rejects a thinking block it did not sign; DeepSeek and Kimi answer
  400 when a tool turn's thinking block is *missing* and never look at the
  signature value (verified live: a UUID, an Anthropic-looking base64 string, and
  no signature at all are all accepted, while omitting the block is
  `The content[].thinking in the thinking mode must be passed back`).
- **The same vendor has opposite rules per wire.** DeepSeek's `/responses` reads
  only plaintext `content[].reasoning_text` and documents `summary` and
  `encrypted_content` as unsupported, while its `/anthropic/v1/messages` requires
  the block to be replayed.

## Decision

**A credential carries its issuer, and one per-dialect admission table owns what
may be replayed where.**

1. **Issuer identity is the provider type.** `SignatureOrigin` becomes `str`
   (`"anthropic"`, `"deepseek"`, `"openai-chatgpt"`, …), and the field exists on
   every block that can hold a credential: `ThinkingBlock.signature_origin`,
   `RedactedThinkingBlock.signature_origin`, `ToolUseBlock.thought_signature_origin`
   (the signature itself stays in `extra["thought_signature"]` so every existing
   wire path keeps round-tripping it). Comparison is by provider type, not by the
   configured display label.

2. **Credentials are stamped where the response is parsed.** A provider cannot
   know its own issuer inside a shared family serializer, so
   `BaseHttpProvider._parse_response` stamps the adapter's provider type on every
   credential the response carries. Streaming converters take an `issuer` from
   the adapter and put it on the `signature_origin` field of the deltas they
   emit; the segment accumulator passes any non-empty issuer through, and
   materializes a blob it is still holding when a turn ends without the text or
   signature it was waiting for (an OpenAI `store: false` turn whose reasoning
   item carries only `encrypted_content`), so that credential reaches a block and
   can carry an issuer at all. The Gemini-family converters keep `"gemini"`
   rather than the adapter's provider type: a generateContent `thoughtSignature`
   is Google-minted by construction of the format, whoever serves the dialect.

3. **The proxy tags what it bridges.** When the proxy itself puts a credential
   into a carrier the issuer did not mint — an Anthropic signature in a Responses
   `encrypted_content`, a signature in a chat client's `reasoning_signature`, a
   Gemini signature on the Anthropic wire — the value travels as
   `llmp1.<issuer>.<base64url payload>` (`core/reasoning_credentials.py`). The tag
   rides the same field, so it survives a client round-trip, multi-worker deploys
   and restarts; every parse seam unwraps it back to the byte-identical payload
   and its issuer. A blob→issuer registry was rejected: it loses entries on
   restart and in every worker that did not see the response. A credential the
   carrier's own vendor minted stays **untagged**: untagged already reads as
   native to that wire (item 4), and tagging it would base64 the payload a second
   time on every thinking block the client stores for no information gained.
   The proxy's own `/v1/responses/compact` carrier is tagged `llm-proxy`: it is
   not vendor-minted, so every provider type reads it as foreign and it is
   rehydrated locally (`decode_compaction_blob`) before any upstream sees it.

4. **Untagged means native to the wire it rides.** A value with no tag is
   either the client echoing what that vendor gave it (the common case: a Codex
   `encrypted_content`, a Claude Code signature) or something the client brought
   from outside. Treating it as foreign would silently kill the common case;
   treating it as native is what keeps it working. The proxy tags everything it
   manufactures, so the ambiguous middle no longer exists. Gemini is the one
   exception: its signatures are matched strictly, because it rejects a value it
   did not mint and the proxy can fall back to its dummy signature injection.

5. **One table, two projections.** `core/reasoning_admission.py` states per wire
   dialect what a thinking block, a redacted payload, a `thoughtSignature` and a
   structured `reasoning_details` array may do, then applies it as
   - `sanitize_blocks` on the rebuilt tier (blocks with `signature_origin`),
   - `sanitize_wire_body` on the verbatim tiers (JSON body, provenance in the
     tags).

   | Wire | Thinking block | Redacted | thoughtSignature | reasoning_details |
   |---|---|---|---|---|
   | Anthropic Messages, `anthropic` | drop if the credential is foreign | keep | drop | drop |
   | Anthropic Messages, any other provider | keep, strip a foreign signature, restore cached text on a tool turn | drop | drop | drop |
   | OpenAI Responses | keep text, strip a foreign blob | drop | same issuer | drop |
   | OpenAI Chat | keep text, strip a foreign credential | drop | same issuer | keep on OpenRouter/NanoGPT |
   | Gemini generateContent / Interactions | keep text, strict credential match | drop | strict | drop |
   | Ollama / Cohere | keep text | drop | drop | drop |

   Every dialect not in the table defaults to "strip the credential, keep the
   text": it never turns a fallback into a 400, and a newly added provider needs
   a line only when it is *stricter* than that. An operator pointing a provider
   type at a different implementation sets the rule directly with provider
   metadata `reasoning_admission: strict|tolerant`. `TargetAdmission` binds the
   resolved profile to the issuer and the "may this turn gain a block" flag, so
   every seam applies the same three facts and no call site can drop the override
   by omitting one argument.

6. **The seams are `_build_outbound_body` and `prepare_native_body`.**
   Native passthrough sanitizes after `native_body_hook` (the body is already in
   the client protocol's dialect, which is the target's); wire reuse sanitizes
   the reused chat body; full conversion sanitizes a copy of the conversation
   before the builder runs. The same call was added to the paths that bypass
   `_build_outbound_body`: `count_tokens`, the `/v1/responses/compact`
   passthrough, and batch bodies.

7. **The plaintext rides both Responses carriers.** A Responses reasoning item
   now carries `summary` (OpenAI) *and* `content: [{"type": "reasoning_text"}]`
   (DeepSeek) at client emit, in the rebuilt builder and in the native-body
   rewrite. Live probe: DeepSeek accepts a summary-only item with HTTP 200 but
   drops the reasoning, so the defect on that wire is silent loss rather than the
   400 the earlier report attributed to it.

8. **A mixed history that no dialect can admit degrades, silently.** Real
   Anthropic accepts an omitted thinking block (it loses the reasoning and keeps
   the turn), so a foreign block is dropped rather than returned as a proxy 400;
   DeepSeek/Kimi get cached real reasoning restored on a tool turn when the
   cache has it. A turn with no cached text is forwarded unchanged and the
   upstream's rejection propagates. The behaviour is documented in
   `docs/api/tools.md`.

## Consequences

- `core/adapter.py` gains `credential_issuer`, `resolve_reasoning_wire` and
  `target_admission`; `_target_endpoint`/`is_native_responses_upstream` moved
  down onto `BaseAdapter` because admission decisions in `core` need them.
  `credential_issuer` reads the `@register_adapter` name only: a provider type is
  what credentials are compared on, and the configured display label is not one.
- `accepts_upstream_response_id` splits "the upstream holds the ids it minted"
  from "the rebuilt body is Responses-shaped". xAI serves a stateful
  `/responses` while rebuilding a chat body; the opencode gateway decides per
  model. `native_streaming_veto` now also vetoes the native stream whenever a
  materialized history has to be rebuilt into a different protocol, which is what
  the `/v1/responses` WebSocket path needed (it resolves ids before the pipeline
  runs and used to keep a native body with `summary`-only items).
- The web-search continuation keeps the reasoning blocks and the built-in call's
  `extra` instead of copying text and `web_search` calls only; the admission seam
  decides whether the target receives them.
- A rejected-request status (400/404/409/413/422) no longer counts as a circuit
  breaker failure: the proxy can manufacture one, and counting it opened the
  circuit against a provider that was merely handed an inadmissible body.
- New tests: `tests/core/test_reasoning_admission.py` (table rows, tag round-trip,
  tier equivalence, cache synthesis, compaction rehydration).

## Rejected alternatives

- **Veto the raw tiers** when the body carries anything the target cannot admit,
  instead of rewriting it. Cheaper, but it moves a DeepSeek `/responses` request
  onto the chat wire (and drops the native stream) because of one replayed
  reasoning item.
- **Strip a foreign credential but keep the block** (the previous Anthropic
  behaviour). Strictly worse than either option: the block is schema-invalid, so
  the turn fails where omission would have succeeded.
- **Gate the plaintext duplication per dialect.** Client emit does not know which
  provider the next request will reach, so the second carrier has to be there for
  the round trip to be survivable.

## Addendum: missing reasoning passes through (2026-12)

Clients commonly drop a turn's reasoning item. When the proxy then refused or
substituted a placeholder, one such turn broke every later request to a
DeepSeek or Kimi target, or left fabricated reasoning in the outbound body. The
proxy now restores only real reasoning it has recorded; a turn with none is
forwarded unchanged and the upstream's rejection is returned as-is. Applies to
both the Chat bridge and the Anthropic admission path.

## Evidence

Live probes against `api.deepseek.com` (2026-12-12, `deepseek-flash` and
`deepseek-v4-pro`): `/responses` accepts summary-only, content-only, both, and a
fake `encrypted_content` (all HTTP 200; the docs state `summary` and
`encrypted_content` are unsupported and ignored); `/anthropic/v1/messages`
accepts a UUID signature, an Anthropic-looking base64 signature, and no signature,
returns 422 for `redacted_thinking`, and 400 for a tool turn with no thinking
block. Anthropic's own documentation states that a dropped thinking block is
accepted and only a modified one is an error.

## Addendum: cross-provider compatibility follow-ups (2026-12)

- **Gemini on the OpenAI Chat wire.** Google's OpenAI-compatible Gemini wire carries
  the tool-call `thoughtSignature` in `tool_calls[].extra_content.google.thought_signature`.
  The proxy now reads that field (stamping issuer `gemini` from the vendor namespace)
  and emits it alongside its own top-level `thought_signature` for Gemini-origin
  signatures, non-streaming and streaming. The `extra_content` value stays untagged:
  the namespace already names the issuer, and tagging it would alter the value Google
  expects to see unchanged on replay.
- **Gateway Gemini credentials.** `admission_for` now uses `gemini` as the issuer on both
  Gemini wires for every provider type, not only the `gemini` adapter. Previously
  OpenCode/Command Code (provider type `opencode-zen`, …) compared Google-minted
  signatures against their own type, stripped them, and injected the dummy
  `skip_thought_signature_validator` on every turn.
- **`reasoning_details` homes.** MiniMax joins OpenRouter and NanoGPT:
  `profile_for("minimax", OPENAI_CHAT).forwards_reasoning_details` is true. A
  details-only `ThinkingBlock` (no text, only `extra["reasoning_details"]`) now survives
  `sanitize_blocks` at those homes instead of being dropped by the empty-block check.
- **Plain assistant turns.** The reasoning cache also stores each response's reasoning
  under a key derived from its visible answer text, so an assistant turn without tool
  calls whose reasoning the client dropped is restored on DeepSeek/Kimi echo turns
  (`ensure_reasoning_echo`, `ensure_thinking_text`, and the Anthropic wire insertion).
- **Interleaved thinking beta.** Rebuilt Anthropic Messages requests that carry legacy
  `thinking.type == "enabled"` add `interleaved-thinking-2025-05-14` to
  `anthropic-beta` (deduplicated with any client value); adaptive thinking needs none.
