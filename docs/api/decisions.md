---
pageClass: api-reference kicker-decisions
aside: false
title: Decisions (/v1/decisions)
description: POST /v1/decisions structured decision routing endpoint.
---

# Decisions

Answer a list of typed questions about shared evidence and get one typed answer
per question. This is OpenAI's Decisions endpoint (`POST /v1/decisions`,
model `gpt-6-luna`), and it is also served by the decision models the proxy
already reaches through [System One](systemone.md). Both endpoints provide the same
capability in different envelopes, and the proxy translates between them.

::: endpoint POST /v1/decisions
:::

```bash [Request]
curl http://localhost:8080/v1/decisions \
  -H "Authorization: Bearer $LLM_PROXY_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-6-luna",
    "input": "I was charged twice for my order.",
    "questions": [
      {
        "type": "predicate",
        "name": "urgent",
        "instructions": "Does this customer need a reply today?"
      },
      {
        "type": "choice",
        "name": "department",
        "instructions": "Which department should handle this complaint?",
        "choices": [
          {"value": "billing", "description": "Payments, invoices, and refunds."},
          {"value": "technical", "description": "Problems using the product."},
          {"value": "other", "description": "Requests outside these categories."}
        ]
      },
      {
        "type": "score",
        "name": "severity",
        "instructions": "How severe is this issue?",
        "levels": [
          {"label": "Cosmetic", "description": "Appearance only; no lost functionality."},
          {"label": "Workaround available", "description": "A task fails, but another way works."},
          {"label": "Fully blocked", "description": "A task fails with no workaround."}
        ]
      }
    ]
  }'
```

```json [Response]
{
  "model": "gpt-6-luna",
  "answers": [
    {"type": "predicate", "name": "urgent", "probability": 0.92},
    {
      "type": "choice",
      "name": "department",
      "choice": "billing",
      "probabilities": [
        {"value": "billing", "probability": 0.95},
        {"value": "technical", "probability": 0.02},
        {"value": "other", "probability": 0.03}
      ],
      "confidence": 0.93
    },
    {
      "type": "score",
      "name": "severity",
      "score": 1.1,
      "probabilities": [
        {"value": 0, "label": "Cosmetic", "probability": 0.1},
        {"value": 1, "label": "Workaround available", "probability": 0.7},
        {"value": 2, "label": "Fully blocked", "probability": 0.2}
      ],
      "confidence": 0.55
    }
  ],
  "usage": {
    "input_tokens": 296,
    "input_tokens_details": {"cache_write_tokens": 0, "cached_tokens": 0},
    "output_tokens": 0,
    "output_tokens_details": {"reasoning_tokens": 0},
    "total_tokens": 296
  }
}
```

## Request fields

`input` (required) is the shared evidence every question reads: a plain string,
or an ordered list of conversation items.

A conversation item is either a **message** (with `role` set to `user`,
`developer`, `system` or `assistant`, and `content` as a string or list of parts)
or a **tool item** (`function_call`, `function_call_output`, `custom_tool_call`
or `custom_tool_call_output`, carrying `call_id` and the fields its type
requires). A message's parts must match its role: `input_text`, `input_image` and
`input_json` for a user message, `input_text` only for a developer or system
message, and `output_text`/`refusal` for an assistant message.

An `input_image` part takes an **inline base64 data URL**
(`data:image/png;base64,…`) or a **publicly accessible HTTP(S) URL**; a file id
is rejected. At most 128 image parts are allowed in one request, counting the
ones a question's instructions carry.

`input_json.data` is a JSON object or an **array of objects** (arrays of scalars
are rejected). Tool outputs (`function_call_output` /
`custom_tool_call_output.output`) accept only `input_text` and `input_image`
parts, never `input_json`.

`model` (required) selects the decision model. Point the model at a provider
whose type supports evaluation: `openai` for the Decisions endpoint itself, or
`typesafe`, `openrouter`, `ollama`, `command-code` and the `opencode-*` gateway
lanes for the System One models the proxy bridges onto it.

`questions` (required) is the ordered list of 1–400 questions; answers come back
in the same order. Every question has a `type` and `instructions`, and may carry
a `name` (a string when given; explicit `null` is rejected) that the answer
echoes. An empty string `""` is a provided name and round-trips unchanged through
the System One bridge; an omitted name answers with `"name": null`. Native
OpenAI accepts duplicate names and typed choice values, including `true` beside
`"true"`; the System One bridge additionally requires unique names, rejects the
reserved `__unnamed_question_` prefix, and rejects boolean/string choice-key
collisions with `400`.

`instructions` is a string, or a list of `input_text`/`input_image`/`input_json`
parts so one question can carry its own image next to its text.

| `type` | Shape | Extra fields |
| --- | --- | --- |
| `predicate` | Yes/no question; returns the probability the condition is true | — |
| `choice` | Picks one option; returns the option and the full distribution | `choices`: 2–255 `{value, description?}`. `value` is a **string or a boolean** (`true` and `"true"` are distinct options) |
| `score` | Rates along a rubric; returns a probability-weighted value | `levels`: 2–26 ordered `{label, description?}`, lowest first |

Three optional request fields follow the upstream's own contract:
`safety_identifier`, `prompt_cache_key` (at most 64 characters) and
`prompt_cache_options` (`mode` of `implicit`/`explicit`, and `ttl`) are accepted
and forwarded to the upstreams that document them (`openai`); a
`prompt_cache_breakpoint` may also sit on an `input_text` or `input_image` part.
The System One upstreams have no counterpart for any of them and drop them.
Prompt caching itself needs no request field: the upstream places one implicit
breakpoint at the end of the shared `input` by default.

Unknown top-level fields are rejected with a `422`.

### One endpoint, two envelopes

System One and Decisions answer the same three primitives. The proxy keeps both
endpoints available on every evaluation model and translates at the provider:

| | Decisions | System One |
| --- | --- | --- |
| Evidence | `input` (string or conversation) | `state` (string, object or array) |
| Questions | ordered array, each with a `name` | map of id to question |
| Yes/no | `predicate` | `noul` |
| Pick one | `choices[{value, description}]` | `criteria{value: description}` |
| Rate | `levels[{label, description}]` | `criteria[level, …]` |
| Locate | — (no counterpart) | `box` |
| Answers | ordered array, echoing `name` | map keyed by question id |

So a request to `/v1/decisions` naming a Jev model is converted to a System One
request, sent to `/v1/systemone`, and its answers converted back. A request to
`/v1/systemone` naming a `gpt-6-luna` model takes the reverse path. See
[Cross-endpoint losses](#cross-endpoint-losses) for what each direction cannot
carry.

## Limits

The proxy rejects a malformed request up front with a `422` naming the offending
question. Where the upstreams disagree on a limit, the proxy accepts the union
and lets the upstream that does not support the request answer for itself:

- `score` takes 2–26 ordered levels: Ollama's ceiling. TypeSafe and OpenRouter
  stop at 10, so a rubric above that is served by Ollama and rejected upstream
  by the other two.
- `choice` takes 2–255 options.
- `questions` takes 1–400 entries.
- The System One bridge (not the native OpenAI path) requires unique non-empty
  key space for names and choice keys: duplicate names, the reserved
  `__unnamed_question_` prefix, and a boolean choice beside its string form are
  rejected with `400` only on that bridge path.

## Response

`answers` carries one typed answer per question, in question order. Every answer
has a `type`: `predicate`, `choice`, `score`, or `refusal` (the host declined
one question without disclosing a score).

- `predicate` → `probability`, 0 to 1
- `choice` → `choice` (a supplied value, string or boolean), `probabilities` for
  every option, and `confidence`
- `score` → `score` (the probability-weighted average of the level indices, so
  it can fall between levels), `probabilities` with each level's `value` and
  `label`, and `confidence`

`model` identifies the model that performed the evaluation and `usage` reports
input and output tokens. There is no streaming variant: a decision is a single
synchronous evaluation. `usage` is echoed verbatim from an upstream that reports
this envelope's usage object; an upstream reporting a different vocabulary
(Gemini's `total_input_tokens`, System One's flat pair) is mapped onto it
instead, so the client always sees the fields above.

An unnamed question has `"name": null` in its answer; correlate it by position.
An explicit `""` name stays `""`. A bridged answer whose System One upstream
omits the required `confidence` fails with a diagnosable `502` rather than
returning a Decisions body missing a required field.

## Provider support

The model named in the request must be marked as a decision model
(`supports_systemone`) in the admin model configuration; a chat model is
rejected with a `400 invalid_request_error` before any provider is called. The
same flag gates [`/v1/systemone`](systemone.md) and the
[routing judge](../api/routing.md#routing-judge).

| Provider type | Upstream endpoint | Notes |
| --- | --- | --- |
| `openai` | `POST /v1/decisions` | Native. Inline data URLs and hosted HTTP(S) image URLs both reach it. |
| `typesafe` | `POST /v1/systemone` | Bridged. Images travel as `assets` (a placeholder map substituted into the text), and the request carries TypeSafe's `TypeSafe-Danger-Zone-Images` opt-in header. PNG and JPEG only. |
| `openrouter` | `POST /v1/decisions` | Bridged onto OpenRouter's `/api/v1/decisions`, which serves the System One envelope. Images travel as `image_url` parts inside `state`; a client's top-level `assets` map is forwarded as documented. |
| `ollama` | `POST /v1/systemone` | Bridged. Inline images become the local `images` field (raw base64, as Ollama documents). |
| `opencode-zen`, `opencode-go` | `POST /systemone/v1/systemone` | Bridged. Images travel as `image_url` parts in the top-level `state` array; a question's own image joins the shared state. |
| `command-code` | `POST /v1/systemone` | Bridged. Images are not supported on this endpoint, so images in bridged requests are dropped. |
| `gemini` | `POST /decisions` | Bridged onto Gemini's Decisions route, which takes the System One question vocabulary in its own `input`/content-block spelling. Inline images become typed content blocks (`{"type": "image", "data": …, "mime_type": …}`); a question's own image joins the shared evidence, because Gemini documents text-only question instructions. `predicate` arrives as `noul` and a score level's description is folded into its label, which is the legend Gemini echoes back. |

A **hosted** image URL is downloaded by the proxy and inlined before a bridged
request leaves it, because no System One upstream fetches remote URLs. Redirects
are followed (at most five hops, each validated like the first), so an ordinary
image host that answers `302` still works. If a download fails (blocked by the
SSRF guard, over the size cap, unreachable, or empty), the proxy returns `400`
naming the URL. The per-image cap is 20 MiB (`HTTP_MAX_DOWNLOAD_BYTES`), and a
request's inlined images may total 64 MiB (`HTTP_MAX_REQUEST_DOWNLOAD_BYTES`). A
private or internal image host must be listed in `HTTP_ALLOWED_HOSTS`; see
[Security Hardening](../guides/security.md#outbound-media-downloads).

Typesafe and Ollama serve one route for both endpoints, so an
`endpoint_base_urls.systemone` override moves both. OpenRouter uses
`/api/v1/decisions` for this endpoint and `/api/v1/systemone` for its sibling;
`endpoint_base_urls.decisions` overrides the former (for example, to pin the
former alpha route) without moving the latter:

```yaml
endpoint_base_urls:
  decisions: "https://openrouter.ai/api/alpha/decisions"
```

## Cross-endpoint losses

Both directions are lossless except where one envelope has no field for a fact:

**Decisions → System One**

- A `predicate` has no rubric, so the System One `noul` `criteria` map is left
  empty rather than invented.
- `score` level `description`s move into the question text (as a numbered
  rubric) because System One's `criteria` array holds the level strings the
  answer legend echoes. The labels the client sent come back unchanged.
- Conversation items are flattened into one text `state` in request order: a
  message's parts as they read, and a tool call or output as its own JSON,
  because System One evaluates one state and has no field for a role, call, or
  output.
- Images use the target upstream's format: `assets` for `typesafe` (PNG and JPEG
  only, with TypeSafe's danger-zone header), `state` parts for `openrouter` and
  the `opencode-*` lanes (where a question's own image joins the shared state),
  the shared `images` array for `ollama`, and typed content blocks for `gemini`
  (where a question's own image joins the shared evidence because Gemini takes
  text-only question instructions). `command-code` receives the text alone.
  `safety_identifier` and the prompt-cache fields have no System One counterpart
  and are dropped.

**System One → Decisions**

- A `noul` rubric (`criteria.true`/`criteria.false`) is folded into the
  instructions, since a `predicate` has no rubric field.
- A `box` or `multi_choice` question is refused with a `400`: the Decisions
  envelope has no question that answers with coordinates or multi-choice
  subsets, so the answer would otherwise have to be invented or dropped.
- Missing/null System One `instructions` become an empty string for the
  Decisions envelope (never the literal text `"null"`).
- A structured `state` without recognised content parts becomes JSON text.
  OpenRouter/OpenCode `image_url` parts and Gemini typed image blocks in a
  top-level `state` and question `instructions` are converted to inline
  `input_image` parts; Ollama's `images` become `input_image` parts whose media
  type is read from the image's leading bytes. The OpenRouter-only fields
  (`provider`, `session_id`, `trace`, `user`), TypeSafe's `assets` and Ollama's
  `keep_alive` have no Decisions counterpart and are dropped.

## Related

- [System One evaluation](systemone.md): the sibling envelope
- [Endpoint Index](endpoints.md)
- [Errors & Rate Limits](errors.md)
