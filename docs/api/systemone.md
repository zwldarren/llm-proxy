---
pageClass: api-reference kicker-systemone
aside: false
title: System One Evaluation (/v1/systemone)
description: POST /v1/systemone evaluation endpoint with image channel and usage tracking.
---

# System One evaluation

Evaluate a state against a map of typed questions and get back one structured
answer per question. This endpoint mirrors [TypeSafe's System One API](https://docs.typesafe.ai/api)
and is also served by OpenRouter's `/systemone` endpoint.

::: tip Sibling endpoint
[Decisions](decisions.md) (`POST /v1/decisions`) answers the same three
primitives under OpenAI's field names. Both endpoints work on every evaluation
model: the proxy translates between the two envelopes at the provider.
:::

::: endpoint POST /v1/systemone
:::

```bash [Request]
curl http://localhost:8080/v1/systemone \
  -H "Authorization: Bearer $LLM_PROXY_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "state": "Help! My payouts have been failing for 3 days.",
    "model": "jev-latest",
    "questions": {
      "is_urgent": {"type": "noul", "instructions": "Does this convey urgency?"},
      "department": {
        "type": "choice",
        "instructions": "Which team should handle this?",
        "criteria": {
          "billing": "Payments, invoicing, refunds",
          "technical": "Bugs, outages, integrations"
        }
      },
      "frustration": {
        "type": "score",
        "instructions": "How frustrated is the customer?",
        "criteria": ["Calm", "Frustrated", "Very angry"]
      }
    }
  }'
```

```python [Request — TypeSafe SDK]
from typesafe_sdk import Choice, Noul, Score, TypeSafeClient

client = TypeSafeClient(base_url="http://localhost:8080", api_key="sk-your-proxy-key")

response = client.system_one(
    state="Help! My payouts have been failing for 3 days.",
    questions={
        "is_urgent": Noul(instructions="Does this convey urgency?"),
        "department": Choice(
            instructions="Which team should handle this?",
            criteria={"billing": "Payments", "technical": "Bugs"},
        ),
        "frustration": Score(
            instructions="How frustrated is the customer?",
            criteria=["Calm", "Frustrated", "Very angry"],
        ),
    },
)
print(response.answers["is_urgent"].noul)
```

```json [Response]
{
  "model": "jev-1.13.0",
  "answers": {
    "is_urgent": {"type": "noul", "noul": 0.95},
    "department": {
      "type": "choice",
      "choice": "billing",
      "probabilities": {"billing": 0.88, "technical": 0.12},
      "confidence": 0.81
    },
    "frustration": {
      "type": "score",
      "score": 1.05,
      "legend": {"0": "Calm", "1": "Frustrated", "2": "Very angry"},
      "probabilities": {"0": 0.0, "1": 0.95, "2": 0.05},
      "confidence": 0.92
    }
  },
  "usage": {"input_tokens": 392, "output_tokens": 65}
}
```

## Request fields

`state` (required) is the content to evaluate: a plain string, or a JSON object
or array of related context such as a chat log or application state.

`model` (required) selects the System One model, e.g. `jev-latest`. Point the
model at a provider whose type supports System One (`typesafe`, `openrouter`,
`ollama`, `command-code` or the `opencode-*` gateway lanes) in the console.

`questions` (required) maps a question id you choose to a typed question. The id
is not sent to the model; answers come back under the same id.

| `type` | Shape | `criteria` |
| --- | --- | --- |
| `noul` | Yes/no question; returns the probability the answer is yes | Optional object with `true` / `false` descriptions; either key may be given on its own, and either value may be `null` |
| `choice` | Picks one option; returns the option and the full distribution | Required map of option → rubric description (`null` for no extra detail; at most 255) |
| `multi_choice` | Selects any subset of options; native OpenRouter models only (`/v1/decisions` refuses it with `400` when bridging) | Required non-empty map of option → rubric description (at most 255) |
| `score` | Rates along a rubric; returns a probability-weighted value | Required ordered array of level descriptions (1–26; TypeSafe and OpenRouter cap at 10) |
| `box` | Locates what the instructions describe in an image and returns its edges as fractions of the image's width and height | None. System One only (Jev 1.14, or TypeSafe with its danger-zone header); `/v1/decisions` and `gemini` models reject it with a `400` |

`instructions` is optional and may be omitted or `null`; when given it can be a
string, or a structured object/array that holds the question in one field and
the data it references in others. The optional
OpenRouter-only fields `provider` (routing preferences), `session_id`, `trace`
and `user` are accepted and forwarded to OpenRouter; TypeSafe does not document
them, so they are stripped before the request reaches it.

Each upstream also adds fields of its own, which the proxy validates and forwards
only where they are documented, stripping them for other upstreams:

| Field | Upstream | Shape | Meaning |
| --- | --- | --- | --- |
| `images` | `ollama` | Array of base64 strings | Images shared by every question, in request order. Needs a vision-capable System One model (Clef). URLs and data URLs are not accepted. |
| `keep_alive` | `ollama` | Duration string (`"5m"`) or seconds (number) | How long to keep the model loaded after the request. Zero unloads it; a negative value keeps it loaded. Defaults to the server's setting. |
| `assets` | `typesafe`, `openrouter` | Map of placeholder → `{type?: "image", format: "png"\|"jpg"\|"jpeg", data_base64}` | Images the upstream substitutes wherever the placeholder appears in `state`, instructions or criteria. Requires a vision-capable model; any TypeSafe request carrying assets (or a `box` question) sends TypeSafe's `TypeSafe-Danger-Zone-Images: true` header automatically. OpenRouter accepts the same map on its System One and Decisions routes. |
| `state` content blocks | `gemini` | Array of `{type: "text", text}` / `{type: "image", data, mime_type}` / `audio` / `video` / `document` | The typed blocks Gemini's Decisions API reads in its `input`. A data URL splits into `data` plus `mime_type`; a hosted URL is downloaded and inlined first. Question instructions take text only upstream, so an image a question carries joins the shared evidence. |

Images can also ride inside `state` itself for a model that reads parts there.
OpenRouter documents `{"type": "image_url", "image_url": {"url": "data:…"}}`
parts in the top-level `state` array (and, on Jev and Microsoft-Decision-1.1, in
a question's `instructions`), and OpenCode documents the same top-level `state`
parts for its decision models. A structured `state`/`instructions` value passes
through untouched. OpenRouter does not fetch remote URLs, so a part's `url` must
be a base64 data URL.

Unknown top-level fields are rejected with a `422`.

## Limits

The proxy rejects a malformed question up front with a `422` naming it. Where
the upstreams disagree on a limit, the proxy accepts the union and lets the
upstream that does not support the request answer for itself:

- `score` takes 1–26 ordered levels: TypeSafe's minimum and Ollama's ceiling.
  TypeSafe and OpenRouter stop at 10, so a rubric above that is served by Ollama
  and rejected upstream by the other two.
- `choice` and `multi_choice` take at most 255 options (Ollama's own ceiling is 26).

Ollama adds two limits of its own that the proxy does not enforce, because only
it knows the loaded context window: a request body of 64 KiB without images and
32 MiB with them, and the whole input must fit the loaded context. Input is
never truncated.

## Response

`model` identifies the model that performed the evaluation, and `answers`
carries one answer per question, keyed by the ids you supplied. `usage` reports
`input_tokens` and `output_tokens`; when an upstream uses different field names
(such as Gemini's `total_input_tokens`), the proxy maps them onto this pair.
When OpenRouter serves the request, the response also carries `id` and `provider`,
top-level `annotations` are preserved verbatim, and `usage.cost` is preserved.
There is no streaming variant: System One is a single synchronous evaluation.

Errors follow the System One envelopes: TypeSafe-style `{"detail": ...}` for
errors (and FastAPI's `{"detail": [{loc, msg, type}]}` for request validation),
or `{"error": {"code": <number>, "message": ...}}` when the selected provider is
OpenRouter.

## Provider support

The model named in the request must be marked as a System One model
(`supports_systemone`) in the admin model configuration; a chat model is
rejected with a `400 invalid_request_error` before any provider is called. The
same flag gates the [routing judge](../api/routing.md#routing-judge), which consults
a System One model on the request path without going through this endpoint.

| Provider type | Base URL | Notes |
| --- | --- | --- |
| `typesafe` | `https://api.typesafe.ai/v1` | TypeSafe direct (the Jev model). Chat requests are rejected. An OpenRouter-namespaced `typesafe/…` model id is reduced to the bare id before the request is sent. Images use `assets`, and any request carrying assets or a `box` question sends the `TypeSafe-Danger-Zone-Images` opt-in header. |
| `openrouter` | `https://openrouter.ai/api/v1` | TypeSafe's Jev resold through OpenRouter. OpenRouter maps bare `jev-*` model ids onto its `typesafe/` namespace. Uses `/api/v1/systemone` here and `/api/v1/decisions` for [`/v1/decisions`](decisions.md); `endpoint_base_urls.decisions` can override the latter. Its other decision models (Clef, Mercury Decide, D1, …) use the same envelope. |
| `ollama` | `http://localhost:11434` | System One models (`nimble`, `clef`, `tev`) on Ollama v0.35 or later, local or in Ollama's cloud (v0.40.5 or later for cloud models). Chat and embeddings use `/api/*`; `/v1/systemone` is served under Ollama's OpenAI-compatibility prefix. |
| `opencode-zen`, `opencode-go` | the lane's base URL | Serves this envelope for System One models. Images travel as Chat-style `image_url` parts in the top-level `state` array; a question's own image joins the shared state. |
| `command-code` | `https://api.commandcode.ai/provider/v1` | The Provider API's `/systemone` endpoint for `typesafe/jev` models. Chat requests are rejected. Images are not supported, so images in bridged Decisions requests are dropped. |
| `gemini` | `https://generativelanguage.googleapis.com/v1beta` | Gemini Decision 1 (`gemini-decision-1`). Uses Google's `POST /decisions` route with the System One question vocabulary (`questions` map keyed by id, `noul` / `choice` / `score`, and the same `criteria` shapes). The proxy sends `state` as `input`: a string passes through, a structured `state` becomes JSON text, and images become typed content blocks (inline base64 with `mime_type`). Question instructions are text only upstream, so a structured `instructions` value becomes JSON text and a question's own image joins the shared evidence. `box` is refused with a `400`. The proxy's 26-level score ceiling still applies, though Gemini accepts up to 255. `multi_choice` is not forwarded there. |
| `openai` | `https://api.openai.com/v1` | Bridged: `state` and typed `questions` are translated into a `POST /v1/decisions` request and the answers translated back. `noul` `criteria` maps are folded into the question text, `box` questions are refused with a `400`, and upstream-only fields are dropped. |

Every provider above also serves [`/v1/decisions`](decisions.md) for the same
models. OpenRouter uses its `/api/v1/decisions` route for that endpoint and
keeps `/api/v1/systemone` for this one; `endpoint_base_urls.decisions` can still
pin another route.

## Related

- [Decisions](decisions.md): the sibling envelope (OpenAI's `/v1/decisions`)
- [Endpoint Index](endpoints.md)
- [Errors & Rate Limits](errors.md)
