---
pageClass: api-reference kicker-chat
aside: false
title: Create Chat Completion (/v1/chat/completions)
description: "OpenAI-compatible POST /v1/chat/completions endpoint with streaming, tools, vision, reasoning, and cross-provider translation."
---

# Create chat completion

The main OpenAI-compatible endpoint. Any OpenAI SDK, LangChain, LlamaIndex, or
raw HTTP client works against it.

::: endpoint POST /v1/chat/completions
Aliases `/chat/completions` and `/v1/v1/chat/completions` are served too, for clients
whose base URL adds or drops the `/v1` prefix.
:::

```bash [Request]
curl http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer $LLM_PROXY_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "auto",
    "messages": [
      {"role": "system", "content": "You are a helpful assistant."},
      {"role": "user", "content": "Hello!"}
    ]
  }'
```

```python [Request — OpenAI SDK]
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="sk-your-proxy-key")
resp = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(resp.choices[0].message.content)
```

```json [Response]
{
  "id": "chatcmpl-9f2c…",
  "object": "chat.completion",
  "created": 1718047200,
  "model": "auto",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "Hello! How can I help you today?"
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 25,
    "completion_tokens": 9,
    "total_tokens": 34
  }
}
```

## Request fields

Unknown top-level fields are accepted and forwarded upstream, except Responses-only
keys (`previous_response_id`, `background`, `truncation`, `include`, `conversation`,
`max_tool_calls`, `text`), which are stripped for Chat Completions upstreams.

Supported: `temperature`, `top_p`, `max_tokens`, `max_completion_tokens`, `n`,
`stream`, `stream_options`, `stop`, `presence_penalty`, `frequency_penalty`,
`logit_bias`, `logprobs`, `top_logprobs`, `user`, `response_format`, `seed`, `tools`,
`tool_choice`, `parallel_tool_calls`, `thinking`, `audio`, `modalities`,
`reasoning_effort`, `prediction`, `web_search_options`, `service_tier`, `verbosity`,
`store`, `metadata`, `prompt_cache_key`, `prompt_cache_retention`,
`safety_identifier`.

Notable translations:

| Input | Behavior |
| --- | --- |
| `max_completion_tokens` alone | Mirrored to `max_tokens`; if both are set, `max_tokens` wins |
| `response_format: {"type":"json_schema", …}` | Preserved in the upstream Chat Completions request |
| `tool_choice: {"type":"allowed_tools", …}` | Responses-style only: collapses to its mode (`auto`/`required`) and filters the tool list. On Chat Completions requests, the object is forwarded upstream as-is |
| `parallel_tool_calls: false` | Forwarded upstream and disables parallel tool use |
| Unknown tool types | Accepted by validation, dropped from the upstream tool list |

When routing to an OpenAI upstream (which uses the Responses API), `seed`, `n`,
`logit_bias`, penalties, `prediction`, `modalities`, `audio`, and
`prompt_cache_retention` are dropped, and `response_format: json_schema` is mapped to
`text.format`.

### Messages

- Roles: `system`, `developer` (preserved as sent), `user`, `assistant`, `tool`
  (matched to the pending tool call via `tool_call_id`), and unknown roles passed
  through.
- Content parts: `text`, `image_url` (remote or `data:` base64), `input_audio`
  (base64 + `format`), `file` (`file_data`/`file_id`/`filename`), `video_url`,
  `refusal`. Unrecognized parts degrade to text rather than failing.
- Assistant turns may include `tool_calls` (function or custom; `thought_signature`
  preserved), `reasoning_content` (with `reasoning_signature`,
  `reasoning_is_redacted`, `encrypted_content`), `reasoning_segments`, `refusal`,
  and `audio`.
- On input, reasoning is read from `reasoning_content` or the
  OpenRouter/NanoGPT `reasoning` spelling (`reasoning_content` wins when both
  are present). Redacted reasoning is read from `reasoning_is_redacted` +
  `encrypted_content`, which carries the opaque payload. `reasoning_content` only
  holds the `[redacted]` display placeholder.
- An interleaved assistant turn (`thinking → tool_call → thinking`) cannot be
  expressed by the single `reasoning_content` field. The proxy then emits a
  `reasoning_segments` array of `{type, text?, signature?, encrypted_content?,
  after_tool_calls?}` entries (redacted: `{type: "redacted", data}`), where
  `after_tool_calls` is the number of preceding tool calls. Echo it back verbatim
  to preserve tool-call positions; clients that drop the unknown field fall back
  to the concatenated `reasoning_content`.

## Response

`{"id", "object":"chat.completion", "created", "model", "choices":[…], "usage", …}`

- `model` echoes the **client-requested alias** (`auto`, or your model name), never the
  resolved upstream model.
- Each choice: `index`, `message`, `finish_reason` (`stop`, `length`, `tool_calls`,
  `content_filter`, `context_length`).
- Message: `content` (text joined; `null` when empty or when only a refusal is
  present), `tool_calls` with JSON-string `arguments`, `reasoning_content` (always
  `reasoning_content`, never `reasoning`), `reasoning_signature`,
  `encrypted_content` (opaque payload for redacted reasoning or a bridged
  provider signature), `reasoning_segments` (only for an interleaved turn; see
  above), `refusal`, `audio`, and `annotations` when applicable. Generated images
  appear as markdown inside `content`. Audio uses the native `audio` field; a video
  block has no Chat Completions slot and becomes a `[Video: …]` text stand-in, and a
  `file_id` image (which has no URL to render) a `[Image: …]` placeholder.
- `usage`: `prompt_tokens`, `completion_tokens`, `total_tokens`, with details
  (`prompt_tokens_details.cached_tokens`/`audio_tokens`,
  `completion_tokens_details.reasoning_tokens`/`audio_tokens`/…). `n > 1` produces `n`
  choices; if the provider returns fewer distinct outputs, the last one is duplicated
  with a warning in the logs.
- `logprobs` and `system_fingerprint`/`service_tier` pass through when the provider
  supplies them.

Upstream rate-limit headers (`x-ratelimit-*`, `retry-after`, `openai-processing-ms`, …)
are forwarded on responses, alongside the proxy's own `X-Request-Id`.

## Streaming

`stream: true` returns `chat.completion.chunk` frames, then a usage-only chunk, then
`data: [DONE]`. The usage chunk is emitted whenever the upstream reports usage. When a
request is translated for another upstream format, the proxy requests
`include_usage: true` automatically regardless of `stream_options`. Mid-stream
failures emit an error frame followed by `[DONE]`. See [Streaming](../streaming.md).

## Validation errors

Two shapes exist, mirroring upstream behavior:

- JSON endpoints (chat, embeddings, speech) return **422** `{"detail": [...]}`.
- Multipart endpoints (audio, images) return **400** with an OpenAI-shaped
  `{"error": {…}}` body.

## Related

- [Tools, Reasoning & Web Search](../tools.md)
- [Streaming](../streaming.md) · [Errors & Rate Limits](../errors.md)
- [Virtual Models & Routing](../routing.md)
