---
pageClass: api-reference kicker-chat
aside: false
title: Create Response (/v1/responses)
description: OpenAI Responses API POST /v1/responses endpoint supporting SSE, WebSocket, stateful previous_response_id, tools, and Anthropic/Gemini translation.
---

# Create response

The OpenAI Responses API, with stored responses, background mode, and WebSocket
transport.

::: endpoint POST /v1/responses
Aliases `/responses` and `/v1/v1/responses` are served too.
:::

::: endpoint WS /v1/responses
Same event objects as the SSE stream; the client sends
`{"type": "response.create", …}`. See [WebSocket transport](#websocket-transport).
:::

```bash [Request]
curl http://localhost:8080/v1/responses \
  -H "Authorization: Bearer $LLM_PROXY_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "auto", "input": "Hello!"}'
```

```python [Request — OpenAI SDK]
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="sk-your-proxy-key")
resp = client.responses.create(model="auto", input="Hello!")
print(resp.output_text)
```

```json [Response]
{
  "id": "resp_9f2c…",
  "object": "response",
  "created_at": 1718047200,
  "status": "completed",
  "model": "auto",
  "output": [
    {
      "id": "msg_9f2c…",
      "type": "message",
      "role": "assistant",
      "status": "completed",
      "content": [
        {"type": "output_text", "text": "Hello! How can I help?", "annotations": []}
      ]
    }
  ],
  "usage": {
    "input_tokens": 25,
    "output_tokens": 9,
    "total_tokens": 34,
    "input_tokens_details": {"cached_tokens": 0},
    "output_tokens_details": {"reasoning_tokens": 0}
  }
}
```

## Request

Required: `model`, `input` (string or item list).

Input items: `message` (roles user/system/developer/assistant), `function_call`,
`function_call_output`, `reasoning`, `item_reference`, `custom_tool_call(_output)`,
`web_search_call`, `image_generation_call`, `local_shell_call(_output)`,
`tool_search_call` / `tool_search_output`, `agent_message`, `additional_tools`
(used by clients such as Codex; its `tools` merge into the effective tool set), and
compaction items. Unrecognized items are accepted without failing validation.

Content parts: `input_text`, `input_image` (`image_url`, `detail`), `input_file`
(`file_url` / `file_data` / `file_id`, `filename`), `input_video` (`video_url`),
`input_video_reference` (`file_id` for server execution or `video_id` for client
execution, plus `execution`), `input_audio` (`file_id` / `audio_data` /
`audio_url`, and `format` as a container name or a `{type, sample_rate}` object
for raw PCM), `encrypted_content`.

Audio file references, inline audio and video references are forwarded to a
Responses upstream unchanged, which is what lets `gpt-6.3-astra` read audio and
resolve `video_read` calls; audio parts belong in a user message, and a remote
audio URL is rejected upstream. Chat Completions upstreams take inline audio
only, and name its container as `wav` or `mp3` (`aiff`, `aac`, `ogg`, `flac`,
`m4a` and raw PCM as well on OpenRouter), so every other audio source degrades
to a text placeholder, as do video references.

`input_file.file_url` is kept as a URL for Responses upstreams. When routed to a
provider that does not accept file URLs directly, the URL is mapped to that
provider's native URL field where one exists (Anthropic `document` / `image` URL
source, Gemini `file_data.file_uri`, OpenRouter `file.file_data`, Zhipu / Z.AI
`file.file_url`, Mistral `document_url`). If the upstream accepts inline bytes
instead, the URL is downloaded and inlined (Gemini, and OpenAI / `openai-compatible`
Chat Completions `file` parts). Otherwise it degrades to a text placeholder;
see [FAQ](../../reference/faq.md#how-are-files-and-media-mapped-when-i-route-to-another-provider).

Key parameters:

| Parameter | Notes |
| --- | --- |
| `instructions` | System-level instructions |
| `store` | **Defaults to true**. Responses are persisted for retrieval |
| `background` | Forces `store=true, stream=false`; requires Redis (see below) |
| `previous_response_id` | Continuation; resolved from the local store, else against the upstream |
| `truncation` | `auto` / `disabled` |
| `max_output_tokens` | Maximum output tokens; must be ≥ 1, echoed in the response |
| `top_logprobs` | Number of top logprobs, 0–20, echoed in the response |
| `reasoning` | `effort` (`none` … `max`), `mode`, `context`, `summary` |
| `text` | `{format: text/json_object/json_schema, verbosity}` |
| `tools` | `function`, `web_search`/`web_search_preview` (with filters, context size, user location), `custom`, `tool_search`, `namespace` (child tools flattened and restored), plus `file_search`/`code_interpreter` preserved for native upstreams |
| `tool_choice` | `auto` / `required` / `none`, `{type:"function",name}`, `{type:"allowed_tools",…}` |
| `metadata` | Up to 16 pairs (≤ 64-char keys, ≤ 512-char values) |
| `service_tier`, `safety_identifier`, `prompt_cache_key`, `max_tool_calls` | Forwarded where supported |
| `stream_options` | Only `include_obfuscation` is forwarded; `include_usage` is rejected by the Responses API |

`conversation` and `prompt` are forwarded only to native Responses providers; on other
providers they are dropped. Unknown `include` values are accepted and forwarded.

Reasoning items carry `encrypted_content` when the client requests
`include: ["reasoning.encrypted_content"]` **or** when the response is stateless
(`store: false`). Stateless mode returns encrypted reasoning by default; `include`
remains supported as an explicit opt-in.

Anthropic-origin reasoning items also carry their verification payload
(`thinking.signature` / `redacted_thinking.data`) in `encrypted_content`
regardless of `include` or `store`, because the Responses format has no other field
for it and omitting it breaks extended thinking on the next turn.

::: tip Zero Data Retention (ZDR)
ZDR organizations are stateless upstream, but when `store` is omitted the proxy
cannot see that and treats the response as stored, so it gates the encrypted
reasoning behind `include`. Pass `store: false` or
`include: ["reasoning.encrypted_content"]` explicitly to receive it.
:::

## Response

The response object carries the full spec surface: `id`, `status` (`queued`,
`in_progress`, `completed`, `failed`, `incomplete`, `cancelled`), `output`,
`usage`, `error`, `incomplete_details`, plus echoes of the request parameters
(`temperature`, `top_p`, `tool_choice`, `truncation`, …).

- `usage`: `input_tokens`, `output_tokens`, `total_tokens`,
  `input_tokens_details.cached_tokens` (and `cache_write_tokens` when reported),
  `output_tokens_details.reasoning_tokens`.
- Status derivation: finish reason `length`/`content_filter` → `incomplete`;
  an error → `failed` with an `error` object.
- Output items: `message` (with `output_text` and annotations), `output_audio` (generated
  speech), `function_call`, `custom_tool_call`, `web_search_call`, reasoning items, and
  any other upstream items (preserved at their original position).
- An empty output still returns a message item with an empty `output_text`.
- The spec has a native `output_audio` item (`data`, `transcript`) for generated
  audio, streamed as `response.audio.delta` and `response.audio.transcript.delta`; it
  has no output part for generated video and none for a model-produced image, so those
  blocks (and a `file_id` image, and an audio block whose source is a `file_id` or
  URL reference) are surfaced as `output_text` items (`[Video: …]`, `[Image: …]`,
  `[Audio: …]`); the stream emits the same placeholders.

Unresolvable `previous_response_id` fails with **400** `previous_response_not_found`
instead of silently continuing.

## Stored responses

With `store` defaulting to **true**, every response is persisted: storage is
Redis-backed, keyed per API key, and expires after **24 hours** (fixed). The stored
response can then be managed with the sub-resource endpoints:

| Endpoint | Page |
| --- | --- |
| `GET /v1/responses/{id}` | [Retrieve response](retrieve-response.md) |
| `DELETE /v1/responses/{id}` | [Delete response](delete-response.md) |
| `POST /v1/responses/{id}/cancel` | [Cancel response](cancel-response.md) |
| `GET /v1/responses/{id}/input_items` | [List input items](list-input-items.md) |
| `POST /v1/responses/compact` | [Compact response](compact-response.md) |

`store: false` responses are not retrievable via `GET` (streamed responses without an
API key are not persisted either).

### Background mode

`background: true`:

- Requires Redis **and** an authenticated API-key request: otherwise 503
  `redis_not_available` (fail fast instead of returning a dead poll id).
- Returns **HTTP 200 immediately** with `status: "in_progress"`, a pre-generated id,
  `output: []`.
- The stored body is overwritten with the final result on completion, or
  `status: "failed"` with an `error` object on failure.
- Poll with `GET /v1/responses/{id}` and stop it with `/cancel`.

## Streaming

Full event set with `sequence_number` on every event and `event:` matching the body
`type`; terminal `data: [DONE]`. Failures emit `error` then `response.failed` then
`[DONE]`. Details: [Streaming](../streaming.md#openai-responses-api).

## Input token estimate

`POST /v1/responses/input_tokens` estimates the prompt size of a request
without invoking the model.

```bash
curl https://your-proxy/v1/responses/input_tokens \
  -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "gpt-5", "input": "Summarize the release notes."}'
```

```json
{"object": "response.input_tokens", "input_tokens": 12}
```

The body carries the counting-relevant fields only (`model`, `input`,
`instructions`, `tools`, `tool_choice`, `text`, `reasoning`). When the
selected provider serves its own counter (MiniMax does), the upstream's count
is returned; otherwise a local `o200k_base` estimate is used.

## WebSocket transport

`WS /v1/responses` speaks the same events as the SSE stream, as JSON text frames.

- Send `{"type": "response.create", …}` with the same fields as the HTTP request
  (`type`, `stream`, `stream_options`, `background` are stripped; streaming is forced).
- Any other message type → `400 invalid_request`.
- Turns are **sequential**: one in-flight response per connection.
- `previous_response_id` resolves from connection-local state first, then Redis
  (`store=true`). `store=false` continuations work within the same socket.
- Caps: 64 MiB per message, 60-minute connection. Auth failure closes the socket with
  `4401`; forbidden models and upstream failures arrive as `403`/`500` error frames
  instead of close codes.

## Related

- [Streaming](../streaming.md#openai-responses-api): event reference
- [Errors & Rate Limits](../errors.md)
