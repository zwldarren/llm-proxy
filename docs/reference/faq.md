---
title: Frequently Asked Questions (FAQ)
description: "Answers to common LLM Proxy questions: API keys vs console login, fallback priority/weights, media conversion, MCP endpoints, multi-replica scaling, and recovery."
---

# FAQ

## Can I use my console login as an API key?

No. Console JWTs are accepted only on `/api/*`. Clients use an API key (`sk-…`) on `/v1/*` and `/servers/*` (except `GET /v1/models`, which is public by default). API keys are likewise rejected on `/api/*`.

## Can I move an existing SQLite database to PostgreSQL?

Yes. Stop the proxy, back up the SQLite file, create an empty PostgreSQL database, and run `llm-proxy-migrate --source /path/to/config.db --target postgresql://user:pass@host:5432/llmproxy`. It copies every table (including secrets, API keys, providers, and usage history), resets sequences, and refuses a non-empty target. See [PostgreSQL & Redis → Migrating from SQLite to PostgreSQL](../deployment/databases.md#migrating-from-sqlite-to-postgresql).

## My key is lost: can I recover it?

No. Keys are stored as SHA-256 digests and shown once at creation. To rotate without downtime, create a replacement key, switch clients to it, and delete the old key.

## Can one model name map to several providers?

Yes. A model mapping can point to multiple providers. Set a `priority` on each mapping: higher priority is tried first, and failures fall back down the chain. Mappings with the same priority can also set a `weight` (default `1`) to split traffic (for example, `2` beside `1` receives twice the requests). See [Models & Pricing](../admin/models.md#provider-priority-and-fallback).

## Why does `cost_usd` show as null?

`null` means unknown, not free: either no rate is configured for the model/mapping, or the request had nothing billable. Configure pricing manually or via models.dev sync to compute cost. See [Cost Control](../guides/cost-control.md#1-prices).

## Why did I get HTTP 200 with an error JSON body?

The non-streaming [keepalive](../deployment/reverse-proxy.md#cloudflare-and-other-impatient-cdns) had already committed HTTP 200 before the failure occurred. Check the logs for the full error; the response body contains the error JSON. This only affects non-streaming requests that outlive the grace period (60 s by default).

## A request returned 403 `model_not_allowed`. Where do I fix it?

Two allowlists apply: the **user's** and the **key's**, and effective access is their intersection. Check [Users & Roles](../admin/users.md#model-allowlists) and [API Keys](../admin/api-keys.md). An explicitly empty allowlist denies all models.

## Does the proxy support vision / tools / reasoning / JSON mode?

Yes, provided the selected upstream supports them; the proxy translates between protocols. Capability flags on the model record drive routing and the model catalog, and do not block non-chat endpoints. See [Create chat completion](../api/chat/create-completion.md) and [Tools & Reasoning](../api/tools.md).

## How are files and media mapped when I route to another provider?

The proxy converts each media part into the form the target upstream accepts, whether as inline bytes, a remote URI, or an uploaded-file reference:

- `file_id` is passed through as-is. Because the proxy has no `/v1/files` store, the ID must have been issued by the receiving upstream. Sending an OpenAI Files API ID to Gemini (or vice versa) fails upstream.
- HTTP(S) image URIs are sent as native URL sources where supported (Anthropic `image` URL sources, Gemini `file_data.file_uri`, OpenAI / OpenRouter `image_url`). Otherwise, the proxy downloads and inlines the image before forwarding, subject to SSRF protection.
- Document URLs on Chat Completions vary by provider: OpenRouter uses `file.file_data`, Zhipu / Z.AI (GLM) uses `file.file_url`, and Mistral uses `document_url`. OpenAI and generic `openai-compatible` providers do not accept file URLs, so URL documents routed there are **downloaded and inlined as base64** (with SSRF protection) when the media type is supported. PDFs become `file` parts, while non-PDFs degrade because OpenAI's `file` part is PDF-only. DeepSeek's `file` part supports images and Files API IDs only, so documents routed there degrade.
- Zhipu / Z.AI (GLM) cannot mix a `file` part with an image or video part in the same message. Such messages are split into separate messages (`file` in one, `image_url` / `video_url` in another) while keeping text parts and ordering intact.
- Video URIs are not downloaded. Gemini fetches video itself and reliably accepts only YouTube URLs, File API URIs, or `gs://` URIs; arbitrary `https://…/v.mp4` URLs are rejected upstream.
- Anthropic has no `file` content block. Responses `input_file` parts map to Anthropic's native blocks: `application/pdf` (base64 or URL) and plain text (`.txt`, `.md`, `.csv`, etc.) become `document` blocks, images become `image` blocks, and `file_id` becomes a `document` or `image` file source. Unsupported media types (`.docx`, `.xlsx`, etc.) follow `unsupported_block_policy`.
- Anthropic has no audio content block. Audio routed there degrades to an `[Audio: …]` text placeholder; with `unsupported_block_policy: error` the request fails with a `400` instead.
- OpenAI Responses messages accept `input_text`, `input_image`, `input_file`, `input_audio` (a Files API `file_id` or an inline `audio_url` data URL, plus an optional `format` object for raw PCM), and `input_video_reference` (an uploaded `file_id`, or a `video_id` for client execution, read by the `video_read` tool). Remote audio URLs are not supported there. A Chat Completions upstream has no `file_id` or URL audio source and names its inline container as `wav` or `mp3`, so other audio degrades to an `[Audio: …]` text placeholder; OpenRouter is the exception, since its `input_audio.format` also takes `aiff`, `aac`, `ogg`, `flac`, `m4a` and `pcm16`/`pcm24`; a raw PCM source the target cannot name safely (`audio/pcm` with no depth, big-endian `audio/L16`/`L24`) degrades rather than sending a container name it would misread.
- An image carried in a `file` part (Responses `input_file`, a Chat Completions `file` part) is forwarded as the target's own image part when the upstream has no image-capable file part: `image_url` on Chat Completions, `image` content items on Gemini Interactions, `image` blocks on Cohere. DeepSeek takes images on its own `file` part but has no URL field there, so a URL-only image becomes `image_url`.
- Responses `input_video` becomes a video block: providers that accept video (Gemini) receive it as video, while providers without a video input degrade it to text. `input_video_reference` keeps its `file_id` / `video_id` and `execution` for Responses upstreams and degrades elsewhere. A hosted reference carries no bytes, so Gemini gets `file_data` without a guessed MIME type.
- Multimodal tool results stay structured where supported (Responses `function_call_output.output`, Gemini 3 `functionResponse.parts`). A wire with no media slot inside a tool message (Chat Completions `role: "tool"`, Ollama, Cohere `ToolContent`) carries the representable media in a following user turn instead of degrading it to a placeholder; documents, audio and video also keep a text placeholder in the tool message.
- Any block the target provider cannot represent follows `unsupported_block_policy`. **Provider default** resolves to `drop` for all providers today, while `degrade` keeps a text placeholder (`[Image: …]`, `[File: …]`, or `[<TypeName> block]`). A media payload inside a block type the wire does support but cannot address (an audio URL on Chat Completions, a video reference, audio on Anthropic, an unrepresentable image or document source, audio or video inside a tool result) keeps that placeholder under `drop`/`degrade` and fails with a `400` under `error`; the block is never lost silently.
- Generated media on the response side keeps whatever the client can still act on: the URL, or the reference (`file_id=…`, `video_id=…`), falling back to the media type when the block carries neither. That is deliberately different from a degraded request prompt, which reports the media type only, because a handle means nothing to the model reading it. Chat Completions delivers audio in `message.audio`, images as markdown, and a video block as a `[Video: …]` text stand-in. The Responses wire carries audio natively as an `output_audio` item (streamed as `response.audio.delta` / `response.audio.transcript.delta`); it has no output part for video or for a model-produced image, so those (and a `file_id` image) become `output_text` items, and the streaming path emits the same placeholders. Anthropic Messages carries images and documents natively, while audio, video and streamed media render as text placeholders.

## Can I export logs to my own system?

There is no bulk export endpoint. Use `GET /api/logs` with cursor pagination (up to 200 per page) or collect container stdout. Per-user tracing to Langfuse, OpenTelemetry, or LangSmith covers LLM-level observability.

## Is there an OpenAPI/Swagger page?

Not at runtime: `/docs`, `/redoc`, and `/openapi.json` stay disabled on the server. A generated OpenAPI 3.1 document covering `/v1` is published at [OpenAPI Specification](../api/openapi.md), matching the request schemas the server validates. Pair it with the [Endpoint Index](../api/endpoints.md).

## Can I run multiple replicas?

Yes, with PostgreSQL and `REDIS_ENABLED=true` plus `REDIS_RATE_LIMIT_ENABLED=true`. Without Redis, rate limits, circuit breaker state, and provider statistics are per-process. Migrations run at startup per process, so run migrations once before scaling out. See [PostgreSQL & Redis](../deployment/databases.md).

## Is response keepalive on by default?

Yes. With no saved override, the runtime defaults to **enabled, 60 s grace, 15 s interval**, matching what the Settings form displays. Disable it there if a client cannot tolerate whitespace heartbeats.

## Does the proxy inject MCP tools into model requests?

No. MCP servers are exposed as MCP endpoints at `/servers/<name>/mcp` for MCP clients; they are not injected into `/v1/*` model requests. See [MCP Servers](../admin/mcp.md).

## What happens to a request when the client disconnects?

The upstream call is cancelled and the request is logged with status **499**. Budgets count whatever usage was recorded up to that point.

## I'm locked out of the console. How do I get back in?

- Login lockout is **off by default**, so a wrong password normally returns 401. If you enabled it and are locked out, wait out the 15-minute window or restart the proxy (lockout counters live in process memory).
- Another admin can reset your password from **Team** (which forces a password change at next sign-in).
- If you are the **last admin** and forgot your password, run the offline recovery command on the host with database access:

  ```bash
  uv run llm-proxy-reset-password --username admin --config /path/to/config.db
  ```

  The password is read interactively so it never appears in shell history. The account is forced to change it at next sign-in, and all existing JWTs and session API keys for that account are revoked. Omit `--config` if the database is at the default path, and stop the proxy first so there is only one writer.

## Which languages does the console support?

English and 中文, switchable per user in **Account → Preferences** (stored locally in the browser).

## Where do feature requests and bugs go?

Open an issue on [GitHub issues](https://github.com/zwldarren/llm-proxy/issues).
