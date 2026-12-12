# Media output keeps the wire's slot; media input gates the candidate pool

## Status

Accepted (2026-12). Extends the media-reference contract of
[ADR-0070](0070-media-references-on-the-responses-wire.md) to the response side.

## Context

ADR-0070 made every client-wire media part survive the request build: a payload a
provider cannot address degrades to a measured placeholder rather than a part the
upstream rejects. Two gaps remained.

**The response side was silent.** A Gemini or Interactions turn can return audio
(TTS) or video. Chat Completions has `message.audio` but no video slot; the Responses
schema has a native `output_audio` item (plus `response.audio.delta` events) but no
`output_video` and no model-produced-image part; Anthropic Messages has none of the
three. The formatters dropped audio and video, so a client saw an empty completion for
a turn the provider had answered. The Anthropic streaming transformer suppressed media
segments outright.

**Routing ignored two modalities.** The candidate pool filtered on
`supports_images` only. A request carrying `input_audio` or `input_video` could be
routed to a model with no audio or video support, and the failure surfaced upstream
rather than as an explicit refusal.

## Decision

**A media block the client wire cannot carry keeps the client informed, on every
output path.**

- Chat Completions: `message.audio` keeps its native field; a video block renders
  `[Video: <url>|<type>=<id>|<media type>]`, and a `file_id` image (no URL to render)
  renders `[Image: file_id=<id>]`.
- Responses: audio keeps the spec's native `output_audio` item (`data`, `transcript`),
  streamed as `response.audio.delta` / `response.audio.transcript.delta` on an item of
  its own — `ResponseOutputMessage.content` is text or refusal, so audio cannot ride a
  message item. Video, `file_id` images and an audio block whose source is a URL or
  file reference become `output_text` items with the placeholder vocabulary; the
  stream emits those as text deltas.
- Anthropic Messages: audio and video render as text blocks, and the stream opens a
  text block for an image/audio media segment instead of suppressing it.
- Output placeholders may carry the URL or reference the client can still use. This
  is deliberately different from the request-side degrader, which reports the media
  type only: a handle means nothing to the model reading the degraded prompt.

**`unsupported_block_policy: error` reaches media payloads, not only block types.** A
block type the wire supports but cannot address (audio on Anthropic, a video reference
or audio URL on Chat Completions, a video URL on Responses, an unrepresentable image or
document source, audio or video inside a tool result) now fails the request with a
`400` under `error`. `drop`/`degrade` keep the ADR-0070 placeholder instead: dropping a
supported block would lose data the client did send. For a tool result this supersedes
ADR-0070's "degrades inside tool output instead of shipping a 400" for the `error`
policy only.

**The payload has to be parsed before the policy can see it.** For the error policy
to reach media, the parse side must produce a block rather than a `RawBlock`: an
OpenAI-wire `input_video`/`input_audio` part arriving at `/v1/messages` is parsed into
the shared video and audio blocks, so a target that cannot address it follows the
policy like any other payload. Two audio shapes carry information the unified
`AudioBlock` must not drop: the Responses `format` object (raw PCM with a sample
rate) is kept in `AudioBlock.extra`, and a PCM source the target cannot name safely
(`audio/pcm` with no depth, or big-endian `audio/L16`/`L24`) degrades on OpenRouter
instead of sending a container name it would misread.

**An audio endpoint a provider does not serve answers `400`, not `500`.** Cohere's v2
API has no speech-synthesis or translation endpoint and Gemini exposes neither a
transcription nor a translation route in the shape this proxy calls; both now reject
those requests with a `ValidationError` naming the endpoint that does exist. This is
an endpoint-existence check, not capability gating: `supports_tts` and `supports_stt`
stay descriptive (see Consequences).

**A model declares its media inputs; smart routing filters on them.** Models gain
`supports_audio_input` and `supports_video_input`, derived from models.dev
`modalities.input` during metadata sync like `supports_images`. The router detects
`input_audio`/`audio`/`audio_url` and `input_video`/`input_video_reference`/
`video_url`/`video` parts in the request, including parts nested in a tool result
(Anthropic `tool_result.content`, Responses `function_call_output.output`), and drops
candidates that do not declare the modality — never relaxed by the
graceful-degradation ladder, for the same reason image capability is not.

## Consequences

- A TTS or video model served through any client protocol returns the media the wire
  can carry — native `audio` on Chat Completions, `output_audio` on Responses — and a
  visible text stand-in where it has no slot, so billing, logs and the client all agree
  that the turn produced media.
- The capability flags gate routing only. `supports_image_generation`,
  `supports_tts`, `supports_stt` and `supports_embedding` stay descriptive: the
  dedicated audio and image endpoints are not gated by them, and the admin UI copy
  says so.
- `docs/api/chat/create-completion.md`, `create-response.md`, `messages.md` and the
  FAQ state the placeholder vocabulary, including the request/response difference.
