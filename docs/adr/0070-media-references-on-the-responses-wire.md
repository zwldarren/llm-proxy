# Media references ride the Responses wire; every other wire degrades loudly

## Status

Accepted (2026-12). Extends the schema-widening rule of
[ADR-0067](0067-responses-api-2026-11-parity.md) from tools to media input.

## Context

ADR-0067 widened a schema that was narrower than the wire it claims to speak:
a request the proxy rejects with a 422 never reaches an upstream that could have
answered it. Media input had the same defect, in both directions.

**Narrower than the wire.** `input_audio.format` was a closed enum of six
container names, but the Responses API also takes an object form for raw PCM
(`{"type": "audio/pcm", "sample_rate": 16000}`), and `input_audio` accepts a
Files API `file_id` where the proxy modelled only `audio_data` and `audio_url`.
Video had no reference form at all: a `video_read` call is answered by a client
holding a `video_id`, and a server-execution `file_id`, and neither survived
parsing. A part the schema did not model fell back to a raw item dict and was
dispatched as an unrelated item type, silently dropping the whole user turn.

**Wider than the wire.** In the other direction, `AudioBlock` sources addressed
by `file_id` were rebuilt as `input_text` placeholders, and a chat wire received
`audio_url` parts (an assistant-output shape) and file ids dressed up as URLs.

## Decision

**The unified model gains one field and one source type, not a parallel type.**

- `AudioBlock.extra["format"]` carries the raw wire format object. `sample_rate`
  has no `AudioSource` field, and it must survive to a native upstream or raw
  PCM arrives unplayable. `extra` is the established carrier for wire knobs
  (`VideoBlock`, `ToolUseBlock`), so no new model is introduced.
- `VideoSource.type` gains `video_id`. A caller-owned handle and an uploaded
  file are two different wire fields; encoding the second as
  `file_id` + `extra["reference"]` made the string a lie that three modules had
  to agree on.
- `execution` (`server` / `client`) rides `VideoBlock.extra`. It is a
  wire-level declaration about who inspects the video, not a property of the
  bytes.

**One builder per part, shared by both sides.** `serialization/responses_parts.py`
defines `audio_input_part()` and `video_reference_part()`. The Open Responses
protocol serializer rebuilds stored input for the client and the OpenAI
Responses provider serializer builds the upstream body; they emitted the same
shapes twice before (ADR-0009 permits protocol code to call a shared dialect
helper).

**The protocol rebuild echoes a remote `audio_url`; the provider body degrades
it.** A remote `audio_url` is legal on the protocol wire because the client sent
it, and `response.input` must round-trip. The OpenAI upstream rejects a
non-`data:` URL, so the provider builder returns nothing and the block degrades.

**Chat Completions carries inline audio only, named per provider.** The part
takes base64 in a container the target recognizes: `wav`/`mp3` for OpenAI's
enum, and additionally `aiff`, `aac`, `ogg`, `flac`, `m4a` and raw PCM for
OpenRouter, whose format set is documented
(https://openrouter.ai/docs/guides/overview/multimodal/audio). A `file_id` or
URL source, or a container the target cannot name, degrades to a text
placeholder rather than a part the upstream rejects.

**A degraded block reports its media type, never an upstream handle.** The
`[Audio: …]` placeholder shows the media type, matching the image and video
degraders. A file id is meaningless to the provider that receives the degraded
prompt.

## Consequences

- A `gpt-6.3-astra` client can send audio by `file_id`, raw PCM with a sample
  rate, and a client-execution `video_id`; the proxy forwards all three and the
  `video_read` tool resolves the reference.
- `docs/api/chat/create-response.md`, `docs/reference/faq.md` and their Chinese
  mirrors state what each wire accepts, including the OpenRouter exception.
- `function_call_output.output` cannot carry audio or video references: the part
  types are user-message content only, so `serialization/openai/serializer.py`
  degrades them inside tool output instead of shipping a 400.
- Gemini receives a hosted reference as `file_data` without a MIME type. The
  defaults (`audio/mp3`, `video/mp4`) were guesses, and labelling an uploaded
  wav `audio/mp3` is worse than leaving the optional field out.
