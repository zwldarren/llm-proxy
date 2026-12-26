---
pageClass: api-reference kicker-audio
aside: false
title: Create Transcription (/v1/audio/transcriptions)
description: "OpenAI-compatible speech-to-text POST /v1/audio/transcriptions endpoint."
---

# Create transcription

Speech-to-text on an uploaded audio file. Multipart form data.

::: endpoint POST /v1/audio/transcriptions
`multipart/form-data`. Missing `model`/`file` or a non-numeric `temperature` → 400
with an OpenAI-shaped error.
:::

```bash [Request]
curl http://localhost:8080/v1/audio/transcriptions \
  -H "Authorization: Bearer $LLM_PROXY_KEY" \
  -F file=@recording.mp3 \
  -F model=whisper-model \
  -F response_format=verbose_json \
  -F timestamp_granularities[]=word
```

```python [Request — OpenAI SDK]
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="sk-your-proxy-key")
text = client.audio.transcriptions.create(
    model="whisper-model",
    file=open("recording.mp3", "rb"),
)
print(text.text)
```

```json [Response]
{
  "task": "transcribe",
  "language": "en",
  "duration": 12.5,
  "text": "Hello from the proxy!",
  "segments": [
    {
      "id": 0,
      "start": 0.0,
      "end": 2.1,
      "text": " Hello from the proxy!",
      "words": [
        {"word": " Hello", "start": 0.0, "end": 0.4},
        {"word": " proxy!", "start": 1.7, "end": 2.1}
      ]
    }
  ]
}
```

## Request fields

`file` (required), `model` (required), `language`, `prompt`,
`response_format` (default `json`), `temperature`, `stream` (strict boolean
`true`/`false`; other values are rejected with `400`), `chunking_strategy`,
multi-value `timestamp_granularities[]`, `include[]`, `languages[]`, `keywords[]`,
`known_speaker_names[]` and `known_speaker_references[]`. Other form fields stay
subject to the provider's unknown-fields policy.

## Response formats

- `json` → `{"text": …}` (default), plus `languages` when reported
- `verbose_json` → adds `task`, `language`, `duration`, `segments`, `words`
- `text` / `srt` / `vtt` → `text/plain`
- `diarized_json` → `duration`, `segments`, `task`

`usage` is included when reported. The token variant carries `type: "tokens"`,
token counters and `input_token_details.{audio_tokens,text_tokens}`; the duration
variant is `{type: "duration", seconds}`. `stream: true` returns SSE with
blank-line event delimiters preserved; the proxy does not inject `include[]=usage`.

## Provider support

`openai`, the `openai-compatible` family (except `qwen`/`qwen-intl`, whose
OpenAI-compatible ASR surface is `/chat/completions` with `input_audio` instead),
and `openrouter` (STT). `gemini` has no transcription endpoint: send the audio
as an `input_audio` content part to `/v1/chat/completions` instead. See the
[capability matrix](../endpoints.md#capability-matrix).

## Related

- [Create speech](speech.md) · [Create translation](translation.md)
- [Errors & Rate Limits](../errors.md)
