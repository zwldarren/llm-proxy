---
pageClass: api-reference kicker-images
aside: false
title: Create Image (/v1/images/generations)
description: "OpenAI-compatible POST /v1/images/generations endpoint for image generation across supported upstream providers."
---

# Create image

Generate an image from a text prompt.

::: endpoint POST /v1/images/generations
JSON body. Unrecognized fields are forwarded to the provider as extension
parameters. See [Vendor extension fields](#vendor-extension-fields).
:::

```bash [Request]
curl http://localhost:8080/v1/images/generations \
  -H "Authorization: Bearer $LLM_PROXY_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "gpt-image-1", "prompt": "A lighthouse at dusk", "size": "1024x1024"}'
```

```python [Request — OpenAI SDK]
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="sk-your-proxy-key")
img = client.images.generate(model="gpt-image-1", prompt="A lighthouse at dusk")
print(img.data[0].url)
```

```json [Response]
{
  "created": 1718047200,
  "data": [
    {
      "url": "https://…/lighthouse.png",
      "revised_prompt": "A lighthouse at dusk, warm light"
    }
  ],
  "usage": {
    "input_tokens": 50,
    "output_tokens": 1240,
    "input_tokens_details": {"text_tokens": 50, "image_tokens": 0}
  }
}
```

## Request fields

`prompt` (required), `model`, `n` (1–12), `quality`, `size`, `style`,
`response_format` (`url` default, or `b64_json`), `user`, `safety_identifier`,
`background`, `moderation`, `output_format`, `output_compression`, `complexity`,
`frame_count`, `frame_duration_ms`, `partial_images`, `stream`, `svg`.

- `size`: `auto`, or `WIDTHxHEIGHT` where both edges ≥ 16 and divisible by 16, the
  larger edge ≤ 3840, and the aspect ratio within 1:3–3:1.
- `n`: the schema accepts 1–12 (the widest documented provider range). Providers
  apply their own caps; see [Vendor extension fields](#vendor-extension-fields).
- `gpt-image-*` models additionally receive `background`, `moderation`,
  `output_compression`, `output_format`, `complexity`, `frame_count`,
  `frame_duration_ms`, `partial_images`, `safety_identifier` and `svg`;
  `response_format` and `style` are omitted for them.

## Animated GIF and SVG output

GPT Image 2.6 (`gpt-image-2.6-flare`, `gpt-image-2.6-sunburst`) adds `gif` and
`svg` to `output_format` on `/v1/images/generations`.

- `gif`: `frame_count` is 2–16 (default 9) and `frame_duration_ms` has a minimum
  of 20 (default 200; the provider rounds to 10 ms and caps the encoded delay at
  655,350 ms per frame). `size` is `auto` or a `WIDTHxHEIGHT` resolution whose
  edges are multiples of 16.
- `svg`: `n` must be `1`; `svg` carries `{model?, reasoning?}` author settings.
- Both formats reject `stream`, `partial_images` and `output_compression` with
  **400** `invalid_request_error`. On `/v1/images/edits`, `gif` additionally
  rejects `mask`, and both keep the same `n`/streaming/compression constraints.
- `frame_count` and `frame_duration_ms` are GIF-only: sending either with another
  `output_format` is a **400**.

`complexity` (`low`, `medium`, `high`; upstream default `high`) controls how much
planning the model does before rendering, and is forwarded for any `gpt-image-*`
model.

Media bytes pass through unchanged: a GIF or SVG is exactly what the provider
produced, delivered as `b64_json` or `url` depending on the request.

## Vendor extension fields

Fields outside the OpenAI Images schema are passed through to the provider's
request body, so upstream-specific options stay reachable without `extra_body`
(which the OpenAI SDK offers for chat, not images).

`qwen` / `qwen-intl` (DashScope) accept:

- `image`: a public image URL, a base64 data URL, or an array of either. Supplying
  it runs image-to-image; omitting it runs text-to-image.
- `negative_prompt`, `seed`, `prompt_extend`, `prompt_extend_mode`, `enable_thinking`,
  `watermark`: forwarded into DashScope's `parameters` block.
- On `/v1/images/edits`: `color_palette`, `bbox_list`, `enable_sequential`,
  `thinking_mode`.

`qwen`/`qwen-intl` per-model caps (violations return **400** `invalid_request_error`):
`n` is 1–6 for `qwen-image-*` and 1–4 for `wan*` (1–12 with `enable_sequential`).

`gemini` maps the standard fields onto `generationConfig`. The mapping does not
depend on the model id: a field is translated whenever the request carries it,
and a model that does not understand it returns its own error.

- `size` → `imageConfig.aspectRatio` (nearest supported ratio) and
  `imageConfig.imageSize` (`512`, `1K`, `2K`, `4K`). The OpenAI `size` cap
  (larger edge ≤ 3840) leaves 8K output unreachable through this endpoint.
- `background` → `imageConfig.background` (`AUTO`, `OPAQUE`, `TRANSPARENT`), or
  `response_format.background` on the Interactions variant.
- The response's `output_format` reports the MIME type the model returned
  (`png`, `jpeg`, `webp`, `svg`), which can differ from the requested one.

On `/v1/images/edits`, `mask` is sent as a tagged part
(`image_metadata.reference_type: "MASK"` on a `generateContent` part, or an
`image_metadata` annotation on the Interactions variant), and the first of
several images is tagged `BASE_IMAGE`. Gemini masks are binary PNGs where white
marks the editable area; an OpenAI mask marks it with transparency, so invert the
polarity before sending. The proxy forwards the bytes unchanged.

With `server_params.unknown_fields_policy: error`, the proxy rejects unknown fields
instead of forwarding them, while keeping documented upstream fields for each
provider working.

## Response

`{"created": <int>, "model"?, "data":[{"url"|"b64_json", "revised_prompt"?,
"encrypted_edit_state"?}], …}` with optional `background`, `output_format`,
`quality`, `size`, `safety_identifier`, `svg_usage` and `usage` (`input_tokens`,
`output_tokens`, `total_tokens`, `input_tokens_details.{text_tokens,image_tokens}`,
optional `output_tokens_details.{text_tokens,image_tokens}`).

- The proxy does not convert between `url` and `b64_json`; you receive whatever the
  provider produced. `encrypted_edit_state` is preserved for the edits
  continuation flow.
- `stream: true` emits SSE events `image_generation.partial_image` and
  `image_generation.completed`, then `[DONE]`. Proxy-generated events carry the
  request's `background`, `output_format`, `quality` and `size`; partial events
  include `partial_image_index`; completed events include the final `b64_json`
  and a complete `usage`. A chunk split so usage arrives after the image still
  yields one completed event carrying both.
- There is no async/background image mode.

## Provider support

`openai`, the `openai-compatible` family, `gemini`, and `qwen` providers can serve
image requests. See the [capability matrix](../endpoints.md#capability-matrix) and
[Vendor extension fields](#vendor-extension-fields).

## Related

- [Edit image](edit.md)
- [Errors & Rate Limits](../errors.md)
