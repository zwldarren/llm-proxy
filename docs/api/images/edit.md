---
pageClass: api-reference kicker-images
aside: false
title: Edit Image (/v1/images/edits)
description: "OpenAI-compatible POST /v1/images/edits endpoint for image editing and inpainting."
---

# Edit image

Edit or extend an existing image with a text prompt, using a JSON body referencing
uploaded files or a multipart form with raw image files.

::: endpoint POST /v1/images/edits
JSON or multipart. Unrecognized fields are forwarded to the provider as extension
parameters. See [Vendor extension fields](create.md#vendor-extension-fields).
:::

```bash [Request — multipart]
curl http://localhost:8080/v1/images/edits \
  -H "Authorization: Bearer $LLM_PROXY_KEY" \
  -F image=@lighthouse.png \
  -F mask=@mask.png \
  -F model=gpt-image-1 \
  -F prompt="Replace the sky with a starry night" \
  -F size=1024x1024
```

```python [Request — OpenAI SDK]
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="sk-your-proxy-key")
img = client.images.edit(
    model="gpt-image-1",
    image=open("lighthouse.png", "rb"),
    mask=open("mask.png", "rb"),
    prompt="Replace the sky with a starry night",
)
print(img.data[0].url)
```

```json [Response]
{
  "created": 1718047200,
  "data": [
    {"url": "https://…/lighthouse-edited.png"}
  ]
}
```

## JSON body

`prompt` and a source: either `images` (1–16 entries with `file_id` or `image_url`)
or a stored-edit continuation via `previous_request_id` (using the prior response's
`x-request-id` header), which may omit `images`. Also `mask` and `markup`
(`file_id`/`image_url`), `model`, `n`, `size`, `quality`, `response_format`,
`user`, `safety_identifier`, `background`, `input_fidelity`, `moderation`,
`complexity`, `encrypted_edit_state`, `frame_count`, `frame_duration_ms`,
`output_compression`, `output_format`, `partial_images`, `store`, `stream` and
`svg`. Unknown fields reach the provider as extension parameters (see
[Vendor extension fields](create.md#vendor-extension-fields)); for `qwen`/`qwen-intl`
those include `watermark`, `seed`, `bbox_list`, `color_palette` and
`enable_sequential`.

`output_format` accepts `png`, `jpeg`, `webp`, `gif` and `svg` (see
[Animated GIF and SVG output](create.md#animated-gif-and-svg-output) for the
GIF/SVG constraints; edits additionally reject `mask` with `gif` and reject
combining `mask` and `markup`). `store: false` is forwarded explicitly so it
cannot be dropped by the unknown-fields policy. A continuation with an empty
`images` list omits `images` from the upstream body.

The response's `x-request-id` header is the upstream request id when present, so
a client can feed it back as `previous_request_id`.

## Multipart

File parts `image` and `image[]` (up to 16) plus a `mask` file; other fields as form
strings. Every image **must** be an uploaded file, or the request fails with
`Multipart image edits require every image to be an uploaded file`.

## Response

Same shape as [Create image](create.md): `{"created", "model"?, "data":[{"url"|"b64_json",
"encrypted_edit_state"?}], …}` with optional `safety_identifier`, `svg_usage` and
`usage` (including `output_tokens_details`). Streamed edits emit
`image_edit.partial_image` / `image_edit.completed` events with the same complete
metadata, final image and usage fields.

## Provider support

`openai`, the `openai-compatible` family, `gemini`, and `qwen` providers. See the
[capability matrix](../endpoints.md#capability-matrix).

## Related

- [Create image](create.md)
- [Errors & Rate Limits](../errors.md)
