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

`images` (1–16 entries with `file_id` or `image_url`), optional `mask`
(`file_id`/`image_url`), plus `prompt`, `model`, `n`, `size`, `quality`,
`response_format`, `user`, `background`, `input_fidelity`, `moderation`,
`output_compression`, `output_format`, `partial_images`, `stream`. Unknown fields
reach the provider as extension parameters (see
[Vendor extension fields](create.md#vendor-extension-fields)); for `qwen`/`qwen-intl`
those include `watermark`, `seed`, `bbox_list`, `color_palette` and
`enable_sequential`.

`output_format` on this endpoint is limited to `png`, `jpeg` and `webp`; `gif`
and `svg` are generation-only (see
[Animated GIF and SVG output](create.md#animated-gif-and-svg-output)).

## Multipart

File parts `image` and `image[]` (up to 16) plus a `mask` file; other fields as form
strings. Every image **must** be an uploaded file, or the request fails with
`Multipart image edits require every image to be an uploaded file`.

## Response

Same shape as [Create image](create.md): `{"created", "data":[{"url"|"b64_json"}], …}`
with optional `usage`. Streamed edits emit `image_edit.partial_image` /
`image_edit.completed` SSE events.

## Provider support

`openai`, the `openai-compatible` family, `gemini`, and `qwen` providers. See the
[capability matrix](../endpoints.md#capability-matrix).

## Related

- [Create image](create.md)
- [Errors & Rate Limits](../errors.md)
