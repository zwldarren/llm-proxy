---
pageClass: api-reference kicker-images
aside: false
title: 生成图像 (/v1/images/generations)
description: 兼容 OpenAI 的 POST /v1/images/generations 图像生成端点。
---

# 生成图像

根据文字提示生成图像。

::: endpoint POST /v1/images/generations
JSON 请求体。未在 schema 中定义的字段会作为扩展参数转发给提供商，见
[厂商扩展字段](#vendor-extension-fields)。
:::

```bash [请求]
curl http://localhost:8080/v1/images/generations \
  -H "Authorization: Bearer $LLM_PROXY_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "gpt-image-1", "prompt": "A lighthouse at dusk", "size": "1024x1024"}'
```

```python [请求 — OpenAI SDK]
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="sk-your-proxy-key")
img = client.images.generate(model="gpt-image-1", prompt="A lighthouse at dusk")
print(img.data[0].url)
```

```json [响应]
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

## 请求字段

`prompt`（必填）、`model`、`n`（1–12）、`quality`、`size`、`style`、
`response_format`（默认 `url`，或 `b64_json`）、`user`、`safety_identifier`、
`background`、`moderation`、`output_format`、`output_compression`、`complexity`、
`frame_count`、`frame_duration_ms`、`partial_images`、`stream`、`svg`。

- `size`：`auto`，或 `宽x高`：两条边都 ≥ 16 且能被 16 整除，较长边 ≤ 3840，宽高比
  在 1:3–3:1 之间。
- `n`：schema 接受 1–12（各提供商公开的最宽范围）。实际生效的上限由提供商自己决定，
  见[厂商扩展字段](#vendor-extension-fields)。
- `gpt-image-*` 系列的模型还会收到 `background`、`moderation`、`output_compression`、
  `output_format`、`complexity`、`frame_count`、`frame_duration_ms`、`partial_images`、
  `safety_identifier` 和 `svg`；对它们不下发 `response_format` 和 `style`。

## GIF 与 SVG 输出 {#animated-gif-and-svg-output}

GPT Image 2.6（`gpt-image-2.6-flare`、`gpt-image-2.6-sunburst`）在
`/v1/images/generations` 的 `output_format` 上增加了 `gif` 和 `svg`。

- `gif`：`frame_count` 为 2–16（默认 9），`frame_duration_ms` 最小 20（默认 200；
  提供商按 10 ms 取整，并把编码后的单帧时长封顶在 655,350 ms）。`size` 取 `auto`，
  或两条边都是 16 的倍数的 `宽x高`。
- `svg`：`n` 必须为 `1`；`svg` 携带 `{model?, reasoning?}` 作者设置。
- 两种格式都不接受 `stream`、`partial_images` 和 `output_compression`，带上会返回
  **400** `invalid_request_error`。在 `/v1/images/edits` 上，`gif` 还不接受 `mask`，
  两种格式的 `n`／流式／压缩约束与生成端点相同。
- `frame_count` 和 `frame_duration_ms` 只对 GIF 有效：与其它 `output_format` 一起发送
  返回 **400**。

`complexity`（`low`、`medium`、`high`，上游默认 `high`）控制模型渲染前的规划量，对任何
`gpt-image-*` 模型都会下发。

代理原样透传媒体字节：GIF 或 SVG 就是提供商产出的内容，放在 `b64_json` 还是 `url` 里
取决于请求本身。

## 厂商扩展字段 {#vendor-extension-fields}

OpenAI Images schema 之外的字段会直接进入提供商的请求体，不借助 `extra_body` 也能使用
特定上游的选项（OpenAI SDK 只在 chat 上提供 `extra_body`，图像接口没有）。

`qwen` / `qwen-intl`（DashScope）接受：

- `image`：公网图片 URL、base64 data URL，或二者的数组。带上它就是图生图，不带就是
  文生图。
- `negative_prompt`、`seed`、`prompt_extend`、`prompt_extend_mode`、`enable_thinking`、
  `watermark`：放进 DashScope 的 `parameters` 块。
- 在 `/v1/images/edits` 上：`color_palette`、`bbox_list`、`enable_sequential`、
  `thinking_mode`。

`qwen`/`qwen-intl` 按模型规定上限（超出返回 **400** `invalid_request_error`）：
`qwen-image-*` 的 `n` 为 1–6，`wan*` 为 1–4（带 `enable_sequential` 时为 1–12）。

`gemini` 会把标准字段映射到 `generationConfig`。映射不看模型 id：请求里带了这个字段就
翻译，模型不支持时由上游返回它自己的错误。

- `size` → `imageConfig.aspectRatio`（取最接近的支持比例）和
  `imageConfig.imageSize`（`512`、`1K`、`2K`、`4K`）。OpenAI 的 `size` 上限
  （长边 ≤ 3840）使得这个接口拿不到 8K 输出。
- `background` → `imageConfig.background`（`AUTO`、`OPAQUE`、`TRANSPARENT`）；
  Interactions 变体上是 `response_format.background`。
- 响应里的 `output_format` 报告模型实际返回的 MIME 类型（`png`、`jpeg`、`webp`、
  `svg`），可能与请求的不同。

在 `/v1/images/edits` 上，`mask` 会作为带标记的 part 发送（`generateContent` 里是
`image_metadata.reference_type: "MASK"`，Interactions 变体上是 `image_metadata` 注解），
多张图时第一张标记为 `BASE_IMAGE`。Gemini 的遮罩是二值 PNG，白色表示可编辑区域；
OpenAI 的遮罩用透明表示可编辑区域，发送前需要反转极性。代理不会改动图片字节。

设置 `server_params.unknown_fields_policy: error` 后，代理会拒收未知字段，但各提供商
已文档化的上游字段仍可正常使用。

## 响应

`{"created": <int>, "model"?, "data":[{"url"|"b64_json", "revised_prompt"?,
"encrypted_edit_state"?}], …}`，可能附带 `background`、`output_format`、`quality`、
`size`、`safety_identifier`、`svg_usage` 和 `usage`（`input_tokens`、`output_tokens`、
`total_tokens`、`input_tokens_details.{text_tokens,image_tokens}`，以及可选的
`output_tokens_details.{text_tokens,image_tokens}`）。

- 代理不会在 `url` 和 `b64_json` 之间转换，提供商返回什么就是什么。
  `encrypted_edit_state` 会保留，用于编辑续接流程。
- `stream: true` 会发出 SSE 事件 `image_generation.partial_image` 和
  `image_generation.completed`，最后是 `[DONE]`。代理合成的 partial 事件带请求的
  `background`、`output_format`、`quality`、`size` 和 `partial_image_index`；completed
  事件带最终 `b64_json` 与完整 `usage`。图像与 usage 分在不同 chunk 时，仍只产出一个同时
  携带两者的 completed 事件。
- 没有异步或后台图像模式。

## 提供商支持

`openai`、`openai-compatible` 家族、`gemini` 和 `qwen` 类型的提供商都能承接图像请求，见
[能力矩阵](/zh/api/endpoints#capability-matrix)和[厂商扩展字段](#vendor-extension-fields)。

## 相关

- [编辑图像](/zh/api/images/edit)
- [错误与速率限制](/zh/api/errors)
