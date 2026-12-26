---
pageClass: api-reference kicker-images
aside: false
title: 编辑图像 (/v1/images/edits)
description: 兼容 OpenAI 的 POST /v1/images/edits 图像编辑端点。
---

# 编辑图像

用文字提示编辑或向外扩展已有图像。可以用 JSON 请求体引用已上传的文件，也可以用
multipart 直接上传图片文件。

::: endpoint POST /v1/images/edits
JSON 或 multipart。未在 schema 中定义的字段会作为扩展参数转发给提供商，见
[厂商扩展字段](/zh/api/images/create#vendor-extension-fields)。
:::

```bash [请求 — multipart]
curl http://localhost:8080/v1/images/edits \
  -H "Authorization: Bearer $LLM_PROXY_KEY" \
  -F image=@lighthouse.png \
  -F mask=@mask.png \
  -F model=gpt-image-1 \
  -F prompt="Replace the sky with a starry night" \
  -F size=1024x1024
```

```python [请求 — OpenAI SDK]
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

```json [响应]
{
  "created": 1718047200,
  "data": [
    {"url": "https://…/lighthouse-edited.png"}
  ]
}
```

## JSON 请求体

`prompt` 加来源：`images`（1–16 条，每条带 `file_id` 或 `image_url`），或通过
`previous_request_id` 续接已保存的编辑（值为上次响应的 `x-request-id` 请求头），此时可以
省略 `images`。还可带 `mask` 和 `markup`（`file_id`/`image_url`）、`model`、`n`、`size`、
`quality`、`response_format`、`user`、`safety_identifier`、`background`、
`input_fidelity`、`moderation`、`complexity`、`encrypted_edit_state`、`frame_count`、
`frame_duration_ms`、`output_compression`、`output_format`、`partial_images`、`store`、
`stream` 和 `svg`。未知字段作为扩展参数进入提供商（见
[厂商扩展字段](/zh/api/images/create#vendor-extension-fields)）；对 `qwen`/`qwen-intl`
来说，这些扩展字段包括 `watermark`、`seed`、`bbox_list`、`color_palette` 和
`enable_sequential`。

`output_format` 接受 `png`、`jpeg`、`webp`、`gif` 和 `svg`（GIF/SVG 约束见
[GIF 与 SVG 输出](/zh/api/images/create#animated-gif-and-svg-output)；编辑端点还规定 `gif`
不接受 `mask`，且 `mask` 与 `markup` 不能同时使用）。`store: false` 会显式转发，不会被
未知字段策略删除。续接请求的 `images` 为空时，上游请求体不发送 `images`。

响应的 `x-request-id` 请求头在上游给出时即上游请求 id，客户端可以把它作为下一次的
`previous_request_id`。

## Multipart

文件字段 `image` 和 `image[]`（最多 16 个），外加一个 `mask` 文件；其他字段以表单字符串
提交。每张图片**必须**是上传的文件，否则请求会以
`Multipart image edits require every image to be an uploaded file` 失败。

## 响应

结构与[生成图像](/zh/api/images/create)相同：`{"created", "model"?, "data":[{"url"|"b64_json",
"encrypted_edit_state"?}], …}`，可能带 `safety_identifier`、`svg_usage` 和 `usage`（含
`output_tokens_details`）。流式编辑会发出 `image_edit.partial_image` /
`image_edit.completed` 事件，同样带完整元数据、最终图像和 usage。

## 提供商支持

`openai`、`openai-compatible` 家族、`gemini` 和 `qwen` 类型的提供商，见
[能力矩阵](/zh/api/endpoints#capability-matrix)。

## 相关

- [生成图像](/zh/api/images/create)
- [错误与速率限制](/zh/api/errors)
