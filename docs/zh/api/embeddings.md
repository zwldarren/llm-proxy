---
pageClass: api-reference kicker-embeddings
aside: false
title: 生成向量嵌入 (/v1/embeddings)
description: 兼容 OpenAI 的 POST /v1/embeddings 向量嵌入端点，支持用量计费与跨提供商回退。
---

# 创建 Embeddings

文本嵌入向量，兼容 OpenAI。

::: endpoint POST /v1/embeddings
:::

```bash [请求]
curl http://localhost:8080/v1/embeddings \
  -H "Authorization: Bearer $LLM_PROXY_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "text-embedding-model", "input": ["hello", "world"]}'
```

```python [请求 — OpenAI SDK]
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="sk-your-proxy-key")
emb = client.embeddings.create(model="text-embedding-model", input=["hello", "world"])
print(len(emb.data[0].embedding))
```

```json [响应]
{
  "object": "list",
  "data": [
    {"object": "embedding", "index": 0, "embedding": [0.012, -0.031, "…"]},
    {"object": "embedding", "index": 1, "embedding": [0.008, 0.044, "…"]}
  ],
  "model": "text-embedding-model",
  "usage": {"prompt_tokens": 4, "total_tokens": 4}
}
```

## 请求字段

`model`（必填）、`input`（非空字符串、1–2048 个字符串、一个 Token id 数组，或 1–2048 个
Token id 数组）、`encoding_format`（默认 `float`，或 `base64`）、`dimensions`（`≥ 1`）、
`user`。

- `input`：文本输入按提供商转换。Token id 数组会原样转发给支持它的 OpenAI 兼容上游；纯文本
  提供商（`gemini`、`ollama`、`cohere`）会以 `400 invalid_request_error` 明确拒绝，不会把
  它拆成多个文本输入。
- Gemini 把多项输入合成一次 `batchEmbedContents` 调用，只有在 HTTP 400/401/403/404/405
  时才退回到逐项 `embedContent`。
- 响应中的 `encoding_format` 始终与客户端请求一致：`float` 返回数字数组，`base64` 返回
  小端 float32 的 base64 字符串，只提供单一形态的上游也是如此。
- 提供商专属控制字段（例如 OpenRouter 的 `input_type`、`provider`、`session_id`、`trace`；
  Ollama 的 `keep_alive`、`truncate`、`options`；Cohere 的 `input_type`）会从请求的未知字段
  收集，只转发给有文档说明的提供商。`user` 会被接受，但不会转发给上游。

## 响应

`{"object":"list","data":[{"object":"embedding","embedding":…,"index":…}],
"model": <alias>}`，提供商报告时还会带上 `usage`。没有流式形态。

上游完全没有报告 Token 计数时，代理会省略 OpenAI schema 必需的 `usage`，而不是编造零
Token；这是有文档说明的宽松行为（ADR-0043）。OpenRouter 的 `usage.cost`、`cost_details`
和 `is_byok` 会保留在计费元数据中，`cost: 0` 也会保留为零。

## 提供商支持

`openai`、`openai-compatible` 家族（包括 DeepSeek、Kimi、MiniMax、Moonshot、Qwen、
xAI、vLLM、SGLang、Chutes、Mistral、NanoGPT、OpenRouter）、`gemini` 和 `ollama`，见
[能力矩阵](/zh/api/endpoints#capability-matrix)。

## 相关

- [错误与速率限制](/zh/api/errors)
