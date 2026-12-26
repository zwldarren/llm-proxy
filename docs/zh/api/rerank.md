---
pageClass: api-reference kicker-rerank
aside: false
title: 文档重排序 (/v1/rerank)
description: 兼容 Cohere v1 的 POST /v1/rerank 文档重排序端点。
---

# 重排文档

按查询语句给文档列表打分，返回最相关的文档，得分高的排前面。兼容 Cohere。

::: endpoint POST /v1/rerank
:::

客户端只提供 `POST /v1/rerank`。Cohere v2 的协议格式（`POST /v2/rerank`）与这套归一化
的 v1 契约不同（文档只能为字符串、usage 位于 `meta`、没有 `return_documents`），因此
`/v2/rerank` 不作为别名注册，Cohere v2 SDK 也不能直接当本端点的客户端使用。

```bash [请求]
curl http://localhost:8080/v1/rerank \
  -H "Authorization: Bearer $LLM_PROXY_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "cohere/rerank-v3.5",
    "query": "What is the capital of France?",
    "documents": [
      "Paris is the capital of France.",
      "Berlin is the capital of Germany."
    ],
    "top_n": 1
  }'
```

```json [响应]
{
  "id": "gen-rerank-1234567890-abc",
  "model": "cohere/rerank-v3.5",
  "provider": "Cohere",
  "results": [
    {
      "index": 0,
      "relevance_score": 0.98,
      "document": {"text": "Paris is the capital of France."}
    }
  ],
  "usage": {"total_tokens": 150, "search_units": 1, "cost": 0.001}
}
```

## 请求字段

`model`（必填）、`query`（必填）、`documents`（必填，且不能为空）。

- `query` 可为字符串，也可为供多模态模型（如 Jina `jina-reranker-m0`）使用的
  `{text?, image?}` 对象。`cohere` 提供商收到非字符串 `query` 会返回 `400`。
- `documents` 的每一项可以是纯字符串，也可以是带 `text` 和／或 `image`（远程 URL 或
  base64 data URI）的对象，供多模态重排模型使用。两者都没有的对象会被以 `422` 拒绝。
- `top_n`（`≥ 1`）限制返回多少条文档。取值超过文档总数时，代理会把它截断为文档总数。
  省略时沿用上游自己的默认值。
- `return_documents`：设为 `false` 时每条结果都不再带 `document`，只留索引和分数；
  设为 `true` 时保证每条结果都带文档，优先用上游回显，缺失时按索引从请求的 `documents`
  补回；省略时沿用上游自己的默认值。这一投影由代理完成，不会转发给上游。
- `user` 会被接受，并转发给在该端点上对此有文档说明的提供商（OpenRouter）；没有说明的
  提供商（Cohere）收不到它。

OpenRouter 还文档化了 `provider`（它的路由块）、`session_id` 和 `trace`；Jina 文档化了
`max_doc_length` 和 `return_embeddings`。这里同样接受，并且只转发给有文档说明的提供商
（当 rerank 上游主机为 `jina.ai` 时 Jina 选项会被豁免放行）。

Cohere 的 v2 专属选项会被接受，并转发给 `cohere` 类型的提供商：`max_tokens_per_doc`
（截断过长的文档）、`priority`（接纳顺序）和 `relevant_spans`
（`{mode: enabled|disabled, threshold?, max_spans?}`，Rerank 5 及更新版本；打开后，
驱动每条得分的片段会通过 `results[].relevant_spans` 返回）。Cohere v1 专属的排序控制字段
（`rank_fields`、`max_chunks_per_doc`）在协议 schema 中声明，供 v1 兼容上游使用；发往
`cohere` 提供商时会以 `400` 拒绝，不会静默丢失排序语义。

结构化文档是开放的：上游有文档说明的额外键会被透传。

## 响应

`results` 里带 `index`（在请求 `documents` 列表中的位置）、`relevance_score`（越大越
相关），以及上游回显的 `document`（除非被抑制）。请求启用了 `relevant_spans` 且上游
有报告时，`relevant_spans` 会原样出现在结果里，格式为上游的 `{start, end, score}`
对象。上游报告了 `id` 时响应里才有 `id`；由路由器（OpenRouter）指明应答提供商时才有
`provider`。

上游返回向量嵌入时，`results[].embedding` 会原样回显（例如 Jina 开启
`return_embeddings: true`）。

上游返回 `usage` 时才给出 `usage`，各提供商用同一套字段：`total_tokens`、
`search_units`，以及提供商报告时的计费 `cost`（合法的 `cost: 0` 也会保留）。
OpenRouter 本身就用这些键；Cohere 的 `meta.tokens`、`meta.billed_units`（计费输入
Token 的回退来源）和 `meta.billed_units.search_units` 会映射到这些键，提供商在 usage
块里加的其他键不会传给客户端。上游为 Cohere 时原始 `meta` 也会一并回显。

没有流式形态：重排以单个 JSON 响应体返回。本路径的错误使用 Cohere 顶层
`{"message": ...}` 信封。提供商报告的 `cost` 优先于代理自己的价格估算用于计费。

## 提供商支持

`cohere`（原生 `/v2/rerank`，例如 `rerank-v3.5`、`rerank-v5.0-pro`）、`openrouter`
（它的 `/api/v1/rerank` 路由，例如 `cohere/rerank-v3.5`、`cohere/rerank-4-fast`、
`cohere/rerank-4-pro`），以及 `openai-compatible` 家族（它们的 `/rerank` 路由由提供商的
base URL 或 `endpoint_base_urls` 里的 `rerank` 项解析而来，例如 vLLM、SGLang、
Jina 或自建的 Cohere 兼容服务）。原生 Cohere v2 会以 `400` 拒绝只有图片或结构化的文档、
结构化 query 以及 v1 专属排序控制字段。见[能力矩阵](/zh/api/endpoints#capability-matrix)。

请求指定的模型必须带 `supports_rerank` 标志；没有该标志的模型会在调用任何提供商之前
以 `400 invalid_request_error` 拒绝。

## 相关

- [错误与速率限制](/zh/api/errors)
