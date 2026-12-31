---
pageClass: api-reference kicker-models
aside: false
title: 列出模型 (/v1/models)
description: "通过 GET /v1/models 列出代理配置的模型。默认公开；开启「模型列表需要 API 密钥」后需要 API 密钥，并按密钥白名单过滤。"
---

# 列出模型

列出代理配置的模型。

::: endpoint GET /v1/models
默认公开：无需凭据，返回所有已配置的模型。在 **设置 → 安全策略** 中开启
**模型列表需要 API 密钥** 后，请求需要有效的 API 密钥，列表会按该密钥的模型
白名单过滤。`/v1/*` 始终不接受控制台 JWT；开启鉴权后本路由同样只接受 API 密钥。
:::

```bash [请求]
curl http://localhost:8080/v1/models
```

开启 **模型列表需要 API 密钥** 后：

```bash [请求 — 带鉴权]
curl http://localhost:8080/v1/models \
  -H "Authorization: Bearer $LLM_PROXY_KEY"
```

```python [请求 — OpenAI SDK]
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="sk-your-proxy-key")
for model in client.models.list():
    print(model.id)
```

```json [响应]
{
  "object": "list",
  "data": [
    {"id": "my-model", "provider": "openai-prod", "object": "model"},
    {"id": "auto", "provider": "routing", "object": "model"}
  ]
}
```

## 响应

- `provider` 是该模型优先级最高的提供商。
- 开启 **模型列表需要 API 密钥** 时，列表按 API 密钥的白名单过滤（`null` = 全部，`[]` = 无）。关闭时（默认），无论请求是否携带凭据，都返回所有已配置的模型。
- 开启智能路由时，`auto`、`fast`、`best` 会以 `"provider": "routing"` 出现。
- 没有 `created`/`owned_by` 字段，也没有分页。

## 相关

- [虚拟模型与路由](/zh/api/routing)：`auto` / `fast` / `best` 三个虚拟模型
- [端点索引](/zh/api/endpoints)：所有路由，包括 `GET /v1/protocols`
