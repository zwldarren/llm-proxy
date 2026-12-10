---
pageClass: api-openapi
aside: false
title: OpenAPI 3.1 规范
description: LLM Proxy 全量 /v1 接口的 OpenAPI 3.1 交互式文档与可下载 JSON Schema。
---

# OpenAPI 规范

面向客户端的 `/v1` 端点机器可读 OpenAPI 规范。

::: info 范围
本规范仅覆盖 `/v1` HTTP 接口，不包含管理 API（`/api/*`）、MCP 代理（`/servers/*`）
和兼容路径别名（`/v1/v1/...`、末尾斜杠）。WebSocket 端点（`WS /v1/responses`、
`WS /v1/realtime`）不在 OpenAPI 范围内，请参见[流式响应](/zh/api/streaming)和
[端点索引](/zh/api/endpoints)。
:::

<OASpec groupByTags hideBranding />
