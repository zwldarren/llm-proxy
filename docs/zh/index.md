---
home: true
layout: home
title: 可自托管的高性能 LLM API 网关（OpenAI / Anthropic / MCP）
titleTemplate: false
description: 可自托管的多提供商 LLM API 网关，吞吐量达到 LiteLLM 的 4 倍。支持 OpenAI、Anthropic 与 Cohere 协议互转，开箱接入 Claude Code 与 Codex，内置 MCP 托管、预算控制与 Vue 3 管理控制台。
hero:
  name: LLM Proxy
  tagline: 可自托管的高性能 LLM 网关，吞吐量达到 LiteLLM 的 4 倍。支持 OpenAI、Anthropic 与 Cohere 协议接入，开箱适配 Claude Code 与 Codex，内置 MCP 托管、预算控制与管理控制台。
  actions:
    - text: 开始使用
      link: /zh/getting-started/installation
      type: primary
    - text: 对比 LiteLLM
      link: /zh/guides/litellm-alternative
      type: secondary
    - text: API 参考
      link: /zh/api/
      type: secondary
features:
  - title: 统一的 base URL
    details: 保留现有的 OpenAI 或 Anthropic SDK，把 base URL 指向网关。网关按上游格式重写请求，再把响应翻译回来。
  - title: 自动重试与回退
    details: 模型映射按优先级排序。请求失败时先在同一提供商重试，再沿映射链回退；连续失败的提供商会暂时被熔断器跳过。
  - title: 本地虚拟模型路由
    details: auto、fast、best 在本地对请求分类（不调用 LLM），再按复杂度、成本和能力选择已配置的模型。
  - title: 密钥与账户预算
    details: 价格覆盖输入、输出、缓存、音频和图像 Token。用量分析显示钱花在哪里，美元预算在账单到来前拦住请求。
  - title: 控制台管理配置
    details: 提供商、模型、定价、密钥、MCP 服务器、追踪和策略都存在数据库里，修改后自动重载，不需要重启，也不需要改配置文件。
  - title: MCP 托管与网络搜索
    details: 在 /servers/<name>/mcp 暴露 MCP 服务器，团队成员用同一套密钥访问；web_search 调用交给 SearXNG、Ollama 或托管搜索 API。
footer: MIT 许可 · LLM Proxy
---

LLM Proxy 是一个可自托管的 LLM API 网关。把现有的 OpenAI 或 Anthropic SDK 指向它
（或者把 Cohere SDK 指向 rerank 端点），网关会把请求发给实际提供该模型的上游，再把
响应翻译回来。回退、成本感知路由、预算、请求日志和控制台都内置，修改配置不需要重启。

![使用统计面板](../screenshots/usage.png)

## 工作原理

```text
客户端                      LLM Proxy                                上游
OpenAI / Anthropic /  ──▶  鉴权、白名单与预算检查
Cohere rerank 协议         路由：映射、重试、回退、熔断          ──▶ 提供商 API
                      ◀──  翻译回客户端协议
```

请求可以以 OpenAI Chat Completions 进入、以 Anthropic Messages 离开；两端协议相同
时也可以原样转发。[核心概念](/zh/getting-started/concepts)解释了这些术语。

## 协议翻译

| 协议 | 端点 |
| --- | --- |
| **OpenAI Chat Completions** | `POST /v1/chat/completions` |
| **OpenAI Responses** | `POST /v1/responses`（检索、删除、取消、输入条目、压缩、SSE 与 WebSocket） |
| **Anthropic Messages** | `POST /v1/messages`（以及 `POST /v1/messages/count_tokens`） |
| **Cohere 兼容 rerank** | `POST /v1/rerank`（别名 `POST /v2/rerank`） |
| **评估** | `POST /v1/systemone` · `POST /v1/decisions` |
| **OpenAI 兼容工具集** | `/v1/embeddings` · `/v1/images/generations` · `/v1/images/edits` · `/v1/audio/speech` · `/v1/audio/transcriptions` · `/v1/audio/translations` · `/v1/models` |

完整的路由、鉴权列和提供商能力矩阵见[端点索引](/zh/api/endpoints)。

## 智能路由与容错

- 请求里写 `auto`、`fast` 或 `best`，网关会在本地分类（不调用 LLM），按复杂度、成本
  和能力挑一个已配置的模型。可选的路由判定器可以处理拿不准的首轮请求。
- 成本感知路由分 `ECONOMY`、`BALANCED`、`PREMIUM` 三个档位，并根据实际请求结果动态
  调整选择。
- 请求失败先在同一提供商重试，再回退到映射链中的下一个提供商。连续失败的提供商会触发
  熔断，暂时被跳过。
- 非流式请求较慢时发送保活心跳，避免被 CDN 断开。客户端放弃的请求会被取消并记为 499。

## MCP 与网络搜索

- 以 stdio 或 HTTP 接入 MCP 服务器后，团队成员在 `/servers/<name>/mcp` 使用同一套
  API 密钥、预算、限流和日志。按密钥的白名单和默认拒绝策略限制进程与外发请求。
- 任意客户端的 `web_search` 调用由 SearXNG、Ollama 或托管搜索 API 回答，再按客户端
  格式（包括 Anthropic）返回。提供商列表及其可填字段见[网络搜索](/zh/admin/settings#web-search)。

## 成本控制与计费

- 每个模型可分别设置输入、输出、缓存输入、音频和图像 Token 价格，支持从
  [models.dev](https://models.dev) 一键同步。也可以从上游提供商批量导入模型列表，
  再对导入的记录做批量编辑。
- API 密钥可设日、周、月美元预算；成员账户可设覆盖其全部密钥的账户预算。
- Token 统计覆盖输入、输出与缓存命中，控制台会估算缓存读取省下的费用。

## 可观测性

- 请求日志记录首字时间、耗时、Token、成本、状态、重试和回退。
- 用量分析显示趋势、提供商与模型拆分、缓存效率、平均延迟和吞吐。
- 审计事件用哈希链串联，控制台可以校验完整性。
- 追踪支持 Langfuse、任意 OTLP 收集器（Tempo、Jaeger、Phoenix、Grafana）或
  LangSmith，按账户配置。

## 安全

- 团队分 `admin` 和 `viewer` 两种角色。用户可以设置模型白名单、账户预算和速率限制；
  支持邀请、通行密钥、TOTP 双因素和 OIDC。
- API 密钥可以带模型白名单、MCP 白名单、每分钟请求上限、过期时间和花费跟踪。
- 防滥用包括滑动窗口限流（内存或 Redis）、登录锁定、HSTS、请求体大小限制，以及
  识别可信代理的客户端 IP 解析。
- JWT 密钥和 API 密钥加密密钥在首次启动时生成并保存。

## 文档地图

| 章节 | 内容 |
| --- | --- |
| [快速开始](/zh/getting-started/installation) | 安装、首次设置、接入 SDK 或编程代理、核心概念 |
| [部署](/zh/deployment/docker) | Docker Compose、数据库、反向代理、升级、故障排查 |
| [管理控制台](/zh/admin/overview) | 每个控制台页面与服务器设置的说明 |
| [API 参考](/zh/api/) | 端点、鉴权、流式、工具、路由、错误、OpenAPI |
| [指南](/zh/guides/cost-control) | 成本控制、监控、安全加固、基准测试、[对比 LiteLLM](/zh/guides/litellm-alternative) |
| [参考](/zh/reference/environment) | 环境变量、常见问题 |

## 许可

MIT。见 [LICENSE](https://github.com/zwldarren/llm-proxy/blob/main/LICENSE)。
