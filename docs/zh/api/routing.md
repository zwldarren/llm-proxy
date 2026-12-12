---
pageClass: api-reference kicker-advanced
aside: false
title: 虚拟模型与智能路由
description: 使用 auto、fast、best 虚拟模型、本地复杂度分类、级联模式与影子路由裁判自动选择最佳上游模型。
---

# 虚拟模型与路由

开启智能路由后，会多出三个虚拟模型名。代理会对每个请求分类，并路由到具体的已配置
模型。启用[路由判定器](#routing-judge)后，模糊的首轮请求还可能额外调用一次判定器
模型。该功能默认关闭，首次开启时以影子模式运行。

| 虚拟模型 | 取向 |
| --- | --- |
| `fast` | 最便宜且够用的模型，成本优先 |
| `auto` | 平衡（默认偏向） |
| `best` | 质量优先，成本次要 |

名称不区分大小写。`GET /v1/models` 会以 `"provider": "routing"` 列出它们。

## 启用

需要同时满足两个条件：

1. 在 **设置 → 高级 → 智能路由** 中开启智能路由（`server_config.smart_routing`）。
2. 至少有一条模型记录设置了 **`auto_eligible: true`**，只有这些模型会进入候选池。

用以下字段配置候选池：

| 字段 | 作用 |
| --- | --- |
| `auto_eligible` | 是否加入路由池（默认 `false`） |
| `quality_tier` | `economy`、`balanced` 或 `premium`；缺失或无效时按 `economy` 处理 |
| `context_length` | 估算的输入 + 最大输出装不下时排除该候选 |
| `supports_images` | 含图像内容的请求必需，包括嵌套在工具结果里的部分 |
| `supports_audio_input` | 含音频内容的请求必需（`input_audio`、`audio`、`audio_url`），包括嵌套在工具结果里的部分 |
| `supports_video_input` | 含视频内容的请求必需（`input_video`、`input_video_reference`、`video_url`、`video`），包括嵌套在工具结果里的部分 |
| `routing_assignments` | 将模型限定到特定模式（如 `["fast", "auto"]`）；不设表示所有模式 |
| 定价 | 预测成本是主要评分信号 |

如果开启了智能路由但没有可用模型，请求 `auto`、`fast` 或 `best` 会返回配置错误。

## 请求分类

代理根据请求元数据（工具使用、图像、Token 限制、模型提示）和消息文本计算复杂度
得分，并映射到公开档位：**SIMPLE**（低于 0.33）、**MEDIUM**（低于 0.67）或
**COMPLEX**。每次决策都记录在日志元数据中（`routing_complexity`、
`routing_confidence`、`routing_reasoning`、`routing_cost_estimate`、
`routing_savings`、`routing_tier`、`resolved_model`）。

## 路由判定器 {#routing-judge}

可选功能，默认关闭。**路由判定器**是一个 [System One](/zh/api/systemone) 决策模型，
当内置分类器把握不足时调用。判定器返回结论后，该请求的档位由其结论决定。

运行行为：

- 只判定首轮请求，不对后台请求（`/v1/responses` 的 `background: true`）做判定。
  判定器只看到当前用户提问、配置数量的更早用户轮次以及能力标志，不包含助手或工具
  输出。
- 默认只对 `auto` 和 `best` 启用。`fast` 不调用判定器，以避免额外延迟和成本。
- 可配置的闸门决定哪些首轮请求调用判定器，包括置信度阈值、半开复杂度区间和
  `not_low_anchor`（跳过复杂度为 `0.0` 的请求）。所有闸门条件默认关闭，便于先用
  影子模式收集数据。
- 可选的消费门槛（`apply_min_confidence`、`apply_min_escalation`）决定哪些结论
  生效。设置后，未达到任一门槛的结论仍会完整记录，但档位沿用内置分类器结果（推理
  说明中记为 `judge-held=`）。两者都不设时（默认），所有非弃权结论均生效。
- 视觉、结构化输出、最终校验等下限以及常规上限仍在判定器之后照常生效。
- 任何失败（超时、HTTP 错误、响应无法解析、`ambiguous` 结论或熔断开启）都会回退
  到内置分类器。
- 影子模式（启用时的默认状态）只记录判定器结论，不改变实际路由的模型，并会抽样
  一小部分未触发闸门的轮次。
- 每次判定会发起一次上游调用，按判定器模型的输入 Token 计费。`deadline_s` 需覆盖
  判定器模型的响应时间（包括本地模型的冷启动）。超时会回退到内置分类器，并在
  `routing.judge.error` 中记录原因。
- 每次判定调用以 `judge` 日志类型单独记为一行，归属到触发请求和 API 密钥预算，
  显示在日志的 **判定调用** 标签页中，不计入客户端请求数。触发请求在
  `routing.judge` 下保存结论。

在 **设置 → 高级 → 智能路由 → 路由判定器**（`server_config.smart_routing.judge`）
中配置。选择器只列出标记了 **`supports_systemone`** 的模型。

## 训练数据导出

通过管理 API 以 JSONL 格式导出路由反馈和判定器影子结论：

```http
GET /api/routing/export/dataset?format=feedback|judge_shadow|all
```

- `feedback`：显式用户反馈标签，附带被路由的 prompt 和档位决策。
- `judge_shadow`：判定器记录的结论，附带内置分类器决策、结论分布及用户反馈（如有）。

响应按时间升序流式返回。数据量超过一页时，用已见的最新时间戳作为 `since` 参数继续
分页，`limit` 每份语料最高 50,000 行。

## 模型选择

候选模型先经过硬性过滤：密钥/用户白名单、上下文长度、图像能力和预算。通过过滤的
候选按以下因素综合打分：

- 基于模型生效定价的预测成本。
- 请求复杂度与模型 `quality_tier` 的匹配度。各模式质量权重（`fast` 0.35、`auto`
  0.65、`best` 1.0，可配置）控制质量与成本的权衡。相对质量门槛会排除低于最佳可用
  质量 50%（`fast`）、60%（`auto`）或 85%（`best`）的候选。
- 历史表现：观测到的可靠性、延迟、缓存命中率和显式用户反馈。
- 对话连续性：优先沿用同一对话之前轮次使用的模型（需要 Redis，30 分钟窗口），并
  计入保留的前缀缓存收益。
- 新模型或采样不足的模型会获得少量试探流量以评估表现；工具/agent 步骤中会关闭此
  机制以保持连贯。

若无模型满足条件，请求返回结构化 4xx 错误：

- `400 no_available_models`：没有支持图像或上下文足够的模型。
- `403 allowlist_exhausted`：密钥白名单内无可用模型。
- `400 routing_constraints_unmet`：其他路由约束无法满足。
- `429 budget_exceeded`（`insufficient_quota`）：超出配置的 `max_cost` 上限。

开启**优雅降级**（`smart_routing.graceful_degradation`）后，两项偏好会放宽而非
直接报错（推理说明中记为 `degraded=...`）：使候选池为空的 `routing_assignments`
限制会被忽略；若没有模型能同时装下输入和输出，则选用能装下输入 Token 的模型。
图像能力、白名单和预算上限从不放宽。

## 反馈

通过 `POST /api/me/feedback` 或在日志详情页对智能路由决策评分：

| 信号 | 含义 |
| --- | --- |
| `ok` | 模型合适 |
| `weak` | 对此请求偏弱 |
| `strong` | 强于实际需要 |

反馈仅适用于经过智能路由的请求：未经路由返回 `422`，已评分过返回 `409`（每个请求
限一次），非管理员评价他人请求返回 `404`。

## 诊断

在 **设置 → 高级 → 智能路由** 中开启**路由诊断**后，请求日志会附带候选评分卡、
信号详情、所用权重和护栏说明。每个智能路由请求都包含 `routing` 块；只要判定器运行，
`routing.judge`（闸门、影子标志、结论、分布、延迟、输入 Token、成本、错误）无论
是否开启诊断都会记录。参见[判定调用](/zh/admin/observability)。

## 运维说明

- 虚拟模型**仅支持聊天**：embeddings、图像和音频端点会拒绝它们。
- 解析出具体模型后仍会按白名单校验，因此受限于部分模型的密钥依然可以在白名单范围
  内使用 `auto`。
- 对话连续性和粘性提供商状态依赖 Redis；未启用 Redis 时，每个请求独立评分。
