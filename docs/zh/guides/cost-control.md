---
description: 通过输入/输出/缓存/音频/图像定价、models.dev 同步、用户与密钥级美元硬预算及用量分析控制 LLM 成本。
---

# 成本控制

LLM Proxy 的成本控制依靠模型定价、密钥与账户预算以及用量统计。

## 1. 价格 {#1-prices}

费用按模型记录上的定价字段计算；如果在单个提供商映射上覆盖了定价，就以映射上的值为准。字段名、单位和分层规则见[模型与定价](/zh/admin/models#pricing)。

给现有模型补充价格：

1. 打开 **模型 → 从 models.dev 同步**，先查看定价差异预览（此时不会写入）。
2. 确认后写入映射级定价，未勾选的行保留原有手动值。
3. 手动补齐目录未覆盖的模型。

::: warning `cost_usd: null` 不等于 $0
费用为 `null` 表示未知，可能是没有配置费率，也可能是请求没有可计费内容。预算检查只计入能算出花费的请求，请为每个提供服务的模型配置价格。
:::

价格还会受三种叠加规则影响：**上下文分层**（超过指定输入阈值后生效）、**时间窗口**（高峰/低谷，按窗口自身时区计算）和**服务层级**（`flex` 或 `priority`，由请求的 `service_tier` 决定）。三者按此顺序叠加，每一层只覆盖自己设置的费率。在提供商映射上，留空（`null`）表示继承模型级设置，显式设为空列表或空映射表示对该上游禁用。推理 Token 在设置了 `reasoning_cost_per_1m` 时按该价格计费，否则按输出费率计费。

`openrouter` 和 `nanogpt` 会直接上报每次请求的费用，上报值会替换代理的计算费用（包含上游的高峰/低谷或服务层级折扣）。

## 2. 预算

每个携带 API 密钥且会产生花费的请求都会做预算检查。其他只读请求（`/v1/*` 下的 `GET` 和 `HEAD`，如已存储响应、文件、批处理列表）仍会校验鉴权和速率限制，但不会因预算耗尽被拒。`GET /v1/models` 默认公开且不受预算限制；开启**模型列表需要 API 密钥**后，它同样会校验鉴权和速率限制，但仍不会因预算被拒。

| 预算 | 范围 | 设置位置 | 重置方式 |
| --- | --- | --- | --- |
| 密钥预算 | 单个 API 密钥 | [API 密钥](/zh/admin/api-keys#budgets) | 所有者点击**重置**（`POST /api/api-keys/{name}/budget/reset`） |
| 账户预算 | 某用户所有密钥合计 | [用户与角色](/zh/admin/users#account-budgets) | 仅管理员（`POST /api/team/members/{user_id}/budget/reset`） |

- 周期支持每日（00:00 UTC）、每周（ISO 周一）、每月（重置日可配，默认 1 号）和终身（自上次重置起）。
- 超出预算返回 **429** `budget_exceeded`（账户预算为 `user_budget_exceeded`）。如果无法读取当前花费，检查会失败关闭并拒绝请求。
- 预算周期始终按 UTC 日历计算，用量面板里的日期选择器只用于查看。

常见生产配置：

| 密钥 | 预算 | 用途 |
| --- | --- | --- |
| `prod-backend` | 每月 | 给服务设上限，重置日对齐账单周期 |
| `dev-playground` | 每日（小额） | 尽早拦截失控循环 |
| `one-off-batch` | 终身 | 固定项目成本上限 |

建议把预算和 `rate_limit_rpm` 配合使用，防止突发流量在几秒内耗尽预算。

## 3. 可见性

| 界面 | 显示内容 |
| --- | --- |
| **使用统计**面板 | 花费、Token、请求数、成功率、缓存节省、趋势、按提供商/模型细分 |
| **日志 → 代理日志** | 单次请求的费用、Token、缓存 Token、重试和回退 |
| `GET /api/logs/usage-stats` | JSON 格式的聚合用量，可按日期范围筛选 |
| `GET /api/api-keys/spend/summary` | 每个密钥的当前花费 |
| `GET /api/api-keys/{name}/usage` | 单个密钥在指定时间段的用量 |
| `GET /api/me/budget` | 当前账户的预算状态 |

计算缓存节省需要模型配置 `cached_read_cost_per_1m`；未配置时会跳过该指标并在应用日志中记录警告。该数值为净额，会从读取节省中扣除缓存写入溢价，因此写一次、读一次的回合会显示为净成本。如果上游对长存活缓存写入收费更高（例如 OpenAI 的 12 小时写入），请配置 `cached_write_long_cost_per_1m`，否则按普通缓存写入费率计费。

## 4. 从结构上降低花费

- 使用智能路由（`fast`、`auto`、`best`）把简单请求分流到更便宜的模型。日志元数据会记录每次请求的 `routing_savings`，提交 `weak`/`strong` 反馈可逐步优化路由。见[虚拟模型与路由](/zh/api/routing)。
- 将提供商选择策略设为 `cost_optimized`（同优先级按价格排序）或 `balanced`（综合价格与实测延迟）。
- 配置缓存读写费率，确保缓存命中准确计费并统计节省金额。
- 使用模型白名单，将密钥限制在所需的低价模型范围内。

## 示例：查询昨天的花费

```bash
curl -s "http://localhost:8080/api/logs/usage-stats?start_date=2026-09-12&end_date=2026-09-12" \
  -H "Authorization: Bearer $ADMIN_JWT" | jq '{
    cost: .summary.total_cost,
    requests: .summary.total_requests,
    success_rate: .summary.success_rate,
    cache_savings: .summary.cache_savings_usd,
    top_models: (.by_model | sort_by(-.cost) | .[:5])
  }'
```

## 相关阅读

- [用户与角色](/zh/admin/users#account-budgets)：账户级上限
- [API 密钥](/zh/admin/api-keys)：密钥级上限与限制
- [监控与告警](/zh/guides/monitoring)：长期观察花费与健康状况
