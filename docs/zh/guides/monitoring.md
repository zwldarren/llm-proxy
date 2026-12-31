---
description: 监控 LLM Proxy 健康检查、就绪探针、提供商状态、熔断器指标与分页请求日志，对接告警与观测面板。
---

# 监控与告警

代理的健康状态和流量数据都可以通过 API 读取，用来搭建仪表盘和告警规则。

## 健康检查

| 端点 | 用途 |
| --- | --- |
| `GET /api/health` | 完整快照，包含数据库与 Redis 状态，始终返回 HTTP 200 |
| `GET /api/health/ready` | 未就绪时返回 **503**，用于负载均衡器或编排器的就绪探针 |
| `GET /api/health/live` | 始终返回 200，用于存活探针 |

```bash
curl -s http://localhost:8080/api/health/ready | jq .
```

## 流量与可靠性

| 信号 | 位置 |
| --- | --- |
| 请求数、费用、Token、成功率 | `GET /api/logs/usage-stats` 或**使用统计**面板 |
| 平均响应时间、平均首字时间、Token/秒、缓存节省 | 同一响应的 `summary` |
| 按提供商/模型的细分、每日序列 | `by_provider`、`by_model`、`daily_usage` |
| 按状态码的错误率 | `GET /api/logs?status_code=…` 或 `status_code_from`/`status_code_to` |
| 重试与回退 | 日志元数据：`retry_count`、`fallback_count`、`fallback_providers` |
| 熔断器状态 | `GET /api/config/circuit-breaker`（管理员），另有重置端点 |
| 最新日志时间戳、存在性与可选总条数 | `GET /api/logs/stats`（`include_count=false` 时省略 `total`；`exists_only=true` 时仅执行 `LIMIT 1` 探针，返回 `has_logs` 并将 `latest_timestamp` 与 `total` 设为 `null`） |
| 客户端断开 | 状态为 **499** 的日志；计入 `summary.cancelled_requests`，不计入成功率 |

`GET /api/logs` 支持 `include_count=false`，用于相邻页预取时跳过 `COUNT(*)` 并返回 `total: null`。其 `search` 参数仅匹配元数据列（`model`、`provider`、`endpoint`、`request_id`、`trace_id`、`user_identity`、`api_key_name`、`error_message`），不再扫描 `request_body` 或 `response_body`。

默认情况下，用量桶按 UTC 天和小时切分，与服务器时区无关：不带时区偏移的 `start_date` 按 UTC 当天解析，`daily_usage` 的键也是 UTC 日期。**使用统计** 页面会传入带偏移的本地时间 ISO 起止值并附上 `tz_offset_minutes`，因此页面上的时间预设和图表桶都按浏览器的本地时间对齐。通过 API 查询时，也可以同时传 `tz_offset_minutes`（分钟偏移量，范围 `-840` 到 `840`）和带完整偏移的 ISO `start_date`/`end_date` 来按本地时区切桶；省略该参数或传 `0` 则保持 UTC 切桶。小时桶还会返回 `bucket_start`，即该小时对应的精确 UTC 起点。

`summary` 额外返回 `fallback_requests`（窗口内 `fallback_count > 0` 的客户端请求数）和 `recorded_requests`（`usage_records` 中记录的客户端请求数）。使用统计页面的提供商和模型拆分来自 `usage_records`，因此当部分失败请求没有写入用量记录时，`request_logs` 统计出的 `total_requests` 会略大于下方拆分项之和。

成功率不计入 499 客户端断开（统计在 `summary.cancelled_requests`）。如果所选范围内全部请求都被取消，成功率为 `null`。

::: note 平均值，不含百分位数
延迟和吞吐只报告平均值，没有 p50/p95/p99 端点。需要百分位数时，可以通过 `GET /api/logs`（游标分页，每页最多 200 条）将请求日志导出到自己的存储中计算。
:::

## 需要告警的情况

| 情况 | 原因 |
| --- | --- |
| `/api/health/ready` != 200 | 数据库宕机，或启用了 Redis 但连接不健康 |
| 5xx 状态码上升 | 提供商故障、超时或配置错误（502 = 上游/解析错误，504 = 超时） |
| `fallback_count > 0` 反复出现 | 某个首选提供商状态异常 |
| 熔断器打开 | 提供商故障，代理已自动绕开 |
| 499 上升 | 客户端或 CDN 超时断开，需检查保活设置和 CDN 超时 |
| 429 `budget_exceeded` | 客户端触达预算上限（正常限额或失控循环） |
| 429 `too_many_auth_failures` | 部署了错误密钥，或存在探测流量 |
| 审计链校验失败 | 存在篡改或数据损坏，需立即排查 |

```bash
# 过去一小时的 5xx
curl -s "http://localhost:8080/api/logs?status_code_from=500&status_code_to=599&page_size=200" \
  -H "Authorization: Bearer $ADMIN_JWT" | jq '.items | length'

# 审计完整性（管理员）
curl -s "http://localhost:8080/api/logs/audit/verify-integrity" \
  -H "Authorization: Bearer $ADMIN_JWT" | jq '{valid, verified_count, errors}'
```

## 外部系统

| 系统 | 集成方式 |
| --- | --- |
| **Langfuse** | 按用户配置追踪（账户 → 偏好 → 追踪）。每次请求生成一条观测记录，携带对应类型的输入输出（聊天消息、嵌入、重排、图像、音频），以及用量、费用和用户/会话 ID |
| **OpenTelemetry（OTLP）** | 按用户配置追踪，通过 HTTP/protobuf 或 gRPC 发送到任意 OTLP 收集器。每次请求生成一个 `CLIENT` span，包含 GenAI 语义约定属性、输入输出和 `llm_proxy.*` 元数据。见[日志、用量与追踪](/zh/admin/observability#tracing) |
| **LangSmith** | 按用户配置追踪，发送到 LangSmith 的 OTLP/HTTP 网关。span 结构相同，额外附带 `gen_ai.system`、展平的消息属性和 `langsmith.*` 关联信息 |
| **日志聚合** | 代理不主动向外推送日志（Redis 日志外发未实现）。可从 `GET /api/logs` 拉取，或采集应用 stdout |
| **应用日志** | `LOG_LEVEL`（启动时）、`--log-file`、容器 stdout |

追踪关联：在请求中带上 `x-langfuse-trace-id`（或 `x-trace-id`），Langfuse 会将其用作追踪 ID。响应也会带回追踪 ID 头，且两个请求头都已对浏览器客户端暴露（CORS）。

## 运维习惯

- 请求日志和用量记录默认保留 30 天。审计日志使用独立的**审计日志保留天数**（留空继承日志保留期；`0` 表示永久保留），批量文件和作业记录使用**批量任务保留期**（默认 30 天）。可在[设置 → 日志管理](/zh/admin/settings#log-management)中调整保留期，或通过 `DELETE /api/logs/cleanup?older_than_days=N` 手动清理（仅管理员；不带参数时按配置的保留窗口执行，早于截止时间的请求日志、审计行与用量记录会一起清理）。加 `delete_all=true` 可忽略天数清空请求日志（含审计行）与用量记录两张表。批量文件和作业记录不受手动日志清理影响。
- 排查问题期间保持 `sampling_rate` 为 `1.0`；需要节省存储时可以调低，元数据不会丢失。
- 用量和日志都保存在数据库中，备份方式见[升级与备份](/zh/deployment/upgrades#backups)。
- 如果应用日志出现丢弃记录警告，调大 `LOG_WRITE_QUEUE_SIZE` 或 `USAGE_WRITE_QUEUE_SIZE` 并重启。
