---
description: 排查 LLM Proxy 启动失败、数据库迁移、403 白名单拦截、流式超时与上游提供商错误。
---

# 故障排查

先检查健康检查端点，再看启动日志和请求级错误。

## 健康检查端点 {#health-endpoints}

三个端点均无需鉴权：

| 端点 | 返回 |
| --- | --- |
| `GET /api/health` | 始终返回 200。包含 `status`、`services.database`（执行 `SELECT 1`）和 `services.redis`（`status`、`healthy`、`enabled`，关闭 Redis 时为 `disabled`）。同时包含 `services.rate_limiting`（仅供参考，不影响 `status`）：`backend`（`redis` 表示全局共享窗口，`memory` 表示**每个进程**独立窗口，N 个工作进程实际执行 N 倍限额）、`shared` 和 `disabled`（对应 `rate_limit_disabled`） |
| `GET /api/health/ready` | 健康时返回 200 `{"status":"ready"}`，否则返回 **503**。编排系统的就绪探针应使用该端点 |
| `GET /api/health/live` | 始终返回 200 `{"status":"alive"}`。仅表示进程存活，不检查外部依赖 |

## 启动失败

配置有误时进程会直接退出，不会带病启动。请在容器或控制台日志中查看具体错误：

| 错误 | 原因 / 处理 |
| --- | --- |
| 启动时报迁移错误 | 数据库无法连接、凭据错误或迁移失败。端口不会绑定，请修复数据库后重启 |
| `Could not find alembic.ini` | 当前工作目录和仓库根目录均缺少 `alembic.ini` |
| 启动时 Redis 连接失败 | `REDIS_ENABLED=true` 但无法连接 Redis。启动阶段不会静默降级 |
| `TRUSTED_PROXIES` 的 CIDR 非法 | 修正 CIDR 格式，启动时会校验 |
| 设置校验错误 | 数值或范围配置非法，例如 `DB_POOL_SIZE < 1` 或 `REDIS_TIMEOUT <= 0` |
| 配置校验错误 | 已保存的提供商、模型或用户记录不合法，错误信息会指明具体记录 |

## 现象 → 原因 → 处理

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| `401 authorization header missing` / `invalid authorization header format` | 未携带密钥，或 `Authorization` 未使用 `Bearer` 格式 | 发送 `Authorization: Bearer sk-…` 或 `x-api-key: sk-…`。控制台 JWT **不能**用于 `/v1/*` |
| `429 too_many_auth_failures`，带 `Retry-After` | 启用了 API 密钥 IP 锁定（默认关闭），且该 IP 使用无效密钥达到了 `max_failed_api_key_attempts` 次 | 等待 `Retry-After` 并修正密钥。由于按 IP 锁定，单个错误客户端会挡住同地址的所有请求（本地开发即 `127.0.0.1`）。可在 **设置 → 高级 → 安全与速率限制** 中关闭，或打开 **禁用限流**，或重启清零内存计数 |
| `403 model_not_allowed` | 密钥或用户的模型白名单不包含该模型 | 调整白名单或改用允许的模型。白名单为空表示拒绝全部模型 |
| `404 model_not_found` | 模型名不在模型映射中 | 添加映射或修正名称。虚拟模型需要先启用智能路由 |
| `500 configuration_error` 并提到虚拟模型 | 智能路由**关闭**时使用了 `auto`/`fast`/`best`，或在非聊天端点上使用 | 启用智能路由，或改用具体模型名 |
| `429 rate_limit_exceeded` | 触发单密钥 RPM 上限或鉴权速率限制 | 调高 `rate_limit_rpm` 或等待 60 秒窗口重置 |
| `429 budget_exceeded` / `user_budget_exceeded` | 密钥或账户预算耗尽 | 调高或重置预算（账户预算仅管理员可重置） |
| `413 body_size_exceeded` | 请求体超过 `max_request_body_size_bytes`（默认 64 MiB） | 调高上限或缩小请求体 |
| 日志出现 `499 client_disconnected` | 响应完成前连接已关闭：SDK/浏览器读超时、反向代理 `proxy_read_timeout` 或 CDN 524 | 调高客户端或反向代理的读超时，保持响应保活开启，或改用流式请求。最后一帧之后的正常关闭会记为成功 |
| 响应为 **200 但正文是错误 JSON** | 发生错误前保活心跳模式已经提交了 HTTP 200 | 预期取舍；请检查响应正文，并在代理日志中查看真实错误。见 [反向代理与 TLS](/zh/deployment/reverse-proxy) |
| 浏览器报 CORS 失败，看不到真实状态码 | 鉴权、请求体大小和速率限制检查会在添加 CORS 头**之前**返回 | 用 `curl` 复现以查看真实状态码，再处理根因 |
| 流式请求卡住无数据 | 上游长时间无输出，代理正在发送 `: keep-alive` 注释帧 | 正常现象。如果反向代理缓冲了 SSE 响应，请关闭缓冲 |
| `/` 无管理界面（API 正常） | 启动时 `frontend/dist` 不存在 | 运行 `uv run llm-proxy --build-frontend` 后重启 |
| 日志页面有记录，但正文为 `{"_bodies_disabled": true}` | **记录输入/输出** 默认关闭，请求/响应体、上游错误体及 MCP/网络搜索负载会被省略，仅写入元数据行 | 在 **设置 → 日志管理** 中打开 **记录输入/输出**。总开关关闭时，`x-log-full: true` 不生效 |
| 正文日志已开启，但部分行显示 `{"_sampled_out": true}` | **正文采样率** 低于 1.0，该请求未被抽中 | 将 **正文采样率** 调为 1.0，或在需要捕获的请求中携带 `x-log-full: true` |
| 使用统计为空，但存在日志 | 用量和日志分开写入 | 检查日期范围；用量记录会按日志保留窗口清理 |
| Responses 端点返回 `503 redis_not_available` | 未启用 Redis，而响应存储功能依赖 Redis | 启用 Redis，或避免调用响应存储端点 |
| MCP 服务器拒绝启动 | 默认拒绝策略拦截了不在白名单中的命令或环境变量 | 在 **设置 → 常规 → MCP 安全** 中将确切命令加入白名单（见 [MCP 服务器](/zh/admin/mcp)） |
| MCP `403 Access denied to MCP server` | 密钥的 MCP 白名单不包含该服务器 | 更新该密钥的 MCP 白名单 |
| MCP 对已存在的服务器返回 404 | 服务器已停止、已禁用或启动时崩溃 | 在控制台检查状态，先禁用再启用以重启 |
| MCP 修改未生效 | 更新配置不会自动重启运行中的服务器 | 先禁用该服务器，再重新启用 |
| `web_search` 工具调用返回 `web_search_tool_result_error` | 搜索后端不可达、被限流或密钥无效 | 模型仍会继续作答；请查看网络搜索日志标签页和后端配置 |
| 智能路由选中的模型不符合预期 | 分类器信号或模式权重配置问题 | 检查 **设置 → 高级 → 智能路由**；开启 `verbose_routing_logs` 并结合逐请求反馈排查 |
| Claude Code 提示会话「isn't eligible」使用免费自动模式 | 上游不支持服务端自动模式检查 | 见下文 [Claude Code 自动模式](#claude-code-auto-mode) |

## Claude Code 自动模式 {#claude-code-auto-mode}

Claude Code（v2.1.278+）在自动模式下会在请求中附加 `safeguards` 字段和 `dangerous-tool-use-2026-09-03` 这一 `anthropic-beta` 值，要求上游执行安全检查；上游需返回以工具调用 id 为键的 `safeguard_results` 字段（流式场景位于末尾的 `message_delta` 中）。缺少这些字段时，Claude Code 会回退到自身分类器（按 Token 计费），并在首次检查操作时弹出提示。

出现该提示时，自动模式仍可正常工作。

- 非 Anthropic 上游（Ollama、vLLM、SGLang，以及 z.ai、Kimi、MiniMax、Moonshot、DeepSeek、Qwen 等第三方 Claude 兼容提供商）不提供服务端检查，走这些路由时出现提示属于正常现象。
- Anthropic 格式的上游只要这些字段能端到端保留即可工作。原生 Anthropic 透传会原样转发 `safeguards`、`anthropic-beta` 及全部响应键；转换路径也会保留 `safeguard_results`。
- 如需关闭该提示，在启动 Claude Code 的环境中设置 `CLAUDE_CODE_AUTO_MODE_SERVER=0`。

要确认当前会话状态，可在 Claude Code 中运行 `/status` 查看 **Auto mode server**：`Enabled` 表示由服务端执行检查，`Disabled` 表示已回退到客户端分类器。

## 获取更多细节

- 请求 ID：每个响应都带有 `X-Request-Id`，可在日志页面按此搜索。入站的 `x-request-id` 用于追踪和路由，响应头中始终返回服务端生成的 ID。
- 应用日志：设置 `LOG_LEVEL=DEBUG`（需重启）或传入 `--log-file`。
- 审计记录：管理操作和安全事件位于 **日志 → 审计日志**，点击 **校验完整性** 可验证哈希链。
- 提供商失败：错误会附带上游状态码和消息。`502` 表示提供商、网络或解析失败；`504` 表示超时（上游调用固定使用 600 秒读超时和 10 秒连接超时，提供商配置中的 `timeout` 字段不生效）。
