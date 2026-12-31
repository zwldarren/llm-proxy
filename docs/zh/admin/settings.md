---
description: 在线配置 LLM Proxy 实例级设置：智能路由、重试与熔断阈值、web_search 拦截、响应保活与邮件通知。
---

# 服务器设置

只有管理员能打开**设置**。从右侧常驻的分组目录中选择一个主题，页面只显示该主题的内容。窄屏上可用紧凑的选择器切换主题。搜索范围包括所有主题名称和当前已加载的字段标签。**常规**是目录中的一个分组。旧链接（如 `/config/settings?tab=advanced#smartRouting`）仍会打开对应主题。

修改会自动保存，保存后立即生效，无需重启。如果保存失败，可以重试，也可以恢复上次保存的值。

开启 Redis（`REDIS_ENABLED=true`，随附的 Compose 已默认开启）时，变更会在约 1 秒内热加载到所有工作进程，涵盖网络搜索、熔断器阈值、MCP 服务器进程、个人追踪、API 密钥和团队角色。未开启 Redis 时，多工作进程部署只会热加载处理请求的那个进程。提供商/模型查询缓存由独立开关 `REDIS_CACHE_ENABLED` 控制。

主题、语言和个人追踪位于 **账户 → 偏好设置**。外观设置将 **外观模式**（浅色、深色或跟随系统）与 **配色主题**（Flight Plate 默认、Ocean 深海、Nebula 星云、Graphite 石墨四套配色，每套均含浅色与深色变体）分开，保存在当前浏览器中。也可按 `Ctrl K`（macOS 上为 `⌘K`）在命令面板中直接切换模式或配色。

## 常规 {#常规标签}

### 日志管理 {#log-management}

控件分为 **采集**、**保留与清理** 和 **审计** 三组：

| 字段 | 默认值 | 效果 |
| --- | --- | --- |
| **记录输入/输出** | 关 | 存储请求/响应正文的总开关。关闭时仍记录状态、Token、费用、路由和请求头，但所有内容载荷（请求/响应正文、上游错误正文、MCP/网络搜索参数与结果）存为 `{"_bodies_disabled": true}`。优先于 `x-log-full: true` |
| **记录原始流** | 关 | 保存流式响应的原始 SSE 文本。关闭时流式响应会重组成非流式 JSON（体积更小、支持脱敏和搜索）；通用图像流保留原始帧。需要检查原始帧时开启（或对单次请求发送 `x-log-full: true`） |
| **日志保留期** | `30` | 请求日志和用量记录的保留天数（`0` 表示永久保留）。设置**审计日志保留天数**后，审计行改用该值。启动时和每日各清理一次，修改保留天数后立即触发清理。使用按月或总额预算时请保持 ≥ 31 天，因为预算校验会汇总预算窗口内的用量记录 |
| **审计日志保留天数** | 继承 | 审计行的独立保留期；留空继承**日志保留期**，`0` 表示永久保留 |
| **批量任务保留期** | `30` | 代理保存的批量文件和作业记录保留天数（`0` 表示永久保留）。不影响上游副本 |
| **请求体采样率** | `1.0` | 开启 **记录输入/输出** 后存储正文的请求比例。未采中的正文存为 `{"_sampled_out": true}`，元数据照常记录。客户端可通过 `x-log-full: true` 强制采集单次请求 |
| **日志正文大小上限** | `1048576`（1 MiB） | 存储正文的最大字节数（`0` = 不限）。超限正文存为 `{"_truncated": true, "size": N}`。对 `x-log-full: true` 同样生效 |
| **审计采样率** | 继承 | 审计行的采样率 |
| **脱敏敏感数据** | 开 | 存储前对请求头和正文中的凭据做掩码 |
| **额外敏感字段** | 空 | 在内置列表（`authorization`、`api_key`、`password`、`token`、`access_token`、`refresh_token`、`jwt_secret` 等）外额外脱敏的字段名，逗号分隔 |
| **手动清理** | — | **清理日志**会永久删除早于指定天数的请求日志（含审计行）与用量记录。**删除全部历史**忽略天数限制，清空两张表的全部行（含当天），预算花费历史也会一并清除 |

用量记录与请求日志共用 **日志保留期**（设为 `0` 可同时永久保留）。审计行使用**审计日志保留天数**（留空继承日志保留期）。批量文件和作业记录使用 **批量任务保留期**。

### 网络搜索 {#web-search}

| 字段 | 说明 |
| --- | --- |
| **启用** | 默认关闭。开启后，代理会拦截不支持原生搜索的提供商的 `web_search` 工具调用 |
| **提供商** | `searxng`、`ollama`、`deepseek`、`brave`、`exa` 或 `firecrawl` |
| **SearXNG** | `url`（必填）、可选的 `api_key` 或 basic-auth 用户名/密码、`engines` 列表、`timeout`（默认 30 秒）、`max_results`（默认 10，最大 10） |
| **Ollama** | `api_key`（必填）、`base_url`（默认 `https://ollama.com`）、`timeout`（默认 30 秒）、`max_results`（默认 10，最大 10） |
| **DeepSeek** | `api_key`（必填）、`base_url`（默认 `https://api.deepseek.com`）、`timeout`（默认 30 秒）、`max_results`（默认 10，最大 50）、`include_content`（默认关闭） |
| **Brave** | `api_key`（必填）、`base_url`（默认 `https://api.search.brave.com/res/v1`）、`timeout`（默认 30 秒）、`max_results`（默认 10，最大 20） |
| **Exa** | `api_key`（必填）、`base_url`（默认 `https://api.exa.ai`）、`timeout`（默认 30 秒）、`max_results`（默认 10，最大 100）、`include_content`（默认关闭） |
| **Firecrawl** | `api_key`（必填）、`base_url`（默认 `https://api.firecrawl.dev/v2`）、`timeout`（默认 30 秒）、`max_results`（默认 10，最大 100）、`include_content`（默认关闭） |

搜索凭据为只写字段：配置了 `ENCRYPTION_KEY` 时落盘加密，界面显示 `****`。保持掩码或留空会保留现有密钥；轮换时清空字段并输入新密钥；删除时清空整个提供商配置块。

网络搜索设置使用显式的「保存」按钮，输入过程中不会自动提交。管理员配置的搜索端点、提供商 `base_url` 和追踪收集器允许使用 `localhost` 和内网 IP 字面量（例如 `http://localhost:8080` 或 `http://192.168.1.53:8080`）；链路本地和云元数据地址仍被禁止。解析到内网地址的域名可在「安全策略 → 允许的内网主机」（热更新生效）或 `HTTP_ALLOWED_HOSTS` 中放行。

详情见[工具、推理与网络搜索](/zh/api/tools#web-search)。

### MCP 安全

MCP 服务器的默认拒绝策略：允许/禁止的命令、环境变量过滤和 URL/IP 拦截。完整说明见[MCP 服务器](/zh/admin/mcp#security-policy)。

### 关于

显示当前运行版本，并对照 GitHub 标签检查更新（缓存 6 小时）。设置 `UPDATE_CHECK__ENABLED=false` 可关闭检查。

## 路由与模型 {#高级标签仅管理员}

### 请求策略 {#request-policy}

控制代理如何处理未识别的顶层请求字段和不支持的内容块。**提供商默认**由各提供商自行决定（当前聊天请求默认为 `passthrough`，保留 Qwen `enable_thinking`、Ollama `think` 或 vLLM/SGLang 等扩展参数；非聊天端点默认为 `ignore`）。选择具体值会覆盖所有提供商的默认行为。

| 字段 | 选项 | 默认值 |
| --- | --- | --- |
| **未知字段处理策略** | `provider default` · `ignore` · `passthrough` · `error` | **提供商默认**（聊天默认 `passthrough`，非聊天默认 `ignore`） |
| **不支持块策略** | `provider default` · `drop` · `degrade` · `error` | **提供商默认**（`drop`） |

走原生透传的请求（Anthropic 和 Responses 客户端发往支持的提供商）绕过未知字段策略，原样转发。

内容块会先尝试无损转换，无法表示的剩余块按策略处理：`drop` 删除，`degrade` 替换为文本占位符（`[Image: …]` 或 `[<TypeName> block]`），`error` 拒绝请求。

### 智能路由

| 字段 | 默认值 | 效果 |
| --- | --- | --- |
| **启用** | 关 | 启用虚拟模型 `auto`、`fast`、`best` |
| **模式权重** | `fast 0.35`、`auto 0.65`、`best 1.0` | 各虚拟模型在质量与成本之间的偏重 |
| **路由判定器** | 关 | 在人类轮次上咨询 System One 模型（默认 `judge_followups` 开启，包含后续追问）；见[路由判定器](/zh/api/routing#routing-judge) |
| **路由诊断** | 关 | 在智能路由日志元数据中记录完整路由决策详情 |
| **优雅降级** | 关 | 无法满足偏好时降级服务而不是直接拒绝；见[虚拟模型与路由](/zh/api/routing) |
| **本地语义信号** | 开 | 零依赖折叠 Model2Vec Signal C（`semantic_signal.weight` 0.08、`min_confidence` 0.30、`max_chars` 16000） |
| **远端 Embedding 信号** | 关 | 可选 API Embedding Signal C（`embedding_signal`、`deadline_s` 0.25、`weight` 0.35、`min_confidence` 0.45） |
| **按任务领域选模** | 开 | 领域能力先验、分桶经验与模型/推理强度联合候选（`capabilities`） |
| **隐式质量反馈** | 开 | 从会话重试、纠错与工具失败中提取质量信号（`implicit_feedback`） |
| **缓存感知粘性** | 开 | 按上下文缩放的粘性加成、缓存写入溢价与长会话棘轮（`cache_stickiness`） |
| **隐私合规条件路由** | 关 | 将含个人信息/密钥的请求限制在私有提供商（`privacy`，各检测器默认开启） |
| **确定性输出兜底升级** | 关 | 对缺陷响应升级到更强模型重试（`cascade`、`max_escalations` 1、`streaming` 开） |

`smart_routing.capabilities` 下还有以下选项（同样可在 **设置 → 智能路由** 中调整）：
`soft_lanes`（默认开启）在 `auto` 模式下允许各档位候选共同参与评分，把档位对齐作为
评分偏好（`soft_lane_alignment_scale` 默认 `0.35`，`soft_lane_cost_gamma` 默认 `1.0`）；
设为 `false` 恢复硬性档位过滤。`marginal_gain_prior`（默认开启，`marginal_gain_scale`
默认 `1.7`）在未手动设置分任务能力先验时，为短上下文事实查询提升高档位先验。
`auto_sync_benchmarks`（默认开启）会运行后台任务，启动时先拉取一次，之后按
`benchmark_refresh_interval_s`（默认 `21600` 秒，即 6 小时；范围 `60`–`604800`）周期刷新；
任务通过 OpenRouter 的 `/api/v1/models` 目录获取公开基准分数，将 Artificial Analysis
能力指数与经 Logistic 校准的 Design Arena ELO 融合到 `intelligence_index` 同一标尺，并为
`auto_eligible` 模型填入质量、分任务能力与 Agent 工具循环先验。该功能不需要 Artificial
Analysis API 密钥；实例需能通过 HTTPS 访问 OpenRouter，可用 `benchmark_url`（默认
`https://openrouter.ai/api/v1/models`）替换目录接口。若配置了已启用的 `openrouter`
提供商密钥且 `benchmark_url` 指向 `openrouter.ai`，同步还会拉取 OpenRouter 原生
`/api/v1/benchmarks` 评测补充任务先验；该附加接口失败时会保留上一份原生快照。主目录
拉取或解析失败不会中断服务，会保留上一份先验并按指数退避重试；运行期新增的模型会立刻
与本地缓存目录重新匹配，也可以在 **设置 → 智能路由** 中手动触发立即同步或重置在线
路由学习经验。关闭 `auto_sync_benchmarks` 会立即停用并清空已同步先验。手动设置的模型级
`routing_capabilities` 与 `quality_tier` 优先于同步先验；当自动名称匹配选错 OpenRouter
条目时，可用 `routing_benchmark_slug` 指定提供同步基准先验的目标。

路由判定器、Cascade 重试与可选的 API Embedding 信号都可能发起额外上游调用；Cascade
与 Embedding 信号默认关闭，需显式开启。每次判定调用都会记录在 **日志 → 判定调用** 中，
归属到触发它的请求并计入花费和预算。你可以在日志详情页提交单次请求反馈。

见[虚拟模型与路由](/zh/api/routing)。

### 提供商选择 {#provider-selection}

多个同优先级提供商可服务同一模型时的排序策略：

| 策略 | 行为 |
| --- | --- |
| `session_sticky`（默认） | 将同一对话固定到同一提供商以保持提示缓存命中。配置了 Redis 时由 Redis 记住选择，否则按对话键做确定性哈希；无对话键时随机选择 |
| `random` | 在优先级组内随机选择，均匀分摊负载 |
| `cost_optimized` | 优先选择最便宜的可用提供商（同优先级映射价格不同时与 `random` 有区别） |
| `balanced` | 在成本与实测延迟之间权衡，并保留少量探索比例 |

高优先级组始终先于低优先级组尝试。

每个提供商映射还带有**权重**（默认 `1`），用于在同优先级组内排序：概率型策略按比例分配流量，排序型策略把打分除以权重，权重 `0` 仅作最后兜底。见[模型与定价 → 提供商优先级](/zh/admin/models#provider-priority-and-fallback)。

会话粘性依次取用客户端会话头（`x-opencode-session`、`x-claude-code-session-id`、Codex `x-codex-turn-metadata`、Pi `x-session-affinity` 等）、请求体中的会话 ID、可信代理传入的 `x-session-id`，最后取首条用户消息的哈希。Redis 会保留绑定 30 分钟，并在回退提供商持续服务时自动续期。

配置了多个上游密钥的提供商在选中映射内部再选择密钥：带会话键的请求使用加权 rendezvous 哈希，使同一对话固定在同一密钥上；没有会话键的请求使用进程内平滑加权轮询计数器。密钥级 `401`/`402`/`403`/`429` 失败会冷却该密钥并在同一提供商内换下一个密钥重试，不消耗 `max_fallback_attempts`；提供商级错误仍会跨映射回退。冷却状态位于各 worker 内存中，可在提供商详情页查看。见[提供商 → 多密钥](/zh/admin/providers#multiple-keys-per-provider)。

## 韧性与传输

### 重试与回退 {#retry-fallback}

| 字段 | 默认值 | 效果 |
| --- | --- | --- |
| **最大重试次数** | `3` | 对同一提供商的重试次数（可按模型覆盖） |
| **最大回退次数** | `10` | 单次请求最多切换的提供商次数 |

### 熔断器

| 字段 | 默认值 | 效果 |
| --- | --- | --- |
| **启用** | 开 | 跳过正在故障的提供商 |
| **失败阈值** | `5` | 连续失败多少次后熔断 |
| **冷却时间** | `60` 秒 | 重新尝试该提供商前的等待时间 |

页面列出每个提供商的实时熔断状态，并提供 **全部重置** 和按提供商重置按钮。计数器在重启后清零。

### 响应保活

| 字段 | 运行时默认值 | 效果 |
| --- | --- | --- |
| **启用** | 开 | 对较慢的非流式响应启用心跳模式 |
| **宽限期** | `60` 秒 | 开始发送心跳前的等待时间 |
| **间隔** | `15` 秒 | 心跳间隔（同时用于 SSE `: keep-alive` 注释） |

修改前请阅读注意事项：[反向代理与 TLS](/zh/deployment/reverse-proxy#cloudflare-and-other-impatient-cdns)。

## 访问与限额

### 安全策略 {#security-rate-limiting}

| 字段 | 默认值 | 效果 |
| --- | --- | --- |
| 模型列表需要 API 密钥 | 关 | 关闭时 `GET /v1/models` 公开访问，列出所有已配置的模型；开启后该路由需要有效的 API 密钥，并按密钥的模型白名单过滤 |
| 启用登录锁定 | 关 | 多次登录失败后锁定账户（按用户名计数） |
| 启用 API 密钥 IP 锁定 | 关 | 多次 API 密钥认证失败后锁定客户端 IP。面向公网建议开启；共享 NAT 或本地测试保持关闭 |
| 最大登录失败次数 / 锁定时长 | `5` / `900` 秒 | 启用登录锁定时生效 |
| 最大 API 密钥失败次数 / 锁定时长 | `10` / `300` 秒 | 启用 API 密钥 IP 锁定时生效 |
| 认证失败延迟 | `100` 毫秒 | 认证失败时的人为延迟（±10% 抖动） |
| 关闭速率限制 | 关 | 关闭限流桶、单密钥 RPM、两种失败锁定和认证失败延迟。预算上限和请求体大小限制不受影响 |
| Redis 失败关闭 | 开 | 使用 Redis 限流时，Redis 出错则拒绝请求 |
| 启用 HSTS / max-age | 开 / `31536000` | `Strict-Transport-Security` 响应头，仅本地 HTTP 开发时关闭 |
| 最大请求体大小 | `67108864`（64 MiB） | `0` 表示不限制。按 `Content-Length` 或流式读取大小校验 |

锁定计数器在重启后清零。未启用 Redis 限流时，限流窗口保存在内存中。

### 端点限流 {#rate-limits}

内置 IP 限制的按桶覆盖值，格式为 `N/period`（如 `5/minute`、`100/hour`），计数必须为正数。单密钥限制（`rate_limit_rpm`）在密钥上设置。

| 桶 | 默认值 |
| --- | --- |
| `auth.login` | `5/minute` |
| `auth.setup` | `5/minute` |
| `auth.setup_status` | `10/minute` |
| `auth.capabilities` | `20/minute` |
| `auth.mfa` | `10/minute` |
| `auth.step_up` | `10/minute` |
| `auth.invite_accept` | `10/minute` |
| `auth.invite_status` | `20/minute` |
| `auth.passkey` | `20/minute` |
| `auth.oauth` | `20/minute` |
| `auth.email_verify` | `20/minute` |
| `auth.password_reset` | `5/minute` |
| `auth.password_reset_confirm` | `10/minute` |
| `account.sensitive` | `10/minute` |
| `config.test_email` | `5/minute` |

### CORS 来源

允许在浏览器中调用 API 的来源列表。留空（默认）表示完全禁用 CORS，适用于同源部署。与认证失败的交互见[反向代理与 TLS](/zh/deployment/reverse-proxy#cors)。

## 实例登录

**实例登录**（`/config/console-auth`）是独立页面。修改后，请在常驻操作栏中手动保存。

| 字段 | 默认值 | 效果 |
| --- | --- | --- |
| 公开 base URL | 空 | 对外访问 URL（`https://proxy.example.com`）。通行密钥和 OIDC 必需，须为 HTTPS（开发时可用 `http://localhost`）。修改会使已注册通行密钥失效 |
| 要求管理员使用 2FA | 关 | 未启用 TOTP 的管理员会被跳转到 **账户 → 登录与安全** 直至完成设置 |
| passkey 登录后仍要求验证码 | 关 | 通行密钥登录后也要求输入 TOTP |
| 启用 SMTP | 关 | 发送邀请、邮箱验证和密码重置邮件 |
| SMTP 主机 / 端口 / 用户名 / 密码 / 发件地址 | 空 / `587` / 空 / 空 / 空 | 标准 SMTP 投递；密码落盘加密并掩码显示 |
| STARTTLS / TLS（SMTPS） | 开 / 关 | SMTP 传输安全 |
| 启用 Resend | 关 | 通过 Resend HTTPS API 发送邮件。开启后优先使用 Resend，不自动回退到 SMTP |
| Resend API 密钥 / 发件地址 | 空 / 空 | Resend 发送密钥和发件地址；密钥落盘加密并掩码显示 |
| OIDC 提供商 | 空 | 具名 OpenID Connect 提供商（`id`、显示名称、issuer、client ID/secret、scopes）。已启用的提供商显示在登录页 |

SMTP 和 Resend 配置独立保存，切换时不会丢失另一方的凭据，但同一时间只生效一个。**发送测试邮件** 使用已保存的配置发送测试邮件（请先保存修改）。**放弃更改** 恢复到上次保存的状态。

SMTP 密码、Resend API 密钥和 OIDC client secret 为只写字段，显示为 `****`。保持掩码或留空会保留现有密钥；轮换时清空字段并输入完整新值。

OIDC 提供商的 **id** 保存后不可更改。每个 **issuer** 须为 HTTPS URL（开发时可用 `http://localhost`）。移除提供商并保存后会删除其配置和密钥；已关联的身份保留在用户账户上，但在以相同 **id** 重新添加提供商前无法通过它登录。

## 相关页面

- [日志、使用统计与追踪](/zh/admin/observability)
- [环境变量](/zh/reference/environment)：只能在启动时设置的项
