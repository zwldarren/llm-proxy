---
description: LLM Proxy 启动环境变量完整参考，涵盖数据库、Redis、端口、日志、安全策略与默认配置。
---

# 环境变量

环境变量在**启动时**从进程环境和当前工作目录下的 `.env` 文件读取一次，修改后需要重启生效。运行时配置（提供商、模型、限流、日志策略和安全阈值）在[管理控制台](/zh/admin/overview)中管理并热重载，无需重启。

## 常用变量

| 变量 | 默认值 | 作用 |
| --- | --- | --- |
| `DATABASE_URL` | 未设置 | 完整的数据库 URL，优先于 `LLM_PROXY_DB_PATH`。`postgresql://` 会自动改写为 `postgresql+asyncpg://` |
| `LLM_PROXY_DB_PATH` | 平台数据目录 + `config.db` | SQLite 文件路径（仅在 `DATABASE_URL` 未设置时生效） |
| `JWT_SECRET` | 自动生成 | JWT 签名密钥覆盖值，少于 32 字符会被忽略。修改会使所有会话失效 |
| `ENCRYPTION_KEY` | 自动生成 | 提供商密钥加密覆盖值，少于 32 字符会被忽略。修改会导致已存储的提供商密钥无法解密 |
| `LOG_LEVEL` | `INFO` | 应用日志级别，`--log-level` 优先级更高 |
| `TRUSTED_PROXIES` | RFC1918 + 回环 + 链路本地网段 | 允许传递 `X-Forwarded-For` 和 `X-Real-IP` 的 CIDR 列表。**替换**默认列表；留空表示不信任任何代理；非法 CIDR 会导致启动失败 |
| `REDIS_ENABLED` | `false` | Redis 总开关。关闭时使用内存速率限制且无配置缓存 |
| `REDIS_URL` | `redis://localhost:6379` | Redis 连接 URL |
| `REDIS_RATE_LIMIT_ENABLED` | `false` | 基于 Redis 的滑动窗口速率限制（需开启 `REDIS_ENABLED`） |
| `REDIS_CACHE_ENABLED` | `false` | 提供商和模型配置查询的 Redis 缓存 |
| `REDIS_LOGGING_ENABLED` | `false` | 保留项，无效果。日志始终存储在 SQL 数据库中 |
| `UVICORN_WORKERS` | 自动 | Uvicorn 工作进程数。未设置时按 cgroup 感知的 CPU 核数计算（PostgreSQL 上限 16，SQLite 固定为 1）。`--workers` 优先级更高 |
| `UVICORN_TIMEOUT_KEEPALIVE` | `600` | Keep-alive 超时（秒） |
| `UPDATE_CHECK__ENABLED` | `true` | 注意双下划线。控制 `/api/system/info` 是否向 GitHub 检查新版本 |

## 高级

连接池、超时和后台写入器调优，按需调整。

| 变量 | 默认值 | 作用 |
| --- | --- | --- |
| `HTTP_MAX_CONNECTIONS` | `200` | 提供商调用的外发 HTTP 连接池大小 |
| `HTTP_MAX_KEEPALIVE` | `200` | 外发 HTTP keep-alive 连接池大小 |
| `HTTP_DISABLE_HTTP2` | `true` | 默认禁用外发 HTTP/2 |
| `HTTP_CLIENT_BACKEND` | `auto` | 外发 HTTP 后端：`auto`、`httpx2` 或 `aiohttp`。`auto` 默认选 `aiohttp`；配置了外发代理（`HTTP_PROXY`/`HTTPS_PROXY`/`ALL_PROXY`）时回退到 `httpx2` |
| `HTTP_ALLOWED_HOSTS` | *空* | 逗号分隔的主机列表，豁免 SSRF 私有地址封锁，用于内网自建提供商和内部图像主机。每增加一条都会削弱 SSRF 防护 |
| `HTTP_MAX_DOWNLOAD_BYTES` | `20971520`（20 MiB） | 客户端提供的图像/文件 URL 的单次下载上限，流式读取时生效，与 OpenAI 和 Gemini 的 20 MB 单图上限一致（Anthropic 为 5 MB） |
| `HTTP_MAX_REQUEST_DOWNLOAD_BYTES` | `67108864`（64 MiB） | 单个请求所有引用 URL 的内联媒体总量上限（与请求体上限一致）。单请求内存峰值为该总量加最多 4 个并发下载 |
| `HTTP_MAX_RESPONSE_BYTES` | `67108864`（64 MiB） | 缓冲式上游响应的最大体积，超出直接返回 `502` |
| `DB_POOL_SIZE` | `min((cpu_count * 2 + 1) / workers, 80 / (2 * workers))`，最小为 1 | 每个工作进程的 PostgreSQL 连接池大小（SQLite 下忽略）。第二个上界将总连接数控制在约 80（溢出默认等于池大小），避免耗尽 `max_connections`。`.env.example` 中的 `DB_POOL_SIZE=10` 和 `DB_MAX_OVERFLOW=10` 仅为示例 |
| `DB_MAX_OVERFLOW` | 与连接池大小相同 | 每个工作进程的 PostgreSQL 溢出连接数 |
| `DB_POOL_RECYCLE_SECONDS` | `3600`（最小 60） | PostgreSQL 连接回收间隔（秒） |
| `DB_POOL_TIMEOUT_SECONDS` | `30`（最小 1） | PostgreSQL 连接池获取超时（秒） |
| `REDIS_POOL_SIZE` | `10` | Redis 连接池大小 |
| `REDIS_TIMEOUT` | `5.0` | Redis socket 和连接超时（秒） |
| `REDIS_RATE_LIMIT_PREFIX` | `rate_limit:` | 速率限制键前缀 |
| `REDIS_CACHE_PREFIX` | `cache:` | 配置缓存键前缀 |
| `REDIS_CACHE_TTL_PROVIDER_CONFIG` | `300` | 提供商配置缓存 TTL（秒） |
| `REDIS_CACHE_TTL_MODEL_MAPPING` | `300` | 模型映射缓存 TTL（秒） |
| `REDIS_LOGGING_PREFIX` / `_TTL_DAYS` / `_BATCH_SIZE` / `_FLUSH_INTERVAL_MS` | `logs:` / `30` / `50` / `250` | 保留项，无效果 |
| `LOG_WRITE_QUEUE_SIZE` | `2000` | 请求日志写入队列深度，队列满时会丢弃记录 |
| `LOG_WRITE_BATCH_SIZE` | `100` | 请求日志批大小 |
| `LOG_WRITE_FLUSH_INTERVAL_MS` | `500` | 请求日志刷写间隔（毫秒） |
| `USAGE_WRITE_QUEUE_SIZE` | `2000` | 用量写入队列深度 |
| `USAGE_WRITE_BATCH_SIZE` | `200` | 用量批大小 |
| `USAGE_WRITE_FLUSH_INTERVAL_MS` | `500` | 用量刷写间隔（毫秒） |

## 不能用环境变量配置

以下配置保存在数据库中，通过管理控制台修改并热重载，无需重启：

- 日志策略：保留期、正文记录、原始流捕获、脱敏、采样、敏感字段
- 安全：锁定阈值、HSTS、请求体大小、认证失败延迟、速率限制桶
- 网络行为：CORS 来源、响应保活
- 功能：网络搜索、智能路由、提供商选择策略、重试/回退、熔断器、MCP 安全策略
- 提供商、模型、定价、API 密钥、用户和 MCP 服务器

## `.env.example`

仓库附带注释完整的 `.env.example`，包含上述所有变量以及 Docker/Traefik 和 Cloudflare 的 `TRUSTED_PROXIES` 示例。

## 保留变量（请勿手动设置）

`LLM_PROXY_LOG_LEVEL`、`LLM_PROXY_LOG_FILE` 和 `LLM_PROXY_WORKER_COUNT` 由启动器在启动 uvicorn 前自动写入，以便工作进程继承解析后的值。请改用 `LOG_LEVEL`、`--log-level`、`--log-file` 和 `--workers`；手动设置的值会在启动时被覆盖。
