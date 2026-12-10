---
description: 使用 Docker Compose 与预构建 GHCR 镜像部署 LLM Proxy，包含 PostgreSQL 18、Redis 8、健康检查与持久化卷配置。
---

# Docker Compose

仓库自带的 `docker-compose.yaml` 包含代理、PostgreSQL 和 Redis，带有持久化卷和按健康检查控制的启动顺序。

## 组成

```yaml
services:
  llm-proxy:   # ghcr.io/zwldarren/llm-proxy:stable   → 8080:8080
  db:          # postgres:18                          → volume postgres_data
  redis:       # redis:8-alpine                       → volume redis_data
```

## 开始之前

直接运行 `docker compose up -d` 即可启动。`POSTGRES_PASSWORD` 默认是 `llmproxy`，`.env` 为可选文件。需要修改默认配置时再复制模板：

```bash
cp .env.example .env
```

`.env.example` 列出了所有支持的变量，按需取消注释即可。

::: warning 首次启动前修改默认密码
Postgres 只在 `postgres_data` 卷**第一次**初始化时应用 `POSTGRES_PASSWORD`。本地试用可以用默认的 `llmproxy`，但只要服务会被 localhost 之外访问，就必须在第一次 `docker compose up` **之前**在 `.env` 中设置自己的密码。之后再改只能重建卷。
:::

## 关键细节

- 数据库 URL 已预配为 `postgresql+asyncpg://llmproxy:<POSTGRES_PASSWORD>@db:5432/llmproxy`。
- `POSTGRES_PASSWORD` 默认为 `llmproxy`，会同时注入代理的 `DATABASE_URL` 和数据库初始化配置。请在 `.env` 中覆盖。
- `.env` 为可选文件（`required: false`）。没有该文件时，服务按内置默认值启动。
- 启动顺序由健康检查控制：代理在 `pg_isready` 成功且 `redis-cli ping` 返回正常后才会启动。
- Redis 默认启用（`REDIS_ENABLED=true`、`REDIS_URL=redis://redis:6379`），共享速率限制和配置缓存也已开启（`REDIS_RATE_LIMIT_ENABLED=true`、`REDIS_CACHE_ENABLED=true`），满足多工作进程模式的运行要求。见 [PostgreSQL 与 Redis](/zh/deployment/databases)。
- Redis 使用 `allkeys-lru` 淘汰策略并开启 AOF 持久化。代理写入 Redis 的数据均可重建，被淘汰也不影响核心数据。

## 环境变量

compose 会读取 `.env` 做变量插值，同时在文件存在时通过 `env_file` 传给容器。`POSTGRES_*`、`JWT_SECRET`、`ENCRYPTION_KEY`、`TRUSTED_PROXIES`、连接池参数和 `REDIS_*` 开关都只需写在 `.env` 一处。

完整列表见 [环境变量](/zh/reference/environment)。

## 镜像标签

由 CI 发布到 GHCR：

| 标签 | 含义 |
| --- | --- |
| `stable` | 最新的带标签发布版。compose 默认使用该标签，生产环境推荐 |
| `latest` | `main` 分支的最新构建 |
| `0.5.3`（pep440） | 精确的发布版本，适合固定版本 |
| `main` | 分支构建 |
| `pr-<n>` | Pull Request 构建（仅构建，不推送） |

发布版本的镜像带有 cosign 签名。如果镜像仓库策略有要求，可按 digest 校验。

## 端口与暴露

只有 `llm-proxy` 暴露了端口（`8080`），`db` 和 `redis` 仅在内部网络可见。对外提供服务时，请在前面加一层带 TLS 的反向代理，见 [反向代理与 TLS](/zh/deployment/reverse-proxy)。

## 健康检查与重启

自带的 compose 文件为 `db` 和 `redis` 配置了健康检查，但没有为 `llm-proxy` 配置（尽管应用提供了[健康检查端点](/zh/deployment/troubleshooting#health-endpoints)）。此外，所有服务默认都没有设置 `restart:` 策略，主机重启后服务不会自动拉起。建议自行补充：

```yaml
healthcheck:
  test: ["CMD", "python", "-c", "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8080/api/health/ready')"]
  interval: 30s
  timeout: 5s
  retries: 3
restart: unless-stopped
```

## 升级

```bash
docker compose pull
docker compose up -d
```

数据库迁移会在启动时自动执行。升级前的检查项见 [升级与备份](/zh/deployment/upgrades)。

## 数据存放在哪

| 数据 | 位置 |
| --- | --- |
| 提供商、模型、密钥、用户、日志、用量、机密 | PostgreSQL 卷 `postgres_data`（挂载点 `/var/lib/postgresql`） |
| 路由/会话状态、响应存储、AOF | Redis 卷 `redis_data` |

代理容器本身是无状态的，不挂载卷。只要具名卷未被删除，执行 `docker compose down` 不会丢失任何数据。
