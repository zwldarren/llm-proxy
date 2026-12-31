---
description: 为 LLM Proxy 配置 SQLite 或 PostgreSQL 与 Redis，支持多副本水平扩展、分布式限流与熔断器状态共享。
---

# PostgreSQL 与 Redis

## 数据库

LLM Proxy 将提供商、模型、API 密钥、用户、日志、用量以及自动生成的机密都存放在同一个 SQL 数据库中。默认使用 SQLite；涉及多工作进程或多副本部署时，必须使用 PostgreSQL。

| 模式 | 适用场景 | 配置 |
| --- | --- | --- |
| **SQLite** | 默认，单进程 | `LLM_PROXY_DB_PATH` 或 `--config`（Linux 默认 `~/.local/share/llm-proxy/config.db`） |
| **PostgreSQL** | 生产、扩展、compose 部署 | `DATABASE_URL=postgresql+asyncpg://user:pass@host:5432/db` |

- `postgresql://` 和 `postgres://` 格式的 URL 会自动改写为 `postgresql+asyncpg://`。
- SQLite 运行在 WAL 模式下并开启外键约束。新建的 SQLite 数据库还会开启增量自动回收，每次按保留策略清理旧记录后会逐步回收磁盘空间。已有的 SQLite 文件保持原有模式；如果要回收老文件的空间，先停止服务，再执行一次 `VACUUM`（或用 `.backup` 导出到新文件后替换）：

  ```bash
  systemctl stop llm-proxy            # 或按你的方式停止服务
  sqlite3 ~/.local/share/llm-proxy/config.db "VACUUM;"
  systemctl start llm-proxy
  ```

  直接操作主数据库文件即可，同目录下的 `-wal` 和 `-shm` 文件由 SQLite 自动管理。
- PostgreSQL 连接在复用前会检查可用性，并支持通过 `DB_POOL_SIZE`、`DB_MAX_OVERFLOW`、`DB_POOL_RECYCLE_SECONDS` 和 `DB_POOL_TIMEOUT_SECONDS` 调优连接池（见 [环境变量](/zh/reference/environment)）。
- SQLite 同一时间只允许一个写者，不要搭配 `--workers > 1` 或多副本使用。

### 迁移

数据库表结构的创建和更新全部通过迁移完成。

- 启动时，代理会在绑定端口前执行一次 `alembic upgrade head`。如果数据库无法连接或迁移失败，进程会直接退出并输出错误信息。
- 当前工作目录或仓库根目录下必须存在 `alembic.ini`，缺少该文件时启动会报错 `Could not find alembic.ini`。
- 手动执行或查看迁移前，请先将环境变量指向目标数据库：

```bash
uv run alembic upgrade head   # 执行迁移
uv run alembic current        # 查看当前版本
```

::: info 每次启动只迁移一次
使用 `--workers N` 时，启动进程会在派生工作进程前执行 `alembic upgrade head`，派生出的工作进程会跳过迁移。部署多个副本时，由于每个副本独立启动，仍应在扩容前先完成一次迁移。
:::

## 从 SQLite 迁移到 PostgreSQL {#migrating-from-sqlite-to-postgresql}

`llm-proxy-migrate` 会把现有的 SQLite 数据库复制到 PostgreSQL。它会保留配置、`server_config` 中自动生成的机密（`jwt_secret` 和 `encryption_key_store`）、用户、API 密钥、提供商、模型、用量历史、请求日志以及其他所有表，已保存的提供商密钥仍可解密。

1. 停止代理，确保没有进程继续写入 SQLite 文件。
2. 备份 SQLite 数据库，见[升级与备份 → SQLite](/zh/deployment/upgrades#sqlite)。如果请求日志很大，先在控制台清理旧日志；命令会复制所有表，包括 `request_logs`。
3. 创建一个空的 PostgreSQL 数据库。使用自带的 Compose 时：

   ```bash
   docker compose up -d db
   docker compose exec -T db createdb -U llmproxy llmproxy_migrated
   ```

   目标库的应用表只要已有数据，命令就会拒绝执行，请使用全新的数据库。
4. 运行迁移。源库和目标库的表结构都会先升级到当前 Alembic head，因此 SQLite 文件需要可写并已备份。

   ```bash
   uv run llm-proxy-migrate \
     --source ~/.local/share/llm-proxy/config.db \
     --target postgresql://llmproxy:llmproxy@localhost:5432/llmproxy_migrated
   ```

   在 Compose 部署中，可以把数据目录（连同 SQLite 的 `-wal`、`-shm` 文件）挂载进容器，再用镜像里的二进制运行：

   ```bash
   docker compose run --rm \
     -v "$HOME/.local/share/llm-proxy:/data" \
     llm-proxy /app/.venv/bin/llm-proxy-migrate \
     --source /data/config.db \
     --target postgresql://llmproxy:llmproxy@db:5432/llmproxy_migrated
   ```

   命令按 `--batch-size` 指定的批量大小（默认 `1000`）在目标库的单个事务中复制数据，校验行数，重置 PostgreSQL 序列，出错时回滚数据复制。不会输出目标库密码。
5. 设置 `DATABASE_URL=postgresql+asyncpg://user:pass@host:5432/llmproxy_migrated`（Compose 部署则同时调整对应的 `POSTGRES_DB`），然后启动代理。
6. 登录后台，确认提供商密钥可解密、API 密钥可鉴权、模型和用量数据完整，并在**日志 → 审计日志 → 验证完整性**中确认审计链通过。确认 PostgreSQL 实例正常前请保留 SQLite 备份。

## Redis

Redis 是可选组件，但跨工作进程或跨副本共享状态的功能都依赖它。

| 功能 | 前提 |
| --- | --- |
| 跨工作进程/副本的共享速率限制 | `REDIS_ENABLED=true` **且** `REDIS_RATE_LIMIT_ENABLED=true` |
| 配置缓存（提供商/模型查询） | `REDIS_ENABLED=true` **且** `REDIS_CACHE_ENABLED=true` |
| 设置在所有工作进程/副本上热重载（网络搜索、熔断器、MCP 服务器、MCP 安全策略） | `REDIS_ENABLED=true` |
| API 密钥与用户角色变更跨工作进程/副本生效（吊销、角色、启用状态、预算、模型白名单） | `REDIS_ENABLED=true` |
| 个人追踪配置在所有工作进程/副本上热重载 | `REDIS_ENABLED=true` |
| 粘性提供商路由 | `REDIS_ENABLED=true` **且**提供商选择策略为 `session_sticky`（全局默认）；其他策略不读写粘性键 |
| 上一次模型延续（智能路由 `auto`/`fast`/`best`） | `REDIS_ENABLED=true` 且开启智能路由 |
| OpenResponses 响应存储：`GET`/`DELETE`/取消/`input_items`，以及 `background: true` | Redis 已连接 |
| 日志外发 | 不支持；日志始终写入 SQL 数据库 |

行为说明：

- 启用 Redis（`REDIS_ENABLED=true`）但启动时无法连接时，代理会直接报错退出，不会静默降级。运行期间缓存查询失败会降级并记录警告。
- `redis_rate_limit_fail_closed`（默认 `true`）在 Redis 出错时拒绝请求；设为 `false` 则放行。
- 速率限制键前缀为 `REDIS_RATE_LIMIT_PREFIX`（默认 `rate_limit:`），缓存键前缀为 `REDIS_CACHE_PREFIX`（默认 `cache:`）。
- 粘性路由仅在提供商选择策略为 `session_sticky`（全局默认）时生效，键格式为 `routing:conv:{conversation}:provider:{model}`。没有 Redis 时，该策略仍会在进程内稳定固定会话。上一次模型延续只由智能路由（`auto`/`fast`/`best`）写入，过期时间为 30 分钟。
- 已存储的 Responses 在 **24 小时**（TTL 86400 秒）后过期，并按 API 密钥隔离命名空间，租户之间无法读取彼此的响应。
- Redis 中只存放可重建的状态，清空是安全的，但会丢失粘性路由状态和已存储的 Responses。

## Compose 默认值

自带的 compose 文件已设置 `REDIS_ENABLED=true` 和 `REDIS_URL=redis://redis:6379`。如需在工作进程间共享速率限制和配置缓存，可在 `.env` 中确认已开启：

```bash
REDIS_RATE_LIMIT_ENABLED=true
# 可选：在 Redis 中缓存提供商/模型查询
REDIS_CACHE_ENABLED=true
```

## 相关页面

- [环境变量](/zh/reference/environment)：所有数据库与 Redis 配置项
- [升级与备份](/zh/deployment/upgrades)：导出与恢复流程
