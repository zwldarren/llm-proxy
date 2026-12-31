---
description: 安全升级 LLM Proxy，包含自动 Alembic 数据库迁移、PostgreSQL/SQLite 备份命令与回滚步骤。
---

# 升级与备份

## 升级

### Docker Compose

```bash
docker compose pull
docker compose up -d
```

- `stable` 跟踪最新的带标签发布版。如果需要明确控制版本升级，请固定到具体标签（例如 `ghcr.io/zwldarren/llm-proxy:0.5.3`）。
- 数据库迁移会在启动时自动执行，将表结构升级到 `head`。迁移失败时容器会退出并保持停止状态，请查看日志、修复数据库后再重新启动。
- 数据库迁移只向前执行，不支持降级。

### 从源码运行

```bash
git pull
uv sync
uv run llm-proxy --build-frontend
```

### 升级之前

1. 备份数据库（见下文）。数据库变更是不可逆的。
2. 查看 [CHANGELOG](https://github.com/zwldarren/llm-proxy/blob/main/CHANGELOG.md)，确认目标版本是否有破坏性变更。
3. 如果固定了镜像标签，请记录当前标签以便回滚镜像（数据库表结构不会随镜像回滚）。

### 版本检查

管理员可以在 **设置 → 关于**（`GET /api/system/info`）查看更新。服务会将当前版本与 GitHub 最新标签对比，结果缓存 6 小时（加 `?force=true` 可绕过缓存，每分钟最多一次）。设置 `UPDATE_CHECK__ENABLED=false` 可关闭外发版本检查。

### 从 SQLite 迁移到 PostgreSQL

先停止代理并备份 SQLite 数据库，再按[PostgreSQL 与 Redis → 从 SQLite 迁移到 PostgreSQL](/zh/deployment/databases#migrating-from-sqlite-to-postgresql)操作。迁移命令会升级两边表结构、复制所有表（含 `server_config` 中的机密）、重置 PostgreSQL 序列，并拒绝写入非空目标库。确认 PostgreSQL 实例正常前请保留 SQLite 备份。

## 备份 {#backups}

### PostgreSQL

使用自带的 compose 文件时，数据库存放在 `postgres_data` 卷中：

```bash
docker compose exec -T db pg_dump -U llmproxy llmproxy > llm-proxy-$(date +%F).sql
```

恢复到全新的卷：

```bash
docker compose down
docker compose up -d db
docker compose exec -T db psql -U llmproxy -d llmproxy < llm-proxy-2026-01-01.sql
docker compose up -d
```

### SQLite

数据库包含主文件以及同目录下的 `-wal` 和 `-shm` 文件。停止服务后一并复制这三个文件，或执行 `sqlite3 config.db ".backup out.db"`。默认路径为 `~/.local/share/llm-proxy/config.db`。

### Redis

Redis 中只存放可重建的状态（速率限制窗口、粘性路由、已存储的 Responses），并启用了 AOF 持久化。是否备份取决于你的需要。

### 备份内容

数据库备份包含全部持久化数据：提供商、模型、定价、API 密钥（SHA-256 摘要）、用户、日志、用量记录，以及两个自动生成的机密（`server_config` 表中的 `jwt_secret` 和 `encryption_key_store`）。恢复备份即可恢复有效会话和可解密的提供商密钥。

## 机密：轮换会破坏什么 {#secrets-what-rotation-breaks}

两个机密均在首次启动时自动生成并写入数据库。通过环境变量覆盖（`JWT_SECRET`、`ENCRYPTION_KEY`）时，长度必须 **≥ 32 个字符**，否则会被忽略。

| 操作 | 后果 |
| --- | --- |
| 轮换 `JWT_SECRET` | 所有控制台会话失效，用户需重新登录 |
| 轮换 `ENCRYPTION_KEY` | **已保存的提供商 API 密钥将无法解密。** 日志会输出警告 `"The ENCRYPTION_KEY may have changed."`，轮换后需重新录入每个提供商的密钥 |
| 丢失数据库 | 会话、可解密的提供商密钥、日志、用量和配置全部丢失 |

如需从数据库中导出机密（用于迁移或托管）：

PostgreSQL：

```sql
SELECT key, value->>'key' AS secret FROM server_config WHERE key IN ('jwt_secret','encryption_key_store');
```

SQLite：

```sql
SELECT key, json_extract(value, '$.key') AS secret FROM server_config WHERE key IN ('jwt_secret','encryption_key_store');
```

`server_config.value` 列存储的是 JSON 对象，实际机密位于其中的 `key` 字段。

## 扩展说明

| 拓扑 | 要求 |
| --- | --- |
| 单进程 | 使用 SQLite 即可，速率限制和熔断器在内存中生效 |
| 多工作进程或多副本 | 使用 PostgreSQL + `REDIS_ENABLED=true` + `REDIS_RATE_LIMIT_ENABLED=true`（自带的 compose 已配置）。在 PostgreSQL 上工作进程会自动扩展。扩容新副本前请先完成迁移 |
| 位于 CDN 之后 | 保持响应保活开启（默认）以避免 524 超时，见 [反向代理与 TLS](/zh/deployment/reverse-proxy) |
