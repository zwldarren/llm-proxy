---
description: "Configure SQLite or PostgreSQL and Redis for multi-replica LLM Proxy deployments, distributed rate limiting, and circuit breaker state."
---

# PostgreSQL & Redis

## Database

LLM Proxy stores providers, models, API keys, users, logs, usage, and generated secrets in a single SQL database. SQLite is the default; PostgreSQL is required for multi-worker or multi-replica deployments.

| Mode | When | Configuration |
| --- | --- | --- |
| **SQLite** | Default, single process | `LLM_PROXY_DB_PATH` or `--config` (default: `~/.local/share/llm-proxy/config.db` on Linux) |
| **PostgreSQL** | Production, scaling, compose | `DATABASE_URL=postgresql+asyncpg://user:pass@host:5432/db` |

- Bare `postgresql://` and `postgres://` URLs are rewritten to `postgresql+asyncpg://` automatically.
- SQLite runs in WAL mode with foreign keys enabled. Newly created SQLite databases also enable incremental auto-vacuum, so retention sweeps gradually reclaim disk space after deleting old rows. Existing SQLite files keep their original mode; to reclaim space from an existing file, stop the service and run a one-time `VACUUM` (or use `.backup` into a new file and swap it in):

  ```bash
  systemctl stop llm-proxy            # or however you stop the service
  sqlite3 ~/.local/share/llm-proxy/config.db "VACUUM;"
  systemctl start llm-proxy
  ```

  Run these commands against the main database file. SQLite manages the `-wal` and `-shm` sibling files automatically.
- PostgreSQL connections check liveness before reuse and support `DB_POOL_SIZE`, `DB_MAX_OVERFLOW`, `DB_POOL_RECYCLE_SECONDS`, and `DB_POOL_TIMEOUT_SECONDS`. See [Environment Variables](../reference/environment.md).
- SQLite allows only one writer at a time. Do not use it with `--workers > 1` or multiple replicas.

### Migrations

Schema migrations are the only way tables are created and updated.

- At startup, the proxy runs `alembic upgrade head` once before binding the port. If the database is unreachable or a migration fails, the process exits with the migration error.
- `alembic.ini` must be present in the current working directory or the repository root. Starting without it fails with `Could not find alembic.ini`.
- To run or inspect migrations manually, point the environment variables at the target database first:

```bash
uv run alembic upgrade head   # apply migrations
uv run alembic current        # show the current revision
```

::: info Migrations run once per launch
With `--workers N`, the launching process runs `alembic upgrade head` before spawning workers, and the workers skip it. When deploying multiple replicas, run migrations once before scaling out, because each replica launches independently.
:::

## Migrating from SQLite to PostgreSQL {#migrating-from-sqlite-to-postgresql}

`llm-proxy-migrate` copies an existing SQLite database into PostgreSQL. It preserves configuration, the generated secrets in `server_config` (`jwt_secret` and `encryption_key_store`), users, API keys, providers, models, usage history, request logs, and every other table, so stored provider keys remain decryptable.

1. Stop the proxy so nothing writes to the SQLite file.
2. Back up the SQLite database; see [Upgrades & Backups → SQLite](upgrades.md#sqlite). If request logs are large, prune old logs from the console before migrating; the command copies every table, including `request_logs`.
3. Create an empty PostgreSQL database. With the shipped Compose setup:

   ```bash
   docker compose up -d db
   docker compose exec -T db createdb -U llmproxy llmproxy_migrated
   ```

   The command refuses a target whose application tables already contain rows, so use a fresh database.
4. Run the migration. Both schemas are upgraded to the current Alembic head first; keep the SQLite file writable and backed up.

   ```bash
   uv run llm-proxy-migrate \
     --source ~/.local/share/llm-proxy/config.db \
     --target postgresql://llmproxy:llmproxy@localhost:5432/llmproxy_migrated
   ```

   In a Compose deployment, mount the data directory (so SQLite's `-wal` and `-shm` siblings are included) and run the binary from the image instead:

   ```bash
   docker compose run --rm \
     -v "$HOME/.local/share/llm-proxy:/data" \
     llm-proxy /app/.venv/bin/llm-proxy-migrate \
     --source /data/config.db \
     --target postgresql://llmproxy:llmproxy@db:5432/llmproxy_migrated
   ```

   The command copies rows in `--batch-size` batches (default `1000`) inside one target transaction, verifies row counts, resets PostgreSQL sequences, and rolls the data copy back on error. It never prints the target password.
5. Point the proxy at the new database by setting `DATABASE_URL=postgresql+asyncpg://user:pass@host:5432/llmproxy_migrated` (or the matching `POSTGRES_DB` for Compose), then start it.
6. Sign in and verify providers decrypt, API keys authenticate, models and usage are present, and **Logs → Audit Logs → Verify Integrity** passes. Keep the SQLite backup until the PostgreSQL instance is verified.

## Redis

Redis is optional, but it is required for features that need shared state across workers or replicas.

| Feature | Requires |
| --- | --- |
| Shared rate limiting across workers/replicas | `REDIS_ENABLED=true` **and** `REDIS_RATE_LIMIT_ENABLED=true` |
| Config cache (provider/model lookups) | `REDIS_ENABLED=true` **and** `REDIS_CACHE_ENABLED=true` |
| Settings hot-reload on every worker/replica (web search, circuit breaker, MCP servers, MCP security policy) | `REDIS_ENABLED=true` |
| API-key and user-role changes across workers/replicas (revocation, role, activation, budget, model allowlist) | `REDIS_ENABLED=true` |
| Personal tracing config changes on every worker/replica | `REDIS_ENABLED=true` |
| Sticky provider routing | `REDIS_ENABLED=true` **and** provider selection strategy `session_sticky` (the global default); other strategies never read or write the sticky key |
| Last-model continuity (smart routing `auto`/`fast`/`best`) | `REDIS_ENABLED=true` and smart routing enabled |
| OpenResponses response store: `GET`/`DELETE`/cancel/`input_items`, and `background: true` | Redis connected |
| Log shipping | Not supported; logs are always stored in the SQL database |

Behavior details:

- If Redis is enabled (`REDIS_ENABLED=true`) but unreachable at startup, the proxy exits with a configuration error rather than degrading silently. At runtime, cache lookups fall back with warnings.
- `redis_rate_limit_fail_closed` (default `true`) blocks requests when Redis errors. Set it to `false` to allow requests through on Redis failure.
- Rate-limit keys use the prefix `REDIS_RATE_LIMIT_PREFIX` (default `rate_limit:`). Cache keys use `REDIS_CACHE_PREFIX` (default `cache:`).
- Sticky routing applies only with the `session_sticky` provider-selection strategy (the global default) and stores keys as `routing:conv:{conversation}:provider:{model}`. Without Redis, `session_sticky` still pins conversations deterministically in-process. Last-model continuity is written only by smart routing (`auto`/`fast`/`best`) and expires after 30 minutes.
- Stored Responses expire after **24 hours** (TTL 86400 s) and are namespaced per API key so tenants cannot read each other's responses.
- Redis holds only reconstructible state. Flushing it is safe, though it clears sticky routing state and stored Responses.

## Compose defaults

The shipped compose file sets `REDIS_ENABLED=true` and `REDIS_URL=redis://redis:6379`. To share rate limiting and config caching across workers, add these to `.env` if they are not already set:

```bash
REDIS_RATE_LIMIT_ENABLED=true
# Optional: cache provider/model lookups in Redis
REDIS_CACHE_ENABLED=true
```

## Related

- [Environment Variables](../reference/environment.md): database and Redis settings
- [Upgrades & Backups](upgrades.md): dump and restore procedures
