import base64
import hashlib
import time
from collections.abc import Sequence
from itertools import batched
from threading import RLock
from typing import Any

from sqlalchemy import and_, case, func, inspect, literal, or_, select, tuple_, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from llm_proxy.database.repositories.base_usage import CANCELLED_STATUS_CODE, BaseUsageRepository
from llm_proxy.database.tables import AuditSequence, FeedbackRecord, RequestLog

#: Content hash algorithm version stamped on audit rows (this repository owns
#: the hash chain).
CONTENT_HASH_VERSION: int = 1

#: Chunk size for ``IN (...)`` lookups. A training export names up to 50,000
#: parent requests, past SQLite's ``SQLITE_MAX_VARIABLE_NUMBER`` (32,766), so
#: the ids are looked up in batches that both SQLite and PostgreSQL accept.
_IN_CHUNK_SIZE: int = 500


class _SchemaCache:
    """Thread-safe cache for database schema information."""

    def __init__(self) -> None:
        self._column_cache: dict[str, set[str]] = {}
        self._table_cache: set[str] | None = None
        self._lock = RLock()

    def get_table_columns(self, table_name: str) -> set[str] | None:
        with self._lock:
            return self._column_cache.get(table_name)

    def set_table_columns(self, table_name: str, columns: set[str]) -> None:
        with self._lock:
            self._column_cache[table_name] = columns

    def get_tables(self) -> set[str] | None:
        with self._lock:
            return self._table_cache

    def set_tables(self, tables: set[str]) -> None:
        with self._lock:
            self._table_cache = tables

    def invalidate(self) -> None:
        with self._lock:
            self._column_cache.clear()
            self._table_cache = None


_schema_cache = _SchemaCache()


class LogRepository(BaseUsageRepository):
    def __init__(self, session: AsyncSession):
        super().__init__(session, RequestLog)

    _API_LOG_COLUMNS: tuple[str, ...] = (
        "id",
        "timestamp",
        "request_id",
        "trace_id",
        "endpoint",
        "log_type",
        "method",
        "status_code",
        "response_time_ms",
        "ttft_ms",
        "user_identity",
        "user_id",
        "model",
        "provider",
        "provider_key_id",
        "provider_key_label",
        "api_key_name",
        "auth_method",
        "client_ip",
        "user_agent",
        "session_id",
        "request_headers",
        "request_body",
        "response_headers",
        "response_body",
        "error_message",
        "error_stack_trace",
        "log_metadata",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "cost_usd",
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
        "cached_prompt_tokens",
        "fallback_count",
        "server_hostname",
        "service_name",
        "service_version",
        "event_type",
        "action_category",
        "resource_type",
        "resource_id",
        "outcome",
        "sequence_number",
        "content_hash",
        "previous_hash",
    )

    async def _get_request_log_column_names(self) -> set[str]:
        cached = _schema_cache.get_table_columns(RequestLog.__tablename__)
        if cached is not None:
            return cached

        conn = await self.session.connection()
        columns = await conn.run_sync(
            lambda sync_conn: inspect(sync_conn).get_columns(RequestLog.__tablename__)
        )
        result = {str(col["name"]) for col in columns}
        _schema_cache.set_table_columns(RequestLog.__tablename__, result)
        return result

    async def _build_column_projection(self, column_names: tuple[str, ...]) -> list[Any]:
        """Select columns tolerant of missing schema fields: a missing column in an
        older database projects NULL under the expected label so API responses
        still validate and the logs page stays usable."""
        available_columns = await self._get_request_log_column_names()
        table = RequestLog.__table__

        projection: list[Any] = []
        for name in column_names:
            if name in available_columns and name in table.c:
                projection.append(table.c[name].label(name))
            else:
                projection.append(literal(None).label(name))
        return projection

    _LIST_LOG_COLUMNS: tuple[str, ...] = (
        "id",
        "timestamp",
        "request_id",
        "trace_id",
        "endpoint",
        "log_type",
        "method",
        "status_code",
        "response_time_ms",
        "ttft_ms",
        "user_identity",
        "model",
        "provider",
        "provider_key_id",
        "provider_key_label",
        "api_key_name",
        "auth_method",
        "client_ip",
        "error_message",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "cost_usd",
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
        "cached_prompt_tokens",
        "fallback_count",
        "event_type",
        "action_category",
        "resource_type",
        "outcome",
        "log_metadata",
    )

    async def _build_api_log_projection(self) -> list[Any]:
        return await self._build_column_projection(self._API_LOG_COLUMNS)

    async def _build_list_log_projection(self) -> list[Any]:
        return await self._build_column_projection(self._LIST_LOG_COLUMNS)

    @staticmethod
    def _normalize_api_log_row(row: dict[str, Any]) -> dict[str, Any]:
        """Normalize nullable JSON-ish fields for the Pydantic response schema."""
        row["request_headers"] = row.get("request_headers") or {}
        row["request_body"] = row.get("request_body") or {}
        row["response_headers"] = row.get("response_headers") or {}
        row["response_body"] = row.get("response_body") or {}
        row["log_metadata"] = row.get("log_metadata") or {}
        return row

    @staticmethod
    def _normalize_list_log_row(row: dict[str, Any]) -> dict[str, Any]:
        """Normalize list-view rows without touching excluded body/header columns."""
        row["log_metadata"] = row.get("log_metadata") or {}
        return row

    @staticmethod
    def _build_insert_values(log: RequestLog) -> dict[str, Any]:
        """Build INSERT payload for ``request_logs``.

        ``content_hash_version`` is stamped explicitly: the column default
        describes no algorithm this repository writes (only the audit path
        computes hashes), so a row inserted without it would record a version
        the hash chain never used.
        """
        version = log.content_hash_version

        return {
            "request_id": log.request_id,
            "trace_id": log.trace_id,
            "timestamp": log.timestamp,
            "endpoint": log.endpoint,
            "log_type": log.log_type,
            "method": log.method,
            "status_code": log.status_code,
            "response_time_ms": log.response_time_ms,
            "user_id": log.user_id,
            "user_identity": log.user_identity,
            "model": log.model,
            "provider": log.provider,
            "provider_key_id": log.provider_key_id,
            "provider_key_label": log.provider_key_label,
            "request_headers": log.request_headers,
            "request_body": log.request_body,
            "response_headers": log.response_headers,
            "response_body": log.response_body,
            "error_message": log.error_message,
            "error_stack_trace": log.error_stack_trace,
            "prompt_tokens": log.prompt_tokens,
            "completion_tokens": log.completion_tokens,
            "total_tokens": log.total_tokens,
            "cost_usd": log.cost_usd,
            "fallback_count": log.fallback_count,
            "log_metadata": log.log_metadata,
            "api_key_name": log.api_key_name,
            "ttft_ms": log.ttft_ms,
            "cache_creation_input_tokens": log.cache_creation_input_tokens,
            "cache_read_input_tokens": log.cache_read_input_tokens,
            "cached_prompt_tokens": log.cached_prompt_tokens,
            "cache_savings_usd": log.cache_savings_usd,
            "audio_input_tokens": log.audio_input_tokens,
            "audio_output_tokens": log.audio_output_tokens,
            # Audit fields
            "client_ip": log.client_ip,
            "user_agent": log.user_agent,
            "session_id": log.session_id,
            "auth_method": log.auth_method,
            "server_hostname": log.server_hostname,
            "service_name": log.service_name,
            "service_version": log.service_version,
            "event_type": log.event_type,
            "action_category": log.action_category,
            "resource_type": log.resource_type,
            "resource_id": log.resource_id,
            "outcome": log.outcome,
            "sequence_number": log.sequence_number,
            "content_hash": log.content_hash,
            "previous_hash": log.previous_hash,
            "content_hash_version": CONTENT_HASH_VERSION if version is None else version,
        }

    async def _get_table_names(self) -> set[str]:
        cached = _schema_cache.get_tables()
        if cached is not None:
            return cached

        conn = await self.session.connection()
        table_names = await conn.run_sync(lambda sync_conn: inspect(sync_conn).get_table_names())
        result = {str(name) for name in table_names}
        _schema_cache.set_tables(result)
        return result

    async def _get_table_column_names(self, table_name: str) -> set[str]:
        cached = _schema_cache.get_table_columns(table_name)
        if cached is not None:
            return cached

        conn = await self.session.connection()
        columns = await conn.run_sync(lambda sync_conn: inspect(sync_conn).get_columns(table_name))
        result = {str(col["name"]) for col in columns}
        _schema_cache.set_table_columns(table_name, result)
        return result

    async def _build_filtered_insert_values(
        self, rows: Sequence[RequestLog | dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Build INSERT payloads filtered to columns that actually exist; accepts
        ORM instances (audit/single-row callers) and pre-built dicts (background
        writer), so both paths share the filter.
        """

        existing_columns = await self._get_request_log_column_names()
        filtered_values: list[dict[str, Any]] = []
        for row in rows:
            if isinstance(row, dict):
                payload = {"content_hash_version": CONTENT_HASH_VERSION, **row}
            else:
                payload = self._build_insert_values(row)
            filtered_values.append({k: v for k, v in payload.items() if k in existing_columns})
        return filtered_values

    async def create_log(self, log: RequestLog) -> RequestLog:
        self.session.add(log)
        await self.session.flush()
        await self.session.refresh(log)
        return log

    async def create_logs_bulk(self, logs: list[RequestLog]) -> int:
        """Dialect-specific upsert so a rare duplicate ``request_id`` fails only
        that row, not the whole batch (SQLite and PostgreSQL).
        """

        if not logs:
            return 0

        values = await self._build_filtered_insert_values(logs)
        return await self._insert_values(values)

    async def create_log_values_bulk(self, rows: list[dict[str, Any]]) -> int:
        """Persist pre-built INSERT values (background writer path), with the same
        upsert and column filtering as :meth:`create_logs_bulk`.
        """

        if not rows:
            return 0

        values = await self._build_filtered_insert_values(rows)
        return await self._insert_values(values)

    async def _insert_values(self, values: list[dict[str, Any]]) -> int:
        if not values:
            return 0

        # The dicts are passed as executemany parameters (no ``.values(list)``)
        # so the statement compiles once regardless of batch size; a multi-row
        # VALUES clause keys the compilation cache on the row count and would
        # recompile for every distinct batch size.
        dialect_name = self.session.bind.dialect.name if self.session.bind else "sqlite"

        if dialect_name == "postgresql":
            stmt = pg_insert(RequestLog).on_conflict_do_nothing()
        else:
            stmt = sqlite_insert(RequestLog).prefix_with("OR IGNORE")

        await self.session.execute(stmt, values)
        return len(values)

    async def _supports_integrity(self) -> bool:
        request_log_columns = await self._get_request_log_column_names()
        table_names = await self._get_table_names()

        required_log_columns = {"sequence_number", "content_hash", "previous_hash"}
        if not required_log_columns.issubset(request_log_columns):
            return False

        if "audit_sequence" not in table_names:
            return False

        audit_sequence_columns = await self._get_table_column_names("audit_sequence")
        required_audit_columns = {"id", "current_sequence", "last_hash", "updated_at"}
        return required_audit_columns.issubset(audit_sequence_columns)

    async def create_audit_log_with_integrity(
        self,
        log: RequestLog,
    ) -> RequestLog:
        """Create an audit log entry with hash chain integrity (``log_type='audit'``).

        Atomically takes the next sequence number, links the chain hash,
        inserts, and updates the counter, so the chain cannot be modified
        without detection.
        """
        if not await self._supports_integrity():
            await self.create_logs_bulk([log])
            return log

        seq_result = await self.session.execute(
            select(AuditSequence).where(AuditSequence.id == 1).with_for_update()
        )
        seq = seq_result.scalar_one_or_none()

        if seq is None:
            # Genesis row missing: seed it and fall back to bulk insert; the
            # next write picks up the chain from sequence 1.
            ts = time.time()
            genesis = AuditSequence(id=1, current_sequence=0, last_hash="GENESIS", updated_at=ts)
            self.session.add(genesis)
            await self.session.flush()
            await self.create_logs_bulk([log])
            return log

        sequence_number = seq.current_sequence + 1
        content_hash = compute_content_hash(_build_audit_content_hash_data(log))
        chain_hash = compute_chain_hash(sequence_number, content_hash, seq.last_hash)

        log.sequence_number = sequence_number
        log.content_hash = content_hash
        log.previous_hash = seq.last_hash
        log.content_hash_version = CONTENT_HASH_VERSION

        self.session.add(log)

        await self.session.execute(
            update(AuditSequence)
            .where(AuditSequence.id == 1)
            .values(
                current_sequence=sequence_number,
                last_hash=chain_hash,
                updated_at=time.time(),
            )
        )

        await self.session.flush()
        await self.session.refresh(log)
        return log

    async def get_feedback_dataset_rows(
        self,
        *,
        since: float | None = None,
        limit: int = 5000,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Feedback labels joined with the routed request's log (training export).

        Rows are ``(feedback, log)`` pairs in creation order; a feedback whose
        request log has been pruned still comes back (with ``log=None``), the
        row builder decides whether it is usable. ``since`` plus ``offset``
        pages a sweep without loading the corpus at once.
        """
        stmt = (
            select(
                FeedbackRecord.request_id,
                FeedbackRecord.signal,
                FeedbackRecord.model,
                FeedbackRecord.created_at,
                RequestLog.request_body,
                RequestLog.log_metadata,
            )
            .outerjoin(RequestLog, FeedbackRecord.request_id == RequestLog.request_id)
            # ``created_at`` is a float epoch and rows can tie (written in one
            # flush); offset paging over a non-unique sort key can drop or
            # duplicate a tie straddling a page boundary, so ``request_id`` pins
            # each page.
            .order_by(FeedbackRecord.created_at, FeedbackRecord.request_id)
            .limit(limit)
            .offset(offset)
        )
        if since is not None:
            stmt = stmt.where(FeedbackRecord.created_at >= since)
        result = await self.session.execute(stmt)
        rows: list[dict[str, Any]] = []
        for row in result.all():
            log = (
                {
                    "request_body": row.request_body,
                    "log_metadata": row.log_metadata or {},
                }
                if row.request_body is not None or row.log_metadata is not None
                else None
            )
            rows.append(
                {
                    "feedback": {
                        "request_id": row.request_id,
                        "signal": row.signal,
                        "model": row.model,
                        "created_at": row.created_at,
                    },
                    "log": log,
                }
            )
        return rows

    async def get_judge_dataset_rows(
        self,
        *,
        since: float | None = None,
        limit: int = 5000,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Recorded judge verdicts joined with their parent request (training export).

        Driven by ``log_type='judge'`` rows, each naming the parent request it
        was consulted for; returns ``(judge_log, parent_log, signal)`` triples.
        Ascending timestamp order matches :meth:`get_feedback_dataset_rows`, so
        ``since`` advances page over page for both corpora.
        """
        judge_stmt = select(RequestLog.request_id, RequestLog.log_metadata).where(
            RequestLog.log_type == "judge"
        )
        if since is not None:
            judge_stmt = judge_stmt.where(RequestLog.timestamp >= since)
        # Same stable-page tiebreaker as ``get_feedback_dataset_rows``: sibling
        # judge rows can tie on the float timestamp, and offset paging over a
        # non-unique sort key drops or duplicates verdicts.
        judge_stmt = (
            judge_stmt.order_by(RequestLog.timestamp, RequestLog.request_id)
            .limit(limit)
            .offset(offset)
        )
        judge_result = await self.session.execute(judge_stmt)
        judge_rows = judge_result.all()
        if not judge_rows:
            return []

        parent_ids = sorted(
            {
                parent_id
                for row in judge_rows
                if isinstance(row.log_metadata, dict)
                and (parent_id := row.log_metadata.get("parent_request_id"))
            }
        )
        parents: dict[str, dict[str, Any]] = {}
        signals: dict[str, str] = {}
        # Chunked: ``limit`` reaches 50,000, well past SQLite's bound-parameter
        # ceiling (``SQLITE_MAX_VARIABLE_NUMBER``), and one IN list per lookup
        # would fail the whole export with "too many SQL variables".
        for chunk in batched(parent_ids, _IN_CHUNK_SIZE, strict=False):
            parent_stmt = select(
                RequestLog.request_id, RequestLog.request_body, RequestLog.log_metadata
            ).where(RequestLog.request_id.in_(chunk))
            parent_result = await self.session.execute(parent_stmt)
            parents.update(
                {
                    row.request_id: {
                        "request_body": row.request_body,
                        "log_metadata": row.log_metadata or {},
                    }
                    for row in parent_result.all()
                }
            )
            feedback_stmt = select(FeedbackRecord.request_id, FeedbackRecord.signal).where(
                FeedbackRecord.request_id.in_(chunk)
            )
            feedback_result = await self.session.execute(feedback_stmt)
            signals.update({row.request_id: row.signal for row in feedback_result.all()})

        rows: list[dict[str, Any]] = []
        for row in judge_rows:
            metadata = row.log_metadata if isinstance(row.log_metadata, dict) else {}
            parent_request_id = metadata.get("parent_request_id")
            rows.append(
                {
                    "judge_log": {
                        "request_id": row.request_id,
                        "log_metadata": metadata,
                    },
                    "parent_log": parents.get(parent_request_id),
                    "signal": signals.get(parent_request_id),
                }
            )
        return rows

    async def get_log_by_request_id_for_api(
        self, request_id: str, user_id: int | None = None
    ) -> dict[str, Any] | None:
        """Get a log entry for API responses.

        When ``user_id`` is provided (non-admin callers), the result is scoped
        to logs owned by that user.
        """

        projection = await self._build_api_log_projection()
        table = RequestLog.__table__
        stmt = select(*projection).where(table.c.request_id == request_id)
        if user_id is not None:
            stmt = stmt.where(table.c.user_id == user_id)
        result = await self.session.execute(stmt)
        row = result.mappings().one_or_none()
        if row is None:
            return None
        return self._normalize_api_log_row(dict(row))

    @staticmethod
    def _apply_user_id_filter(filters: list[Any], user_id: int | None) -> list[Any]:
        """Append a user_id filter when provided; shared by the API query builders."""
        if user_id is not None:
            filters.append(RequestLog.user_id == user_id)
        return filters

    @staticmethod
    def _apply_fallback_filter(filters: list[Any], had_fallback: bool | None) -> list[Any]:
        """Filter on whether the request needed a provider fallback.

        ``fallback_count`` is three-state: NULL (predates the column, the fact
        is unknown), 0 (no provider failure), >0 (switch count). ``True``
        matches only >0 and ``False`` only explicit 0; legacy NULL rows match
        neither, because pretending they had no fallback would be a guess.
        """
        if had_fallback is True:
            filters.append(RequestLog.fallback_count > 0)
        elif had_fallback is False:
            filters.append(RequestLog.fallback_count == 0)
        return filters

    @staticmethod
    def _build_search_filter(table: Any, search: str) -> Any:
        """Shared metadata search predicate for both log list paths.

        Request/response bodies are excluded on purpose: casting per-row
        overflow JSON pages to text for LIKE scans every page twice (COUNT and
        page query) on large stores.
        """
        pattern = f"%{search}%"
        return or_(
            table.c.model.ilike(pattern),
            table.c.provider.ilike(pattern),
            table.c.endpoint.ilike(pattern),
            table.c.request_id.ilike(pattern),
            table.c.trace_id.ilike(pattern),
            table.c.user_identity.ilike(pattern),
            table.c.api_key_name.ilike(pattern),
            table.c.error_message.ilike(pattern),
        )

    async def has_matching_logs(
        self,
        *,
        start_ts: float | None = None,
        end_ts: float | None = None,
        log_type: str | Sequence[str] | None = "endpoint",
        user_id: int | None = None,
        model: str | None = None,
    ) -> bool:
        """Whether at least one row matches, as a single LIMIT 1 index probe."""
        filters = self._build_time_filters(
            start_ts=start_ts,
            end_ts=end_ts,
            log_type=log_type,
            user_id=user_id,
            model=model,
        )
        stmt = select(literal(1)).select_from(RequestLog)
        if filters:
            stmt = stmt.where(*filters)
        result = await self.session.execute(stmt.limit(1))
        return result.scalar_one_or_none() is not None

    async def get_request_status_summary(
        self,
        *,
        start_ts: float | None = None,
        end_ts: float | None = None,
        log_type: str | Sequence[str] | None = "endpoint",
        user_id: int | None = None,
        model: str | None = None,
    ) -> dict[str, float | int | bool | None]:
        """Request count, cancellation count, success rate, and row existence.

        Reads only ``log_type``, ``timestamp``, and ``status_code`` so the query
        stays inside ``ix_request_logs_log_type_ts_status`` instead of traversing
        inline JSON body overflow pages for unused token/cost columns.

        ``has_rows`` reports whether any row matches the original filter, which
        differs from ``total_requests`` on spend views where judge/batch rows
        are not requests. It lets the empty-window fallback skip rescanning
        ``request_logs`` when the window truly holds no rows.
        """
        is_log_type_seq = isinstance(log_type, Sequence) and not isinstance(log_type, str)
        effective_log_type: str | Sequence[str] | None = log_type
        if self._counts_only_endpoint_rows(log_type):
            if not is_log_type_seq or self.REQUEST_LOG_TYPE not in log_type:
                has_rows = await self.has_matching_logs(
                    start_ts=start_ts,
                    end_ts=end_ts,
                    log_type=log_type,
                    user_id=user_id,
                    model=model,
                )
                return {
                    "total_requests": 0,
                    "cancelled_requests": 0,
                    "success_rate": None,
                    "has_rows": has_rows,
                }
            effective_log_type = self.REQUEST_LOG_TYPE

        filters = self._build_time_filters(
            start_ts=start_ts,
            end_ts=end_ts,
            log_type=effective_log_type,
            user_id=user_id,
            model=model,
        )
        stmt = select(
            func.count().label("total_requests"),
            func.coalesce(
                func.sum(
                    case(
                        (
                            and_(RequestLog.status_code >= 200, RequestLog.status_code < 300),
                            1,
                        ),
                        else_=0,
                    )
                ),
                0,
            ).label("success_count"),
            func.coalesce(
                func.sum(
                    case(
                        (RequestLog.status_code == CANCELLED_STATUS_CODE, 1),
                        else_=0,
                    )
                ),
                0,
            ).label("cancelled_count"),
        ).select_from(RequestLog)
        if filters:
            stmt = stmt.where(*filters)

        row = (await self.session.execute(stmt)).one()
        total_requests = int(row.total_requests)
        success_count = int(row.success_count)
        cancelled_requests = int(row.cancelled_count)
        completed_requests = total_requests - cancelled_requests
        success_rate = (
            (success_count / completed_requests * 100) if completed_requests > 0 else None
        )
        has_rows = total_requests > 0
        if (
            not has_rows
            and is_log_type_seq
            and any(name != self.REQUEST_LOG_TYPE for name in log_type)
        ):
            # The count narrowed a spend view to endpoint rows; other row kinds
            # may still exist in the window.
            has_rows = await self.has_matching_logs(
                start_ts=start_ts,
                end_ts=end_ts,
                log_type=log_type,
                user_id=user_id,
                model=model,
            )
        return {
            "total_requests": total_requests,
            "cancelled_requests": cancelled_requests,
            "success_rate": success_rate,
            "has_rows": has_rows,
        }

    async def count_fallback_requests(
        self,
        *,
        start_ts: float | None = None,
        end_ts: float | None = None,
        user_id: int | None = None,
        model: str | None = None,
    ) -> int:
        """Count ``endpoint`` requests that needed at least one provider switch."""
        filters: list[Any] = [RequestLog.log_type == self.REQUEST_LOG_TYPE]
        if start_ts is not None:
            filters.append(RequestLog.timestamp >= start_ts)
        if end_ts is not None:
            filters.append(RequestLog.timestamp <= end_ts)
        filters = self._apply_user_id_filter(filters, user_id)
        filters = self._apply_fallback_filter(filters, True)
        if model is not None:
            filters.append(RequestLog.model == model)
        stmt = select(func.count()).select_from(RequestLog).where(*filters)
        result = await self.session.execute(stmt)
        return int(result.scalar_one())

    async def get_logs_for_api(
        self,
        *,
        page: int = 1,
        page_size: int = 50,
        start_ts: float | None = None,
        end_ts: float | None = None,
        status_code: int | None = None,
        status_code_min: int | None = None,
        status_code_max: int | None = None,
        model: str | None = None,
        provider: str | None = None,
        user: str | None = None,
        api_key: str | None = None,
        endpoint: str | None = None,
        log_type: str | None = None,
        search: str | None = None,
        trace_id: str | None = None,
        user_id: int | None = None,
        had_fallback: bool | None = None,
        include_count: bool = True,
    ) -> tuple[list[dict[str, Any]], int | None]:
        if page < 1:
            page = 1
        if page_size < 1:
            page_size = 1
        if page_size > 200:
            page_size = 200

        filters = []
        if start_ts is not None:
            filters.append(RequestLog.timestamp >= start_ts)
        if end_ts is not None:
            filters.append(RequestLog.timestamp <= end_ts)
        if status_code is not None:
            filters.append(RequestLog.status_code == status_code)
        if status_code_min is not None:
            filters.append(RequestLog.status_code >= status_code_min)
        if status_code_max is not None:
            filters.append(RequestLog.status_code <= status_code_max)
        if model:
            filters.append(RequestLog.model == model)
        if provider:
            filters.append(RequestLog.provider == provider)
        if user:
            filters.append(RequestLog.user_identity == user)
        if api_key:
            filters.append(RequestLog.api_key_name == api_key)
        if endpoint:
            filters.append(RequestLog.endpoint.like(f"{endpoint}%"))
        if log_type:
            filters.append(RequestLog.log_type == log_type)
        if trace_id:
            filters.append(RequestLog.trace_id == trace_id)
        filters = self._apply_user_id_filter(filters, user_id)
        filters = self._apply_fallback_filter(filters, had_fallback)
        if search:
            filters.append(self._build_search_filter(RequestLog.__table__, search))

        total: int | None = None
        if include_count:
            count_stmt = select(func.count()).select_from(RequestLog)
            if filters:
                count_stmt = count_stmt.where(*filters)
            total = int((await self.session.execute(count_stmt)).scalar_one())

        projection = await self._build_list_log_projection()
        stmt = (
            select(*projection)
            .select_from(RequestLog.__table__)
            .order_by(RequestLog.__table__.c.timestamp.desc())
        )
        if filters:
            stmt = stmt.where(*filters)
        stmt = stmt.offset((page - 1) * page_size).limit(page_size)

        result = await self.session.execute(stmt)
        rows = [self._normalize_list_log_row(dict(row)) for row in result.mappings().all()]
        return (rows, total)

    @staticmethod
    def _decode_cursor(cursor: str) -> tuple[float, int]:
        decoded = base64.b64decode(cursor).decode()
        ts_str, id_str = decoded.rsplit(":", 1)
        return float(ts_str), int(id_str)

    @staticmethod
    def _encode_cursor(timestamp: float, row_id: int) -> str:
        return base64.b64encode(f"{timestamp}:{row_id}".encode()).decode()

    async def get_logs_cursor(
        self,
        *,
        cursor: str | None = None,
        before_cursor: str | None = None,
        limit: int = 20,
        start_ts: float | None = None,
        end_ts: float | None = None,
        status_code: int | None = None,
        status_code_min: int | None = None,
        status_code_max: int | None = None,
        model: str | None = None,
        provider: str | None = None,
        user: str | None = None,
        api_key: str | None = None,
        endpoint: str | None = None,
        log_type: str | None = None,
        search: str | None = None,
        trace_id: str | None = None,
        include_count: bool = True,
        user_id: int | None = None,
        had_fallback: bool | None = None,
    ) -> tuple[list[dict[str, Any]], int | None, str | None]:
        if limit < 1:
            limit = 1
        if limit > 200:
            limit = 200

        table = RequestLog.__table__
        filters: list[Any] = []
        if start_ts is not None:
            filters.append(table.c.timestamp >= start_ts)
        if end_ts is not None:
            filters.append(table.c.timestamp <= end_ts)
        if status_code is not None:
            filters.append(table.c.status_code == status_code)
        if status_code_min is not None:
            filters.append(table.c.status_code >= status_code_min)
        if status_code_max is not None:
            filters.append(table.c.status_code <= status_code_max)
        if model:
            filters.append(table.c.model == model)
        if provider:
            filters.append(table.c.provider == provider)
        if user:
            filters.append(table.c.user_identity == user)
        if api_key:
            filters.append(table.c.api_key_name == api_key)
        if endpoint:
            filters.append(table.c.endpoint.like(f"{endpoint}%"))
        if log_type:
            filters.append(table.c.log_type == log_type)
        if trace_id:
            filters.append(table.c.trace_id == trace_id)
        filters = self._apply_user_id_filter(filters, user_id)
        filters = self._apply_fallback_filter(filters, had_fallback)
        if search:
            filters.append(self._build_search_filter(table, search))

        total: int | None = None
        if include_count:
            count_stmt = select(func.count()).select_from(table)
            if filters:
                count_stmt = count_stmt.where(*filters)
            total = int((await self.session.execute(count_stmt)).scalar_one_or_none() or 0)

        projection = await self._build_list_log_projection()

        going_backward = before_cursor is not None
        if going_backward:
            cursor_ts, cursor_id = self._decode_cursor(before_cursor)
            filters.append(
                tuple_(table.c.timestamp, table.c.id)
                > tuple_(literal(cursor_ts), literal(cursor_id))
            )
            order = (table.c.timestamp.asc(), table.c.id.asc())
        else:
            if cursor is not None:
                cursor_ts, cursor_id = self._decode_cursor(cursor)
                filters.append(
                    tuple_(table.c.timestamp, table.c.id)
                    < tuple_(literal(cursor_ts), literal(cursor_id))
                )
            order = (table.c.timestamp.desc(), table.c.id.desc())

        stmt = select(*projection).select_from(table).order_by(*order).limit(limit + 1)
        if filters:
            stmt = stmt.where(*filters)

        result = await self.session.execute(stmt)
        raw_rows = [self._normalize_list_log_row(dict(row)) for row in result.mappings().all()]

        has_more_rows = len(raw_rows) > limit
        rows = raw_rows[:limit]

        if going_backward:
            rows.reverse()

        next_cursor: str | None = None
        if rows and (going_backward or has_more_rows):
            last = rows[-1]
            next_cursor = self._encode_cursor(last["timestamp"], last["id"])

        return (rows, total, next_cursor)

    async def get_log_stats(
        self,
        *,
        start_ts: float | None = None,
        end_ts: float | None = None,
        log_type: str | None = None,
        user_id: int | None = None,
        include_count: bool = True,
        exists_only: bool = False,
    ) -> dict[str, Any]:
        table = RequestLog.__table__
        filters: list[Any] = []
        if start_ts is not None:
            filters.append(table.c.timestamp >= start_ts)
        if end_ts is not None:
            filters.append(table.c.timestamp <= end_ts)
        if log_type:
            filters.append(table.c.log_type == log_type)
        filters = self._apply_user_id_filter(filters, user_id)

        if exists_only:
            exists_stmt = select(literal(1)).select_from(table)
            if filters:
                exists_stmt = exists_stmt.where(*filters)
            exists = (await self.session.execute(exists_stmt.limit(1))).scalar_one_or_none()
            return {"latest_timestamp": None, "total": None, "has_logs": exists is not None}

        if not include_count:
            max_ts_stmt = select(func.max(table.c.timestamp)).select_from(table)
            if filters:
                max_ts_stmt = max_ts_stmt.where(*filters)
            max_ts = (await self.session.execute(max_ts_stmt)).scalar_one_or_none()
            return {
                "latest_timestamp": max_ts,
                "total": None,
                "has_logs": max_ts is not None,
            }

        stats_stmt = select(
            func.max(table.c.timestamp).label("latest_timestamp"),
            func.count().label("total"),
        ).select_from(table)
        if filters:
            stats_stmt = stats_stmt.where(*filters)
        row = (await self.session.execute(stats_stmt)).one()
        count = int(row.total or 0)

        return {
            "latest_timestamp": row.latest_timestamp,
            "total": count,
            "has_logs": count > 0,
        }

    async def delete_old_logs(
        self, *, older_than_ts: float, log_type: str | None = None, user_id: int | None = None
    ) -> int:
        """Delete logs older than ``older_than_ts``; returns rowcount.

        Bounded batches (``_delete_in_batches``) so a large backlog cannot hold
        the write lock in one long transaction.
        """
        conditions = [RequestLog.timestamp < older_than_ts]
        if log_type is not None:
            conditions.append(RequestLog.log_type == log_type)
        if user_id is not None:
            conditions.append(RequestLog.user_id == user_id)
        return await self._delete_in_batches(conditions)


def _build_audit_content_hash_data(log: RequestLog) -> dict[str, Any]:
    """Canonical data for an audit log's content hash: every meaningful audit
    field (identity, classification, cost, tokens, timing, payload), so
    tampering with any recorded attribute is detectable. Integrity fields are
    excluded to avoid circularity; ``compute_chain_hash`` covers them.
    """
    return {
        # Who
        "user_identity": log.user_identity,
        "user_id": log.user_id,
        "client_ip": log.client_ip,
        "user_agent": log.user_agent,
        "session_id": log.session_id,
        "auth_method": log.auth_method,
        "api_key_name": log.api_key_name,
        # Where
        "server_hostname": log.server_hostname,
        "service_name": log.service_name,
        # What
        "timestamp": log.timestamp,
        "endpoint": log.endpoint,
        "method": log.method,
        "status_code": log.status_code,
        "response_time_ms": log.response_time_ms,
        "ttft_ms": log.ttft_ms,
        "event_type": log.event_type,
        "action_category": log.action_category,
        "resource_type": log.resource_type,
        "resource_id": log.resource_id,
        "outcome": log.outcome,
        "error_message": log.error_message,
        # Model / provider
        "model": log.model,
        "provider": log.provider,
        # Cost & tokens
        "cost_usd": log.cost_usd,
        "prompt_tokens": log.prompt_tokens,
        "completion_tokens": log.completion_tokens,
        "total_tokens": log.total_tokens,
        "cache_creation_input_tokens": log.cache_creation_input_tokens,
        "cache_read_input_tokens": log.cache_read_input_tokens,
        "cached_prompt_tokens": log.cached_prompt_tokens,
        "cache_savings_usd": log.cache_savings_usd,
        # Payload
        "request_headers": log.request_headers,
        "request_body": log.request_body,
        "response_headers": log.response_headers,
        "response_body": log.response_body,
    }


def compute_content_hash(log_data: dict[str, Any]) -> str:
    """SHA-256 of canonicalized log content (hex)."""
    import orjson

    try:
        canonical = orjson.dumps(log_data, option=orjson.OPT_SORT_KEYS)
    except TypeError:
        serialized = {
            k: str(v)
            if not isinstance(v, str | int | float | bool | list | dict | type(None))
            else v
            for k, v in log_data.items()
        }
        canonical = orjson.dumps(serialized, option=orjson.OPT_SORT_KEYS)
    return hashlib.sha256(canonical).hexdigest()


def compute_chain_hash(
    sequence_number: int,
    content_hash: str,
    previous_hash: str | None,
) -> str:
    """Hash ``seq:content_hash:prev`` so modifying any entry of the audit chain
    requires recomputing all subsequent hashes; ``None`` previous hash is the
    ``GENESIS`` marker.
    """
    prev = previous_hash or "GENESIS"
    data = f"{sequence_number}:{content_hash}:{prev}"
    return hashlib.sha256(data.encode()).hexdigest()
