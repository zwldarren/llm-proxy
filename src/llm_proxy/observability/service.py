"""Request/response logging service.

This module provides database-backed storage for request logs and a small
service layer used by middleware and API routes.
"""

import asyncio
import threading
import time
import traceback
from abc import ABC, abstractmethod
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.exc import IntegrityError

from llm_proxy.config.manager import resolve_logging_config
from llm_proxy.config.settings import (
    LogBatchWriterSettings,
    Settings,
    UsageBatchWriterSettings,
    get_settings,
)
from llm_proxy.config.types.logging_config import DEFAULT_RETENTION_DAYS, LoggingConfig
from llm_proxy.database import RequestLog, get_async_session_context
from llm_proxy.database.connection import get_writer_session_context, reclaim_sqlite_space
from llm_proxy.database.repositories import LogRepository, UsageRepository
from llm_proxy.observability.logger import get_logger
from llm_proxy.observability.observation.policy import cap_payload
from llm_proxy.observability.redaction import BODIES_DISABLED_MARKER, scrub_log_metadata
from llm_proxy.observability.types import LogType

logger = get_logger(__name__)


class _BackgroundBatchWriter[T](ABC):
    """Base class for background batch writers with dynamic batch sizing.

    Provides common functionality for:
    - Queue management with configurable size
    - Dynamic batch sizing based on queue depth
    - Writer loop with timeout-based batching
    - Start/stop lifecycle management
    - Exponential backoff on failures
    - Circuit breaker pattern for degraded mode
    """

    MIN_BATCH_SIZE = 100
    MAX_BATCH_SIZE = 1000
    MIN_FLUSH_INTERVAL_MS = 500
    MAX_FLUSH_INTERVAL_MS = 2000
    HIGH_LOAD_THRESHOLD = 500
    LOW_LOAD_THRESHOLD = 50
    LOAD_CHECK_INTERVAL = 10

    BACKOFF_BASE_MS = 100
    BACKOFF_MAX_MS = 30000
    FAILURE_THRESHOLD = 5
    RECOVERY_TIMEOUT_S = 60

    # Bounded window to let the writer drain queued items on shutdown so buffered
    # records (notably audit logs) are not lost when the process exits.
    SHUTDOWN_DRAIN_TIMEOUT_S: float = 5.0

    # Subclasses provide their concrete batch settings via _get_batch_settings().

    @abstractmethod
    def _get_batch_settings(
        self, settings: Settings
    ) -> LogBatchWriterSettings | UsageBatchWriterSettings:
        """Return the appropriate batch settings for this writer."""
        ...

    def __init__(self) -> None:
        self._logger = get_logger(__name__)

        settings = get_settings()
        batch = self._get_batch_settings(settings)

        maxsize = max(1, batch.queue_size)
        self._queue: asyncio.Queue[T] = asyncio.Queue(maxsize=maxsize)
        self._stop_event = asyncio.Event()
        # Set by ``request_retention_sweep`` when the retention window changes,
        # so the cleanup loop prunes now instead of waiting for its next tick.
        self._sweep_event = asyncio.Event()
        self._writer_task: asyncio.Task[None] | None = None
        self._cleanup_task: asyncio.Task[None] | None = None

        self._current_batch_size = max(
            self.MIN_BATCH_SIZE,
            min(batch.batch_size, self.MAX_BATCH_SIZE),
        )
        self._current_flush_interval_ms = max(
            self.MIN_FLUSH_INTERVAL_MS,
            min(batch.flush_interval_ms, self.MAX_FLUSH_INTERVAL_MS),
        )
        self._batches_since_load_check = 0
        self._lock = asyncio.Lock()

        self._consecutive_failures = 0
        self._backoff_ms = 0
        self._circuit_open = False
        self._circuit_opened_at: float = 0
        self._recovery_attempted = False

    def start(self) -> None:
        if self._writer_task is not None:
            return
        self._writer_task = asyncio.create_task(self._writer_loop())
        self._cleanup_task = asyncio.create_task(self._cleanup_loop())

    async def stop(self) -> None:
        self._stop_event.set()
        # Cancel the retention cleanup loop immediately; it is housekeeping only.
        if self._cleanup_task is not None:
            self._cleanup_task.cancel()
            with suppress(Exception, asyncio.CancelledError):
                await self._cleanup_task
        # Let the writer finish its current iteration and drain any items still
        # queued, bounded so a stuck write cannot hang shutdown. The writer loop
        # exits once _stop_event is set, then runs _drain_remaining().
        if self._writer_task is not None:
            try:
                await asyncio.wait_for(self._writer_task, timeout=self.SHUTDOWN_DRAIN_TIMEOUT_S)
            except TimeoutError:
                self._writer_task.cancel()
                with suppress(Exception, asyncio.CancelledError):
                    await self._writer_task
            except Exception as e:
                self._logger.warning(f"Background writer task ended unexpectedly: {e}")
        self._writer_task = None
        self._cleanup_task = None

    def request_retention_sweep(self) -> None:
        """Ask the cleanup loop to sweep now instead of at its next tick.

        Called from the config reload listener when the operator shortens a
        retention window: the loops re-read the window on every sweep, but
        their next tick is up to a day away, so a shortened window would
        otherwise look like it did nothing. The flag is sticky, so a request
        made while a sweep is running (or before ``start``) is honored on the
        next iteration.
        """
        self._sweep_event.set()

    async def _wait_for_next_sweep(self, interval: float) -> bool:
        """Wait for the sweep interval, an explicit sweep request, or stop.

        Returns ``False`` when the writer is stopping (the caller's loop must
        end), ``True`` when the next sweep should run now. Both events are
        awaited together: ``stop`` cancels the cleanup task anyway, but a
        stop that arrives between ticks must not make the loop wait out a
        whole (up to 24-hour) interval first.
        """
        if self._stop_event.is_set():
            return False
        waiters = {
            asyncio.create_task(self._stop_event.wait()),
            asyncio.create_task(self._sweep_event.wait()),
        }
        try:
            await asyncio.wait(waiters, timeout=interval, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for waiter in waiters:
                waiter.cancel()
            await asyncio.gather(*waiters, return_exceptions=True)
        self._sweep_event.clear()
        return not self._stop_event.is_set()

    def enqueue(self, data: T) -> None:
        if self._circuit_open:
            self._on_circuit_open_drop(data)
            return
        try:
            self._queue.put_nowait(data)
        except asyncio.QueueFull:
            self._on_queue_full(data)

    @abstractmethod
    def _on_queue_full(self, data: T) -> None: ...

    def _on_circuit_open_drop(self, data: T) -> None:  # noqa: B027
        pass

    def _record_success(self) -> None:
        self._consecutive_failures = 0
        self._backoff_ms = 0
        if self._circuit_open:
            self._logger.info("Circuit breaker closed, resuming writes")
        self._circuit_open = False
        self._recovery_attempted = False

    def _record_failure(self, error: Exception) -> None:
        self._consecutive_failures += 1
        self._backoff_ms = min(
            self.BACKOFF_BASE_MS * (2 ** (self._consecutive_failures - 1)),
            self.BACKOFF_MAX_MS,
        )
        self._logger.warning(
            f"Write failed (attempt {self._consecutive_failures}): {error}, "
            f"backing off for {self._backoff_ms}ms"
        )

        if self._consecutive_failures >= self.FAILURE_THRESHOLD:
            self._circuit_open = True
            self._circuit_opened_at = time.time()
            self._recovery_attempted = False
            self._logger.error(
                f"Circuit breaker opened after {self._consecutive_failures} "
                "consecutive failures, will retry after "
                f"{self.RECOVERY_TIMEOUT_S}s"
            )

    def _should_attempt_recovery(self) -> bool:
        if not self._circuit_open:
            return True
        elapsed = time.time() - self._circuit_opened_at
        if elapsed >= self.RECOVERY_TIMEOUT_S:
            if not self._recovery_attempted:
                self._recovery_attempted = True
                self._logger.info("Circuit breaker recovery timeout reached, attempting write")
            return True
        return False

    async def _writer_loop(self) -> None:
        while not self._stop_event.is_set():
            if not self._should_attempt_recovery():
                await asyncio.sleep(1.0)
                continue

            await self._adjust_batch_size_if_needed()
            flush_interval = self._current_flush_interval_ms / 1000.0

            if self._backoff_ms > 0:
                await asyncio.sleep(self._backoff_ms / 1000.0)

            try:
                first = await asyncio.wait_for(self._queue.get(), timeout=0.5)
            except TimeoutError:
                continue

            batch: list[T] = [first]
            deadline = time.time() + flush_interval

            async with self._lock:
                batch_size = self._current_batch_size

            # Accumulate up to batch_size or the flush deadline. Await each
            # item instead of spinning on get_nowait: a busy loop here blocks
            # the event loop for up to flush_interval per batch, starving
            # every in-flight request (~1s added latency observed under load).
            while len(batch) < batch_size:
                remaining = deadline - time.time()
                if remaining <= 0:
                    break
                try:
                    item = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                except TimeoutError:
                    break
                batch.append(item)

            try:
                await self._write_batch(batch)
                self._record_success()
            except Exception as e:
                self._record_failure(e)
                self._on_write_failure(batch, e)

        # Shutdown: best-effort drain of items still queued so buffered records
        # (notably audit logs) are not lost when the process exits.
        await self._drain_remaining()

    async def _drain_remaining(self) -> None:
        """Flush queued items remaining after the writer loop exits (shutdown).

        Each drain batch is written in its own transaction so one failure does
        not lose the whole queue. Failures are logged but not re-enqueued — the
        process is shutting down and re-enqueueing could hang.
        """
        batch: list[T] = []
        while True:
            try:
                batch.append(self._queue.get_nowait())
            except asyncio.QueueEmpty:
                break
            if len(batch) >= self.MAX_BATCH_SIZE:
                await self._flush_drain_batch(batch)
                batch = []
        if batch:
            await self._flush_drain_batch(batch)

    async def _flush_drain_batch(self, batch: list[T]) -> None:
        if not batch:
            return
        try:
            await self._write_batch(batch)
        except Exception as e:
            self._logger.warning(f"Shutdown drain write failed: {e}")

    async def _adjust_batch_size_if_needed(self) -> None:
        self._batches_since_load_check += 1
        if self._batches_since_load_check < self.LOAD_CHECK_INTERVAL:
            return

        self._batches_since_load_check = 0
        queue_size = self._queue.qsize()

        async with self._lock:
            old_batch_size = self._current_batch_size
            old_flush_interval = self._current_flush_interval_ms

            if queue_size > self.HIGH_LOAD_THRESHOLD:
                self._current_batch_size = min(
                    int(self._current_batch_size * 1.5), self.MAX_BATCH_SIZE
                )
                self._current_flush_interval_ms = min(
                    int(self._current_flush_interval_ms * 1.2), self.MAX_FLUSH_INTERVAL_MS
                )
            elif (
                queue_size < self.LOW_LOAD_THRESHOLD
                and self._current_batch_size > self.MIN_BATCH_SIZE
            ):
                self._current_batch_size = max(
                    int(self._current_batch_size * 0.8), self.MIN_BATCH_SIZE
                )
                self._current_flush_interval_ms = max(
                    int(self._current_flush_interval_ms * 0.9), self.MIN_FLUSH_INTERVAL_MS
                )

            if (
                self._current_batch_size != old_batch_size
                or self._current_flush_interval_ms != old_flush_interval
            ):
                self._on_batch_size_changed(old_batch_size, old_flush_interval, queue_size)

    def _on_batch_size_changed(  # noqa: B027
        self, old_batch_size: int, old_flush_interval: int, queue_size: int
    ) -> None:
        pass

    def _on_write_failure(self, batch: list[T], error: Exception) -> None:  # noqa: B027
        pass

    @abstractmethod
    async def _write_batch(self, batch: list[T]) -> None: ...

    @abstractmethod
    async def _cleanup_loop(self) -> None: ...

    async def _reclaim_free_space(self) -> None:
        """Reclaim pages freed by a retention sweep (no-op off SQLite).

        A plain ``DELETE`` never returns space to the filesystem: the file keeps
        its size and the freed pages only get reused by later writes. Called
        only when a sweep actually deleted rows, and failures are non-fatal —
        the space is reclaimed by a later sweep or a manual ``VACUUM``.
        """
        try:
            async with get_async_session_context() as session:
                await reclaim_sqlite_space(session)
        except Exception as e:
            self._logger.warning("Failed to reclaim freed database space", extra={"error": str(e)})


class _BackgroundLogWriter(_BackgroundBatchWriter["RequestLogCreate"]):
    """Background writer for request logs."""

    def _get_batch_settings(self, settings: Settings) -> LogBatchWriterSettings:
        return settings.log_batch

    def __init__(self, config: LoggingConfig, config_manager: Any = None) -> None:
        self._config = config
        self._config_manager = config_manager
        # Guards ``_config_manager``: the startup thread adopts a manager on a
        # writer born lazily from a request path, while the writer's own thread
        # reads it on every batch (``_effective_config``).
        self._config_lock = threading.Lock()
        super().__init__()

    def adopt_config_manager(self, config_manager: Any) -> None:
        """Adopt the startup config manager when born without one.

        Idempotent: never overwrites an already-resolved manager with ``None``,
        and a no-op once a manager has been adopted. Synchronized with
        :meth:`_effective_config` so the read is never seen half-applied.
        """
        with self._config_lock:
            if self._config_manager is None and config_manager is not None:
                self._config_manager = config_manager

    def _effective_config(self) -> LoggingConfig:
        """Resolve the logging config for one write/sweep.

        The startup ``config`` is only a fallback for callers without a config
        manager (tests, lazy/embedded use). With a manager, the UI-managed
        config is re-read on every batch from the manager's cache — refreshed
        on each settings change — so the master body switch, body-size cap and
        retention window apply without a restart. The writers used to hold the
        startup snapshot forever, which silently froze all three.
        """
        with self._config_lock:
            config_manager = self._config_manager
        if config_manager is not None:
            return resolve_logging_config(config_manager)
        return self._config

    def _on_queue_full(self, data: RequestLogCreate) -> None:
        self._logger.warning(
            "log write queue full; dropping log",
            extra={"request_id": data.request_id, "endpoint": data.endpoint},
        )

    def _on_batch_size_changed(
        self, old_batch_size: int, old_flush_interval: int, queue_size: int
    ) -> None:
        self._logger.debug(
            f"Log batch sizing adjusted: batch_size={self._current_batch_size} "
            f"(was {old_batch_size}), flush_interval={self._current_flush_interval_ms}ms "
            f"(was {old_flush_interval}ms), queue_depth={queue_size}"
        )

    async def _write_batch(self, batch: list[RequestLogCreate]) -> None:
        if not batch:
            return

        # Resolve once per batch, not per row: the config governs every row here.
        config = self._effective_config()
        audit_data = [data for data in batch if data.log_type == LogType.AUDIT]
        other_data = [data for data in batch if data.log_type != LogType.AUDIT]

        async with get_writer_session_context() as session:
            repo = LogRepository(session)

            if other_data:
                other_values = [_request_log_values(data, config=config) for data in other_data]
                await repo.create_log_values_bulk(other_values)

            for data in audit_data:
                audit_log = _request_log_from_create(data, config=config)
                await repo.create_audit_log_with_integrity(audit_log)

            await session.commit()

    async def _cleanup_loop(self) -> None:
        await asyncio.sleep(1)
        while not self._stop_event.is_set():
            # One guard around the whole iteration, not just the delete: config
            # resolution sits outside the per-type try, and an exception there
            # used to end the task silently, freezing retention for the rest of
            # the process lifetime.
            try:
                await self._sweep_expired()
            except Exception as e:  # noqa: BLE001 - a failed sweep retries next tick
                self._logger.error("Failed to cleanup old logs", extra={"error": str(e)})
            if not await self._wait_for_next_sweep(24 * 60 * 60):
                return

    async def _sweep_expired(self) -> None:
        """Delete rows past the live window, one log type at a time.

        One type's failure does not stop the others; the outer loop reports it
        and retries on the next tick.
        """
        deleted_any = False
        config = self._effective_config()
        for log_type in (
            LogType.AUDIT,
            LogType.ENDPOINT,
            LogType.MCP,
            LogType.WEB_SEARCH,
            LogType.JUDGE,
        ):
            retention_days = config.get_retention_days(log_type)
            if retention_days <= 0:
                continue
            cutoff = time.time() - (retention_days * 24 * 60 * 60)
            try:
                async with get_async_session_context() as session:
                    repo = LogRepository(session)
                    deleted = await repo.delete_old_logs(
                        older_than_ts=cutoff, log_type=log_type.value
                    )
                    deleted_any = deleted_any or bool(deleted)
            except Exception as e:
                self._logger.error("Failed to cleanup old logs", extra={"error": str(e)})

        if deleted_any:
            await self._reclaim_free_space()


class _BackgroundAuditLogWriter(_BackgroundLogWriter):
    """Dedicated background writer for AUDIT (hash-chain) logs.

    AUDIT logs are compliance-critical and must not be crowded out of a shared
    queue by high-volume ENDPOINT traffic, so they get their own queue and
    writer task. Hash-chain writes are sequential (row lock on
    ``audit_sequence``), so batches are kept small for faster visibility, and
    each batch is its own transaction to isolate integrity failures from
    ENDPOINT logs. Drops (queue full / circuit open) are logged at ERROR level
    because losing an audit record is a compliance concern.
    """

    MIN_BATCH_SIZE = 1
    MAX_BATCH_SIZE = 50

    def _on_queue_full(self, data: RequestLogCreate) -> None:
        self._logger.error(
            "audit log write queue full; dropping audit record",
            extra={"request_id": data.request_id, "endpoint": data.endpoint},
        )

    def _on_circuit_open_drop(self, data: RequestLogCreate) -> None:
        self._logger.error(
            "audit log writer circuit open; dropping audit record",
            extra={"request_id": data.request_id, "endpoint": data.endpoint},
        )

    async def _write_batch(self, batch: list[RequestLogCreate]) -> None:
        if not batch:
            return
        config = self._effective_config()
        async with get_writer_session_context() as session:
            repo = LogRepository(session)
            for data in batch:
                audit_log = _request_log_from_create(data, config=config)
                await repo.create_audit_log_with_integrity(audit_log)
            await session.commit()

    async def _cleanup_loop(self) -> None:
        # Retention cleanup is owned by the main log writer to avoid duplicate
        # deletion sweeps across multiple writers; this writer only writes.
        await self._stop_event.wait()


_background_writer: _BackgroundLogWriter | None = None
_background_audit_writer: _BackgroundAuditLogWriter | None = None


def start_background_log_writer(config: LoggingConfig, config_manager: Any = None) -> None:
    """Start the endpoint/audit log writers (idempotent).

    ``config_manager`` is kept by the writers so each batch resolves the
    current UI-managed :class:`LoggingConfig` (master body switch, body cap,
    retention) instead of the startup snapshot. ``config`` is the fallback used
    when no manager is available.

    A writer created lazily from a request path (``RequestLogService`` passes no
    manager) later adopts the manager from app startup, mirroring
    :func:`start_background_usage_writer`; without that it would stay frozen on
    the snapshot it was born with — the exact failure this parameter fixes.
    """
    global _background_writer, _background_audit_writer
    if _background_writer is None:
        _background_writer = _BackgroundLogWriter(config, config_manager)
        _background_writer.start()
    else:
        _background_writer.adopt_config_manager(config_manager)
    if _background_audit_writer is None:
        _background_audit_writer = _BackgroundAuditLogWriter(config, config_manager)
        _background_audit_writer.start()
    else:
        _background_audit_writer.adopt_config_manager(config_manager)


async def stop_background_log_writer() -> None:
    global _background_writer, _background_audit_writer
    # Stop the audit writer first so it drains compliance-critical records,
    # then the main (ENDPOINT) writer.
    if _background_audit_writer is not None:
        await _background_audit_writer.stop()
        _background_audit_writer = None
    if _background_writer is not None:
        await _background_writer.stop()
        _background_writer = None


def request_log_retention_sweep() -> None:
    """Wake the log writer's retention sweep (used by the reload listener).

    A no-op before the writers start (tests, embedded callers) and after they
    stop, so a settings change outside the server lifespan stays harmless.
    """
    if _background_writer is not None:
        _background_writer.request_retention_sweep()


@dataclass(frozen=True)
class RequestLogCreate:
    """Input data for creating a request log entry."""

    request_id: str
    timestamp: float
    endpoint: str
    method: str
    #: The trace id the tracing backends were handed for this request. It is
    #: what joins a stored row to an exported trace, so it is a first-class
    #: field of the row rather than a ``log_metadata`` entry.
    trace_id: str | None = None
    status_code: int | None = None
    response_time_ms: int | None = None
    user_identity: str | None = None
    model: str | None = None
    provider: str | None = None
    log_type: LogType = field(default=LogType.ENDPOINT)
    request_headers: dict[str, Any] = field(default_factory=dict)
    request_body: Any = field(default_factory=dict)
    response_headers: dict[str, Any] = field(default_factory=dict)
    response_body: Any = field(default_factory=dict)
    error_message: str | None = None
    error_stack_trace: str | None = None
    user_id: int | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cache_creation_input_tokens: int | None = None
    cache_read_input_tokens: int | None = None
    cached_prompt_tokens: int | None = None
    audio_input_tokens: int | None = None
    audio_output_tokens: int | None = None
    cost_usd: float | None = None
    cache_savings_usd: float | None = None
    fallback_count: int | None = None
    log_metadata: dict[str, Any] = field(default_factory=dict)
    api_key_name: str | None = None
    ttft_ms: int | None = None

    client_ip: str | None = None
    user_agent: str | None = None
    session_id: str | None = None
    auth_method: str | None = None

    server_hostname: str | None = None
    service_name: str | None = None
    service_version: str | None = None

    event_type: str | None = None
    action_category: str | None = None
    resource_type: str | None = None
    resource_id: str | None = None
    outcome: str | None = None

    sequence_number: int | None = None
    content_hash: str | None = None
    previous_hash: str | None = None


def _json_safe(value: Any) -> Any:
    """Recursively convert values that JSON serializers cannot handle.

    Binary payloads (multipart uploads for image edit / audio transcription
    endpoints, raw file bytes in tool results) must never reach the JSON
    columns of ``request_logs`` — asyncpg raises
    ``TypeError: Object of type bytes is not JSON serializable`` and the
    whole batch write fails, eventually tripping the writer's circuit
    breaker. Binary values are replaced with a small placeholder that keeps
    the byte count for forensics without bloating the log row.

    Containers that need no substitution are returned as the *same object*
    (no defensive copy): this runs on every log row and most payloads are
    plain JSON scalars/nested dicts with no bytes, so avoiding the recursion
    and the copies is a measurable hot-path saving. Callers must therefore
    treat the result as read-only when they also hold the input.
    """
    if isinstance(value, (bytes, bytearray)):
        return {"$binary": True, "size": len(value)}
    if isinstance(value, dict):
        result: dict[Any, Any] | None = None
        for key, item in value.items():
            if isinstance(item, (bytes, bytearray)):
                if result is None:
                    result = dict(value)
                result[key] = {"$binary": True, "size": len(item)}
            elif isinstance(item, (dict, list, tuple)):
                safe = _json_safe(item)
                if safe is not item:
                    if result is None:
                        result = dict(value)
                    result[key] = safe
        return value if result is None else result
    if isinstance(value, (list, tuple)):
        converted: list[Any] = []
        changed = False
        for item in value:
            if isinstance(item, (bytes, bytearray)):
                converted.append({"$binary": True, "size": len(item)})
                changed = True
            elif isinstance(item, (dict, list, tuple)):
                safe = _json_safe(item)
                converted.append(safe)
                if safe is not item:
                    changed = True
            else:
                converted.append(item)
        # Lists that needed no substitution are reused; tuples always become
        # lists (JSON array semantics), so a plain list is only reused when
        # the input already was one.
        if not changed and isinstance(value, list):
            return value
        return converted
    return value


def _request_log_from_create(
    data: RequestLogCreate, *, config: LoggingConfig | None = None
) -> RequestLog:
    """Build a RequestLog ORM instance from a RequestLogCreate DTO.

    Kept for the audit path, whose integrity helper needs an instance. Bulk
    writers call :func:`_request_log_values` and skip the ORM constructor.
    """
    return RequestLog(**_request_log_values(data, config=config))


def _request_log_values(
    data: RequestLogCreate, *, config: LoggingConfig | None = None
) -> dict[str, Any]:
    """Apply the log-store policies and return one row's INSERT values.

    ``config`` is the log store's ``LoggingConfig``. Two policies are enforced
    here, at the single choke point every writer (endpoint, audit, MCP, web
    search, realtime, middleware) builds its row through:

    - ``max_logged_body_bytes`` caps bodies — bodies over it are stored as
      ``{"_truncated": true, "size": N}``.
    - ``log_input_output`` (the master switch) replaces bodies and
      content-bearing metadata with an explained marker. A writer cannot opt
      out by forgetting to check the setting, and a writer added later is
      covered automatically.

    The audit content hash is computed downstream from the ORM object
    (``create_audit_log_with_integrity``), so it always covers the payload the
    row actually stores. A ``config`` of ``None`` means "no policy" (tests and
    direct calls), matching the historical treatment of the byte cap.
    """
    max_body_bytes = config.max_logged_body_bytes if config is not None else 0
    request_headers = _json_safe(data.request_headers)
    response_headers = _json_safe(data.response_headers)
    if config is not None and not config.log_input_output:
        # Body logging is off. Keep the row (metadata, tokens, cost, routing,
        # headers and audit fields are unaffected) and replace every content
        # payload with a marker the Logs UI explains.
        #
        # ``error_message`` / ``error_stack_trace`` are deliberately kept: they
        # are the diagnostic reason (rate limit vs budget vs upstream failure)
        # and the rejection rows depend on that text, while the content-bearing
        # upstream error payload lives in ``log_metadata["error_details"]``,
        # which ``scrub_log_metadata`` replaces above. For the same reason the
        # per-attempt ``error_message`` in ``fallback_attempts`` /
        # ``retry_attempts`` survives — it is the only record of why an earlier
        # provider failed when a later one served the request.
        request_body = dict(BODIES_DISABLED_MARKER)
        response_body = dict(BODIES_DISABLED_MARKER)
        log_metadata = _json_safe(scrub_log_metadata(data.log_metadata))
    else:
        request_body = cap_payload(_json_safe(data.request_body), max_bytes=max_body_bytes)
        response_body = cap_payload(_json_safe(data.response_body), max_bytes=max_body_bytes)
        log_metadata = _json_safe(data.log_metadata)

    return {
        "user_id": data.user_id,
        "request_id": data.request_id,
        "trace_id": data.trace_id,
        "timestamp": data.timestamp,
        "endpoint": data.endpoint,
        "log_type": data.log_type.value,
        "method": data.method,
        "status_code": data.status_code,
        "response_time_ms": data.response_time_ms,
        "user_identity": data.user_identity,
        "model": data.model,
        "provider": data.provider,
        "request_headers": request_headers,
        "request_body": request_body,
        "response_headers": response_headers,
        "response_body": response_body,
        "error_message": data.error_message,
        "error_stack_trace": data.error_stack_trace,
        "prompt_tokens": data.prompt_tokens,
        "completion_tokens": data.completion_tokens,
        "total_tokens": data.total_tokens,
        "cache_creation_input_tokens": data.cache_creation_input_tokens,
        "cache_read_input_tokens": data.cache_read_input_tokens,
        "cached_prompt_tokens": data.cached_prompt_tokens,
        "audio_input_tokens": data.audio_input_tokens,
        "audio_output_tokens": data.audio_output_tokens,
        "cost_usd": data.cost_usd,
        "cache_savings_usd": data.cache_savings_usd,
        "fallback_count": data.fallback_count,
        "log_metadata": log_metadata,
        "api_key_name": data.api_key_name,
        "ttft_ms": data.ttft_ms,
        "client_ip": data.client_ip,
        "user_agent": data.user_agent,
        "session_id": data.session_id,
        "auth_method": data.auth_method,
        "server_hostname": data.server_hostname,
        "service_name": data.service_name,
        "service_version": data.service_version,
        "event_type": data.event_type,
        "action_category": data.action_category,
        "resource_type": data.resource_type,
        "resource_id": data.resource_id,
        "outcome": data.outcome,
        "sequence_number": data.sequence_number,
        "content_hash": data.content_hash,
        "previous_hash": data.previous_hash,
    }


class RequestLogService:
    """Service for creating and querying request logs."""

    def __init__(self, config: LoggingConfig):
        self._config = config

    async def create_log(self, data: RequestLogCreate) -> None:
        """Create a new log entry. Safe to call from request paths.

        Note: AUDIT log entries MUST go through the background writer
        (``create_log_background``) so that the hash chain integrity is
        applied. If called directly with ``log_type=AUDIT``, this method
        delegates to the background writer automatically.
        """
        # AUDIT logs must go through the background writer for hash chain integrity
        if data.log_type == LogType.AUDIT:
            self.create_log_background(data)
            return

        async with get_async_session_context() as session:
            repo = LogRepository(session)
            log = _request_log_from_create(data, config=self._config)
            try:
                await repo.create_log(log)
            except IntegrityError:
                return

    def create_log_background(self, data: RequestLogCreate) -> None:
        """Create a log entry using a background queue. MUST NOT block."""

        # AUDIT logs go to a dedicated writer/queue so high-volume ENDPOINT
        # traffic cannot crowd out compliance-critical audit records, and so
        # each audit batch is its own hash-chain transaction.
        start_background_log_writer(self._config)
        writer = _background_audit_writer if data.log_type == LogType.AUDIT else _background_writer
        if writer is None:
            return
        writer.enqueue(data)

    async def delete_old_logs(
        self, *, older_than_ts: float, log_type: str | None = None, user_id: int | None = None
    ) -> int:

        async with get_async_session_context() as session:
            repo = LogRepository(session)
            return await repo.delete_old_logs(
                older_than_ts=older_than_ts, log_type=log_type, user_id=user_id
            )


def format_exception_stacktrace(exc: Exception) -> str:

    return "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))


@dataclass(frozen=True)
class UsageRecordCreate:
    """Input data for creating a usage record."""

    timestamp: float
    request_id: str | None = None
    model: str | None = None
    provider: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cost_usd: float | None = None
    cache_creation_input_tokens: int | None = None
    cache_read_input_tokens: int | None = None
    cached_prompt_tokens: int | None = None
    cache_savings_usd: float | None = None
    audio_input_tokens: int | None = None
    audio_output_tokens: int | None = None
    response_time_ms: int | None = None
    status_code: int | None = None
    user_identity: str | None = None
    api_key_name: str | None = None
    is_streaming: bool = False
    ttft_ms: int | None = None
    log_type: str | None = None
    user_id: int | None = None

    @classmethod
    def from_request_log(cls, log: RequestLogCreate) -> UsageRecordCreate:
        """Derive the usage record from a request log.

        The request log is the source of truth for the token/cost facts; the
        usage record mirrors the subset the budget/spend aggregations read.
        Deriving it here keeps both records in lockstep on the shared fields.
        """
        return cls(
            timestamp=log.timestamp,
            request_id=log.request_id,
            model=log.model,
            provider=log.provider,
            prompt_tokens=log.prompt_tokens,
            completion_tokens=log.completion_tokens,
            total_tokens=log.total_tokens,
            cost_usd=log.cost_usd,
            cache_creation_input_tokens=log.cache_creation_input_tokens,
            cache_read_input_tokens=log.cache_read_input_tokens,
            cached_prompt_tokens=log.cached_prompt_tokens,
            cache_savings_usd=log.cache_savings_usd,
            audio_input_tokens=log.audio_input_tokens,
            audio_output_tokens=log.audio_output_tokens,
            status_code=log.status_code,
            user_identity=log.user_identity,
            api_key_name=log.api_key_name,
            user_id=log.user_id,
            log_type=log.log_type.value,
        )


class _BackgroundUsageWriter(_BackgroundBatchWriter["UsageRecordCreate"]):
    """Background writer for usage records."""

    MIN_BATCH_SIZE = 200
    MAX_BATCH_SIZE = 2000

    def _get_batch_settings(self, settings: Settings) -> UsageBatchWriterSettings:
        return settings.usage_batch

    def __init__(self, retention_days: int, config_manager: Any = None) -> None:
        self._retention_days = retention_days
        self._config_manager = config_manager
        super().__init__()

    def _effective_retention_days(self) -> int:
        """Resolve the retention window for one sweep.

        The startup ``retention_days`` is only a fallback for when no config
        manager is available (lazy/embedded callers). With a manager, the
        UI-managed logging config — re-read from the manager's cache, which is
        refreshed on every settings change — governs the window.
        """
        if self._config_manager is not None:
            return resolve_logging_config(self._config_manager).retention_days
        return self._retention_days

    def _on_queue_full(self, data: UsageRecordCreate) -> None:
        self._logger.warning(
            "usage write queue full; dropping record",
            extra={"request_id": data.request_id, "model": data.model},
        )

    async def _write_batch(self, batch: list[UsageRecordCreate]) -> None:
        if not batch:
            return

        values = [
            {
                "timestamp": data.timestamp,
                "request_id": data.request_id,
                "model": data.model,
                "provider": data.provider,
                "prompt_tokens": data.prompt_tokens,
                "completion_tokens": data.completion_tokens,
                "total_tokens": data.total_tokens,
                "cost_usd": data.cost_usd,
                "cache_creation_input_tokens": data.cache_creation_input_tokens,
                "cache_read_input_tokens": data.cache_read_input_tokens,
                "cached_prompt_tokens": data.cached_prompt_tokens,
                "cache_savings_usd": data.cache_savings_usd,
                "audio_input_tokens": data.audio_input_tokens,
                "audio_output_tokens": data.audio_output_tokens,
                "response_time_ms": data.response_time_ms,
                "status_code": data.status_code,
                "user_id": data.user_id,
                "user_identity": data.user_identity,
                "api_key_name": data.api_key_name,
                "is_streaming": data.is_streaming,
                "ttft_ms": data.ttft_ms,
                "log_type": data.log_type,
            }
            for data in batch
        ]

        async with get_writer_session_context() as session:
            repo = UsageRepository(session)
            await repo.create_usage_bulk(values)

    async def _cleanup_loop(self) -> None:
        await asyncio.sleep(1)
        while not self._stop_event.is_set():
            try:
                retention_days = self._effective_retention_days()
                deleted = 0
                if retention_days > 0:
                    cutoff = time.time() - (retention_days * 24 * 60 * 60)
                    async with get_async_session_context() as session:
                        repo = UsageRepository(session)
                        deleted = await repo.delete_old_usage(older_than_ts=cutoff)
                if deleted:
                    await self._reclaim_free_space()
            except Exception as e:
                self._logger.error("Failed to cleanup old usage", extra={"error": str(e)})

            if not await self._wait_for_next_sweep(24 * 60 * 60):
                return


_background_usage_writer: _BackgroundUsageWriter | None = None


def start_background_usage_writer(retention_days: int, config_manager: Any = None) -> None:
    """Start the usage writer, which prunes usage records past the retention window.

    Fixed at startup: the fallback ``retention_days`` (used only when no config
    manager is available, e.g. lazy/embedded callers) and the config manager
    itself. The effective window is re-resolved from the manager on every sweep,
    so UI-managed changes to the logging retention apply to usage records without
    a restart. ``0`` still keeps rows indefinitely.
    """
    global _background_usage_writer
    if _background_usage_writer is None:
        _background_usage_writer = _BackgroundUsageWriter(
            retention_days=retention_days, config_manager=config_manager
        )
    elif _background_usage_writer._config_manager is None and config_manager is not None:
        # The writer was lazily created without a manager; adopt the one from
        # app startup. Never overwrite an already-resolved manager with None.
        _background_usage_writer._config_manager = config_manager
    _background_usage_writer.start()


async def stop_background_usage_writer() -> None:
    global _background_usage_writer
    if _background_usage_writer is None:
        return
    await _background_usage_writer.stop()
    _background_usage_writer = None


def request_usage_retention_sweep() -> None:
    """Wake the usage writer's retention sweep (used by the reload listener)."""
    if _background_usage_writer is not None:
        _background_usage_writer.request_retention_sweep()


class UsageService:
    """Service for recording usage statistics.

    Unlike RequestLogService, this service always records usage data
    regardless of whether logging is enabled or not. Retention is owned by the
    background writer, which app startup configures from the logging config.
    """

    def create_usage_background(self, data: UsageRecordCreate) -> None:
        """Create a usage record using a background queue. MUST NOT block."""
        writer = _background_usage_writer
        if writer is None:
            # Lazily created outside app startup (tests, embedded callers).
            start_background_usage_writer(DEFAULT_RETENTION_DAYS)
            writer = _background_usage_writer
        if writer is None:
            return
        writer.enqueue(data)
