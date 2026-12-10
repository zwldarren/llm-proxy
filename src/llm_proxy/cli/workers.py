"""Uvicorn worker-count resolution for the server entry point.

One worker is the safe default (rate-limit windows, lockout and circuit-breaker
state are per-process); with a shared PostgreSQL store the count is derived from
the CPU budget for multi-worker throughput.

Precedence: ``--reload`` > explicit ``--workers`` > ``UVICORN_WORKERS`` > auto.
"""

import math
import os
from pathlib import Path

from llm_proxy.database.db_config import is_sqlite

#: Ceiling for auto-detected workers. Each worker allocates its own database
#: pool (default: pool + overflow = 6 connections), so 16 stays under
#: PostgreSQL's default ``max_connections=100``.
MAX_AUTO_WORKERS = 16

#: cgroup v2 CPU quota file (``"<quota> <period>"`` or ``"max <period>"``).
_CGROUP_CPU_MAX = Path("/sys/fs/cgroup/cpu.max")


def detect_cpu_budget() -> int:
    """Number of CPUs this process may actually use.

    The cgroup v2 quota wins over ``os.cpu_count()``, then CPU affinity, then the
    host count.
    """
    quota = _cgroup_cpu_quota()
    if quota is not None:
        return quota
    process_cpu_count = getattr(os, "process_cpu_count", None)
    if process_cpu_count is not None:
        count = process_cpu_count()
        if count:
            return count
    return os.cpu_count() or 1


def _cgroup_cpu_quota() -> int | None:
    """CPU count from the cgroup v2 quota, or ``None`` when unlimited.

    ``cpu.max`` holds ``"<quota> <period>"``; partial CPUs round up.
    """
    try:
        fields = _CGROUP_CPU_MAX.read_text().split()
    except OSError:
        return None
    if len(fields) < 2 or fields[0] == "max":
        return None
    try:
        quota, period = int(fields[0]), int(fields[1])
    except ValueError:
        return None
    if quota <= 0 or period <= 0:
        return None
    return max(1, math.ceil(quota / period))


def resolve_workers(requested: int | None, *, reload: bool = False) -> int:
    """Resolve the uvicorn worker count.

    Auto mode is 1 for SQLite, ``min(cpu budget, MAX_AUTO_WORKERS)`` otherwise.
    """
    if reload:
        return 1
    if requested is not None:
        return max(1, requested)

    # Imported lazily: settings and db_config import this package indirectly.
    from llm_proxy.config.settings import get_settings

    configured = get_settings().uvicorn.workers
    if configured is not None:
        return max(1, configured)
    if is_sqlite():
        return 1
    return min(detect_cpu_budget(), MAX_AUTO_WORKERS)


__all__ = ["MAX_AUTO_WORKERS", "detect_cpu_budget", "resolve_workers"]
