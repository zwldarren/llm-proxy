"""Unified sampling decision for logging and tracing, made once per request."""

import random
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fastapi import Request

    from llm_proxy.config.types.logging_config import LoggingConfig
    from llm_proxy.observability.types import LogType


@dataclass(frozen=True)
class SamplingDecision:
    """Result of the sampling decision for a request.

    With ``should_capture_raw_stream`` off, the stream lifecycle reassembles the
    non-streaming body instead of buffering raw SSE text.
    """

    should_capture_full_body: bool
    should_capture_raw_stream: bool
    log_type: LogType


def determine_log_type(path: str) -> LogType:
    """Every model/inference endpoint under ``/v1/``, including ``GET /v1/models``,
    is an ENDPOINT request; non-``/v1/`` paths are the admin API and stay
    audit-classified.
    """
    from llm_proxy.observability.types import LogType

    if path.startswith("/v1/"):
        return LogType.ENDPOINT
    return LogType.AUDIT


def should_exclude_from_logging(path: str) -> bool:
    # Paths that should not be logged to avoid feedback loops or noise
    excluded_paths = {
        "/api/logs",
    }

    if path in excluded_paths:
        return True

    return path.startswith("/api/logs/")


def make_sampling_decision(
    config: LoggingConfig,
    request: Request,
    path: str,
    force_full_log_header: str = "x-log-full",
) -> SamplingDecision:
    """The one sampling decision for every handler, made once per request."""
    log_type = determine_log_type(path)

    # The master switch short-circuits every capture decision: with body
    # logging off there is no request or response body worth buffering, so this
    # is also the point where the request stops paying to accumulate one (the
    # store still scrubs defensively before persisting). Request headers are
    # metadata, not content, and are still snapshotted by the pipeline.
    if not config.log_input_output:
        return SamplingDecision(
            should_capture_full_body=False,
            should_capture_raw_stream=False,
            log_type=log_type,
        )

    force_full = request.headers.get(force_full_log_header, "").lower() in ("true", "1", "yes")

    sampling_rate = config.get_sampling_rate(log_type)

    should_capture_full_body = force_full or (random.random() < sampling_rate)

    # Raw SSE capture is opt-in: it duplicates the reassembled body at roughly
    # twice the size. Sampled-out requests never buffer it, and the
    # ``x-log-full`` debugging escape hatch forces it alongside full capture.
    should_capture_raw_stream = should_capture_full_body and (force_full or config.log_raw_stream)

    return SamplingDecision(
        should_capture_full_body=should_capture_full_body,
        should_capture_raw_stream=should_capture_raw_stream,
        log_type=log_type,
    )
