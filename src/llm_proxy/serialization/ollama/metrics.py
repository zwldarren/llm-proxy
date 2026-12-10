"""Ollama native duration metrics (nanoseconds) for observability.

The response parser and the streaming converter both surface them in
``provider_info``. They are not billable facts, so they stay out of the usage
intake seam (ADR-0025), which handles the ``ollama`` token counters.
"""

from typing import Any

# Ollama native duration metrics (nanoseconds) preserved for observability.
_OLLAMA_DURATION_KEYS = (
    "total_duration",
    "load_duration",
    "prompt_eval_duration",
    "eval_duration",
)


def extract_ollama_metrics(payload: dict[str, Any]) -> dict[str, Any]:
    """Extract Ollama native duration metrics, empty when none are present."""
    metrics = {
        key: payload.get(key) for key in _OLLAMA_DURATION_KEYS if payload.get(key) is not None
    }
    return metrics
