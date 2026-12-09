"""CodeExecution step conversion for the Gemini Interactions API (shared).

Converts Interactions ``code_execution_call`` and ``code_execution_result``
steps into display text, mirroring ``serialization/gemini/code_execution.py``.
Used by both the non-streaming response parser and the streaming converter so
the two paths stay consistent.
"""

from typing import Any

import orjson


def format_code_execution_call(arguments: Any) -> str | None:
    """Format a ``code_execution_call`` arguments payload as a fenced block."""
    if not isinstance(arguments, dict):
        return None
    code = arguments.get("code") or ""
    if not code:
        return None
    lang = str(arguments.get("language") or "python").lower()
    if lang in ("language_unspecified", ""):
        lang = "python"
    return f"```{lang}\n{code}\n```"


def format_code_execution_result(result: Any, *, is_error: bool = False) -> str | None:
    """Format a ``code_execution_result`` payload as display text."""
    if result is None:
        return None
    if isinstance(result, str):
        text = result
    elif isinstance(result, list):
        # ``code_execution_result.result`` is a Content array in the current
        # schema; keep its text items and fall back to the JSON body.
        texts = [
            item.get("text", "")
            for item in result
            if isinstance(item, dict) and item.get("type") == "text" and item.get("text")
        ]
        text = "\n".join(texts) if texts else orjson.dumps(result).decode()
    elif isinstance(result, dict):
        text = str(result.get("output") or result.get("text") or "")
        outcome = str(result.get("outcome") or "")
        if outcome and outcome not in ("OUTCOME_UNSPECIFIED", "OUTCOME_OK"):
            text = f"[{outcome}] {text}".rstrip()
        if not text and not outcome:
            text = orjson.dumps(result).decode()
    else:
        text = str(result)

    if not text:
        return None
    if is_error and not text.startswith("["):
        return f"[error] {text}"
    return text
