from typing import Any

import orjson

from llm_proxy.observability.logger import get_logger
from llm_proxy.streaming.sse_parse import parse_sse_data_line

logger = get_logger(__name__)


def has_meaningful_value(value: Any) -> bool:
    """Whether a parsed chunk field carries anything beyond an empty carrier."""
    if value is None:
        return False
    if isinstance(value, str):
        return value != ""
    if isinstance(value, list | dict | tuple | set):
        return bool(value)
    return True


class OpenAIStreamChunkParser:
    """Parse OpenAI-compatible SSE chunks and judge the output they carry."""

    def parse_chunk(self, chunk: str | dict[str, Any]) -> dict[str, Any] | None:
        """Parse a raw stream chunk into a dict, or return None if not parseable."""
        if isinstance(chunk, dict):
            return chunk
        data = parse_sse_data_line(chunk)
        if not data or data == "[DONE]":
            return None

        try:
            parsed = orjson.loads(data)
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            logger.debug("Failed to parse SSE chunk data", exc_info=True)
            return None

    def chunk_has_meaningful_content(self, parsed: dict[str, Any]) -> bool:
        """Whether a parsed chunk carries anything beyond metadata."""

        choices = parsed.get("choices")
        if not isinstance(choices, list):
            # Provider JSON is unvalidated here: a malformed ``choices`` (absent,
            # ``null``, not a list) simply carries no content.
            choices = []
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            if has_meaningful_value(choice.get("finish_reason")):
                return True

            delta = choice.get("delta", {})
            if not isinstance(delta, dict):
                delta = {}

            for key, value in delta.items():
                if key == "role":
                    continue
                if has_meaningful_value(value):
                    return True

            if has_meaningful_value(choice.get("logprobs")):
                return True

        metadata_keys = {
            "id",
            "object",
            "created",
            "model",
            "system_fingerprint",
            "service_tier",
            "obfuscation",
            "provider",
            "choices",
        }

        def _has_usage_value(value: Any) -> bool:
            if value is None:
                return False
            if isinstance(value, dict):
                return any(_has_usage_value(v) for v in value.values())
            if isinstance(value, list | tuple | set):
                return any(_has_usage_value(v) for v in value)
            if isinstance(value, str):
                return value != ""
            if isinstance(value, int | float) and not isinstance(value, bool):
                return value != 0
            return bool(value)

        for key, value in parsed.items():
            if key in metadata_keys:
                continue
            if key == "usage":
                if _has_usage_value(value):
                    return True
                continue
            if has_meaningful_value(value):
                return True

        return False

    def choice_has_non_role_output(self, choice: dict[str, Any]) -> bool:
        """Whether a streaming choice has output beyond just a role field."""
        delta = choice.get("delta", {})
        if not isinstance(delta, dict):
            return False

        for key, value in delta.items():
            if key == "role":
                continue
            if value is None:
                continue
            if isinstance(value, str) and value == "":
                continue
            if isinstance(value, list | dict | tuple | set) and not value:
                continue
            return True

        return False
