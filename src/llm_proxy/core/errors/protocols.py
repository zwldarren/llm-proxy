"""Error protocol types and the formatting interface the api layer implements.

Living in core breaks the reverse dependency where ``core/errors/handler.py`` and
``protocols/base.py`` imported from ``api/error_responses.py``.
"""

from abc import ABC, abstractmethod
from typing import Any, Literal

ErrorProtocol = Literal["openai", "anthropic", "cohere", "typesafe", "openrouter_systemone"]


def protocol_for_name(protocol_name: str | None, provider_type: str | None = None) -> ErrorProtocol:
    """Map a protocol endpoint (and, where it matters, provider type) to an envelope."""
    if protocol_name == "anthropic":
        return "anthropic"
    if protocol_name == "rerank":
        return "cohere"
    if protocol_name == "systemone":
        if provider_type == "openrouter":
            return "openrouter_systemone"
        return "typesafe"
    return "openai"


class ErrorFormatter(ABC):
    """Formatting interface for errors; the api layer provides ``ErrorResponseBuilder``."""

    @abstractmethod
    def from_provider_error(
        self,
        error: Any,
        protocol: ErrorProtocol = "openai",
    ) -> dict[str, Any]: ...
