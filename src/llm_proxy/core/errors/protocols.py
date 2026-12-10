"""Error protocol types and the formatting interface the api layer implements.

Living in core breaks the reverse dependency where ``core/errors/handler.py`` and
``protocols/base.py`` imported from ``api/error_responses.py``.
"""

from abc import ABC, abstractmethod
from typing import Any, Literal

ErrorProtocol = Literal["openai", "anthropic"]


def protocol_for_name(protocol_name: str | None) -> ErrorProtocol:
    """Map a protocol endpoint name to an ``ErrorProtocol``.

    Only Anthropic Messages formats errors in the Anthropic shape; OpenResponses
    errors use the OpenAI envelope, so everything else maps to ``openai``.
    """
    return "anthropic" if protocol_name == "anthropic" else "openai"


class ErrorFormatter(ABC):
    """Formatting interface for errors; the api layer provides ``ErrorResponseBuilder``."""

    @abstractmethod
    def from_provider_error(
        self,
        error: Any,
        protocol: ErrorProtocol = "openai",
    ) -> dict[str, Any]: ...
