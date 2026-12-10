"""Client-facing ``ProtocolSerializer`` base class.

Converts between a wire protocol and InternalRequest/InternalResponse. The
upstream-facing counterpart is ``ProviderSerializer`` in
``llm_proxy.serialization.providers.base``.
"""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from llm_proxy.models import InternalResponse

if TYPE_CHECKING:
    from llm_proxy.serialization.format_context import FormatContext


class ProtocolSerializer(ABC):
    """Convert between one wire protocol and the Internal* models."""

    @property
    @abstractmethod
    def protocol_name(self) -> str: ...

    @abstractmethod
    def parse_request(self, data: dict[str, Any]) -> Any:
        """Parse a protocol-format request; raises ``ValidationError`` when fields are invalid."""
        ...

    @abstractmethod
    def format_response(
        self, response: InternalResponse, context: FormatContext | None = None
    ) -> dict[str, Any]:
        """Format InternalResponse into protocol wire format.

        ``context`` carries the request fields the response shape depends on.
        """
        ...

    @staticmethod
    def _known_request_fields() -> set[str]:
        """Field names handled explicitly; the rest land in ``InternalRequest.extra``."""
        return set()


__all__ = ["ProtocolSerializer"]
