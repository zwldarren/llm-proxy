"""``ProtocolEndpoint``: pure configuration for a protocol's HTTP surface."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, cast

from pydantic import BaseModel

from llm_proxy.streaming.transformer import StreamingTransformer


@dataclass
class ProtocolEndpoint:
    """Route mounting, request/response models, streaming and lifecycle hooks.

    ``estimate_input_tokens`` is protocol-owned so the converted streaming tier
    can report a prompt count before the upstream sends one (the Anthropic
    ``message_start.usage`` contract); the pipeline never inspects request
    fields itself.
    """

    name: str
    paths: list[str]
    request_model: type[BaseModel] | None

    streaming_transformer: (
        type[StreamingTransformer] | Callable[[], type[StreamingTransformer]] | None
    ) = None
    response_model: type[BaseModel] | None = None
    parse_http_request: Callable[[Any], Awaitable[Any]] | None = field(default=None, repr=False)
    tags: list[str] = field(default_factory=list)
    description: str = ""
    middleware: list[Callable[[Any, Any], Awaitable[None]]] = field(
        default_factory=list, repr=False
    )
    additional_routes: list[
        tuple[str, type[BaseModel], type[BaseModel] | None, Callable[..., Any]]
    ] = field(default_factory=list, repr=False)
    on_parse_request: Callable[[dict[str, Any]], None] | None = field(default=None, repr=False)
    on_format_done: Callable[[], None] | None = field(default=None, repr=False)
    on_provider_selected: Callable[[Any, str, Any], None] | None = field(default=None, repr=False)
    on_response_store: Callable[[dict[str, Any], Any, dict[str, Any]], dict[str, Any]] | None = (
        field(default=None, repr=False)
    )
    estimate_input_tokens: Callable[[dict[str, Any]], int] | None = field(default=None, repr=False)
    _transformer: type[StreamingTransformer] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.description:
            self.description = f"{self.name.replace('_', ' ').title()} protocol implementation"

    def get_streaming_transformer(self) -> type[StreamingTransformer] | None:
        """Resolve the streaming transformer, calling the factory on first use."""
        if self._transformer is None and self.streaming_transformer is not None:
            if isinstance(self.streaming_transformer, type):
                self._transformer = cast(type[StreamingTransformer], self.streaming_transformer)
            else:
                self._transformer = self.streaming_transformer()
        return self._transformer


__all__ = ["ProtocolEndpoint"]
