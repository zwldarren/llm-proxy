from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from llm_proxy.protocols.serializer_base import ProtocolSerializer

import orjson
from fastapi import Response

from llm_proxy.core.adapter import BaseAdapter
from llm_proxy.core.processing.base import RequestContext


class StreamingResponseMarker:
    """Returned by a strategy whose request has ``stream=True``.

    UnifiedProcessor handles it before ``format_response`` is reached.
    """

    def __init__(self, request: Any, adapter: BaseAdapter):
        self.request = request
        self.adapter = adapter


class ProcessingStrategy:
    """Subclasses set ``request_type`` / ``trace_name`` and override ``execute``."""

    async def execute(
        self, unified_request: Any, adapter: BaseAdapter, context: RequestContext
    ) -> Any:
        raise NotImplementedError

    async def format_response(
        self, response: Any, serializer: ProtocolSerializer, protocol_name: str
    ) -> Response:
        # Native passthrough: the adapter stashed the raw upstream body on the
        # response, so emit it verbatim instead of re-serializing parsed blocks.
        raw_body = getattr(response, "provider_info", {}).get("_raw_response_body")
        if raw_body is not None:
            return Response(content=orjson.dumps(raw_body), media_type="application/json")
        response_dict = serializer.format_response(response)
        return Response(content=orjson.dumps(response_dict), media_type="application/json")
