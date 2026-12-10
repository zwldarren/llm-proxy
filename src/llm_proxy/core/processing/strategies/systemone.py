from typing import Any

from llm_proxy.core.adapter import BaseAdapter
from llm_proxy.core.processing.base import RequestContext
from llm_proxy.core.processing.strategies.base import ProcessingStrategy
from llm_proxy.core.request_type import RequestType


class SystemOneStrategy(ProcessingStrategy):
    """Strategy for System One (TypeSafe Jev) evaluation requests.

    Synchronous and non-streaming, so there is no streaming marker branch.
    """

    request_type = RequestType.SYSTEMONE
    trace_name = "llm-proxy-systemone-request"

    async def execute(
        self, unified_request: Any, adapter: BaseAdapter, context: RequestContext
    ) -> Any:
        return await adapter.systemone(unified_request)


__all__ = ["SystemOneStrategy"]
