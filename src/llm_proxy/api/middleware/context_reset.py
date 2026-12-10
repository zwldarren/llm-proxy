from contextlib import suppress

from starlette.types import ASGIApp, Receive, Scope, Send

from llm_proxy.core.context import reset_context


class ContextResetMiddleware:
    """Clear the request-scoped context variables once the response is produced.

    They are task-local, but a task reused across requests (a test client, a keep-alive
    connection) could otherwise observe a stale context, so the reset is unconditional
    and happens even when the request raised.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await self.app(scope, receive, send)
        finally:
            with suppress(Exception):
                reset_context()
