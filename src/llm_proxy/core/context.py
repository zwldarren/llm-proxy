"""Request-scoped context variables for accessing dependencies.

A ContextVar only carries a value from one asyncio task to the tasks it *spawns*.
A value written inside the pipeline task (which ``keepalive.await_with_*`` wraps
in ``ensure_future``) is invisible to the response task that streams the body
back, and vice versa (see ``_RequestState`` in the Langfuse handler for the bug
this already caused). Anything that must cross that boundary travels by explicit
call argument, which is why identity lives on :class:`RequestUserContext`.
"""

from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from llm_proxy.config.manager import DatabaseConfigManager


_config_manager_var: ContextVar[DatabaseConfigManager | None] = ContextVar(
    "config_manager", default=None
)


def set_config_manager(config_manager: DatabaseConfigManager) -> None:
    _config_manager_var.set(config_manager)


def get_config_manager() -> DatabaseConfigManager | None:
    return _config_manager_var.get()


@dataclass
class RequestUserContext:
    """User identity for the current request, carried by argument (see module note)."""

    user_id: int | None = None
    user_identity: str | None = None
    api_key_name: str | None = None
    auth_method: str | None = None

    @classmethod
    def from_event_context(cls, event_context: Any) -> RequestUserContext:
        """Build the bundle from an ``EventContext`` rather than a ContextVar.

        Reading the event object keeps the bundle correct across the streaming
        lifecycle's task boundary (see the module note above).
        """
        return cls(
            user_id=getattr(event_context, "auth_user_id", None),
            user_identity=getattr(event_context, "user_id", None),
            api_key_name=getattr(event_context, "api_key_name", None),
            auth_method=getattr(event_context, "auth_method", None),
        )


def reset_context() -> None:
    """Reset all context variables so the next request starts clean."""
    _config_manager_var.set(None)


__all__ = [
    "RequestUserContext",
    "get_config_manager",
    "reset_context",
    "set_config_manager",
]
