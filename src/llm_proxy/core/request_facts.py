"""The typed record of what the proxy learns about one in-flight request.

One slot in ``request.state`` holds a :class:`RequestFacts`; readers call
:func:`facts_for` (or :func:`facts_from_scope` under a pure-ASGI middleware)
and never probe ``request.state`` by name (ADR-0022).

Ownership is per group. ``request_id`` is minted by the first toucher, for
HTTP the logging middleware outside every auth gate, so a rejected request
still has an id for its rejection row; the auth gates write ``identity`` and
the allowlists; the pipeline writes ``model``/``provider``/``session_id``/
``parsed_request_body``; the audit middleware writes the captured bodies;
``client_disconnected`` and ``audit_log_written`` are latches with exactly one
writer each.
"""

from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

#: The one ``request.state`` slot this module owns.
_FACTS_ATTR = "request_facts"


@dataclass
class RequestIdentity:
    """Authenticated identity, set once by an auth gate.

    Reached through :func:`get_request_identity`, the identity part of the
    request's :class:`RequestFacts`.
    """

    user: str | None = None
    api_key_name: str | None = None
    auth_method: str | None = None
    user_id: int | None = None
    console_session_id: str | None = None

    @property
    def is_authenticated(self) -> bool:
        return self.user is not None or self.api_key_name is not None

    @property
    def display_name(self) -> str | None:
        return self.user or self.api_key_name


def mint_request_id(prefix: str = "") -> str:
    """Mint the opaque id that correlates one request's log rows.

    The format is owned here; ``prefix`` distinguishes a websocket connection's
    id from a request's.
    """
    return f"{prefix}{uuid4().hex}"


#: Prefix for a websocket's ids: the connection's, and every turn's it mints
#: through :meth:`RequestFacts.begin_new_turn`.
MINT_PREFIX_WS = "ws_"


@dataclass
class RequestFacts:
    """What the proxy has learned about one in-flight request.

    Absence is a typed default (``None``/``False``/``{}``) rather than a missing
    attribute; the module docstring names the writer of each field.
    """

    request_id: str = field(default_factory=mint_request_id)
    identity: RequestIdentity = field(default_factory=RequestIdentity)
    #: The API key's model allowlist (``None`` = unrestricted, ``[]`` = deny-all).
    allowed_models: list[str] | None = None
    #: The API key's MCP-server allowlist (``None`` = unrestricted); the mounted
    #: MCP app reads it off the shared scope's facts.
    allowed_mcp_servers: list[str] | None = None
    #: The user-facing model until provider selection replaces it with the model
    #: being served: the value error rows and logs report.
    model: str | None = None
    provider: str | None = None
    #: Registered adapter type of the selected provider (e.g. ``openrouter``);
    #: selects provider-specific error envelopes after selection.
    provider_type: str | None = None
    session_id: str | None = None
    #: The protocol handler's parsed request body, for early-failure logging.
    parsed_request_body: Any = None
    client_disconnected: bool = False
    audit_log_written: bool = False
    request_headers: dict[str, Any] = field(default_factory=dict)
    request_body: Any = None
    response_headers: dict[str, Any] = field(default_factory=dict)
    response_body: Any = None

    def begin_new_turn(self, prefix: str = "") -> None:
        """Make this record stand for a new request on a multiplexed connection.

        Each WebSocket turn is a distinct billable request: it gets its own
        correlation id and audit latch, so a rejection in one turn cannot
        suppress the next turn's row. Identity, allowlists and headers are
        connection-scoped and stay. This is the one sanctioned re-mint.
        """
        self.request_id = mint_request_id(prefix)
        self.audit_log_written = False


def facts_from_scope(scope: Any) -> RequestFacts:
    """Return the record for a raw ASGI scope, creating it on first use.

    Pure-ASGI middlewares hold a scope, not a ``Request``; ``scope["state"]`` is
    the dict ``request.state`` reads.
    """
    state = scope.setdefault("state", {})
    facts = state.get(_FACTS_ATTR) if hasattr(state, "get") else None
    if not isinstance(facts, RequestFacts):
        facts = RequestFacts()
        state[_FACTS_ATTR] = facts
    return facts


def facts_for(request: Any) -> RequestFacts:
    """Return the record for a request, creating it on first use.

    Works on a ``Request``, a websocket-derived fake request, or a test double
    whose ``state`` accepts attribute writes.
    """
    state = request.state
    facts = getattr(state, _FACTS_ATTR, None)
    if not isinstance(facts, RequestFacts):
        facts = RequestFacts()
        setattr(state, _FACTS_ATTR, facts)
    return facts


def set_request_identity(request: Any, identity: RequestIdentity) -> None:
    """Store the authenticated identity (called only by an auth gate)."""
    facts_for(request).identity = identity


def get_request_identity(request: Any) -> RequestIdentity:
    """Retrieve identity from the request's facts.

    Returns a default (unauthenticated) ``RequestIdentity`` when no auth gate has
    run, e.g. a health check or an unverified websocket handshake.
    """
    return facts_for(request).identity


__all__ = [
    "RequestFacts",
    "RequestIdentity",
    "facts_for",
    "facts_from_scope",
    "get_request_identity",
    "mint_request_id",
    "set_request_identity",
]
