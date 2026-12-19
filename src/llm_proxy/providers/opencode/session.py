"""Resolve the stable OpenCode upstream session id for one request.

OpenCode Go keys conversation routing and prompt-cache affinity on
``x-opencode-session``; a fresh value per request throws that benefit away. The
most truthful stable id wins, in order: the client's own session header (see
:mod:`llm_proxy.providers.session_headers`); request metadata (explicit
session/conversation/thread id, Anthropic ``metadata.user_id``, then
``prompt_cache_key``); a deterministic fingerprint of the conversation's first real
user message, so every worker derives the same id with no stored state (identical
client preambles such as Copilot's ``<environment_info>`` are skipped); and finally
a freshly minted id for a sessionless utility call.

This is the provider-scoped affinity key, not the request fact ``session_id``
(ADR-0022), which carries the client's log-correlation id.
"""

from llm_proxy.core.conversation_key import (
    first_text,
    first_user_text,
    session_id_from_request_metadata,
)
from llm_proxy.models import InternalRequest
from llm_proxy.providers.opencode.identity import mint_session_id, session_id_from_seed
from llm_proxy.providers.session_headers import (
    get_client_upstream_session_id,
    normalize_session_id,
)

#: Seed namespace: keeps a conversation fingerprint distinct from any other
#: use of the same text.
_SEED_PREFIX = "opencode-session:"


def resolve_upstream_session_id(
    request: InternalRequest,
    *,
    seed_prefix: str = _SEED_PREFIX,
    preferred_header: str | None = None,
) -> str:
    """The stable session id an upstream should see for this request.

    ``preferred_header`` puts the provider's own session header ahead of the
    shared client-header order.
    """
    client_id = get_client_upstream_session_id(preferred_header=preferred_header)
    if client_id:
        return client_id

    metadata_id = normalize_session_id(session_id_from_request_metadata(request))
    if metadata_id:
        return metadata_id

    messages = request.conversation.messages
    text = first_user_text(messages) or first_text(messages)
    if text:
        return session_id_from_seed(f"{seed_prefix}{text}")

    return mint_session_id()


__all__ = ["resolve_upstream_session_id"]
