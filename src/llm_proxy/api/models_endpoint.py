"""The public-by-default ``/v1/models`` policy shared by the gate and the route.

``models_endpoint_is_public`` is the single predicate both the /v1/* auth middleware
and the route dependency consult, so the two layers cannot disagree on when an
anonymous model-list request is allowed. See ADR-0075.
"""

from llm_proxy.config.manager import DatabaseConfigManager, resolve_security_params

#: The model-list route, with the trailing-slash variant FastAPI redirects.
MODEL_LIST_PATHS: frozenset[str] = frozenset({"/v1/models", "/v1/models/"})

#: Methods that read the list without spending; both are public when auth is off.
_PUBLIC_METHODS: frozenset[str] = frozenset({"GET", "HEAD"})


def models_endpoint_is_public(method: str, config_manager: DatabaseConfigManager) -> bool:
    """Whether *method* on the model list may proceed without an API key.

    Public only when the operator has not enabled ``models_endpoint_auth_required``.
    """
    if method not in _PUBLIC_METHODS:
        return False
    return not resolve_security_params(config_manager).models_endpoint_auth_required
