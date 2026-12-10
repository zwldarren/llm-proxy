"""Model allowlist helpers shared by auth middleware and API-key management.

``None`` means unrestricted, ``[]`` deny-all, a non-empty list allows only those
models.
"""

__all__ = ["intersect_model_lists"]


def intersect_model_lists(
    key_models: list[str] | None,
    user_models: list[str] | None,
) -> list[str] | None:
    """Intersect an API key's allowlist with its owner's user-level allowlist.

    The user-level constraint always wins; disjoint lists yield ``[]`` (deny-all).
    """
    if user_models is None:
        return key_models
    if key_models is None:
        return user_models
    return [model for model in key_models if model in user_models]
