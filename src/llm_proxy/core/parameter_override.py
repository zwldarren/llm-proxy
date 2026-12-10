"""Simple key-value parameter overrides for model and provider configurations."""

import copy
import re
from typing import Any

# Placeholders such as ``{model}`` / ``{original_model}``.
VARIABLE_PATTERN = re.compile(r"\{(\w+)\}")


def apply_parameter_overrides(
    request_data: dict[str, Any],
    overrides: dict[str, Any],
    variables: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Return a copy of ``request_data`` with overrides applied.

    String values have ``{model}``-style placeholders substituted from
    ``variables``; unknown names are left as written.
    """
    if not overrides:
        return request_data

    result = copy.deepcopy(request_data)
    vars_ = variables or {}

    for key, value in overrides.items():
        substituted_value = _substitute_variables(value, vars_)
        result[key] = substituted_value

    return result


def _substitute_variables(value: Any, variables: dict[str, str]) -> Any:
    """Substitute built-in variables in string values; other types pass through."""
    if not isinstance(value, str):
        return value

    return VARIABLE_PATTERN.sub(lambda match: variables.get(match.group(1), match.group(0)), value)


def create_variables(
    model: str,
    provider_model_name: str | None = None,
    original_model: str | None = None,
) -> dict[str, str]:
    """Build the ``model`` / ``upstream_model`` / ``original_model`` substitution map."""
    return {
        "model": provider_model_name or model,
        "upstream_model": provider_model_name or model,
        "original_model": original_model or model,
    }


__all__ = [
    "apply_parameter_overrides",
    "create_variables",
]
