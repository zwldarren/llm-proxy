"""Shared validation helpers for configuration models."""

from typing import Any

from pydantic import field_validator

from llm_proxy.core.exceptions import ValidationError


def validate_parameter_overrides(value: Any) -> Any:
    """Return the mapping after checking its shape and string keys."""
    if not isinstance(value, dict):
        raise ValidationError("parameter_overrides must be a dictionary")
    for key in value:
        if not isinstance(key, str):
            raise ValidationError("Parameter override keys must be strings")
    return value


class ParameterOverridesValidators:
    """Field validator for models that carry ``parameter_overrides``."""

    @field_validator("parameter_overrides", mode="before", check_fields=False)
    @classmethod
    def validate_parameter_overrides(cls, value: Any) -> Any:
        return validate_parameter_overrides(value)
