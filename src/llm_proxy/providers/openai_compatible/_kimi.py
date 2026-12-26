"""Kimi (Moonshot) chat-wire parameter constraints.

Kimi K3-family models (``kimi-k3``, ``kimi-k3.1-pro``, ``kimi-k3.2-flash``, ...)
fix their sampling parameters server-side; explicitly sending temperature, top_p,
n or penalties errors upstream, and the ``thinking`` field is unsupported (only
top-level ``reasoning_effort`` is). Both Moonshot and Kimi Code share this rule.
"""

import re
from typing import Any

from llm_proxy.core.exceptions import ValidationError

_K3_MODEL_RE = re.compile(r"kimi-k3(?:$|[.\-])")
_K3_FIXED_SAMPLING_FIELDS = (
    "temperature",
    "top_p",
    "n",
    "presence_penalty",
    "frequency_penalty",
)


def is_kimi_k3_model(model: str | None) -> bool:
    if not model:
        return False
    base = str(model).lower().rsplit("/", 1)[-1]
    return _K3_MODEL_RE.prefixmatch(base) is not None


def apply_kimi_k3_constraints(body: dict[str, Any], model: str | None = None) -> dict[str, Any]:
    """Drop K3's fixed sampling parameters and reject unsupported ``thinking``."""
    effective_model = model or body.get("model")
    if not is_kimi_k3_model(effective_model):
        return body

    removed = [key for key in _K3_FIXED_SAMPLING_FIELDS if key in body]
    for key in removed:
        body.pop(key, None)

    if "thinking" in body:
        conflict = ", ".join(sorted([*removed, "thinking"]))
        raise ValidationError(
            message=(
                f"Kimi K3 model '{effective_model}' does not support the 'thinking' "
                f"field (use top-level 'reasoning_effort') and fixes its sampling "
                f"parameters; conflicting field(s): {conflict}."
            ),
            status_code=400,
        )
    return body


__all__ = ["apply_kimi_k3_constraints", "is_kimi_k3_model"]
