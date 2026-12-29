"""Kimi (Moonshot) chat-wire parameter constraints.

Kimi K3-family models (``kimi-k3``, ``kimi-k3.1-pro``, ``kimi-k3.2-flash``, ...)
fix their sampling parameters server-side; explicitly sending temperature, top_p,
n or penalties errors upstream, and the ``thinking`` field is unsupported (only
top-level ``reasoning_effort`` is). Both Moonshot and Kimi Code share this rule.
"""

import re
from typing import Any

from llm_proxy.core.exceptions import ValidationError
from llm_proxy.core.thinking import is_thinking_explicitly_disabled

_K3_MODEL_RE = re.compile(r"kimi-k3(?:$|[.\-])")
_K3_FLASH_RE = re.compile(r"kimi-k3\.2(?:$|[.\-])")
_K2_THINKING_RE = re.compile(r"kimi-k2(?:$|[.\-])")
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


def is_anthropic_messages_body(body: dict[str, Any]) -> bool:
    """Whether a native passthrough body is Anthropic Messages shaped.

    Anthropic requires ``max_tokens`` and uses ``messages``; a Responses body
    carries ``input`` instead. The ``thinking`` field is native and valid on
    Anthropic wire, only unsupported on Chat Completions / Responses.
    """
    return "messages" in body and "max_tokens" in body and "input" not in body


def _normalize_k3_effort(body: dict[str, Any], model: str) -> None:
    """Map Chat ``reasoning_effort`` onto the levels the K3 model documents.

    ``kimi-k3.2-flash`` accepts ``low``/``medium``/``high``/``xhigh``/``max``;
    the other K3 models accept ``low``/``high``/``max``. K3 always thinks, so
    ``none`` cannot be honored and is rejected with a clear error.
    """
    raw = body.get("reasoning_effort")
    if not isinstance(raw, str) or not raw.strip():
        return
    effort = raw.strip().lower()
    if effort == "none":
        raise ValidationError(
            message=(
                f"Kimi K3 model '{model}' always has thinking enabled and cannot be "
                "disabled; remove reasoning_effort 'none' or the disabled thinking setting."
            ),
            status_code=400,
        )
    if effort == "minimal":
        effort = "low"
    base = model.lower().rsplit("/", 1)[-1]
    if not _K3_FLASH_RE.prefixmatch(base):
        effort = {"medium": "high", "xhigh": "max"}.get(effort, effort)
    body["reasoning_effort"] = effort


def apply_kimi_k3_constraints(
    body: dict[str, Any],
    model: str | None = None,
    *,
    anthropic_messages: bool = False,
) -> dict[str, Any]:
    """Drop K3's fixed sampling parameters and normalize its thinking controls.

    On the Anthropic wire the ``thinking`` field is the protocol's own control
    and passes through; on Chat Completions/Responses it is unsupported and
    rejected (use top-level ``reasoning_effort``).
    """
    effective_model = model or body.get("model")
    if not is_kimi_k3_model(effective_model):
        return body

    removed = [key for key in _K3_FIXED_SAMPLING_FIELDS if key in body]
    for key in removed:
        body.pop(key, None)

    if anthropic_messages:
        return body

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
    _normalize_k3_effort(body, str(effective_model))
    return body


def apply_kimi_k2_thinking_disable(body: dict[str, Any], request: Any) -> dict[str, Any]:
    """Translate an explicit disable to K2.x's ``thinking.type`` toggle.

    Kimi's Chat disable control is the ``thinking`` object (K2.6: ``disabled``
    turns thinking off; K2.7-code only accepts ``enabled`` and the upstream
    rejects ``disabled``). ``reasoning_effort`` has no ``none`` on K2.x.
    """
    model = str(body.get("model") or getattr(request, "model", "") or "")
    base = model.lower().rsplit("/", 1)[-1]
    if not _K2_THINKING_RE.prefixmatch(base):
        return body
    if not is_thinking_explicitly_disabled(request):
        return body
    thinking = body.get("thinking")
    merged = dict(thinking) if isinstance(thinking, dict) else {}
    merged["type"] = "disabled"
    body["thinking"] = merged
    body.pop("reasoning_effort", None)
    return body


__all__ = [
    "apply_kimi_k2_thinking_disable",
    "apply_kimi_k3_constraints",
    "is_anthropic_messages_body",
    "is_kimi_k3_model",
]
