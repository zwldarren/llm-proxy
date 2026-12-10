"""OpenAI Decisions wire format (``POST /v1/decisions``) ↔ InternalDecision* models.

A provider that speaks System One instead is bridged by
:mod:`llm_proxy.models.decisions_bridge`.
"""

from typing import Any

from llm_proxy.core.exceptions import ValidationError
from llm_proxy.models.decisions import (
    InternalDecisionRequest,
    InternalDecisionResponse,
)
from llm_proxy.models.types import Usage
from llm_proxy.protocols.registry import register_protocol_serializer
from llm_proxy.protocols.serializer_base import ProtocolSerializer


def _decisions_usage_object(usage: Usage | None) -> dict[str, Any]:
    """Build the Decisions usage object; cache and reasoning tokens are nested details.

    Usage is required on the wire, so an absent record yields a zeroed object
    rather than a dropped field.
    """
    if usage is None:
        usage = Usage()
    total_tokens = (
        usage.total_tokens
        if usage.total_tokens is not None
        else usage.input_tokens + usage.output_tokens
    )
    return {
        "input_tokens": usage.input_tokens,
        "input_tokens_details": {
            "cache_write_tokens": usage.cache_creation_input_tokens or 0,
            "cached_tokens": usage.cache_read_input_tokens or 0,
        },
        "output_tokens": usage.output_tokens,
        "output_tokens_details": {"reasoning_tokens": usage.reasoning_tokens or 0},
        "total_tokens": total_tokens,
    }


@register_protocol_serializer("openai_decisions")
class OpenAIDecisionsProtocolSerializer(ProtocolSerializer):
    @property
    def protocol_name(self) -> str:
        return "openai_decisions"

    def parse_request(self, data: dict[str, Any]) -> InternalDecisionRequest:
        model = data.get("model")
        if not model:
            raise ValidationError(
                message="Decisions request is missing required field 'model'.",
                code="invalid_request_error",
                status_code=422,
            )
        if "input" not in data:
            raise ValidationError(
                message="Decisions request is missing required field 'input'.",
                code="invalid_request_error",
                status_code=422,
            )
        questions = data.get("questions")
        if not isinstance(questions, list) or not questions:
            raise ValidationError(
                message="Decisions request requires a non-empty 'questions' array.",
                code="invalid_request_error",
                status_code=422,
            )

        extra = {
            k: v for k, v in data.items() if k not in self._known_request_fields() and v is not None
        }
        return InternalDecisionRequest(
            model=model,
            input=data["input"],
            questions=questions,
            extra=extra,
        )

    def format_response(self, response: object, context: object | None = None) -> dict[str, Any]:
        if isinstance(response, InternalDecisionResponse):
            # Echo the upstream's own usage object verbatim when it reported one,
            # so a field the proxy does not model still reaches the client.
            usage = response.provider_info.get("decisions_usage")
            if usage is None:
                usage = _decisions_usage_object(response.usage)
            return {
                "model": response.model,
                "answers": response.answers,
                "usage": usage,
            }
        if isinstance(response, dict):
            return response
        return {"error": "Invalid response type"}

    @staticmethod
    def _known_request_fields() -> set[str]:
        """Fields handled explicitly; every other key rides ``extra``."""
        return {"model", "input", "questions"}


__all__ = ["OpenAIDecisionsProtocolSerializer"]
