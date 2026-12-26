"""Shared base for the GLM platform adapters (z.ai international + 智谱 bigmodel.cn).

Both sites expose the same layout (docs.z.ai, docs.bigmodel.cn): Chat Completions at
``/api/paas/v4/chat/completions`` or ``/api/coding/paas/v4/chat/completions`` (Coding
Plan), Anthropic Messages at ``/api/anthropic/v1/messages``, Responses at
``/api/v1/responses`` (Coding Plan only).

Auth quirk: the Anthropic-compatible endpoints document ``x-api-key`` (智谱 curl
examples) while the OpenAI-compatible ones use ``Authorization: Bearer``, and z.ai's
Claude Code setup uses ``ANTHROPIC_AUTH_TOKEN`` (Bearer). Sending both everywhere is
harmless, so ``_build_headers`` adds ``x-api-key`` alongside the default Bearer header.
"""

import re
from typing import Any

from llm_proxy.core.exceptions import ValidationError
from llm_proxy.core.thinking import resolve_thinking
from llm_proxy.models import InternalRequest
from llm_proxy.models.tools.core import declares_web_search_tool
from llm_proxy.models.tools.openai_builtin import web_search_options_requested
from llm_proxy.providers.openai_compatible._native import NativePassthroughChatBase
from llm_proxy.serialization.context import BuildContext

_GLM_FORCED_THINKING_RE = re.compile(r"glm-5\.[34](?:$|[-.])")
_GLM_VERSION_RE = re.compile(r"glm-(\d+)(?:\.(\d+))?")
_FORCED_EFFORT_VALUES = frozenset({"max", "high", "low"})


def _glm_model_name(body: dict[str, Any], request: InternalRequest) -> str:
    return str(body.get("model") or request.model or "").lower().rsplit("/", 1)[-1]


def _is_forced_thinking(model: str) -> bool:
    return _GLM_FORCED_THINKING_RE.prefixmatch(model) is not None


def _supports_reasoning_effort(model: str) -> bool:
    match = _GLM_VERSION_RE.prefixmatch(model)
    if match is None:
        return False
    major = int(match.group(1))
    minor = int(match.group(2) or 0)
    return major > 5 or (major == 5 and minor >= 2)


def _is_disabled(body: dict[str, Any], config: Any, effort: Any) -> bool:
    if config is not None and (
        config.type == "disabled" or (config.effort or "").lower() == "none"
    ):
        return True
    if isinstance(effort, str) and effort.lower() == "none":
        return True
    thinking = body.get("thinking")
    return isinstance(thinking, dict) and str(thinking.get("type")) == "disabled"


def _normalize_glm_thinking(body: dict[str, Any], request: InternalRequest) -> dict[str, Any]:
    model = _glm_model_name(body, request)
    config = resolve_thinking(request)
    effort = body.get("reasoning_effort")
    disabled = _is_disabled(body, config, effort)

    if _is_forced_thinking(model):
        if disabled:
            raise ValidationError(
                message=(
                    f"GLM model '{model}' has thinking mode forced on and cannot be "
                    "disabled; remove the disabled thinking/reasoning_effort setting."
                ),
                status_code=400,
            )
        if effort is not None and str(effort).lower() not in _FORCED_EFFORT_VALUES:
            raise ValidationError(
                message=(
                    f"GLM model '{model}' only accepts reasoning_effort 'max', 'high', "
                    f"or 'low' (got {effort!r})."
                ),
                status_code=400,
            )
        return body

    extra = dict(config.extra) if config is not None and config.extra else {}
    raw_thinking = body.get("thinking")
    existing: dict[str, Any] = raw_thinking if isinstance(raw_thinking, dict) else {}
    if disabled:
        body.pop("reasoning_effort", None)
        body["thinking"] = {
            **existing,
            **extra,
            "type": "disabled",
        }
        return body

    if effort is not None and not _supports_reasoning_effort(model):
        body.pop("reasoning_effort", None)
        body["thinking"] = {
            **existing,
            **extra,
            "type": existing.get("type") or "enabled",
        }
    return body


def _validate_glm_native_body(body: dict[str, Any]) -> dict[str, Any]:
    """Apply the forced-thinking validation to native passthrough bodies."""
    model = str(body.get("model") or "").lower().rsplit("/", 1)[-1]
    if not _is_forced_thinking(model):
        return body
    thinking = body.get("thinking")
    if isinstance(thinking, dict) and str(thinking.get("type")) == "disabled":
        raise ValidationError(
            message=(
                f"GLM model '{model}' has thinking mode forced on and cannot be "
                "disabled; remove the disabled thinking setting."
            ),
            status_code=400,
        )
    effort = body.get("reasoning_effort")
    if effort is None:
        reasoning = body.get("reasoning")
        if isinstance(reasoning, dict):
            effort = reasoning.get("effort")
    if effort is None:
        output_config = body.get("output_config")
        if isinstance(output_config, dict):
            effort = output_config.get("effort")
    if effort is not None and str(effort).lower() not in _FORCED_EFFORT_VALUES:
        raise ValidationError(
            message=(
                f"GLM model '{model}' only accepts reasoning_effort 'max', 'high', "
                f"or 'low' (got {effort!r})."
            ),
            status_code=400,
        )
    return body


def _web_search_to_annotations(items: list[Any]) -> list[dict[str, Any]]:
    return [
        {
            "type": "url_citation",
            "url_citation": {
                "url": url,
                "title": str(item.get("title") or ""),
            },
        }
        for item in items
        if isinstance(item, dict) and (url := item.get("link") or item.get("url"))
    ]


class GLMBase(NativePassthroughChatBase):
    """GLM platform base: shared header quirk; concrete adapters add URLs."""

    def _build_request_body(self, request: InternalRequest) -> dict[str, Any]:
        body = super()._build_request_body(request)
        return _normalize_glm_thinking(body, request)

    def native_body_hook(self, body: dict[str, Any]) -> dict[str, Any]:
        body = super().native_body_hook(body)
        return _validate_glm_native_body(body)

    def _build_chat_context(self, request: InternalRequest) -> BuildContext:
        ctx = super()._build_chat_context(request)
        # Z.ai / Zhipu return search citations in top-level ``web_search``
        # rather than ``choices[0].message.annotations``, so parse the response.
        if declares_web_search_tool(request.tools) or web_search_options_requested(
            request.chat_web_search_options
        ):
            ctx.response_passthrough = False
        return ctx

    def native_streaming_veto(self, request: InternalRequest) -> bool:
        # Z.ai / Zhipu return search citations in top-level ``web_search`` on
        # Chat Completions streams; route through _stream_transform_chunk so
        # citations become choices[0].delta.annotations.
        if request.protocol_name == "openai" and (
            declares_web_search_tool(request.tools)
            or web_search_options_requested(request.chat_web_search_options)
        ):
            return True
        return super().native_streaming_veto(request)

    def _stream_transform_chunk(
        self, chunk: dict[str, Any], context: dict[str, Any]
    ) -> dict[str, Any] | None:
        transformed = super()._stream_transform_chunk(chunk, context)
        if transformed is None:
            return None
        raw_search = transformed.get("web_search")
        if isinstance(raw_search, list):
            zai_annotations = _web_search_to_annotations(raw_search)
            if zai_annotations:
                choices = transformed.get("choices")
                if not isinstance(choices, list) or not choices:
                    choices = [{"index": 0, "delta": {}, "finish_reason": None}]
                    transformed["choices"] = choices
                first_choice = choices[0]
                if isinstance(first_choice, dict):
                    delta = first_choice.get("delta")
                    if not isinstance(delta, dict):
                        delta = {}
                        first_choice["delta"] = delta
                    if "annotations" not in delta:
                        delta["annotations"] = zai_annotations
        return transformed

    def _build_headers(
        self,
        auth_header: str | None = None,
        auth_prefix: str | None = None,
    ) -> dict[str, str]:
        headers = super()._build_headers(auth_header, auth_prefix)
        if self._api_key:
            headers.setdefault("x-api-key", self._api_key)
        return headers


__all__ = ["GLMBase"]
