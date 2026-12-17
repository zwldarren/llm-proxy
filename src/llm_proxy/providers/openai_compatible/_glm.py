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

from typing import Any

from llm_proxy.models import InternalRequest
from llm_proxy.models.tools.core import declares_web_search_tool
from llm_proxy.models.tools.openai_builtin import web_search_options_requested
from llm_proxy.providers.openai_compatible._native import NativePassthroughChatBase
from llm_proxy.serialization.context import BuildContext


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
