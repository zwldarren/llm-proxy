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

from llm_proxy.providers.openai_compatible._native import NativePassthroughChatBase


class GLMBase(NativePassthroughChatBase):
    """GLM platform base: shared header quirk; concrete adapters add URLs."""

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
