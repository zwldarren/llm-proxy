"""Shared OpenAI Responses-API response-level field names.

The provider serializer captures these from the upstream response and the
OpenResponses protocol serializer echoes them onto the emitted ResponseResource;
both sides must list the same keys or a field silently drops, so they share this
constant. All nine are Response-object fields in the official spec;
``background_options`` is deliberately absent (a request-only field the response
object does not echo).
"""

RESPONSE_PASSTHROUGH_KEYS: tuple[str, ...] = (
    "moderation",
    "prompt_cache_diagnostics",
    "access_programs",
    "prompt_cache_options",
    "prompt_cache_retention",
    "conversation",
    "image",
    "tool_usage",
    "user",
)

__all__ = ["RESPONSE_PASSTHROUGH_KEYS"]
