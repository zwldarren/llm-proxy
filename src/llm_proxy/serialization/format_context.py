from dataclasses import dataclass, field
from typing import Any


@dataclass
class FormatContext:
    """Request fields needed to construct a protocol response body.

    Replaces the loose **kwargs pattern on format_response(). The
    openresponses formatter consumes most fields; openai/anthropic use none
    so far.
    """

    instructions: str | None = None
    previous_response_id: str | None = None
    store: bool | None = None
    metadata: dict[str, str] | None = None
    temperature: float | None = None
    top_p: float | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    truncation: str | None = None
    parallel_tool_calls: bool | None = None
    max_output_tokens: int | None = None
    max_tool_calls: int | None = None
    reasoning: dict[str, Any] | None = None
    service_tier: str | None = None
    text: Any | None = None
    top_logprobs: int | None = None
    background: bool | None = None
    safety_identifier: str | None = None
    prompt_cache_key: str | None = None
    include: list[str] | None = None
    tool_choice: Any | None = None
    # Tenant (API key name) used to partition shared caches for this request.
    tenant_id: str | None = None
    # Namespace mapping for Responses→Chat tool name restoration:
    # {"flat_name": ["namespace", "original_name"], ...}
    namespace_map: dict[str, list[str]] | None = None
    n: int | None = None
    tools: list[Any] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)
