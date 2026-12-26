"""Supporting types for unified protocol format."""

import hashlib
from dataclasses import dataclass
from typing import Any, Literal

ResponseStatus = Literal["completed", "incomplete", "error"]


@dataclass
class ImageSource:
    type: Literal["base64", "url", "file_id"]
    data: str
    media_type: str | None = None


@dataclass
class AudioSource:
    type: Literal["base64", "url", "file_id"]
    data: str
    media_type: str | None
    # Audio response fields
    id: str | None = None
    expires_at: int | None = None
    transcript: str | None = None


@dataclass
class VideoSource:
    #: ``video_id`` is a caller-owned handle (``video_read_call`` answers it),
    #: not an uploaded file — the two are distinct wire fields.
    type: Literal["base64", "url", "file_id", "video_id"]
    data: str
    media_type: str | None = None


@dataclass
class DocumentSource:
    type: Literal["base64", "url", "file_id", "text", "content"]
    data: Any
    media_type: str | None = None


@dataclass
class UrlCitation:
    url: str
    title: str
    start_index: int
    end_index: int


@dataclass
class Annotation:
    type: Literal["url_citation", "file_citation"]
    url_citation: UrlCitation | None = None
    file_citation: dict | None = None  # file_citation structure may vary


@dataclass
class CompletionTokensDetails:
    accepted_prediction_tokens: int | None = None
    audio_tokens: int | None = None
    reasoning_tokens: int | None = None
    rejected_prediction_tokens: int | None = None
    image_tokens: int | None = None
    text_tokens: int | None = None


@dataclass
class PromptTokensDetails:
    audio_tokens: int | None = None
    cached_tokens: int | None = None
    image_tokens: int | None = None
    text_tokens: int | None = None
    cache_write_tokens: int | None = None
    # How much of ``cache_write_tokens`` was written with a long cache lifetime
    # (OpenAI's ``ttl_12h_tokens``): priced 2.5x input against 1.25x for the
    # default 30 minutes. Absent means the write is entirely short-lived.
    cache_write_long_tokens: int | None = None
    #: Which provider lifetime ``cache_write_long_tokens`` counts: ``"1h"``
    #: (Anthropic ephemeral_1h) or ``"12h"`` (OpenAI ttl_12h). The billing fields
    #: share a slot, but client formatters must not relabel one dialect's TTL as
    #: the other's.
    cache_write_long_ttl: str | None = None
    video_tokens: int | None = None


@dataclass
class Usage:
    """Token usage information, the canonical in-proxy usage record.

    Each billable fact is expressed in exactly one field, normalized at parse
    time: cache read → ``cache_read_input_tokens``, cache write →
    ``cache_creation_input_tokens`` (plus ``cache_write_long_tokens`` for the
    12-hour share), thinking → ``reasoning_tokens``. EventContext and billing
    rely on this; expressing a fact twice double-charges it.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int | None = None
    cache_read_input_tokens: int | None = None
    cache_creation_input_tokens: int | None = None
    reasoning_tokens: int | None = None
    completion_tokens_details: CompletionTokensDetails | None = None
    prompt_tokens_details: PromptTokensDetails | None = None
    # STT: transcribed audio duration in seconds (duration-based billing).
    audio_duration_seconds: float | None = None
    # Web search request count (server_tool_use.web_search_requests).
    web_search_requests: int | None = None
    # Cost the provider itself reported (ADR-0025); the proxy's computed cost
    # never lands here.
    provider_reported_cost: float | None = None

    def __post_init__(self) -> None:
        if self.total_tokens is None:
            self.total_tokens = self.input_tokens + self.output_tokens


@dataclass
class ResponseFormat:
    """Response format specification; ``json_schema`` holds the client's
    wrapper ``{"name", "description", "schema", "strict"}``."""

    type: Literal["text", "json_object", "json_schema"]
    json_schema: dict[str, Any] | None = None


def unwrap_json_schema_wrapper(json_schema: dict[str, Any] | None) -> dict[str, Any] | None:
    """Extract the inner schema from a ``{name, description, schema, strict}`` wrapper.

    A bare schema dict is returned unchanged.
    """
    if isinstance(json_schema, dict) and isinstance(json_schema.get("schema"), dict):
        return json_schema["schema"]
    return json_schema


def stable_schema_name(schema: dict[str, Any]) -> str:
    """Deterministic schema name derived from canonical schema bytes."""
    import orjson

    digest = hashlib.sha256(orjson.dumps(schema, option=orjson.OPT_SORT_KEYS)).hexdigest()[:16]
    return f"schema_{digest}"


@dataclass
class TokenLogprob:
    token: str
    logprob: float
    bytes: list[int] | None = None
    top_logprobs: list[TokenLogprob] | None = None


@dataclass
class ChoiceLogprobs:
    content: list[TokenLogprob] | None = None
    refusal: list[TokenLogprob] | None = None


@dataclass
class ChoiceMetadata:
    """Per-choice finish_reason, logprobs and annotations for ``n > 1`` responses."""

    finish_reason: str | None = None
    logprobs: ChoiceLogprobs | None = None
    annotations: list[dict[str, Any]] | None = None


@dataclass
class StreamOptions:
    """Streaming options; ``include_usage`` defaults to False like the OpenAI API."""

    include_usage: bool = False
    chunk_type: str | None = None
    include_obfuscation: bool | None = None


@dataclass
class ThinkingConfig:
    type: str | None = None
    budget_tokens: int | None = None
    effort: str | None = None
    display: str | None = None
    extra: dict[str, Any] | None = None


@dataclass
class CitationsConfig:
    enabled: bool


@dataclass
class Container:
    id: str
    expires_at: str | None = None


@dataclass
class CacheCreation:
    ephemeral_1h_input_tokens: int = 0
    ephemeral_5m_input_tokens: int = 0


@dataclass
class ServerToolUsage:
    web_fetch_requests: int = 0
    web_search_requests: int = 0
