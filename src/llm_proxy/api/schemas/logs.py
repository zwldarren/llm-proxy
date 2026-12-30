"""Pydantic schemas for request log APIs."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class LogRead(BaseModel):
    id: int
    timestamp: float
    request_id: str
    #: Trace id handed to the tracing backends: the join key between a stored row and an
    #: exported trace, as long as the id is a canonical 32-char hex id (the proxy's own
    #: ``uuid4().hex`` or a caller-supplied Langfuse id). ``None`` on rows written before the
    #: column existed and on situations that carry no trace.
    trace_id: str | None = None

    endpoint: str
    log_type: str | None = None
    method: str
    status_code: int | None = None
    response_time_ms: int | None = None
    ttft_ms: int | None = None

    user_identity: str | None = None
    model: str | None = None
    provider: str | None = None
    provider_key_id: int | None = None
    provider_key_label: str | None = None
    api_key_name: str | None = None

    request_headers: dict[str, Any] = Field(default_factory=dict)
    request_body: Any = Field(default_factory=dict)
    response_headers: dict[str, Any] = Field(default_factory=dict)
    response_body: Any = Field(default_factory=dict)

    error_message: str | None = None
    error_stack_trace: str | None = None

    log_metadata: dict[str, Any] = Field(default_factory=dict)

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cost_usd: float | None = None

    cache_creation_input_tokens: int | None = None
    cache_read_input_tokens: int | None = None
    cached_prompt_tokens: int | None = None

    #: Provider switches this request needed. NULL on rows written before the
    #: column existed (unknown); 0 is "no fallback" and >0 is the count.
    fallback_count: int | None = None

    client_ip: str | None = None
    user_agent: str | None = None
    session_id: str | None = None
    auth_method: str | None = None

    server_hostname: str | None = None
    service_name: str | None = None

    event_type: str | None = None
    action_category: str | None = None
    resource_type: str | None = None
    resource_id: str | None = None
    outcome: str | None = None

    sequence_number: int | None = None
    content_hash: str | None = None
    previous_hash: str | None = None

    model_config = ConfigDict(from_attributes=True)


class LogListItem(BaseModel):
    """Schema for list view - excludes large body fields."""

    id: int
    timestamp: float
    request_id: str
    trace_id: str | None = None

    endpoint: str
    log_type: str | None = None
    method: str
    status_code: int | None = None
    response_time_ms: int | None = None
    ttft_ms: int | None = None

    user_identity: str | None = None
    model: str | None = None
    provider: str | None = None
    provider_key_id: int | None = None
    provider_key_label: str | None = None
    api_key_name: str | None = None
    auth_method: str | None = None
    client_ip: str | None = None

    error_message: str | None = None

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cost_usd: float | None = None

    # Cache token fields: shown on the row so cache hits do not require opening the detail
    # panel.
    cache_creation_input_tokens: int | None = None
    cache_read_input_tokens: int | None = None
    cached_prompt_tokens: int | None = None
    fallback_count: int | None = None

    event_type: str | None = None
    action_category: str | None = None
    # The backend's curated audit classification. The list renders the same action label as
    # the detail panel, so both need the raw resource type rather than re-deriving it.
    resource_type: str | None = None
    outcome: str | None = None

    # Lightweight metadata for list display (e.g., request_type, streaming)
    log_metadata: dict[str, Any] | None = None

    model_config = ConfigDict(from_attributes=True)


class LogListResponse(BaseModel):
    """Paginated logs list response."""

    items: list[LogListItem]
    total: int | None = None
    page: int | None = None
    page_size: int | None = None
    next_cursor: str | None = None
    has_more: bool | None = None


class UsageSummary(BaseModel):
    total_cost: float
    total_requests: int
    #: Client disconnects (499) counted in ``total_requests`` but excluded from
    #: the success-rate denominator.
    cancelled_requests: int = 0
    total_input_tokens: int
    total_output_tokens: int
    avg_response_time_ms: float
    #: ``None`` when every request in the range was cancelled (or there were none).
    success_rate: float | None

    avg_ttft_ms: float = 0.0
    avg_tokens_per_second: float = 0.0

    total_cache_creation_tokens: int = 0
    total_cache_read_tokens: int = 0
    total_cached_prompt_tokens: int = 0
    cache_savings_usd: float = 0.0
    fallback_requests: int = 0
    recorded_requests: int = 0


class UsageByProvider(BaseModel):
    provider: str
    requests: int
    cost: float
    input_tokens: int
    output_tokens: int
    cache_creation_tokens: int = 0
    cache_read_tokens: int = 0
    cached_prompt_tokens: int = 0


class UsageByModel(BaseModel):
    model: str
    provider: str
    requests: int
    cost: float
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_tokens: int = 0
    cache_read_tokens: int = 0
    cached_prompt_tokens: int = 0


class DailyModelUsage(BaseModel):
    model: str
    requests: int
    cost: float
    input_tokens: int
    output_tokens: int
    cache_creation_tokens: int = 0
    cache_read_tokens: int = 0
    cached_prompt_tokens: int = 0


class DailyUsage(BaseModel):
    date: str
    requests: int
    cost: float
    input_tokens: int
    output_tokens: int
    cache_creation_tokens: int = 0
    cache_read_tokens: int = 0
    cached_prompt_tokens: int = 0
    by_model: list[DailyModelUsage] = Field(default_factory=list)


class UsageStatsResponse(BaseModel):
    summary: UsageSummary
    by_provider: list[UsageByProvider]
    by_model: list[UsageByModel]
    daily_usage: list[DailyUsage]


class HourlyUsage(BaseModel):
    bucket: str  # "YYYY-MM-DD HH:00"
    #: Exact UTC start instant of the bucket (e.g. "2026-12-29T08:00:00Z").
    bucket_start: str | None = None
    requests: int
    cost: float
    input_tokens: int
    output_tokens: int
    cache_creation_tokens: int = 0
    cache_read_tokens: int = 0
    cached_prompt_tokens: int = 0
    by_model: list[DailyModelUsage] = Field(default_factory=list)


class HourlyUsageResponse(BaseModel):
    buckets: list[HourlyUsage]
