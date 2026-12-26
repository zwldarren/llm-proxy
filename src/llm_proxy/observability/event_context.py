"""Unified event context for data capture across logging and tracing.

Created at the start of request processing and passed through the whole lifecycle to
every handler, so logging middleware and tracing handlers capture the same facts once.
"""

import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from llm_proxy.core.request_type import RequestType
from llm_proxy.models.types import Usage
from llm_proxy.serialization.usage import copy_usage, merge_latest, merge_latest_anthropic


def _is_count(value: Any) -> bool:
    """Whether a value is a count: an ``int``, and not a ``bool`` (which is one)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _monotonic(current: Any, incoming: Any) -> int | None:
    """The larger of two counts, with a non-count meaning "not reported".

    Usage within one turn is cumulative, so an observation can add to a counter but
    never take away from it (``PendingTerminalState.fold_usage`` states the same rule
    for the converted tier). Details arrive as untyped provider dicts, so a value that
    is not a count is dropped rather than compared: the accounting path must never
    raise on a malformed one.
    """
    if not _is_count(incoming):
        return current if _is_count(current) else None
    if not _is_count(current):
        return incoming
    return max(current, incoming)


@dataclass
class EventContext:
    """Unified context for event capture across logging and tracing.

    Created at the start of request processing, populated during it (provider
    selection, usage, fallback attempts, errors, response body), and passed to every
    tracing handler; the audit handler writes it to the database.

    Ownership: this is the **observability capture** object — stages, adapters and
    transformers WRITE what should be recorded. It is never read for control-flow
    decisions; to influence routing or processing, write :class:`PipelineState`
    (working state) or :class:`RequestContext` (services/hooks) instead.
    """

    request_id: str
    trace_id: str
    model: str | None
    internal_model: str | None = None
    provider: str | None = None
    provider_key_id: int | None = None
    provider_key_label: str | None = None
    # Tier the turn was served at ("default", "flex", "priority", ...): the
    # provider's own answer when it reports one, otherwise the requested tier.
    # Billing picks the rate list from its ``service_tier_pricing`` map.
    service_tier: str | None = None
    session_id: str | None = None
    # ``user_id`` is the display identifier used in logs and usage rows;
    # ``auth_user_id`` is the users table's numeric key, used for filtering and
    # isolation. They are distinct on purpose.
    user_id: str | None = None
    auth_user_id: int | None = None
    request_type: RequestType = RequestType.CHAT
    log_type: str = "endpoint"  # LogType enum value
    is_api_endpoint: bool = False

    should_capture_full_body: bool = True
    should_log_input_output: bool = True
    # The deployment's masking switch and the keys it masks, captured here so every
    # sink (log store, tracing exporters) resolves the same :class:`ContentPolicy`
    # instead of re-reading configuration.
    mask_sensitive_data: bool = True
    sensitive_keys: frozenset[str] = frozenset()
    # Raw SSE capture is opt-in (``logging.log_raw_stream``); ``x-log-full`` forces
    # it for one request. When off, the stream lifecycle assembles
    # ``assembled_response_body`` instead of buffering every chunk.
    should_capture_raw_stream: bool = False

    start_time: float = field(default_factory=time.perf_counter)
    start_timestamp: float = field(default_factory=time.time)
    first_chunk_time: datetime | None = None  # For TTFT calculation

    # One record for every fact a provider reported about the turn (ADR-0025).
    # ``update_usage`` is its only writer, so each fact keeps the intake seam's merge
    # rule instead of a second, hand-maintained copy of the same number.
    usage: Usage | None = None
    # Two billable dimensions also reach billing by another route, so they stay
    # fields rather than moving into the record: ``provider_reported_cost`` also
    # arrives as a provider-info extra (nanogpt_cost / openrouter_cost), and
    # ``web_search_requests`` also counts the searches the proxy executed itself.
    provider_reported_cost: float | None = None
    web_search_requests: int | None = None
    # Proxy-computed dimensions: what the proxy did or derived, not provider facts,
    # so billing prices them beside the record.
    images_generated: int | None = None
    tts_characters: int | None = None
    cache_savings_usd: float | None = None
    cost_usd: float | None = None

    request_headers: dict[str, Any] = field(default_factory=dict)
    request_body: Any = None
    response_headers: dict[str, Any] = field(default_factory=dict)
    response_body: Any = None
    # Non-streaming wire shape reassembled from the streaming transformer's
    # accumulated blocks. Set by the stream lifecycle when raw capture is off; the
    # audit handler stores it in place of the raw SSE text.
    assembled_response_body: dict[str, Any] | None = None
    response_status_code: int | None = None

    error_message: str | None = None
    error_stack_trace: str | None = None
    error_details: dict[str, Any] = field(default_factory=dict)

    client_ip: str | None = None
    user_agent: str | None = None
    api_key_name: str | None = None
    auth_method: str | None = None

    is_streaming: bool = False
    streaming_chunks_captured: int = 0
    streaming_body_bytes: bytearray = field(default_factory=bytearray)
    streaming_truncated: bool = False
    streaming_chunk_limit: int = 0
    max_response_body_bytes: int = 1024 * 1024  # 1MB default

    # Transformer reference, for streaming usage extraction
    transformer: Any = None

    metadata: dict[str, Any] = field(default_factory=dict)

    # The model name actually sent to the provider API
    provider_model_name: str | None = None

    fallback_attempts: list[dict[str, Any]] = field(default_factory=list)

    # Same-provider retry tracking
    retry_attempts: list[dict[str, Any]] = field(default_factory=list)

    # Key-level failover attempts within the same provider mapping
    key_attempts: list[dict[str, Any]] = field(default_factory=list)

    def update_usage(self, usage: Usage | None, *, anthropic: bool = False) -> None:
        """Fold one observation of a turn's usage into the record.

        Usage arrives cumulatively (the native passthrough tier captures one streaming
        frame at a time), so a frame reporting only some facts must not withdraw the
        ones already seen. The rule is
        :func:`~llm_proxy.serialization.usage.merge_latest`, the same one
        ``PendingTerminalState.fold_usage`` applies on the converted tier: a later zero
        never clobbers an earlier non-zero, and a dialect with no wire total keeps the
        total its merged counters imply.

        Every observation is copied in, not just the first: ``merge_latest`` adopts the
        source's nested details block when the record has none, so folding the caller's
        object in directly would leave the record sharing it. The two dimensions with a
        second route are mirrored onto their fields, billing's single home for them.
        """
        if not isinstance(usage, Usage):
            # ``None``, and anything that is not a record at all: the accounting path
            # never raises on a value it cannot read.
            return

        if self.usage is None:
            self.usage = copy_usage(usage)
        elif anthropic:
            merge_latest_anthropic(self.usage, copy_usage(usage))
        else:
            merge_latest(self.usage, copy_usage(usage))

        cost = usage.provider_reported_cost
        if cost is not None and isinstance(cost, int | float) and cost > 0:
            self.provider_reported_cost = cost
        self.web_search_requests = _monotonic(self.web_search_requests, usage.web_search_requests)

    def update_provider_info(self, provider_info: dict[str, Any] | None) -> None:
        """Update provider-reported metadata from ``InternalResponse.provider_info``."""
        if not provider_info:
            return

        # NanoGPT reports ``x_nanogpt_pricing.cost``, OpenRouter ``cost``
        provider_cost = provider_info.get("nanogpt_cost")
        if not (isinstance(provider_cost, int | float) and provider_cost > 0):
            provider_cost = provider_info.get("openrouter_cost")
        if (
            provider_cost is not None
            and isinstance(provider_cost, int | float)
            and provider_cost > 0
        ):
            self.provider_reported_cost = provider_cost

        # The reported tier is the one actually served (OpenAI downgrades ``auto``
        # to ``default``), so it replaces the requested tier.
        reported_tier = provider_info.get("service_tier")
        if isinstance(reported_tier, str) and reported_tier.strip():
            self.service_tier = reported_tier.strip()

        # Anthropic reports the count under ``server_tool_use``. Same fact as the
        # record's ``web_search_requests``, which may also carry searches the proxy
        # executed; a later observation can only raise it.
        server_tool_use = provider_info.get("server_tool_use")
        if isinstance(server_tool_use, dict):
            ws_count = server_tool_use.get("web_search_requests")
            if isinstance(ws_count, int) and ws_count is not None:
                self.web_search_requests = _monotonic(self.web_search_requests, ws_count)

    def record_finish_reason(self, finish_reason: str | None, *, native: str | None = None) -> None:
        """Record how the turn ended, for the row's ``log_metadata``.

        Token counts do not say whether the model finished or the gateway cut it, and
        that is not recoverable from the stored body (a truncated turn's text simply
        stops). The reason is captured as it is observed, whichever tier served, and
        lands on the row as ``finish_reason``.

        ``native`` keeps the upstream's own reason when it differs: OpenRouter's
        ``native_finish_reason`` makes a Gemini ``MALFORMED_RESPONSE`` visible where
        the normalized reason is a plain ``stop``; a Responses
        ``incomplete_details.reason`` names ``max_output_tokens``. Later observations
        win, and one with no reason never withdraws an earlier one.
        """
        if finish_reason:
            self.metadata["finish_reason"] = finish_reason
        if native:
            self.metadata["native_finish_reason"] = native

    @property
    def latency_ms(self) -> float:
        return (time.perf_counter() - self.start_time) * 1000

    @property
    def ttft_ms(self) -> float | None:
        """Time to first token in milliseconds, or ``None`` if nothing streamed."""
        if self.first_chunk_time is None:
            return None
        # Calculate from start_timestamp (unix) to first_chunk_time (datetime)
        return (self.first_chunk_time.timestamp() - self.start_timestamp) * 1000

    @property
    def request_type_display(self) -> str:
        return str(self.request_type) if self.request_type is not None else "chat"

    def capture_streaming_chunk(self, chunk: str | bytes) -> bool:
        """Capture a streaming chunk, or report that a limit truncated it."""
        if not self.should_capture_raw_stream:
            return False

        chunk_bytes = chunk.encode("utf-8") if isinstance(chunk, str) else chunk

        if len(self.streaming_body_bytes) + len(chunk_bytes) > self.max_response_body_bytes:
            self.streaming_truncated = True
            return False

        if (
            self.streaming_chunk_limit > 0
            and self.streaming_chunks_captured >= self.streaming_chunk_limit
        ):
            self.streaming_truncated = True
            return False

        self.streaming_body_bytes.extend(chunk_bytes)
        self.streaming_chunks_captured += 1
        return True

    def get_streaming_body(self) -> bytes:
        """The captured streaming bytes."""
        return bytes(self.streaming_body_bytes)

    def has_token_data(self) -> bool:
        """True once any observation reached the record, zeros included."""
        return self.usage is not None

    def has_billable_data(self) -> bool:
        """True if any billable quantity is available.

        Token-based and unit-based billing both count: the usage record (which
        carries audio duration too) and the proxy-produced dimensions.
        """
        return self.has_token_data() or any(
            v is not None
            for v in [
                self.images_generated,
                self.tts_characters,
                self.web_search_requests,
            ]
        )
