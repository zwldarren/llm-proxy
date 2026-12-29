"""Deterministic execution-time cascade for under-tiered smart-routing responses.

Checks a routed response for deterministic defects (empty, malformed tool JSON,
schema violation, truncation, repetition, refusal, low logprob confidence) and
escalates one served-quality tier, bounded by ``max_escalations``; no LLM calls
or scoring. Streaming checks are limited to the shared prefetch window
(ADR-0024), so only an empty or settled prefetch window is inspected.
"""

import copy
import json
import math
import re
from collections.abc import Collection, Sequence
from contextlib import AsyncExitStack, suppress
from dataclasses import dataclass
from typing import Any

from llm_proxy.config.types.smart_routing import RoutingCascadeConfig
from llm_proxy.models.content_blocks import (
    AudioBlock,
    CustomToolUseBlock,
    ImageBlock,
    RefusalBlock,
    ServerToolUseBlock,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    VideoBlock,
)
from llm_proxy.models.internal import InternalResponse
from llm_proxy.observability.logger import get_logger
from llm_proxy.routing.config import (
    bool_setting,
    float_setting,
    int_setting,
    routing_mode_from_model,
)
from llm_proxy.routing.conformal import ConformalCalibrator
from llm_proxy.routing.pool import build_candidate_pool
from llm_proxy.routing.quality import quality_rank
from llm_proxy.routing.types import (
    CandidatePool,
    RoutingMode,
    ServedQuality,
    Tier,
)

logger = get_logger(__name__)

_TIER_RANK: frozendict[str, int] = frozendict({"SIMPLE": 0, "MEDIUM": 1, "COMPLEX": 2})

_REFUSAL_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern)
    for pattern in (
        r"i(?:'m| am) (?:sorry|afraid)[,]? (?:but )?i (?:can'?t|cannot|am unable to)",
        r"i (?:can'?t|cannot|am unable to) (?:assist|help|comply|fulfill|provide that)",
        r"as an ai(?: language model)?[,]? i (?:can'?t|cannot)",
        r"i(?:'m| am) unable to (?:assist|help|comply) with that",
    )
)


_TRUNCATION_FINISH_REASONS: frozenset[str] = frozenset({"length", "max_tokens"})

_TRUNCATION_OPEN_TRAILERS: frozenset[str] = frozenset("=+-*/([{,:;\\$_")
_TRUNCATION_TERMINALS: frozenset[str] = frozenset(".!?。！？…)]}\"'`》」】”’")
_TRUNCATION_UNCLOSED_WORD_MIN = 8
_TRUNCATION_CJK_MIN_CHARS = 6
_CURRENCY_DOLLAR_RE = re.compile(
    r"(?<!\\)\$\d[\d,]*(?:\.\d+)?(?:\s*[kKmMbB%])?(?![A-Za-z_\\^({=+\-*/])"
)

_RISK_REASONS: frozenset[str] = frozenset(
    {"truncated_response", "repetition_loop", "low_confidence"}
)


def _is_truncated_finish_reason(reason: Any) -> bool:
    return isinstance(reason, str) and reason.strip().lower() in _TRUNCATION_FINISH_REASONS


def _is_cjk(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x3040 <= code <= 0x30FF
        or 0xAC00 <= code <= 0xD7AF
    )


def _looks_unfinished_text(text: str) -> bool:
    """Whether *text* visibly stops inside a fence, formula, CJK clause or token."""
    stripped = text.rstrip()
    if not stripped:
        return False
    if stripped.count("```") % 2 == 1:
        return True
    last = stripped[-1]
    if last in _TRUNCATION_OPEN_TRAILERS:
        return True
    if last in _TRUNCATION_TERMINALS:
        return False
    last_line = stripped.rsplit("\n", 1)[-1].strip()
    math_line = _CURRENCY_DOLLAR_RE.sub("", last_line)
    if math_line.count("$") % 2 == 1:
        return True
    for opener, closer in (("(", ")"), ("[", "]"), ("{", "}")):
        if last_line.count(opener) > last_line.count(closer):
            return True
    if any(mark in last_line for mark in _TRUNCATION_TERMINALS):
        return False
    if _is_cjk(last) and sum(1 for ch in last_line if _is_cjk(ch)) >= _TRUNCATION_CJK_MIN_CHARS:
        return True
    tokens = last_line.split()
    if not tokens:
        return False
    match = re.search(r"[A-Za-z0-9]+$", tokens[-1])
    return bool(match and len(match.group()) >= _TRUNCATION_UNCLOSED_WORD_MIN)


def _requests_structured_output(request: Any) -> bool:
    if extract_response_schema(request) is not None:
        return True
    params = getattr(request, "params", None)
    response_format = getattr(params, "response_format", None) if params is not None else None
    if response_format is None:
        return False
    if isinstance(response_format, dict):
        kind = response_format.get("type")
    else:
        kind = getattr(response_format, "type", None)
    return kind in ("json_schema", "json_object")


def _logprob_number(entry: Any) -> float | None:
    if isinstance(entry, bool):
        return None
    if isinstance(entry, int | float):
        value = float(entry)
    elif isinstance(entry, dict):
        raw = entry.get("logprob")
        if isinstance(raw, bool) or not isinstance(raw, int | float):
            return None
        value = float(raw)
    else:
        raw = getattr(entry, "logprob", None)
        if isinstance(raw, bool) or not isinstance(raw, int | float):
            return None
        value = float(raw)
    return value if math.isfinite(value) else None


def mean_negative_log_likelihood(logprobs: Sequence[Any]) -> tuple[float, int] | None:
    """Mean ``-logprob`` and token count over already-returned logprobs."""
    values = [value for entry in logprobs if (value := _logprob_number(entry)) is not None]
    if not values:
        return None
    return (-sum(values) / len(values), len(values))


def _choice_logprob_values(logprobs: Any) -> list[float]:
    if logprobs is None:
        return []
    entries: list[Any] = []
    for attr in ("content", "refusal"):
        raw = logprobs.get(attr) if isinstance(logprobs, dict) else getattr(logprobs, attr, None)
        if isinstance(raw, list | tuple):
            entries.extend(raw)
    return entries


def _response_logprob_values(response: InternalResponse) -> list[float]:
    entries = _choice_logprob_values(getattr(response, "logprobs", None))
    if not entries:
        for choice in getattr(response, "choices", None) or []:
            entries = _choice_logprob_values(getattr(choice, "logprobs", None))
            if entries:
                break
    return [value for entry in entries if (value := _logprob_number(entry)) is not None]


def detect_repetition(
    text: str,
    *,
    min_tokens: int = 120,
    ngram: int = 5,
    distinct_ratio: float = 0.55,
    loop_count: int = 8,
) -> bool:
    """Whether *text* shows pathological word n-gram repetition."""
    tokens = text.split()
    if len(tokens) < min_tokens or len(tokens) < ngram:
        return False
    normalized = [token.casefold() for token in tokens]
    grams = [tuple(normalized[i : i + ngram]) for i in range(len(normalized) - ngram + 1)]
    if not grams:
        return False
    if len(set(grams)) / len(grams) < distinct_ratio:
        return True
    max_period = min(16, max(1, len(normalized) // max(2, loop_count)))
    for period in range(1, max_period + 1):
        run = 0
        needed = period * (loop_count - 1)
        for index in range(period, len(normalized)):
            if normalized[index] == normalized[index - period]:
                run += 1
                if run >= needed:
                    return True
            else:
                run = 0
    return False


def _response_is_truncated(response: InternalResponse) -> bool:
    reasons: list[Any] = [getattr(response, "finish_reason", None)]
    for choice in getattr(response, "choices", None) or []:
        reasons.append(getattr(choice, "finish_reason", None))
    return any(_is_truncated_finish_reason(reason) for reason in reasons)


def expected_cascade_cost(
    weak_cost: float,
    strong_cost: float,
    p_fail: float,
) -> float:
    """Expected spend of weak-first cascade: ``C_weak + p_fail * C_strong``.

    ``C_weak`` is the full expected cost of the weak attempt. ``C_strong`` is
    the incremental expected cost of a strong attempt (its input and expected
    output, with prompt-cache reads priced separately from fresh input).
    """
    return weak_cost + p_fail * strong_cost


def choose_direct_strong_vs_cascade(
    weak_cost: float,
    strong_cost: float,
    p_fail: float,
    min_savings: float = 0.0,
) -> bool:
    """Return ``True`` when direct-strong beats weak-first expected cost.

    Direct strong costs ``C_strong``; weak-first costs
    ``C_weak + p_fail * C_strong``. Direct strong wins only when the expected
    saving strictly exceeds ``min_savings`` (an exact tie prefers weak-first).
    """
    for name, value in (("weak_cost", weak_cost), ("strong_cost", strong_cost)):
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be a finite non-negative cost, got {value!r}")
    if not math.isfinite(p_fail) or not 0.0 <= p_fail <= 1.0:
        raise ValueError(f"p_fail must be in [0, 1], got {p_fail!r}")
    if not math.isfinite(min_savings) or min_savings < 0.0:
        raise ValueError(f"min_savings must be non-negative, got {min_savings!r}")
    saving = expected_cascade_cost(weak_cost, strong_cost, p_fail) - strong_cost
    return saving > min_savings


def model_turn_cost(
    pricing: Any,
    *,
    input_tokens: float = 1000.0,
    output_tokens: float = 1000.0,
    cached_input_tokens: float = 0.0,
) -> float:
    """Expected dollar cost of one turn at per-1M *pricing*.

    Prompt-cache reads use ``cached_read_price`` when the model publishes one,
    otherwise they bill as fresh input. Cache writes bill as fresh input.
    """
    input_price = max(0.0, float(getattr(pricing, "input_price", 0.0) or 0.0))
    output_price = max(0.0, float(getattr(pricing, "output_price", 0.0) or 0.0))
    cached = getattr(pricing, "cached_read_price", None)
    cached_price = input_price if cached is None else max(0.0, float(cached))
    fresh_input = max(0.0, input_tokens - cached_input_tokens)
    total = (
        fresh_input * input_price
        + max(0.0, cached_input_tokens) * cached_price
        + output_tokens * output_price
    )
    return total / 1_000_000.0


def conformal_escalation_threshold(cfg: Any) -> float | None:
    """Conformal escalation threshold configured on *cfg*, or ``None``."""
    alpha = getattr(cfg, "conformal_alpha", None)
    if isinstance(alpha, bool) or not isinstance(alpha, int | float):
        return None
    scores = getattr(cfg, "conformal_calibration_scores", None)
    if not isinstance(scores, list | tuple):
        return None
    numeric = [
        float(score)
        for score in scores
        if not isinstance(score, bool)
        and isinstance(score, int | float)
        and math.isfinite(float(score))
    ]
    if not numeric:
        return None
    try:
        threshold = ConformalCalibrator(alpha=float(alpha), scores=numeric).threshold()
    except ValueError:
        return None
    # ``inf`` is a valid conformal verdict (sample size too small for alpha):
    # it must block risk escalations rather than disable the gate.
    return threshold


def _conformal_gate(reason: str | None, cfg: Any, decision: Any) -> str | None:
    """Apply the optional conformal risk budget to content/uncertainty triggers."""
    if reason is None or reason not in _RISK_REASONS:
        return reason
    threshold = conformal_escalation_threshold(cfg)
    if threshold is None:
        return reason
    p_under = getattr(decision, "escalation_prob", None) if decision is not None else None
    if isinstance(p_under, bool) or not isinstance(p_under, int | float):
        return None
    if float(p_under) < threshold:
        return None
    return reason


def _text_of(blocks: Sequence[Any]) -> str:
    return "".join(block.text for block in blocks if isinstance(block, TextBlock) and block.text)


def _response_blocks(response: InternalResponse) -> list[Any]:
    blocks = list(getattr(response, "output", None) or [])
    if not blocks:
        for choice in getattr(response, "choices", None) or []:
            blocks.extend(getattr(choice, "output", None) or [])
    return blocks


def _has_tool_block(blocks: Sequence[Any]) -> bool:
    return any(
        isinstance(block, (ToolUseBlock, ServerToolUseBlock, CustomToolUseBlock))
        for block in blocks
    )


def _has_refusal_text(blocks: Sequence[Any]) -> bool:
    return any(isinstance(block, RefusalBlock) and block.refusal.strip() for block in blocks)


def _valid_json_object(raw: str) -> bool:
    try:
        parsed = json.loads(raw)
    except ValueError, TypeError:
        return False
    return isinstance(parsed, dict)


def _tool_block_arguments_valid(block: Any) -> bool:
    if isinstance(block, CustomToolUseBlock):
        # Custom tools carry free-form input (a grammar), never JSON arguments.
        return True
    if not isinstance(block, (ToolUseBlock, ServerToolUseBlock)):
        return True
    extra = getattr(block, "extra", None)
    raw = extra.get("raw_arguments") if isinstance(extra, dict) else None
    if isinstance(raw, str):
        return _valid_json_object(raw)
    value = getattr(block, "input", None)
    if value is None or isinstance(value, dict):
        return True
    if isinstance(value, str):
        return _valid_json_object(value)
    return False


def extract_response_schema(request: Any) -> dict[str, Any] | None:
    """The JSON schema the request asked a structured response to satisfy, if any."""
    params = getattr(request, "params", None)
    response_format = getattr(params, "response_format", None) if params is not None else None
    if response_format is None:
        common = getattr(params, "common", None)
        response_format = getattr(common, "response_format", None) if common is not None else None
    if response_format is None:
        response_format = getattr(request, "response_format", None)
    if response_format is None:
        return None

    if isinstance(response_format, dict):
        format_type = response_format.get("type")
        wrapper = response_format.get("json_schema")
    else:
        format_type = getattr(response_format, "type", None)
        wrapper = getattr(response_format, "json_schema", None)
    if format_type != "json_schema" or not isinstance(wrapper, dict):
        return None
    inner = wrapper.get("schema") if isinstance(wrapper.get("schema"), dict) else wrapper
    return inner if isinstance(inner, dict) and inner else None


def _strip_json_fences(text: str) -> str:
    stripped = text.strip()
    match = re.prefixmatch(r"```(?:json)?\s*(.*?)\s*```$", stripped, re.DOTALL)
    return match.group(1).strip() if match else stripped


def _json_type_matches(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "null":
        return value is None
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, int | float) and not isinstance(value, bool)
    return True


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) != isinstance(right, bool):
        return False
    return left == right


def validate_json_schema(instance: Any, schema: Any, path: str = "$") -> list[str]:
    """Validate *instance* against a compact JSON Schema subset.

    Supports ``type``, ``enum``, ``const``, ``required``, ``properties``,
    ``additionalProperties``, ``items``, numeric/length bounds, and the
    ``allOf``/``anyOf``/``oneOf``/``not`` combinators. Returns a list of
    human-readable violations (empty when valid).
    """
    if schema is True:
        return []
    if schema is False:
        return [f"{path}: rejected by false schema"]
    if not isinstance(schema, dict):
        return []

    errors: list[str] = []

    expected_type = schema.get("type")
    if isinstance(expected_type, str):
        if not _json_type_matches(instance, expected_type):
            errors.append(f"{path}: expected {expected_type}")
    elif isinstance(expected_type, list) and not any(
        isinstance(item, str) and _json_type_matches(instance, item) for item in expected_type
    ):
        errors.append(f"{path}: expected one of {expected_type}")

    enum = schema.get("enum")
    if isinstance(enum, list) and not any(_json_equal(instance, candidate) for candidate in enum):
        errors.append(f"{path}: value is not in enum")

    if "const" in schema and not _json_equal(instance, schema["const"]):
        errors.append(f"{path}: value does not match const")

    if isinstance(instance, dict):
        required = schema.get("required")
        if isinstance(required, list):
            for key in required:
                if isinstance(key, str) and key not in instance:
                    errors.append(f"{path}: missing required property '{key}'")
        properties = schema.get("properties")
        properties = properties if isinstance(properties, dict) else {}
        for key, subschema in properties.items():
            if key in instance:
                errors.extend(validate_json_schema(instance[key], subschema, f"{path}.{key}"))
        additional = schema.get("additionalProperties")
        if additional is False:
            for key in instance:
                if key not in properties:
                    errors.append(f"{path}: unexpected property '{key}'")
        elif isinstance(additional, dict):
            for key, value in instance.items():
                if key not in properties:
                    errors.extend(validate_json_schema(value, additional, f"{path}.{key}"))
        min_props = schema.get("minProperties")
        if isinstance(min_props, int) and len(instance) < min_props:
            errors.append(f"{path}: fewer than {min_props} properties")
        max_props = schema.get("maxProperties")
        if isinstance(max_props, int) and len(instance) > max_props:
            errors.append(f"{path}: more than {max_props} properties")

    if isinstance(instance, list):
        items = schema.get("items")
        if isinstance(items, dict):
            for index, value in enumerate(instance):
                errors.extend(validate_json_schema(value, items, f"{path}[{index}]"))
        min_items = schema.get("minItems")
        if isinstance(min_items, int) and len(instance) < min_items:
            errors.append(f"{path}: fewer than {min_items} items")
        max_items = schema.get("maxItems")
        if isinstance(max_items, int) and len(instance) > max_items:
            errors.append(f"{path}: more than {max_items} items")

    if isinstance(instance, str):
        min_length = schema.get("minLength")
        if isinstance(min_length, int) and len(instance) < min_length:
            errors.append(f"{path}: shorter than {min_length} characters")
        max_length = schema.get("maxLength")
        if isinstance(max_length, int) and len(instance) > max_length:
            errors.append(f"{path}: longer than {max_length} characters")
        pattern = schema.get("pattern")
        if isinstance(pattern, str):
            try:
                if re.search(pattern, instance) is None:
                    errors.append(f"{path}: does not match pattern")
            except re.error:
                pass

    if isinstance(instance, int | float) and not isinstance(instance, bool):
        minimum = schema.get("minimum")
        if isinstance(minimum, int | float) and instance < minimum:
            errors.append(f"{path}: below minimum {minimum}")
        maximum = schema.get("maximum")
        if isinstance(maximum, int | float) and instance > maximum:
            errors.append(f"{path}: above maximum {maximum}")

    all_of = schema.get("allOf")
    if isinstance(all_of, list):
        for subschema in all_of:
            errors.extend(validate_json_schema(instance, subschema, path))
    any_of = schema.get("anyOf")
    if isinstance(any_of, list) and not any(
        not validate_json_schema(instance, subschema, path) for subschema in any_of
    ):
        errors.append(f"{path}: does not satisfy anyOf")
    one_of = schema.get("oneOf")
    if isinstance(one_of, list):
        matches = sum(
            1 for subschema in one_of if not validate_json_schema(instance, subschema, path)
        )
        if matches != 1:
            errors.append(f"{path}: does not satisfy exactly one of oneOf")
    if "not" in schema and not validate_json_schema(instance, schema["not"], path):
        errors.append(f"{path}: satisfies forbidden 'not' schema")

    return errors


def _schema_violation(text: str, schema: dict[str, Any]) -> bool:
    parsed_text = _strip_json_fences(text)
    try:
        parsed = json.loads(parsed_text)
    except ValueError, TypeError:
        return True
    return bool(validate_json_schema(parsed, schema))


def _is_template_refusal(text: str) -> bool:
    if not text or len(text) >= 200:
        return False
    lowered = text.strip().lower()
    return any(pattern.search(lowered) for pattern in _REFUSAL_PATTERNS)


def _truncation_reason(
    blocks: Sequence[Any],
    request: Any,
    cfg: Any,
    has_tool_call: bool,
    text: str | None = None,
) -> str | None:
    if _requests_structured_output(request):
        return "truncated_response"
    if has_tool_call:
        incomplete = any(
            not _tool_block_arguments_valid(block)
            for block in blocks
            if isinstance(block, (ToolUseBlock, ServerToolUseBlock))
        )
        return "truncated_response" if incomplete else None
    if bool_setting(cfg, "escalate_on_plain_text_length", False):
        return "truncated_response"
    plain_text = _text_of(blocks) if text is None else text
    if _looks_unfinished_text(plain_text):
        return "truncated_response"
    return None


def _stream_truncation_reason(
    request: Any,
    cfg: Any,
    tool_calls: dict[int, dict[str, str]],
    has_tool_call: bool,
    text: str = "",
) -> str | None:
    if _requests_structured_output(request):
        return "truncated_response"
    if has_tool_call:
        if any(not _valid_json_object(entry["arguments"]) for entry in tool_calls.values()):
            return "truncated_response"
        return None
    if bool_setting(cfg, "escalate_on_plain_text_length", False):
        return "truncated_response"
    if _looks_unfinished_text(text):
        return "truncated_response"
    return None


def _schema_reason(request: Any, text: str, cfg: Any, *, tool_call: bool) -> str | None:
    if tool_call or not bool_setting(cfg, "on_schema_violation", True):
        return None
    schema = extract_response_schema(request)
    if schema is not None and _schema_violation(text, schema):
        return "schema_violation"
    return None


def _refusal_reason(text: str, cfg: Any) -> str | None:
    if bool_setting(cfg, "on_refusal", False) and _is_template_refusal(text):
        return "refusal"
    return None


def _repetition_reason(text: str, cfg: Any, decision: Any) -> str | None:
    if not bool_setting(cfg, "on_repetition", True):
        return None
    repeated = detect_repetition(
        text,
        min_tokens=max(2, int_setting(cfg, "min_repetition_tokens", 120)),
        ngram=max(2, int_setting(cfg, "repetition_ngram", 5)),
        distinct_ratio=float_setting(cfg, "repetition_distinct_ratio", 0.55),
        loop_count=max(2, int_setting(cfg, "repetition_loop_count", 8)),
    )
    if repeated:
        return _conformal_gate("repetition_loop", cfg, decision)
    return None


def _low_confidence_reason(
    logprobs: Sequence[Any], cfg: Any, decision: Any, *, check: bool = True
) -> str | None:
    max_nll = getattr(cfg, "max_mean_nll", None)
    if (
        not check
        or not bool_setting(cfg, "on_low_confidence", True)
        or isinstance(max_nll, bool)
        or not isinstance(max_nll, int | float)
    ):
        return None
    stats = mean_negative_log_likelihood(logprobs)
    if stats is None:
        return None
    mean_nll, count = stats
    if count >= max(1, int_setting(cfg, "min_logprob_tokens", 16)) and mean_nll > max_nll:
        return _conformal_gate("low_confidence", cfg, decision)
    return None


def inspect_response(
    response: InternalResponse,
    *,
    request: Any,
    cfg: RoutingCascadeConfig,
    decision: Any = None,
) -> str | None:
    """Return the deterministic defect reason for *response*, or ``None``."""
    blocks = _response_blocks(response)
    text = _text_of(blocks)
    tool_call = _has_tool_block(blocks)
    has_visible_text = bool(text.strip()) or _has_refusal_text(blocks)

    if bool_setting(cfg, "on_empty", True) and not has_visible_text and not tool_call:
        return "empty"

    if bool_setting(cfg, "on_truncation", True) and _response_is_truncated(response):
        reason = _truncation_reason(blocks, request, cfg, tool_call, text=text)
        if reason is not None:
            return _conformal_gate(reason, cfg, decision)

    if bool_setting(cfg, "on_invalid_tool_args", True):
        for block in blocks:
            if not _tool_block_arguments_valid(block):
                return "invalid_tool_args"

    reason = _schema_reason(request, text, cfg, tool_call=tool_call)
    if reason is not None:
        return reason
    reason = _refusal_reason(text, cfg)
    if reason is not None:
        return reason
    reason = _repetition_reason(text, cfg, decision)
    if reason is not None:
        return reason
    return _low_confidence_reason(
        _response_logprob_values(response), cfg, decision, check=not tool_call
    )


def inspect_stream_chunks(
    chunks: Sequence[str | dict[str, Any]],
    chunk_parser: Any,
    request: Any,
    cfg: RoutingCascadeConfig,
    *,
    stream_started: bool | None = None,
    decision: Any = None,
) -> str | None:
    """Best-effort deterministic inspection of the prefetched stream window.

    Only OpenAI-shaped chunks are decodable by *chunk_parser*; other wire
    dialects return ``None`` unless the caller reports ``stream_started=False``
    (an empty stream is a deterministic failure on every protocol).
    """
    if stream_started is False:
        return "empty" if bool_setting(cfg, "on_empty", True) else None

    text_fragments: list[str] = []
    tool_calls: dict[int, dict[str, str]] = {}
    logprob_values: list[float] = []
    finish_reason: str | None = None
    parsed_any = False

    for chunk in chunks:
        if not isinstance(chunk, str | dict):
            continue
        payload = chunk_parser.parse_chunk(chunk)
        if not isinstance(payload, dict):
            continue
        choices = payload.get("choices")
        if not isinstance(choices, list):
            continue
        parsed_any = True
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta")
            if isinstance(delta, dict):
                content = delta.get("content")
                if isinstance(content, str) and content:
                    text_fragments.append(content)
                refusal = delta.get("refusal")
                if isinstance(refusal, str) and refusal:
                    text_fragments.append(refusal)
                raw_calls = delta.get("tool_calls")
                if isinstance(raw_calls, list):
                    for call in raw_calls:
                        if not isinstance(call, dict):
                            continue
                        index = call.get("index")
                        index = index if isinstance(index, int) else 0
                        entry = tool_calls.setdefault(
                            index, {"id": "", "name": "", "arguments": ""}
                        )
                        call_id = call.get("id")
                        if isinstance(call_id, str) and call_id:
                            entry["id"] = call_id
                        function = call.get("function")
                        if isinstance(function, dict):
                            name = function.get("name")
                            if isinstance(name, str) and name:
                                entry["name"] += name
                            arguments = function.get("arguments")
                            if isinstance(arguments, str):
                                entry["arguments"] += arguments
            logprobs = choice.get("logprobs")
            if logprobs is None and isinstance(delta, dict):
                logprobs = delta.get("logprobs")
            for entry in _choice_logprob_values(logprobs):
                value = _logprob_number(entry)
                if value is not None:
                    logprob_values.append(value)
            reason = choice.get("finish_reason")
            if isinstance(reason, str) and reason:
                finish_reason = reason

    if not parsed_any:
        return None

    text = "".join(text_fragments)
    has_tool_call = bool(tool_calls)
    if not text.strip() and not has_tool_call:
        return "empty" if bool_setting(cfg, "on_empty", True) else None

    if bool_setting(cfg, "on_truncation", True) and _is_truncated_finish_reason(finish_reason):
        truncated_reason = _stream_truncation_reason(
            request, cfg, tool_calls, has_tool_call, text=text
        )
        if truncated_reason is not None:
            return _conformal_gate(truncated_reason, cfg, decision)

    if has_tool_call:
        if finish_reason is not None and bool_setting(cfg, "on_invalid_tool_args", True):
            for entry in tool_calls.values():
                if not _valid_json_object(entry["arguments"]):
                    return "invalid_tool_args"
        # Arguments arrive incrementally: without a finish reason the call is
        # still incomplete, so a parse failure here would be a false positive.
        return None

    if finish_reason is not None:
        reason = _schema_reason(request, text, cfg, tool_call=False)
        if reason is not None:
            return reason
        reason = _refusal_reason(text, cfg)
        if reason is not None:
            return reason

    reason = _repetition_reason(text, cfg, decision)
    if reason is not None:
        return reason
    return _low_confidence_reason(logprob_values, cfg, decision)


def request_has_tool_results(request: Any) -> bool:
    """Whether the conversation already carries a tool result (a tool-loop step)."""
    conversation = getattr(request, "conversation", None)
    if conversation is None:
        return False
    messages = list(getattr(conversation, "messages", None) or [])
    messages.extend(getattr(conversation, "system_messages", None) or [])
    for message in messages:
        if getattr(message, "role", None) in ("tool", "function"):
            return True
        for block in getattr(message, "content", None) or []:
            if isinstance(block, ToolResultBlock):
                return True
    return False


def request_media_modalities(request: Any) -> frozenset[str]:
    """Modalities (image/audio/video) carried by the request's input blocks."""
    conversation = getattr(request, "conversation", None)
    if conversation is None:
        return frozenset()
    modalities: set[str] = set()
    messages = list(getattr(conversation, "messages", None) or [])
    messages.extend(getattr(conversation, "system_messages", None) or [])
    for message in messages:
        for block in getattr(message, "content", None) or []:
            if isinstance(block, ImageBlock):
                modalities.add("image")
            elif isinstance(block, AudioBlock):
                modalities.add("audio")
            elif isinstance(block, VideoBlock):
                modalities.add("video")
    return frozenset(modalities)


def current_routing_model(
    decision: Any,
    event_context: Any = None,
    request: Any = None,
) -> str | None:
    """The concrete model currently serving a routed request."""
    model = getattr(decision, "model", None) if decision is not None else None
    if isinstance(model, str) and model:
        return model
    model = getattr(event_context, "internal_model", None) if event_context is not None else None
    if isinstance(model, str) and model:
        return model
    model = getattr(request, "model", None) if request is not None else None
    return model if isinstance(model, str) and model else None


def _decision_tier_rank(decision: Any) -> int | None:
    tier = getattr(decision, "tier", None)
    if isinstance(tier, Tier):
        return _TIER_RANK.get(tier.value)
    if isinstance(tier, str):
        return _TIER_RANK.get(tier.strip().upper())
    return None


def can_cascade(
    *,
    cfg: Any,
    decision: Any,
    request: Any,
    requested_model: str | None,
    tried_models: Collection[str],
    escalations: int,
    allowed_models: Sequence[str] | None = None,
    pool: CandidatePool | None = None,
) -> bool:
    """Apply the deterministic guardrails around a cascade escalation."""
    if cfg is None or getattr(cfg, "enabled", None) is not True:
        return False
    if escalations >= max(1, int_setting(cfg, "max_escalations", 1)):
        return False
    if decision is None:
        return False

    # Only virtual-model auto/fast turns cascade; explicit and ``best`` requests
    # already carry a pinned or top-tier choice.
    mode = routing_mode_from_model(requested_model or "")
    if mode not in (RoutingMode.AUTO, RoutingMode.FAST):
        return False

    # API-key and routing allowlists are permissions, never relaxed.
    if allowed_models is not None:
        return False
    constraints = getattr(decision, "constraints", None)
    if constraints is not None:
        if getattr(constraints, "allowed_models", ()) or getattr(
            constraints, "allowed_providers", ()
        ):
            return False
        if getattr(constraints, "max_cost", None) is not None:
            return False

    max_tier = _TIER_RANK.get(str(getattr(cfg, "max_initial_tier", "MEDIUM")).strip().upper())
    lane = None
    if pool is not None:
        model = getattr(decision, "model", None)
        if isinstance(model, str):
            lane = pool.served_qualities.get(model)
    # A below-premium served lane can still step up even if the classifier
    # tier is COMPLEX; the top and unknown lanes keep the tier ceiling.
    if lane is None or quality_rank(lane) >= quality_rank(ServedQuality.PREMIUM):
        tier_rank = _decision_tier_rank(decision)
        if tier_rank is None or max_tier is None or tier_rank > max_tier:
            return False

    if request_has_tool_results(request):
        return False
    return not request_media_modalities(request)


def _pricing_key(pool: CandidatePool, model: str) -> tuple[float, float]:
    pricing = pool.pricing.get(model)
    if pricing is None:
        return (float("inf"), float("inf"))
    return (
        max(0.0, float(pricing.input_price) + float(pricing.output_price)),
        max(0.0, float(pricing.input_price)),
    )


def _served_quality_rank(pool: CandidatePool, decision: Any, model: str) -> int:
    quality = pool.served_qualities.get(model)
    if quality is not None:
        return quality_rank(quality)
    scorecards = getattr(decision, "candidate_scorecards", None) or []
    for scorecard in scorecards:
        if isinstance(scorecard, dict) and scorecard.get("model") == model:
            return quality_rank(scorecard.get("served_quality"))
    return 0


def select_escalation_target(
    *,
    current_model: str,
    pool: CandidatePool | None = None,
    config: Any = None,
    decision: Any = None,
    tried_models: Collection[str] = (),
    requires_tools: bool = False,
    required_media: frozenset[str] = frozenset(),
    mode: str | None = None,
    circuit_breaker: Any = None,
) -> str | None:
    """Pick the deterministic next model one served-quality tier up.

    Candidates come from the auto-eligible pool (circuit-breaker filtered) and
    must cover required tools/media, respect the mode's routing assignments,
    sit in the nearest higher served-quality lane, and never repeat a tried
    model. Within that lane the cheapest model wins, tie-broken by the routing
    score (descending) and model name for determinism.
    """
    if pool is None:
        if config is None:
            return None
        pool = build_candidate_pool(config, circuit_breaker=circuit_breaker)

    current_rank = _served_quality_rank(pool, decision, current_model)
    excluded = set(tried_models)
    excluded.add(current_model)

    candidates: list[tuple[int, str]] = []
    for model in pool.available_models:
        if model in excluded:
            continue
        rank = _served_quality_rank(pool, decision, model)
        if rank <= current_rank:
            continue
        if requires_tools and pool.tool_support.get(model, True) is False:
            continue
        if required_media and not required_media.issubset(
            pool.media_inputs.get(model, frozenset())
        ):
            continue
        if mode:
            assignments = pool.routing_assignments.get(model)
            if assignments and mode not in assignments:
                continue
        candidates.append((rank, model))

    if not candidates:
        return None
    next_rank = min(rank for rank, _ in candidates)
    lane = [model for rank, model in candidates if rank == next_rank]
    candidate_scores = getattr(decision, "candidate_scores", None)
    candidate_scores = candidate_scores if isinstance(candidate_scores, dict) else {}

    def _score_for(model: str) -> float | None:
        score = candidate_scores.get(model)
        if isinstance(score, int | float) and not isinstance(score, bool):
            return float(score)
        arm_scores = [
            float(value)
            for key, value in candidate_scores.items()
            if key.startswith(f"{model}@")
            and isinstance(value, int | float)
            and not isinstance(value, bool)
        ]
        return max(arm_scores) if arm_scores else None

    def sort_key(model: str) -> tuple[float, float, float, str]:
        price, input_price = _pricing_key(pool, model)
        score = _score_for(model)
        return (
            price,
            input_price,
            -score if score is not None else 0.0,
            model,
        )

    return min(lane, key=sort_key)


def allowed_models_for(context: Any, req: Any, decision: Any = None) -> list[str] | None:
    """The active model allowlist from request facts, context or the decision.

    Any present allowlist returns a list (possibly empty, a deny-all), which
    makes :func:`can_cascade` refuse escalation: permissions are never relaxed.
    """
    if req is not None:
        try:
            from llm_proxy.core.request_facts import facts_for

            facts_allowed = getattr(facts_for(req), "allowed_models", None)
            if isinstance(facts_allowed, list):
                return facts_allowed
        except Exception:  # noqa: BLE001 - request doubles may lack state
            pass
    context_allowed = getattr(context, "allowed_models", None)
    if isinstance(context_allowed, list):
        return context_allowed
    for container in (decision, getattr(decision, "constraints", None)):
        allowed = getattr(container, "allowed_models", None)
        if isinstance(allowed, list | tuple) and allowed:
            return list(allowed)
    return None


def plan_target_model(
    *,
    cfg: Any,
    decision: Any,
    request: Any,
    requested_model: str | None,
    allowed_models: Sequence[str] | None,
    config: Any,
    current_model: str,
    tried_models: Collection[str],
    escalations: int,
    circuit_breaker: Any = None,
    pool: CandidatePool | None = None,
) -> str | None:
    """Guard-check and select an escalation target, or return ``None``."""
    resolved_pool = pool
    if resolved_pool is None and config is not None:
        try:
            resolved_pool = build_candidate_pool(config, circuit_breaker=circuit_breaker)
        except Exception:  # noqa: BLE001 - cascade must never break the request path
            resolved_pool = None
    if not can_cascade(
        cfg=cfg,
        decision=decision,
        request=request,
        requested_model=requested_model,
        tried_models=tried_models,
        escalations=escalations,
        allowed_models=allowed_models,
        pool=resolved_pool,
    ):
        return None
    mode = routing_mode_from_model(requested_model or "")
    tools = getattr(request, "tools", None)
    requires_tools = isinstance(tools, list | tuple) and len(tools) > 0
    try:
        return select_escalation_target(
            current_model=current_model,
            pool=resolved_pool,
            config=config,
            decision=decision,
            tried_models=tried_models,
            requires_tools=requires_tools,
            required_media=request_media_modalities(request),
            mode=mode.value if mode is not None else None,
            circuit_breaker=circuit_breaker,
        )
    except Exception:  # noqa: BLE001 - cascade must never break the request path
        return None


async def load_cascade_config(context: Any) -> tuple[Any, Any] | None:
    """Read ``config.smart_routing.cascade`` when enabled, else ``None``."""
    config_manager = getattr(context, "config_manager", None)
    if config_manager is None:
        return None
    try:
        config = await config_manager.get_config()
    except Exception:  # noqa: BLE001 - a config read failure leaves cascade off
        return None
    cascade = getattr(getattr(config, "smart_routing", None), "cascade", None)
    if cascade is None or getattr(cascade, "enabled", None) is not True:
        return None
    return config, cascade


def _turn_cost_for_model(
    pool: CandidatePool,
    decision: Any,
    model: str,
    *,
    input_tokens: float = 1000.0,
    output_tokens: float = 1000.0,
    cached_input_tokens: float = 0.0,
) -> float:
    pricing = pool.pricing.get(model)
    if pricing is not None:
        return model_turn_cost(
            pricing,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_input_tokens=cached_input_tokens,
        )
    rank = _served_quality_rank(pool, decision, model)
    return 1.0 + 0.5 * max(0, rank)


def plan_expected_cost_direct_strong(
    *,
    cfg: Any,
    decision: Any,
    request: Any,
    requested_model: str | None,
    allowed_models: Sequence[str] | None,
    config: Any,
    current_model: str,
    circuit_breaker: Any = None,
) -> str | None:
    """Return a strong target when expected-cost comparison prefers it over weak-first.

    Compares the direct-strong turn cost with ``C_weak + p_fail * C_strong``
    using ``decision.escalation_prob`` as ``p_fail``. Falls back to quality-lane
    relative cost multipliers when the pool has no pricing for a model.
    """
    if decision is None or not bool_setting(cfg, "expected_cost_gate", False):
        return None
    p_fail = getattr(decision, "escalation_prob", None)
    if isinstance(p_fail, bool) or not isinstance(p_fail, int | float):
        return None
    p_fail = float(p_fail)
    if not 0.0 <= p_fail <= 1.0:
        return None
    try:
        pool = build_candidate_pool(config, circuit_breaker=circuit_breaker)
        target = plan_target_model(
            cfg=cfg,
            decision=decision,
            request=request,
            requested_model=requested_model,
            allowed_models=allowed_models,
            config=config,
            current_model=current_model,
            tried_models={current_model},
            escalations=0,
            circuit_breaker=circuit_breaker,
            pool=pool,
        )
        if target is None:
            return None
        weak_cost = _turn_cost_for_model(pool, decision, current_model)
        strong_cost = _turn_cost_for_model(pool, decision, target)
        if choose_direct_strong_vs_cascade(
            weak_cost,
            strong_cost,
            p_fail,
            min_savings=float_setting(cfg, "expected_cost_min_savings", 0.0),
        ):
            return target
    except Exception:  # noqa: BLE001 - cascade must never break the request path
        return None
    return None


@dataclass
class EscalationOutcome:
    """The rebuilt live attempt after an escalation swap."""

    adapter: Any
    request: Any
    model: str
    selection: Any


def _target_reasoning_effort(target_model_config: Any, decision: Any) -> str | None:
    effort_map = getattr(target_model_config, "routing_effort_by_tier", None)
    if not isinstance(effort_map, dict) or not effort_map:
        return None
    tier = getattr(decision, "tier", None)
    key = tier.value.lower() if isinstance(tier, Tier) else str(tier or "").strip().lower()
    effort = effort_map.get(key)
    return effort if isinstance(effort, str) and effort else None


def _decision_tier_str(decision: Any) -> str | None:
    tier = getattr(decision, "tier", None)
    if tier is None:
        return None
    raw = getattr(tier, "value", tier)
    text = str(raw).strip().lower()
    return text or None


def _record_cascade_note(
    *,
    context: Any,
    event_context: Any,
    reason: str,
    source_model: str,
    target_model: str,
    req: Any = None,
    record_source_failure: bool = True,
) -> str:
    note = f"cascade:{reason}->{target_model}"
    decision = getattr(context, "routing_decision", None)
    if decision is not None:
        with suppress(Exception):  # read-only decision doubles in tests
            decision.model = target_model
            decision.append_guardrail_note(note)

    if event_context is not None:
        metadata = getattr(event_context, "metadata", None)
        routing_meta = metadata.get("routing") if isinstance(metadata, dict) else None
        if isinstance(routing_meta, dict):
            routing_meta["resolved_model"] = target_model
            if decision is not None and hasattr(decision, "reasoning"):
                routing_meta["reasoning"] = decision.reasoning
            guardrail_meta = routing_meta.get("guardrail_notes")
            if isinstance(guardrail_meta, list):
                guardrail_meta.append(note)
            cascade_meta = routing_meta.get("cascade")
            if isinstance(cascade_meta, list):
                cascade_meta.append(note)
            else:
                routing_meta["cascade"] = [note]
    logger.debug(f"Cascade escalation for {source_model}: {note}")
    tier_str = _decision_tier_str(decision)
    task_type = getattr(decision, "task_type", None)
    if not isinstance(task_type, str) or not task_type:
        task_type = None

    # The serving model changed: next turn's continuity and the implicit
    # feedback tracker must point at the model that produced the answer.
    services = None
    if req is not None:
        with suppress(Exception):
            from llm_proxy.services import runtime_services

            services = runtime_services(req)
    old_orchestrator = getattr(context, "orchestrator", None)
    conversation_key = getattr(decision, "conversation_key", None) or getattr(
        old_orchestrator, "conversation_key", None
    )
    if services is not None and isinstance(conversation_key, str) and conversation_key:
        with suppress(Exception):
            from llm_proxy.routing.implicit_feedback import update_conversation_feedback_state
            from llm_proxy.routing.orchestrator import remember_session_model

            redis = getattr(old_orchestrator, "redis", None)
            remember_session_model(conversation_key, target_model, services=services, redis=redis)
            update_conversation_feedback_state(
                conversation_key,
                model=target_model,
                tier=tier_str,
                task_type=task_type,
                tracker=services.implicit_feedback_tracker(),
            )

    # Feed the under-tier failure back into the quality channel of the store:
    # HTTP succeeded (reliability stays intact), but answer quality failed.
    if services is not None and record_source_failure:
        with suppress(Exception):
            store = services.experience_store()
            if store is not None:
                store.apply_implicit_signal(
                    source_model,
                    0.05,
                    tier=tier_str,
                    task_type=task_type,
                )
    return note


async def escalate_model(
    *,
    target_model: str,
    reason: str,
    context: Any,
    req: Any,
    exit_stack: AsyncExitStack,
    current_adapter: Any,
    current_request: Any,
    raw_request_data: dict[str, Any],
    param_override_service: Any,
    event_context: Any | None = None,
    config: Any | None = None,
    record_source_failure: bool = True,
) -> EscalationOutcome | None:
    """Build, swap and register a stronger-model attempt for one cascade step.

    Reuses the fallback provider-swap seam so per-provider stages and parameter
    overrides are rebuilt for the target model, updates the visiting state and
    routing/audit metadata, and replaces ``context.orchestrator`` with the
    target model's selector so later fallback stays on the serving model.
    """
    from llm_proxy.config.types.model import DEFAULT_PROVIDER_SELECTION_STRATEGY
    from llm_proxy.core.constants import DEFAULT_MAX_FALLBACK_ATTEMPTS, DEFAULT_MAX_RETRIES
    from llm_proxy.core.processing.stages.fallback import (
        setup_fallback_provider,
        swap_adapters,
    )
    from llm_proxy.core.provider_keys import ProviderKeyRuntime
    from llm_proxy.core.provider_selector import ProviderSelector
    from llm_proxy.core.provider_stats import DEFAULT_LATENCY_KIND
    from llm_proxy.core.request_facts import facts_for

    if config is None:
        loaded = await load_cascade_config(context)
        if loaded is None:
            return None
        config, _cfg = loaded
    target_model_config = getattr(config, "models", {}).get(target_model)
    if target_model_config is None:
        return None
    if event_context is None:
        event_context = getattr(context, "event_context", None)

    old_orchestrator = getattr(context, "orchestrator", None)
    provider_configs = getattr(old_orchestrator, "provider_configs", None)
    if not isinstance(provider_configs, dict):
        provider_configs = getattr(config, "provider_configs", {}) or {}
    key_runtime = getattr(old_orchestrator, "key_runtime", None) or ProviderKeyRuntime()
    selector = ProviderSelector(
        model_config=target_model_config,
        provider_configs=provider_configs,
        key_runtime=key_runtime,
        max_fallback_attempts=getattr(
            old_orchestrator, "max_fallback_attempts", DEFAULT_MAX_FALLBACK_ATTEMPTS
        ),
        default_max_retries=getattr(old_orchestrator, "default_max_retries", DEFAULT_MAX_RETRIES),
        circuit_breaker=getattr(old_orchestrator, "circuit_breaker", None),
        strategy=getattr(old_orchestrator, "strategy", DEFAULT_PROVIDER_SELECTION_STRATEGY),
        model_name=target_model,
        conversation_key=getattr(old_orchestrator, "conversation_key", None),
        redis=getattr(old_orchestrator, "redis", None),
        stats_store=getattr(old_orchestrator, "stats_store", None),
        latency_kind=getattr(old_orchestrator, "latency_kind", DEFAULT_LATENCY_KIND),
    )
    prepare = getattr(selector, "prepare", None)
    if callable(prepare):
        with suppress(Exception):  # sticky resolution is optional
            await prepare()
    selection = selector.select_next_provider()
    if selection is None:
        return None

    decision = getattr(context, "routing_decision", None)
    previous_effort = getattr(decision, "reasoning_effort", None) if decision is not None else None
    if decision is not None:
        with suppress(Exception):
            decision.reasoning_effort = _target_reasoning_effort(target_model_config, decision)

    rebuild_source = copy.copy(current_request)
    wire_model = selection.provider_model_name or target_model
    with suppress(Exception):
        rebuild_source.model = wire_model
    try:
        result = await setup_fallback_provider(
            selection,
            req,
            rebuild_source,
            raw_request_data,
            context,
            param_override_service,
        )
    except Exception:  # noqa: BLE001 - keep the original attempt alive on cascade failure
        if decision is not None:
            with suppress(Exception):
                decision.reasoning_effort = previous_effort
        return None
    if result is None:
        if decision is not None:
            with suppress(Exception):
                decision.reasoning_effort = previous_effort
        return None
    new_adapter, new_request = result

    overrides = getattr(selection, "parameter_overrides", None) or {}
    if isinstance(overrides, dict) and "model" not in overrides:
        with suppress(Exception):
            new_request.model = wire_model

    await swap_adapters(exit_stack, current_adapter, new_adapter)
    process_request = getattr(context, "process_request", None)
    if process_request is not None:
        new_request = await process_request(new_request, new_adapter)

    if event_context is not None:
        set_recorder = getattr(new_adapter, "set_retry_recorder", None)
        if callable(set_recorder):
            set_recorder(event_context.retry_attempts.append)
        event_context.provider = selection.provider_name
        event_context.provider_key_id = getattr(selection, "api_key_id", None)
        event_context.provider_key_label = getattr(selection, "api_key_label", None)
        event_context.internal_model = target_model
        event_context.provider_model_name = wire_model

    with suppress(Exception):  # request doubles may lack state
        facts = facts_for(req)
        facts.provider = selection.provider_name
        facts.provider_type = getattr(new_adapter, "_adapter_type", None) or None
        facts.model = getattr(event_context, "model", None) or facts.model

    _record_cascade_note(
        context=context,
        event_context=event_context,
        reason=reason,
        source_model=getattr(decision, "model", None) or current_request.model,
        target_model=target_model,
        req=req,
        record_source_failure=record_source_failure,
    )
    context.orchestrator = selector
    return EscalationOutcome(
        adapter=new_adapter,
        request=new_request,
        model=target_model,
        selection=selection,
    )


__all__ = [
    "EscalationOutcome",
    "allowed_models_for",
    "can_cascade",
    "choose_direct_strong_vs_cascade",
    "conformal_escalation_threshold",
    "detect_repetition",
    "escalate_model",
    "expected_cascade_cost",
    "extract_response_schema",
    "inspect_response",
    "inspect_stream_chunks",
    "load_cascade_config",
    "mean_negative_log_likelihood",
    "model_turn_cost",
    "plan_expected_cost_direct_strong",
    "plan_target_model",
    "request_has_tool_results",
    "request_media_modalities",
    "select_escalation_target",
    "validate_json_schema",
]
