"""Realized cost-quality simulation over a concrete candidate pool.

Offline evaluation for the section-IV move from tier classification accuracy to
end-to-end policy comparison: each case carries empirical per-model outcomes
(realized quality, token counts, deterministic defect) and the simulator bills
every attempt with the pool's prices and the session's prompt-cache state.
Policies compared: the real router (with or without cascade), fixed-model
baselines, a two-model threshold sweep, and a per-turn oracle envelope.
"""

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import orjson

from llm_proxy.config.types.smart_routing import RoutingCascadeConfig
from llm_proxy.routing.api import classify, route
from llm_proxy.routing.cascade import plan_target_model
from llm_proxy.routing.config import DEFAULT_CONFIG
from llm_proxy.routing.model_experience import ModelExperienceStore
from llm_proxy.routing.types import (
    CandidatePool,
    ModelPricing,
    RoutingConstraints,
    RoutingDecision,
    RoutingMode,
    ServedQuality,
    Tier,
)

#: Default token counts when a case/outcome carries none.
DEFAULT_INPUT_TOKENS = 1000
DEFAULT_OUTPUT_TOKENS = 300

#: Default threshold grid for the two-model baseline sweep.
THRESHOLD_GRID: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)

#: Failed-check fallback when a case names neither a target tier nor a target quality.
DEFAULT_QUALITY_TARGET = 0.5

_TIER_TO_SERVED: frozendict[str, ServedQuality] = frozendict(
    {
        "SIMPLE": ServedQuality.ECONOMY,
        "MEDIUM": ServedQuality.BALANCED,
        "COMPLEX": ServedQuality.PREMIUM,
    }
)

_SERVED_RANK: frozendict[ServedQuality, int] = frozendict(
    {
        ServedQuality.ECONOMY: 0,
        ServedQuality.BALANCED: 1,
        ServedQuality.PREMIUM: 2,
    }
)

_TIER_RANK: frozendict[Tier, int] = frozendict({Tier.SIMPLE: 0, Tier.MEDIUM: 1, Tier.COMPLEX: 2})


@dataclass(frozen=True)
class ModelSimOutcome:
    """Empirical outcome of serving one prompt on one model.

    ``quality`` is a realized score in [0, 1] for this prompt (probe/eval), not
    a router tier guess. ``defective`` simulates an empty/schema/quality failure
    that triggers the deterministic cascade when enabled.
    """

    quality: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    cacheable_input_tokens: int | None = None
    defective: bool = False


@dataclass(frozen=True)
class PoolEvalCase:
    """One simulated turn: the prompt, its per-model outcomes and its target."""

    id: str
    messages: list[dict[str, Any]]
    outcomes: dict[str, ModelSimOutcome]
    target_tier: Tier | None = None
    target_quality: float | None = None
    input_tokens: int = DEFAULT_INPUT_TOKENS
    output_tokens: int = DEFAULT_OUTPUT_TOKENS
    cacheable_input_tokens: int = 0
    session_id: str | None = None
    escalation_prob: float | None = None


@dataclass(frozen=True)
class PoolModelSpec:
    """One pool model: its lane and per-1M-token prices."""

    name: str
    input_price: float
    output_price: float
    cached_input_price: float | None = None
    cache_write_price: float | None = None
    quality_tier: ServedQuality = ServedQuality.BALANCED
    quality_prior: float | None = None

    def resolved_cached_input_price(self) -> float:
        if self.cached_input_price is not None:
            return self.cached_input_price
        return 0.1 * self.input_price

    def resolved_cache_write_price(self) -> float:
        if self.cache_write_price is not None:
            return self.cache_write_price
        return self.input_price

    def turn_cost(
        self,
        *,
        input_tokens: int,
        output_tokens: int,
        cacheable_input_tokens: int = 0,
        cache_hit: bool = False,
    ) -> float:
        """Dollar cost of one attempt on this model.

        Cacheable tokens bill at the read price on a session hit and at the
        write price (default: fresh input price) on a miss; non-cacheable input
        always bills as fresh input.
        """
        cacheable = max(0, min(cacheable_input_tokens, input_tokens))
        fresh_input = max(0, input_tokens - cacheable)
        cache_price = (
            self.resolved_cached_input_price() if cache_hit else self.resolved_cache_write_price()
        )
        total = (
            fresh_input * self.input_price
            + cacheable * cache_price
            + max(0, output_tokens) * self.output_price
        )
        return total / 1_000_000.0


@dataclass(frozen=True)
class PolicySpec:
    """One simulated policy: its reported name and how it picks a model."""

    name: str
    kind: str  # "routing" | "fixed" | "threshold" | "oracle"
    mode: RoutingMode = RoutingMode.AUTO
    cascade: bool = False
    model: str | None = None
    weak: str | None = None
    strong: str | None = None
    tau: float | None = None


@dataclass(frozen=True)
class TurnSimulation:
    """Simulated outcome of one turn for one policy."""

    initial_model: str
    final_model: str
    quality: float
    cost: float
    billed_calls: int
    billed_models: tuple[str, ...]
    escalated: bool
    initial_cache_hit: bool
    passed: bool = True


@dataclass
class PolicyPoint:
    """Aggregated metrics for one policy over all simulated turns."""

    name: str
    kind: str
    mean_quality: float
    mean_cost: float
    total_cost: float
    mean_billed_calls: float
    failure_rate: float
    pass_rate: float
    escalation_rate: float
    cache_hit_rate: float
    n_turns: int
    frontier: bool = False
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "mean_quality": self.mean_quality,
            "mean_cost": self.mean_cost,
            "total_cost": self.total_cost,
            "mean_billed_calls": self.mean_billed_calls,
            "failure_rate": self.failure_rate,
            "pass_rate": self.pass_rate,
            "escalation_rate": self.escalation_rate,
            "cache_hit_rate": self.cache_hit_rate,
            "n_turns": self.n_turns,
            "frontier": self.frontier,
            "detail": self.detail,
        }


@dataclass
class ParetoReport:
    """Every policy's realized point, the non-dominated frontier and config."""

    policies: list[PolicyPoint]
    frontier: list[str]
    n_cases: int
    config: dict[str, Any] = field(default_factory=dict)

    def by_name(self, name: str) -> PolicyPoint:
        for point in self.policies:
            if point.name == name:
                return point
        raise KeyError(name)

    def quality_at_cost_budget(self, max_cost: float) -> float | None:
        return quality_at_cost_budget(self.policies, max_cost)

    def cost_at_quality_target(self, min_quality: float) -> float | None:
        return cost_at_quality_target(self.policies, min_quality)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_cases": self.n_cases,
            "config": self.config,
            "frontier": list(self.frontier),
            "policies": [point.to_dict() for point in self.policies],
        }


def _first(raw: Mapping[str, Any], *names: str) -> Any:
    for name in names:
        if name in raw:
            return raw[name]
    return None


def _parse_served_quality(value: Any) -> ServedQuality:
    if isinstance(value, ServedQuality):
        return value
    if value is None:
        return ServedQuality.BALANCED
    text = str(value).strip().lower()
    if text in _TIER_TO_SERVED:
        return _TIER_TO_SERVED[text]
    try:
        return ServedQuality(text)
    except ValueError as exc:
        raise ValueError(f"unknown quality tier {value!r}") from exc


def _parse_tier(value: Any) -> Tier | None:
    if value is None:
        return None
    if isinstance(value, Tier):
        return value
    text = str(value).strip().upper()
    if text not in _TIER_RANK:
        raise ValueError(f"target tier must be SIMPLE/MEDIUM/COMPLEX, got {value!r}")
    return Tier(text)


def _non_negative_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be numeric, got {value!r}")
    number = float(value)
    if number != number or number in (float("inf"), float("-inf")) or number < 0:
        raise ValueError(f"{name} must be finite and non-negative, got {value!r}")
    return number


def _token_count(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be numeric, got {value!r}")
    number = float(value)
    if number != number or number < 0:
        raise ValueError(f"{name} must be non-negative, got {value!r}")
    return int(number)


def _parse_outcome(raw: Mapping[str, Any], where: str) -> ModelSimOutcome:
    quality_raw = _first(raw, "quality", "score", "realized_quality")
    if quality_raw is None:
        raise ValueError(f"{where}: model outcome needs 'quality'")
    quality = _non_negative_float(quality_raw, f"{where}.quality")
    if quality > 1.0:
        raise ValueError(f"{where}.quality must be in [0, 1], got {quality!r}")
    input_raw = _first(raw, "input_tokens", "input")
    output_raw = _first(raw, "output_tokens", "output")
    cache_raw = _first(
        raw,
        "cacheable_input_tokens",
        "cached_input_tokens",
        "cacheable_tokens",
        "cached_tokens",
    )
    defective_raw = _first(raw, "defective", "fails_check", "failure", "defect")
    return ModelSimOutcome(
        quality=quality,
        input_tokens=None
        if input_raw is None
        else _token_count(input_raw, f"{where}.input_tokens"),
        output_tokens=(
            None if output_raw is None else _token_count(output_raw, f"{where}.output_tokens")
        ),
        cacheable_input_tokens=(
            None if cache_raw is None else _token_count(cache_raw, f"{where}.cacheable_tokens")
        ),
        defective=bool(defective_raw) if defective_raw is not None else False,
    )


def load_pool_cases(path: Path | str) -> list[PoolEvalCase]:
    """Load JSONL pool-evaluation cases with tolerant aliases."""
    source = Path(path)
    cases: list[PoolEvalCase] = []
    seen: set[str] = set()
    for lineno, line in enumerate(source.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        try:
            raw = orjson.loads(line)
        except orjson.JSONDecodeError as exc:
            raise ValueError(f"{source}:{lineno}: invalid JSON: {exc}") from exc
        if not isinstance(raw, dict):
            raise ValueError(f"{source}:{lineno}: case must be a JSON object")
        where = f"{source}:{lineno}"
        case_id = _first(raw, "id", "case_id") or f"case-{lineno}"
        if not isinstance(case_id, str):
            raise ValueError(f"{where}: 'id' must be a string")
        if case_id in seen:
            raise ValueError(f"{where}: duplicate case id {case_id!r}")
        seen.add(case_id)
        messages_raw = raw.get("messages")
        prompt_raw = raw.get("prompt")
        if isinstance(messages_raw, list) and messages_raw:
            messages = [dict(m) for m in messages_raw if isinstance(m, dict)]
        elif isinstance(prompt_raw, str) and prompt_raw:
            messages = [{"role": "user", "content": prompt_raw}]
        else:
            raise ValueError(f"{where}: case needs 'prompt' or non-empty 'messages'")
        outcomes_raw = _first(raw, "model_outcomes", "outcomes", "models")
        if not isinstance(outcomes_raw, dict) or not outcomes_raw:
            raise ValueError(f"{where}: 'model_outcomes' must be a non-empty object")
        outcomes = {
            str(model): _parse_outcome(
                value if isinstance(value, dict) else {"quality": value},
                f"{where}.model_outcomes.{model}",
            )
            for model, value in outcomes_raw.items()
        }
        target_quality_raw = _first(
            raw, "target_quality", "min_quality", "quality_target", "reference_quality"
        )
        target_quality = (
            None
            if target_quality_raw is None
            else _non_negative_float(target_quality_raw, f"{where}.target_quality")
        )
        input_raw = _first(raw, "input_tokens", "input")
        output_raw = _first(raw, "output_tokens", "output")
        cache_raw = _first(raw, "cacheable_input_tokens", "cached_input_tokens", "cacheable_tokens")
        session_raw = _first(raw, "session_id", "session")
        escalation_raw = _first(raw, "escalation_prob", "complexity")
        cases.append(
            PoolEvalCase(
                id=case_id,
                messages=messages,
                outcomes=outcomes,
                target_tier=_parse_tier(
                    _first(raw, "target_tier", "expected_tier", "reference_tier")
                ),
                target_quality=target_quality,
                input_tokens=(
                    DEFAULT_INPUT_TOKENS
                    if input_raw is None
                    else _token_count(input_raw, f"{where}.input_tokens")
                ),
                output_tokens=(
                    DEFAULT_OUTPUT_TOKENS
                    if output_raw is None
                    else _token_count(output_raw, f"{where}.output_tokens")
                ),
                cacheable_input_tokens=(
                    0 if cache_raw is None else _token_count(cache_raw, f"{where}.cacheable_tokens")
                ),
                session_id=None if session_raw is None else str(session_raw),
                escalation_prob=(
                    None
                    if escalation_raw is None
                    else _non_negative_float(escalation_raw, f"{where}.escalation_prob")
                ),
            )
        )
    if not cases:
        raise ValueError(f"{source}: no cases found")
    return cases


def load_pool_specs(path: Path | str) -> list[PoolModelSpec]:
    """Load pool JSON ``{"models": [...]}`` (or a bare list) into specs."""
    source = Path(path)
    raw = orjson.loads(source.read_text(encoding="utf-8"))
    entries = raw.get("models") if isinstance(raw, dict) else raw
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{source}: expected a non-empty 'models' list")
    specs: list[PoolModelSpec] = []
    seen: set[str] = set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"{source}: model #{index} must be an object")
        where = f"{source}:models[{index}]"
        name = _first(entry, "name", "model")
        if not isinstance(name, str) or not name:
            raise ValueError(f"{where}: 'name' must be a non-empty string")
        if name in seen:
            raise ValueError(f"{where}: duplicate model name {name!r}")
        seen.add(name)
        input_price = _non_negative_float(
            _first(entry, "input_price", "input"), f"{where}.input_price"
        )
        output_price = _non_negative_float(
            _first(entry, "output_price", "output"), f"{where}.output_price"
        )
        cached_raw = _first(entry, "cached_input_price", "cached_input", "cached_read_price")
        write_raw = _first(entry, "cache_write_price", "cache_write")
        prior_raw = _first(entry, "quality_prior", "prior")
        specs.append(
            PoolModelSpec(
                name=name,
                input_price=input_price,
                output_price=output_price,
                cached_input_price=(
                    None
                    if cached_raw is None
                    else _non_negative_float(cached_raw, f"{where}.cached_input_price")
                ),
                cache_write_price=(
                    None
                    if write_raw is None
                    else _non_negative_float(write_raw, f"{where}.cache_write_price")
                ),
                quality_tier=_parse_served_quality(
                    _first(entry, "quality_tier", "served_quality", "lane", "tier")
                ),
                quality_prior=(
                    None if prior_raw is None else _non_negative_float(prior_raw, f"{where}.prior")
                ),
            )
        )
    return specs


def build_pool(specs: Sequence[PoolModelSpec]) -> CandidatePool:
    """Build a real ``CandidatePool`` from the simulated pool specs."""
    models = [spec.name for spec in specs]
    return CandidatePool(
        available_models=models,
        pricing={
            spec.name: ModelPricing(
                spec.input_price,
                spec.output_price,
                cached_read_price=spec.resolved_cached_input_price(),
            )
            for spec in specs
        },
        served_qualities={spec.name: spec.quality_tier for spec in specs},
        routing_assignments={},
        media_inputs={name: frozenset({"image", "audio", "video"}) for name in models},
        quality_priors={
            spec.name: spec.quality_prior for spec in specs if spec.quality_prior is not None
        },
    )


def _synthetic_request() -> object:
    """Minimal request double for cascade guards (no tools, no media)."""

    class _SimRequest:
        tools = None
        conversation = None

    return _SimRequest()


def _tier_for_model(spec: PoolModelSpec) -> Tier:
    if spec.quality_tier is ServedQuality.ECONOMY:
        return Tier.SIMPLE
    if spec.quality_tier is ServedQuality.PREMIUM:
        return Tier.COMPLEX
    return Tier.MEDIUM


def _effective_models(
    specs: Sequence[PoolModelSpec],
    allowed_models: Sequence[str] | None,
) -> list[PoolModelSpec]:
    if allowed_models is None:
        return list(specs)
    allowed = set(allowed_models)
    selected = [spec for spec in specs if spec.name in allowed]
    if not selected:
        raise ValueError("allowed_models selects none of the pool models")
    return selected


def _case_token_counts(
    case: PoolEvalCase,
    outcome: ModelSimOutcome,
) -> tuple[int, int, int]:
    return (
        case.input_tokens if outcome.input_tokens is None else outcome.input_tokens,
        case.output_tokens if outcome.output_tokens is None else outcome.output_tokens,
        (
            case.cacheable_input_tokens
            if outcome.cacheable_input_tokens is None
            else outcome.cacheable_input_tokens
        ),
    )


def simulate_turn(
    case: PoolEvalCase,
    initial_model: str,
    *,
    specs_by_name: Mapping[str, PoolModelSpec],
    pool: CandidatePool,
    previous_model: str | None = None,
    cascade_enabled: bool = False,
    decision: RoutingDecision | None = None,
    requested_model: str = "auto",
    allowed_models: Sequence[str] | None = None,
    max_escalations: int = 1,
    max_initial_tier: str = "MEDIUM",
    target_quality_default: float = DEFAULT_QUALITY_TARGET,
) -> TurnSimulation:
    """Bill one turn for ``initial_model``, cascading on a defect if enabled.

    The initial attempt pays its own price (cache-read discount when the same
    model served this session's previous turn, cache-write otherwise). A
    defective response with cascade enabled escalates through the real
    ``plan_target_model`` guard/target selector; the target attempt is billed as
    a fresh cache miss on the new model and its realized quality is final.
    """
    if initial_model not in specs_by_name:
        raise ValueError(f"case {case.id!r}: model {initial_model!r} is not in the pool")
    if initial_model not in case.outcomes:
        raise ValueError(f"case {case.id!r}: missing outcome for model {initial_model!r}")

    cache_hit = previous_model == initial_model
    total_cost = 0.0
    billed_models: list[str] = []
    tried = {initial_model}
    escalations = 0

    def _bill(model: str, *, hit: bool) -> ModelSimOutcome:
        nonlocal total_cost
        outcome = case.outcomes.get(model)
        if outcome is None:
            raise ValueError(f"case {case.id!r}: missing outcome for model {model!r}")
        input_tokens, output_tokens, cacheable = _case_token_counts(case, outcome)
        total_cost += specs_by_name[model].turn_cost(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cacheable_input_tokens=cacheable,
            cache_hit=hit,
        )
        billed_models.append(model)
        return outcome

    current_model = initial_model
    current_outcome = _bill(current_model, hit=cache_hit)

    if cascade_enabled:
        tier_raw = str(max_initial_tier).strip().upper()
        if tier_raw not in ("SIMPLE", "MEDIUM"):
            raise ValueError(f"max_initial_tier must be SIMPLE or MEDIUM, got {max_initial_tier!r}")
        initial_tier: Literal["SIMPLE", "MEDIUM"] = "SIMPLE" if tier_raw == "SIMPLE" else "MEDIUM"
        cascade_cfg = RoutingCascadeConfig(
            enabled=True,
            max_escalations=max_escalations,
            max_initial_tier=initial_tier,
        )
        if decision is None:
            decision = RoutingDecision(
                model=initial_model,
                tier=_tier_for_model(specs_by_name[initial_model]),
            )
        request = _synthetic_request()
        while current_outcome.defective and escalations < max_escalations:
            target = plan_target_model(
                cfg=cascade_cfg,
                decision=decision,
                request=request,
                requested_model=requested_model,
                allowed_models=list(allowed_models) if allowed_models is not None else None,
                config=None,
                current_model=current_model,
                tried_models=tried,
                escalations=escalations,
                pool=pool,
            )
            if target is None:
                break
            escalations += 1
            tried.add(target)
            current_model = target
            # Switching models is a fresh cache miss on the target provider.
            current_outcome = _bill(current_model, hit=False)

    final_quality = current_outcome.quality
    passed = _turn_passes(
        case,
        final_model=current_model,
        quality=final_quality,
        specs_by_name=specs_by_name,
        target_quality_default=target_quality_default,
    )
    return TurnSimulation(
        initial_model=initial_model,
        final_model=current_model,
        quality=final_quality,
        cost=total_cost,
        billed_calls=len(billed_models),
        billed_models=tuple(billed_models),
        escalated=len(billed_models) > 1,
        initial_cache_hit=cache_hit,
        passed=passed,
    )


def _turn_passes(
    case: PoolEvalCase,
    *,
    final_model: str,
    quality: float,
    specs_by_name: Mapping[str, PoolModelSpec],
    target_quality_default: float,
) -> bool:
    if case.target_quality is not None:
        return quality + 1e-12 >= case.target_quality
    if case.target_tier is not None:
        served = specs_by_name[final_model].quality_tier
        return _SERVED_RANK[served] >= _TIER_RANK[case.target_tier]
    return quality + 1e-12 >= target_quality_default


def _case_escalation_prob(case: PoolEvalCase) -> float:
    """Case-supplied escalation probability, else the real classifier's value."""
    if case.escalation_prob is not None:
        return case.escalation_prob
    classification = classify(case.messages, None)
    escalation = classification.v2.escalation_prob
    if escalation is not None:
        return float(escalation)
    return float(classification.v2.complexity)


def default_policies(
    specs: Sequence[PoolModelSpec],
    *,
    mode: RoutingMode = RoutingMode.AUTO,
    cascade: bool = True,
    threshold_grid: Sequence[float] = THRESHOLD_GRID,
    allowed_models: Sequence[str] | None = None,
) -> list[PolicySpec]:
    """Policies compared by default: router, fixed models, threshold sweep, oracle."""
    effective = _effective_models(specs, allowed_models)
    policies = [PolicySpec(name=f"routing:{mode.value}", kind="routing", mode=mode)]
    if cascade:
        policies.append(
            PolicySpec(
                name=f"routing:{mode.value}+cascade",
                kind="routing",
                mode=mode,
                cascade=True,
            )
        )
    for spec in effective:
        policies.append(PolicySpec(name=f"fixed:{spec.name}", kind="fixed", model=spec.name))
    if len(effective) >= 2:
        ordered = sorted(
            effective,
            key=lambda spec: (spec.input_price + spec.output_price, spec.name),
        )
        weak, strong = ordered[0], ordered[-1]
        for tau in threshold_grid:
            policies.append(
                PolicySpec(
                    name=f"threshold:{weak.name}:{strong.name}:{tau:.2f}",
                    kind="threshold",
                    weak=weak.name,
                    strong=strong.name,
                    tau=float(tau),
                )
            )
    policies.append(PolicySpec(name="oracle", kind="oracle"))
    return policies


def _aggregate_policy(
    policy: PolicySpec,
    turns: Sequence[TurnSimulation],
) -> PolicyPoint:
    n = len(turns)
    total_cost = float(sum(turn.cost for turn in turns))
    detail: dict[str, Any] = {}
    if policy.kind == "routing":
        detail = {"mode": policy.mode.value, "cascade": policy.cascade}
    elif policy.kind == "fixed":
        detail = {"model": policy.model}
    elif policy.kind == "threshold":
        detail = {"weak": policy.weak, "strong": policy.strong, "tau": policy.tau}
    failure_rate = sum(0 if turn.passed else 1 for turn in turns) / n if n else 0.0
    return PolicyPoint(
        name=policy.name,
        kind=policy.kind,
        mean_quality=float(sum(turn.quality for turn in turns) / n) if n else 0.0,
        mean_cost=total_cost / n if n else 0.0,
        total_cost=total_cost,
        mean_billed_calls=(float(sum(turn.billed_calls for turn in turns) / n) if n else 0.0),
        failure_rate=failure_rate,
        pass_rate=1.0 - failure_rate,
        escalation_rate=(float(sum(1 for turn in turns if turn.escalated) / n) if n else 0.0),
        cache_hit_rate=(
            float(sum(1 for turn in turns if turn.initial_cache_hit) / n) if n else 0.0
        ),
        n_turns=n,
        detail=detail,
    )


def _point_cost(point: Any) -> float:
    if isinstance(point, Mapping):
        raw = point.get("mean_cost", point.get("cost"))
    else:
        raw = getattr(point, "mean_cost", getattr(point, "cost", None))
    if raw is None:
        raise ValueError("point is missing a cost field")
    return float(raw)


def _point_quality(point: Any) -> float:
    if isinstance(point, Mapping):
        raw = point.get("mean_quality", point.get("quality"))
    else:
        raw = getattr(point, "mean_quality", getattr(point, "quality", None))
    if raw is None:
        raise ValueError("point is missing a quality field")
    return float(raw)


def pareto_frontier(points: Sequence[Any]) -> list[Any]:
    """Non-dominated points under (minimize cost, maximize quality).

    A point is dominated when another has cost <= its cost and quality >= its
    quality with at least one strict inequality. Exact duplicates keep the first.
    Input order is preserved in the returned frontier.
    """
    costs = [_point_cost(point) for point in points]
    qualities = [_point_quality(point) for point in points]
    kept: list[int] = []
    for i in range(len(points)):
        dominated = False
        for j in range(len(points)):
            if i == j:
                continue
            better_or_equal = costs[j] <= costs[i] + 1e-12 and qualities[j] >= qualities[i] - 1e-12
            strictly_better = costs[j] < costs[i] - 1e-12 or qualities[j] > qualities[i] + 1e-12
            duplicate_earlier = (
                abs(costs[j] - costs[i]) <= 1e-12
                and abs(qualities[j] - qualities[i]) <= 1e-12
                and j < i
            )
            if better_or_equal and (strictly_better or duplicate_earlier):
                dominated = True
                break
        if not dominated:
            kept.append(i)
    return [points[i] for i in kept]


def quality_at_cost_budget(points: Sequence[Any], max_cost: float) -> float | None:
    """Highest mean quality among points costing at most ``max_cost``."""
    eligible = [point for point in points if _point_cost(point) <= max_cost + 1e-12]
    if not eligible:
        return None
    return max(_point_quality(point) for point in eligible)


def cost_at_quality_target(points: Sequence[Any], min_quality: float) -> float | None:
    """Lowest mean cost among points reaching at least ``min_quality``."""
    eligible = [point for point in points if _point_quality(point) >= min_quality - 1e-12]
    if not eligible:
        return None
    return min(_point_cost(point) for point in eligible)


def simulate(
    cases: Sequence[PoolEvalCase],
    specs: Sequence[PoolModelSpec],
    *,
    policies: Sequence[PolicySpec] | None = None,
    mode: RoutingMode = RoutingMode.AUTO,
    cascade: bool = True,
    seed: int | str = "routing-eval",
    mode_weights: dict[str, float] | None = None,
    allowed_models: Sequence[str] | None = None,
    max_escalations: int = 1,
    max_initial_tier: str = "MEDIUM",
    threshold_grid: Sequence[float] = THRESHOLD_GRID,
    target_quality_default: float = DEFAULT_QUALITY_TARGET,
) -> ParetoReport:
    """Run every policy over the same cases and return the Pareto report.

    Session continuity is keyed by ``session_id`` (or the case id when absent):
    a turn whose initial model matches the session's previous final model gets
    the prompt-cache read discount; a model switch or cascade target pays the
    cache-write price. Router policy uses a fresh seeded RNG and experience
    store per policy pass so results are deterministic.

    Oracle definition: for each turn it enumerates every allowed pool model as
    the initial choice (no cascade) and picks the attempt with the highest
    realized quality, breaking ties by lowest billed cost then model name. That
    is the maximal-quality endpoint of the true per-turn realized (cost,
    quality) envelope under the same pool and allowlist constraints.
    """
    if not cases:
        raise ValueError("simulate needs at least one case")
    if not specs:
        raise ValueError("simulate needs at least one pool model")
    specs_by_name = {spec.name: spec for spec in specs}
    if policies is None:
        policies = default_policies(
            specs,
            mode=mode,
            cascade=cascade,
            threshold_grid=threshold_grid,
            allowed_models=allowed_models,
        )
    pool = build_pool(specs)
    effective = _effective_models(specs, allowed_models)

    threshold_probs: dict[str, float] = {}
    if any(policy.kind == "threshold" for policy in policies):
        threshold_probs = {case.id: _case_escalation_prob(case) for case in cases}

    report_policies: list[PolicyPoint] = []
    for policy in policies:
        rng = random.Random(f"{seed}:{policy.name}")
        store = ModelExperienceStore()
        session_last_model: dict[str, str] = {}
        turns: list[TurnSimulation] = []
        for case in cases:
            session_key = case.session_id or f"__case__:{case.id}"
            previous = session_last_model.get(session_key)
            decision: RoutingDecision | None = None
            cascade_enabled = False
            if policy.kind == "routing":
                constraints = (
                    RoutingConstraints(allowed_models=tuple(allowed_models))
                    if allowed_models is not None
                    else None
                )
                decision = route(
                    messages=case.messages,
                    features=None,
                    pool=pool,
                    mode=policy.mode,
                    config=DEFAULT_CONFIG,
                    experience_store=store,
                    previous_model=previous,
                    rng=rng,
                    mode_weights=mode_weights,
                    constraints=constraints,
                )
                initial_model = decision.model
                cascade_enabled = policy.cascade
            elif policy.kind == "fixed":
                assert policy.model is not None
                initial_model = policy.model
            elif policy.kind == "threshold":
                assert (
                    policy.weak is not None and policy.strong is not None and policy.tau is not None
                )
                prob = threshold_probs[case.id]
                initial_model = policy.strong if prob >= policy.tau else policy.weak
            elif policy.kind == "oracle":
                candidates = [
                    simulate_turn(
                        case,
                        spec.name,
                        specs_by_name=specs_by_name,
                        pool=pool,
                        previous_model=previous,
                        cascade_enabled=False,
                        requested_model=policy.mode.value,
                        allowed_models=allowed_models,
                        max_escalations=max_escalations,
                        max_initial_tier=max_initial_tier,
                        target_quality_default=target_quality_default,
                    )
                    for spec in effective
                ]
                best = min(candidates, key=lambda t: (-t.quality, t.cost, t.initial_model))
                initial_model = best.initial_model
                # Reuse the already-billed best attempt.
                turns.append(best)
                session_last_model[session_key] = best.final_model
                continue
            else:
                raise ValueError(f"unknown policy kind {policy.kind!r}")
            turn = simulate_turn(
                case,
                initial_model,
                specs_by_name=specs_by_name,
                pool=pool,
                previous_model=previous,
                cascade_enabled=cascade_enabled,
                decision=decision,
                requested_model=policy.mode.value,
                allowed_models=allowed_models,
                max_escalations=max_escalations,
                max_initial_tier=max_initial_tier,
                target_quality_default=target_quality_default,
            )
            turns.append(turn)
            session_last_model[session_key] = turn.final_model
        report_policies.append(_aggregate_policy(policy, turns))

    frontier_points = pareto_frontier(report_policies)
    frontier_ids = {id(point) for point in frontier_points}
    for point in report_policies:
        point.frontier = id(point) in frontier_ids
    return ParetoReport(
        policies=report_policies,
        frontier=[point.name for point in report_policies if point.frontier],
        n_cases=len(cases),
        config={
            "mode": mode.value,
            "cascade": cascade,
            "seed": seed,
            "allowed_models": list(allowed_models) if allowed_models is not None else None,
            "max_escalations": max_escalations,
            "max_initial_tier": max_initial_tier,
            "threshold_grid": list(threshold_grid),
            "model": "realized cost-quality simulation over a concrete candidate pool",
        },
    )


def demo_pool_specs() -> list[PoolModelSpec]:
    """Tiny three-lane pool used when no pool file is supplied."""
    return [
        PoolModelSpec(
            name="demo-weak",
            input_price=0.15,
            output_price=0.60,
            quality_tier=ServedQuality.ECONOMY,
        ),
        PoolModelSpec(
            name="demo-mid",
            input_price=1.00,
            output_price=4.00,
            quality_tier=ServedQuality.BALANCED,
        ),
        PoolModelSpec(
            name="demo-strong",
            input_price=5.00,
            output_price=25.00,
            quality_tier=ServedQuality.PREMIUM,
        ),
    ]


def demo_cases() -> list[PoolEvalCase]:
    """Synthetic cases mixing easy turns, a cascade turn and a shared session."""
    simple = [{"role": "user", "content": "What is the capital of France?"}]
    complex_ask = [
        {
            "role": "user",
            "content": "Prove that there are no positive integer solutions to x^3 + y^3 = z^3.",
        }
    ]
    return [
        PoolEvalCase(
            id="s1-turn1",
            messages=simple,
            target_tier=Tier.SIMPLE,
            target_quality=0.7,
            input_tokens=1200,
            output_tokens=150,
            cacheable_input_tokens=900,
            session_id="s1",
            outcomes={
                "demo-weak": ModelSimOutcome(0.92),
                "demo-mid": ModelSimOutcome(0.95),
                "demo-strong": ModelSimOutcome(0.97),
            },
        ),
        PoolEvalCase(
            id="s1-turn2",
            messages=simple,
            target_tier=Tier.SIMPLE,
            target_quality=0.7,
            input_tokens=1500,
            output_tokens=150,
            cacheable_input_tokens=1200,
            session_id="s1",
            outcomes={
                "demo-weak": ModelSimOutcome(0.91),
                "demo-mid": ModelSimOutcome(0.95),
                "demo-strong": ModelSimOutcome(0.97),
            },
        ),
        PoolEvalCase(
            id="cascade-turn",
            messages=simple,
            target_quality=0.75,
            input_tokens=1600,
            output_tokens=700,
            cacheable_input_tokens=800,
            outcomes={
                "demo-weak": ModelSimOutcome(0.10, defective=True),
                "demo-mid": ModelSimOutcome(0.82),
                "demo-strong": ModelSimOutcome(0.96),
            },
        ),
        PoolEvalCase(
            id="hard-direct",
            messages=complex_ask,
            target_tier=Tier.COMPLEX,
            target_quality=0.9,
            input_tokens=1600,
            output_tokens=700,
            cacheable_input_tokens=800,
            outcomes={
                "demo-weak": ModelSimOutcome(0.20),
                "demo-mid": ModelSimOutcome(0.65),
                "demo-strong": ModelSimOutcome(0.95),
            },
        ),
    ]


def render_summary(report: ParetoReport) -> str:
    """Compact fixed-width summary table of every policy and its frontier flag."""
    header = (
        f"{'policy':<42} {'cost/req':>10} {'quality':>8} "
        f"{'pass':>7} {'calls':>6} {'cache':>6} {'frontier':>8}"
    )
    lines = [header, "-" * len(header)]
    for point in report.policies:
        lines.append(
            f"{point.name:<42} {point.mean_cost:>10.6f} {point.mean_quality:>8.3f} "
            f"{point.pass_rate:>7.3f} {point.mean_billed_calls:>6.2f} "
            f"{point.cache_hit_rate:>6.3f} {'yes' if point.frontier else 'no':>8}"
        )
    lines.append("")
    lines.append("frontier: " + (", ".join(report.frontier) if report.frontier else "(empty)"))
    return "\n".join(lines)
