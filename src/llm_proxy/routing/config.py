from llm_proxy.routing.types import (
    BanditConfig,
    ModeConfig,
    RoutingConfig,
    RoutingMode,
    SelectionWeights,
    Tier,
)

VIRTUAL_MODEL_IDS: frozendict[RoutingMode, str] = frozendict(
    {
        RoutingMode.AUTO: "auto",
        RoutingMode.FAST: "fast",
        RoutingMode.BEST: "best",
    }
)


def bool_setting(cfg: object, name: str, default: bool) -> bool:
    value = getattr(cfg, name, default) if cfg is not None else default
    return value if isinstance(value, bool) else default


def int_setting(cfg: object, name: str, default: int) -> int:
    value = getattr(cfg, name, default) if cfg is not None else default
    if isinstance(value, bool) or not isinstance(value, int):
        return default
    return value


def float_setting(cfg: object, name: str, default: float) -> float:
    value = getattr(cfg, name, default) if cfg is not None else default
    if isinstance(value, bool) or not isinstance(value, int | float):
        return default
    return float(value)


def mapping_setting(cfg: object, name: str) -> dict[str, float] | None:
    value = getattr(cfg, name, None) if cfg is not None else None
    if not isinstance(value, dict):
        return None
    return {
        str(key): float(item)
        for key, item in value.items()
        if isinstance(item, int | float) and not isinstance(item, bool)
    }


def routing_mode_from_model(model_id: str) -> RoutingMode | None:
    """Resolve a model ID string to a RoutingMode, or None if not a virtual model."""
    normalized = (model_id or "").strip().lower()
    for mode, virtual_model in VIRTUAL_MODEL_IDS.items():
        if normalized == virtual_model:
            return mode
    return None


DEFAULT_CONFIG = RoutingConfig(
    version="5.0",
    modes={
        RoutingMode.AUTO: ModeConfig(
            selection=SelectionWeights(
                editorial=0.34,
                cost=0.14,
                latency=0.08,
                reliability=0.10,
                cache_affinity=0.11,
                quality_alignment=0.10,
                continuity=0.06,
            ),
            bandit=BanditConfig(
                enabled=True,
                reward_weight=0.10,
                exploration_weight=0.16,
                warmup_pulls=2,
                min_samples_for_guardrail=3,
                min_reliability=0.25,
                max_cost_ratio=2.8,
                enabled_tiers=(Tier.SIMPLE, Tier.MEDIUM, Tier.COMPLEX),
            ),
        ),
        RoutingMode.FAST: ModeConfig(
            selection=SelectionWeights(
                editorial=0.20,
                cost=0.26,
                latency=0.18,
                reliability=0.13,
                cache_affinity=0.08,
                quality_alignment=0.06,
                continuity=0.04,
            ),
            bandit=BanditConfig(
                enabled=True,
                reward_weight=0.08,
                exploration_weight=0.18,
                warmup_pulls=3,
                min_samples_for_guardrail=3,
                min_reliability=0.30,
                max_cost_ratio=1.7,
                enabled_tiers=(Tier.SIMPLE, Tier.MEDIUM, Tier.COMPLEX),
            ),
        ),
        RoutingMode.BEST: ModeConfig(
            selection=SelectionWeights(
                editorial=0.48,
                cost=0.04,
                latency=0.06,
                reliability=0.12,
                cache_affinity=0.08,
                quality_alignment=0.12,
                continuity=0.08,
            ),
            bandit=BanditConfig(
                enabled=True,
                reward_weight=0.06,
                exploration_weight=0.08,
                warmup_pulls=1,
                min_samples_for_guardrail=4,
                min_reliability=0.35,
                max_cost_ratio=2.2,
                enabled_tiers=(Tier.SIMPLE, Tier.MEDIUM, Tier.COMPLEX),
            ),
        ),
    },
)


def _get_mode_config(config: RoutingConfig, mode: RoutingMode) -> ModeConfig:
    return config.modes.get(mode, config.modes.get(RoutingMode.AUTO, ModeConfig()))


def get_selection_weights(config: RoutingConfig, mode: RoutingMode) -> SelectionWeights:
    return _get_mode_config(config, mode).selection


def get_bandit_config(config: RoutingConfig, mode: RoutingMode) -> BanditConfig:
    return _get_mode_config(config, mode).bandit
