"""Multi-key selection: key ring ordering, weighted rotation, cooldown and failover."""

import random
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import SecretStr

from llm_proxy.config.types.model import ModelConfig, ModelProviderConfig
from llm_proxy.config.types.provider import ProviderApiKeyConfig, ProviderConfig
from llm_proxy.core.circuit_breaker import CircuitBreakerConfig, CircuitBreakerStore
from llm_proxy.core.exceptions import ProviderError
from llm_proxy.core.processing.stages.fallback import FallbackAction, plan_fallback
from llm_proxy.core.provider_keys import (
    ProviderKeyRuntime,
    cooldown_seconds_for,
    key_slots_from_provider,
    provider_key_available,
)
from llm_proxy.core.provider_selector import ProviderSelector


def _key(key_id, secret, *, label=None, weight=1.0, enabled=True):
    return ProviderApiKeyConfig(
        id=key_id,
        label=label,
        api_key=SecretStr(secret),
        weight=weight,
        enabled=enabled,
    )


def _provider(*keys, legacy=""):
    return ProviderConfig(
        type="openai",
        api_key=SecretStr(legacy),
        api_keys=list(keys),
    )


def _error(status_code, message="failed", original_error=None):
    return ProviderError(
        message=message,
        error_type="api_error",
        status_code=status_code,
        original_error=original_error,
    )


def test_key_slots_order_by_id_and_filter_disabled_and_empty():
    config = _provider(
        _key(3, "k3", label="third"),
        _key(1, "k1", label="first"),
        _key(2, "k2", enabled=False),
        _key(4, "", label="empty"),
        legacy="mirror",
    )
    slots = key_slots_from_provider(config)
    assert [slot.id for slot in slots] == [1, 3]
    assert [slot.api_key for slot in slots] == ["k1", "k3"]
    assert slots[0].label == "first"


def test_legacy_key_shorthand_is_synthesized_when_no_key_rows():
    slots = key_slots_from_provider(ProviderConfig(type="openai", api_key=SecretStr("legacy")))
    assert len(slots) == 1
    assert slots[0].id is None
    assert slots[0].api_key == "legacy"
    assert slots[0].ring_key == "legacy"
    assert key_slots_from_provider(ProviderConfig(type="ollama")) == ()


def test_disabled_rows_do_not_resurrect_the_legacy_mirror():
    config = _provider(_key(1, "k1", enabled=False), legacy="mirror")
    assert key_slots_from_provider(config) == ()
    runtime = ProviderKeyRuntime()
    assert not provider_key_available(runtime, "p", config)


def test_cooldown_seconds_for_status_classes_and_retry_after():
    rng = random.Random(1)
    assert 810 <= cooldown_seconds_for(401, rng=rng) <= 990
    assert 810 <= cooldown_seconds_for(403, rng=rng) <= 990
    assert 270 <= cooldown_seconds_for(402, rng=rng) <= 330
    assert cooldown_seconds_for(429, "120", rng=rng) == 120
    assert cooldown_seconds_for(429, "9999", rng=rng) == 1800
    assert 54 <= cooldown_seconds_for(429, "0", rng=rng) <= 66
    future = (datetime.now(UTC) + timedelta(seconds=45)).strftime("%a, %d %b %Y %H:%M:%S GMT")
    parsed = cooldown_seconds_for(429, future, rng=rng)
    assert 35 <= parsed <= 50
    assert cooldown_seconds_for(500, rng=rng) == 0
    assert cooldown_seconds_for(400, rng=rng) == 0


def test_runtime_cooldown_expires_and_prunes():
    now = [1000.0]
    runtime = ProviderKeyRuntime(clock=lambda: now[0], rng=random.Random(2))
    slots = key_slots_from_provider(_provider(_key(1, "k1")))
    ttl = runtime.record_failure("p", slots[0], 401)
    assert ttl > 0
    assert runtime.is_cooling("p", 1)
    assert runtime.get_state("p", 1).status_code == 401
    now[0] += ttl + 1
    assert not runtime.is_cooling("p", 1)
    assert runtime.get_state("p", 1) is None


def test_rendezvous_order_is_sticky_per_conversation_and_weighted():
    config = _provider(_key(1, "k1", weight=2.0), _key(2, "k2", weight=1.0))
    slots = key_slots_from_provider(config)
    runtime = ProviderKeyRuntime(clock=lambda: 100.0)

    first = [slot.id for slot in runtime.order_keys("p", slots, "conv-a")]
    second = [slot.id for slot in runtime.order_keys("p", slots, "conv-a")]
    assert first == second

    counts = {1: 0, 2: 0}
    for index in range(300):
        head = runtime.order_keys("p", slots, f"conversation-{index}")[0]
        counts[head.id] += 1
    assert counts[1] > counts[2] * 1.5


def test_smooth_weighted_round_robin_rotates_without_conversation():
    config = _provider(_key(1, "k1"), _key(2, "k2"))
    slots = key_slots_from_provider(config)
    runtime = ProviderKeyRuntime(clock=lambda: 100.0)
    heads = [runtime.order_keys("p", slots)[0].id for _ in range(4)]
    assert heads == [1, 2, 1, 2]

    weighted = _provider(_key(1, "k1", weight=2.0), _key(2, "k2", weight=1.0))
    weighted_slots = key_slots_from_provider(weighted)
    weighted_runtime = ProviderKeyRuntime(clock=lambda: 100.0)
    counts = {1: 0, 2: 0}
    for _ in range(6):
        head = weighted_runtime.order_keys("p", weighted_slots)[0]
        counts[head.id] += 1
    assert counts == {1: 4, 2: 2}


def test_read_only_key_order_peeks_without_advancing_rotation_state():
    config = _provider(_key(1, "k1"), _key(2, "k2"))
    slots = key_slots_from_provider(config)
    runtime = ProviderKeyRuntime(clock=lambda: 100.0)

    assert runtime.order_keys("p", slots, advance=False)[0].id == 1
    assert runtime.order_keys("p", slots, advance=False)[0].id == 1
    # The read-only peeks did not consume a rotation slot.
    assert [runtime.order_keys("p", slots)[0].id for _ in range(2)] == [1, 2]


def test_zero_weight_key_is_last_resort_only():
    config = _provider(_key(1, "positive", weight=1.0), _key(2, "zero", weight=0.0))
    slots = key_slots_from_provider(config)
    runtime = ProviderKeyRuntime(clock=lambda: 100.0)
    assert runtime.order_keys("p", slots)[0].id == 1
    assert runtime.order_keys("p", slots, "conv")[0].id == 1

    runtime.record_failure("p", slots[0], 401)
    assert runtime.order_keys("p", slots)[0].id == 2
    assert runtime.order_keys("p", slots, "conv")[0].id == 2


def test_sync_providers_prunes_removed_keys_and_resets_changed_rings():
    config = _provider(_key(1, "k1"), _key(2, "k2"))
    slots = key_slots_from_provider(config)
    runtime = ProviderKeyRuntime(clock=lambda: 100.0)
    assert runtime.order_keys("p", slots)[0].id == 1
    runtime.record_failure("p", slots[0], 401)
    assert runtime.is_cooling("p", 1)

    runtime.sync_providers({"p": _provider(_key(2, "k2"))})
    assert not runtime.is_cooling("p", 1)

    # Same ring keeps the round-robin state: the second call moves to key 2.
    runtime.sync_providers({"p": config})
    runtime.order_keys("p", slots)
    runtime.sync_providers({"p": config})
    assert runtime.order_keys("p", slots)[0].id == 2

    # A weight change resets the rotation state: the fresh head is key 1 again.
    runtime.sync_providers({"p": _provider(_key(1, "k1", weight=2.0), _key(2, "k2"))})
    weighted_slots = key_slots_from_provider(_provider(_key(1, "k1", weight=2.0), _key(2, "k2")))
    assert runtime.order_keys("p", weighted_slots)[0].id == 1


def _selector(provider_config, *, providers=None, runtime=None, **kwargs):
    providers = providers or [ModelProviderConfig(provider="p", priority=1)]
    return ProviderSelector(
        model_config=ModelConfig(providers=providers, model_name="m"),
        provider_configs={"p": provider_config},
        key_runtime=runtime or ProviderKeyRuntime(clock=lambda: 100.0),
        **kwargs,
    )


def test_selector_returns_resolved_key_and_selection_follows_key_order():
    config = _provider(_key(1, "k1", label="first"), _key(2, "k2", label="second"))
    runtime = ProviderKeyRuntime(clock=lambda: 100.0)
    selector = _selector(config, runtime=runtime, conversation_key="conv-1")
    result = selector.select_next_provider()
    assert result is not None
    assert result.api_key in ("k1", "k2")
    assert result.api_key_id in (1, 2)
    assert result.api_key_label in ("first", "second")

    # Same conversation always picks the same head on a fresh selector.
    again = _selector(config, runtime=runtime, conversation_key="conv-1").select_next_provider()
    assert again is not None
    assert again.api_key_id == result.api_key_id


def test_key_level_failure_rotates_key_without_consuming_fallback_budget():
    config = _provider(_key(1, "k1"), _key(2, "k2"))
    runtime = ProviderKeyRuntime(clock=lambda: 100.0, rng=random.Random(1))
    breaker = CircuitBreakerStore(CircuitBreakerConfig(failure_threshold=1))
    selector = _selector(
        config,
        runtime=runtime,
        circuit_breaker=breaker,
        max_fallback_attempts=1,
    )
    first = selector.select_next_provider()
    assert first is not None
    error = _error(401)
    decision = plan_fallback(error, selector, "p")
    assert decision.action is FallbackAction.RETRY_NEXT_KEY
    selector.record_key_failure(error, 401)
    second = selector.select_next_key()
    assert second is not None
    assert second.api_key_id != first.api_key_id
    assert len(selector.state.attempts) == 1
    assert selector.state.key_attempts[-1]["status_code"] == 401
    # Key-level failures must not open the mapping breaker.
    assert breaker.is_available(selector.state.last_selected_key or "")
    assert not selector.has_next_key()


def test_provider_level_error_falls_back_to_next_provider():
    good = _provider(_key(1, "k1"), _key(2, "k2"))
    other = _provider(_key(3, "k3"))
    model = ModelConfig(
        providers=[
            ModelProviderConfig(provider="p", priority=2),
            ModelProviderConfig(provider="q", priority=1),
        ],
        model_name="m",
    )
    selector = ProviderSelector(
        model_config=model,
        provider_configs={"p": good, "q": other},
        key_runtime=ProviderKeyRuntime(clock=lambda: 100.0),
    )
    selector.select_next_provider()
    decision = plan_fallback(_error(500), selector, "p")
    assert decision.action is FallbackAction.RETRY_NEXT_PROVIDER
    selector.record_last_failure(500)
    next_provider = selector.select_next_provider()
    assert next_provider is not None
    assert next_provider.provider_name == "q"


def test_all_keys_cooling_skips_the_mapping():
    config = _provider(_key(1, "k1"), _key(2, "k2"))
    other = _provider(_key(3, "k3"))
    runtime = ProviderKeyRuntime(clock=lambda: 100.0, rng=random.Random(1))
    for slot in key_slots_from_provider(config):
        runtime.record_failure("p", slot, 401)
    model = ModelConfig(
        providers=[
            ModelProviderConfig(provider="p", priority=2),
            ModelProviderConfig(provider="q", priority=1),
        ],
        model_name="m",
    )
    selector = ProviderSelector(
        model_config=model,
        provider_configs={"p": config, "q": other},
        key_runtime=runtime,
    )
    result = selector.select_next_provider()
    assert result is not None
    assert result.provider_name == "q"
    assert result.api_key == "k3"


def test_all_disabled_keys_make_provider_unavailable():
    config = _provider(_key(1, "k1", enabled=False))
    selector = _selector(config, runtime=ProviderKeyRuntime(clock=lambda: 100.0))
    assert selector.select_next_provider() is None


def test_last_key_failure_falls_back_or_aborts():
    single = _provider(_key(1, "k1"))
    selector = _selector(single, runtime=ProviderKeyRuntime(clock=lambda: 100.0))
    selector.select_next_provider()
    assert plan_fallback(_error(401), selector, "p").action is FallbackAction.ABORT

    other = _provider(_key(2, "k2"))
    model = ModelConfig(
        providers=[
            ModelProviderConfig(provider="p", priority=2),
            ModelProviderConfig(provider="q", priority=1),
        ],
        model_name="m",
    )
    multi = ProviderSelector(
        model_config=model,
        provider_configs={"p": single, "q": other},
        key_runtime=ProviderKeyRuntime(clock=lambda: 100.0),
    )
    multi.select_next_provider()
    assert plan_fallback(_error(401), multi, "p").action is FallbackAction.RETRY_NEXT_PROVIDER


@pytest.mark.parametrize("status", [400, 404, 422])
def test_request_errors_do_not_consume_keys_or_cool_them(status):
    config = _provider(_key(1, "k1"), _key(2, "k2"))
    runtime = ProviderKeyRuntime(clock=lambda: 100.0)
    selector = _selector(
        config,
        providers=[ModelProviderConfig(provider="p", priority=1)],
        runtime=runtime,
    )
    selector.select_next_provider()
    decision = plan_fallback(_error(status), selector, "p")
    assert decision.action is FallbackAction.ABORT
    selector.record_last_failure(status)
    assert runtime.states_for_provider("p") == {}


def test_retry_after_is_honored_from_provider_error_original_error():
    config = _provider(_key(1, "k1"))
    runtime = ProviderKeyRuntime(clock=lambda: 100.0, rng=random.Random(1))
    selector = _selector(config, runtime=runtime)
    selector.select_next_provider()
    selector.record_key_failure(_error(429, original_error={"retry_after": "120"}), 429)
    remaining = runtime.remaining_cooldown("p", 1)
    assert 119 <= remaining <= 121


def test_selector_success_does_not_clear_cooldown_state():
    config = _provider(_key(1, "k1"))
    runtime = ProviderKeyRuntime(clock=lambda: 100.0)
    selector = _selector(config, runtime=runtime)
    selector.select_next_provider()
    runtime.record_failure("p", key_slots_from_provider(config)[0], 401)
    selector.record_last_success()
    assert runtime.is_cooling("p", 1)


def test_selector_without_keys_calls_adapter_without_key():
    """No-auth provider (Ollama) still selects a mapping with no key ring."""
    config = ProviderConfig(type="ollama")
    selector = _selector(config, runtime=ProviderKeyRuntime(clock=lambda: 100.0))
    result = selector.select_next_provider()
    assert result is not None
    assert result.api_key is None
    assert result.api_key_id is None
    assert result.api_key_label is None
