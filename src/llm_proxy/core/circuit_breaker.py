"""Circuit breaker for provider fallback protection.

Standard three-state breaker: CLOSED counts failures toward the threshold, OPEN
skips the provider entirely, HALF_OPEN allows a single probe after the cooldown
(success closes, failure reopens). Repeatedly failing providers drop out of the
selection pool instead of being retried.
"""

import time
from dataclasses import dataclass, field
from enum import Enum, auto

from llm_proxy.observability.logger import get_logger

logger = get_logger(__name__)


class CircuitState(Enum):
    CLOSED = auto()
    OPEN = auto()
    HALF_OPEN = auto()


@dataclass
class CircuitBreakerConfig:
    """Circuit breaker tuning.

    ``enabled=False`` makes :meth:`CircuitBreakerStore.is_available` always return
    True. Values are validated in ``__post_init__``.
    """

    enabled: bool = True
    failure_threshold: int = 5
    cooldown_seconds: float = 60.0

    def __post_init__(self) -> None:
        if self.failure_threshold < 1:
            raise ValueError(f"failure_threshold must be >= 1, got {self.failure_threshold}")
        if self.cooldown_seconds <= 0:
            raise ValueError(f"cooldown_seconds must be > 0, got {self.cooldown_seconds}")


@dataclass
class _Circuit:
    state: CircuitState = CircuitState.CLOSED
    failure_count: int = 0
    last_failure_time: float = 0.0
    last_state_change: float = field(default_factory=time.time)
    half_open_request_allowed: bool = True


class CircuitBreakerStore:
    """Shared circuit state across requests, one circuit per provider mapping key.

    An application-level singleton installed on the process-lifetime services
    (:mod:`llm_proxy.services`). No locking: asyncio is cooperative and
    single-threaded.
    """

    def __init__(self, config: CircuitBreakerConfig | None = None):
        self._config = config or CircuitBreakerConfig()
        self._circuits: dict[str, _Circuit] = {}

    @property
    def config(self) -> CircuitBreakerConfig:
        return self._config

    def update_config(self, config: CircuitBreakerConfig) -> None:
        self._config = config
        logger.info(
            f"Circuit breaker config updated: enabled={config.enabled}, "
            f"failure_threshold={config.failure_threshold}, "
            f"cooldown_seconds={config.cooldown_seconds}"
        )

    def _probe_window_elapsed(self, circuit: _Circuit, now: float) -> bool:
        return now - circuit.last_state_change >= self._config.cooldown_seconds

    def _admits_request(self, circuit: _Circuit, now: float) -> bool:
        """Whether the circuit admits one request at *now*, without mutating it."""
        if circuit.state == CircuitState.CLOSED:
            return True
        if circuit.state == CircuitState.OPEN:
            return self._probe_window_elapsed(circuit, now)
        if circuit.state == CircuitState.HALF_OPEN:
            # A probe already in flight is presumed lost after ``cooldown_seconds``
            # (e.g. a client disconnect), so a fresh probe is allowed.
            return circuit.half_open_request_allowed or self._probe_window_elapsed(circuit, now)
        # Defensive fallback: unknown future states default to available
        return True

    def is_available(self, provider_key: str) -> bool:
        """Whether *provider_key* could receive a request now, without mutating state.

        Read-only by contract: callers that only inspect candidates (sticky
        resolution, retry planning, internal calls) must not consume the single
        HALF_OPEN probe slot. Actual selection uses :meth:`try_acquire`.
        """
        if not self._config.enabled:
            return True
        circuit = self._circuits.get(provider_key)
        return circuit is None or self._admits_request(circuit, time.time())

    def try_acquire(self, provider_key: str) -> bool:
        """Reserve *provider_key* for one request, transitioning OPEN -> HALF_OPEN.

        Must be called only after choosing the candidate, not while merely
        filtering it: OPEN circuits become HALF_OPEN and HALF_OPEN allows exactly
        one probe at a time.
        """
        if not self._config.enabled:
            return True
        circuit = self._circuits.get(provider_key)
        if circuit is None:
            return True
        now = time.time()
        if not self._admits_request(circuit, now):
            return False
        if circuit.state == CircuitState.CLOSED:
            return True
        if circuit.state == CircuitState.OPEN:
            elapsed = now - circuit.last_state_change
            circuit.state = CircuitState.HALF_OPEN
            circuit.last_state_change = now
            circuit.half_open_request_allowed = False
            logger.info(
                f"Circuit breaker for '{provider_key}' transitioning "
                f"OPEN → HALF_OPEN after {elapsed:.1f}s cooldown"
            )
            return True
        if circuit.state == CircuitState.HALF_OPEN:
            if circuit.half_open_request_allowed:
                circuit.half_open_request_allowed = False
                return True
            elapsed = now - circuit.last_state_change
            circuit.last_state_change = now
            circuit.half_open_request_allowed = False
            logger.info(
                f"Circuit breaker for '{provider_key}' allowing another "
                f"HALF_OPEN probe after {elapsed:.1f}s (previous probe lost)"
            )
            return True
        return True

    def record_failure(self, provider_key: str) -> None:
        """Record a failure, potentially opening or re-opening the circuit."""
        if not self._config.enabled:
            return

        circuit = self._circuits.get(provider_key)
        if circuit is None:
            circuit = _Circuit()
            self._circuits[provider_key] = circuit

        now = time.time()

        if circuit.state == CircuitState.CLOSED:
            circuit.failure_count += 1
            circuit.last_failure_time = now
            if circuit.failure_count >= self._config.failure_threshold:
                circuit.state = CircuitState.OPEN
                circuit.last_state_change = now
                logger.warning(
                    f"Circuit breaker OPEN for '{provider_key}' after "
                    f"{circuit.failure_count} consecutive failures"
                )
        elif circuit.state == CircuitState.HALF_OPEN:
            circuit.state = CircuitState.OPEN
            circuit.last_state_change = now
            circuit.failure_count = self._config.failure_threshold
            logger.warning(f"Circuit breaker RE-OPENED for '{provider_key}' after probe failure")

    def record_success(self, provider_key: str) -> None:
        """Record a success, resetting the circuit to CLOSED."""
        if not self._config.enabled:
            return

        circuit = self._circuits.get(provider_key)
        if circuit is None:
            return

        if circuit.state != CircuitState.CLOSED:
            logger.info(f"Circuit breaker CLOSED for '{provider_key}' after successful request")

        circuit.state = CircuitState.CLOSED
        circuit.failure_count = 0
        circuit.last_failure_time = 0.0
        circuit.half_open_request_allowed = True

    def reset(self, provider_key: str | None = None) -> None:
        if provider_key is None:
            count = len(self._circuits)
            self._circuits.clear()
            if count:
                logger.info(f"All circuit breakers reset ({count} cleared)")
        else:
            removed = self._circuits.pop(provider_key, None)
            if removed:
                logger.info(f"Circuit breaker reset for '{provider_key}'")

    def prune(self, valid_keys: set[str]) -> None:
        """Drop circuits whose mapping key no longer exists in the config."""
        removed = [key for key in self._circuits if key not in valid_keys]
        for key in removed:
            del self._circuits[key]
        if removed:
            logger.info(f"Pruned {len(removed)} stale circuit breaker(s) after config reload")

    @property
    def circuit_count(self) -> int:
        return len(self._circuits)

    def get_state(self, provider_key: str) -> dict | None:
        """Return a snapshot of the circuit state for *provider_key*."""
        circuit = self._circuits.get(provider_key)
        if circuit is None:
            return None
        return {
            "state": circuit.state.name,
            "failure_count": circuit.failure_count,
            "last_failure_time": circuit.last_failure_time,
            "last_state_change": circuit.last_state_change,
            "cooldown_seconds": self._config.cooldown_seconds,
        }

    def get_all_states(self) -> dict[str, dict]:
        """Return snapshots for every known circuit."""
        result = {}
        for k in self._circuits:
            s = self.get_state(k)
            if s is not None:
                result[k] = s
        return result
