"""Per-provider API key ring selection, weighted ordering and cooldown state.

Keys live inside one provider and only split that provider's traffic; provider
mapping priority/weight and fallback order are untouched. A conversation keys a
deterministic weighted rendezvous order (cache affinity, zero I/O) while requests
without a conversation use a process-local smooth weighted round-robin head.
Key-level failures cool a key locally so the request can retry another key of the
same provider before falling back to a different provider mapping.
"""

import hashlib
import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

from llm_proxy.config.types.provider import ProviderConfig
from llm_proxy.core.errors.classification import is_key_level_status

#: Cooldowns for key-level failures (seconds). Retry-After overrides 429.
INVALID_KEY_COOLDOWN_S = 900.0
QUOTA_COOLDOWN_S = 300.0
RATE_LIMIT_COOLDOWN_S = 60.0
MAX_RETRY_AFTER_COOLDOWN_S = 1800.0
#: Defaults carry +/-10% jitter so workers do not re-probe a cooling key together.
COOLDOWN_JITTER_FRACTION = 0.10

_HASH_SPACE = 1 << 256

#: Stable identity of one key inside a provider: its row id, the legacy shorthand,
#: or an index-derived key for an in-memory row that has no id yet.
KeyIdentity = int | str


@dataclass(frozen=True, slots=True)
class KeySlot:
    """One selectable credential in a provider's ring."""

    id: int | None
    label: str | None
    api_key: str
    weight: float
    enabled: bool = True
    slot_key: str | None = None

    @property
    def ring_key(self) -> KeyIdentity:
        """Stable key identity inside a provider (legacy shorthand has no row id)."""
        if self.id is not None:
            return self.id
        return self.slot_key or "legacy"


@dataclass(frozen=True, slots=True)
class KeyCooldownSnapshot:
    """Read-only view of one key's live cooldown for the admin API."""

    cooling: bool
    remaining_seconds: float
    until: str
    status_code: int | None
    reason: str


@dataclass(slots=True)
class _Cooldown:
    expires_at: float
    status_code: int | None
    reason: str = ""


@dataclass(slots=True)
class _RotationState:
    signature: str
    current: dict[KeyIdentity, float] = field(default_factory=dict)


def _key_identity(value: KeySlot | int | None) -> KeyIdentity:
    if isinstance(value, KeySlot):
        return value.ring_key
    return "legacy" if value is None else value


def _clamp_weight(value: float | None) -> float:
    if value is None:
        return 1.0
    try:
        return max(0.0, float(value))
    except TypeError, ValueError:
        return 1.0


def key_slots_from_provider(provider_config: ProviderConfig) -> tuple[KeySlot, ...]:
    """Build the immutable selectable key ring from a provider's configuration.

    Disabled and empty-secret entries are excluded; a configured key list is
    authoritative even when all rows are disabled, so a legacy mirrored
    ``api_key`` never resurrects a disabled key. Rows order by id so every
    worker derives the same ring.
    """
    entries = provider_config.api_keys
    if not entries:
        legacy = provider_config.get_api_key()
        if not legacy:
            return ()
        return (KeySlot(id=None, label=None, api_key=legacy, weight=1.0),)
    slots: list[KeySlot] = []
    for index, entry in enumerate(entries):
        if not entry.enabled:
            continue
        secret = entry.get_api_key()
        if not secret:
            continue
        slots.append(
            KeySlot(
                id=entry.id,
                label=entry.label,
                api_key=secret,
                weight=_clamp_weight(entry.weight),
                enabled=True,
                slot_key=None if entry.id is not None else f"row:{index}",
            )
        )
    slots.sort(key=lambda slot: (slot.id is None, slot.id or 0))
    return tuple(slots)


def ring_signature(slots: tuple[KeySlot, ...] | list[KeySlot]) -> str:
    """Identity of a ring's membership and weights for rotation counter reset."""
    return "|".join(f"{slot.ring_key}:{slot.weight:g}" for slot in slots)


def provider_requires_key(provider_config: ProviderConfig) -> bool:
    """Whether the provider was configured with credentials (even if all disabled)."""
    return bool(provider_config.api_keys) or bool(provider_config.get_api_key())


def provider_key_available(
    runtime: ProviderKeyRuntime,
    provider_name: str,
    provider_config: ProviderConfig,
    *,
    now: float | None = None,
) -> bool:
    """Whether the provider has a usable key now, or needs no key at all."""
    slots = key_slots_from_provider(provider_config)
    if not slots:
        return not provider_requires_key(provider_config)
    return runtime.has_available_key(provider_name, slots, now=now)


def _parse_retry_after(value: object, now: float) -> float | None:
    """Parse an upstream ``Retry-After`` (seconds or HTTP date) to seconds."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return max(0.0, float(value))
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    try:
        return max(0.0, float(text))
    except ValueError:
        pass
    try:
        parsed = parsedate_to_datetime(text)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return max(0.0, parsed.timestamp() - now)
    except TypeError, ValueError, OverflowError:
        return None


def cooldown_seconds_for(
    status_code: int | None,
    retry_after: object = None,
    *,
    rng: random.Random | None = None,
    now: float | None = None,
) -> float:
    """Cooldown length for a key-level failure, or 0 when no cooldown applies."""
    if not is_key_level_status(status_code):
        return 0.0
    current = time.time() if now is None else now
    explicit = _parse_retry_after(retry_after, current)
    # A zero Retry-After is not a usable cooldown: fall back to the default.
    if status_code == 429 and explicit is not None and explicit > 0:
        return min(explicit, MAX_RETRY_AFTER_COOLDOWN_S)
    if status_code in (401, 403):
        base = INVALID_KEY_COOLDOWN_S
    elif status_code == 402:
        base = QUOTA_COOLDOWN_S
    else:
        base = RATE_LIMIT_COOLDOWN_S
    jitter_rng = rng or random.Random()
    return base * (1.0 + jitter_rng.uniform(-COOLDOWN_JITTER_FRACTION, COOLDOWN_JITTER_FRACTION))


def _rendezvous_score(seed: str, slot: KeySlot) -> tuple[int, float, str]:
    """Weighted rendezvous sort key; zero-weight keys rank last deterministically."""
    if slot.weight <= 0:
        return (1, 0.0, str(slot.ring_key))
    digest = hashlib.sha256(f"{seed}:{slot.ring_key}".encode()).digest()
    unit = (int.from_bytes(digest, "big") + 1) / _HASH_SPACE
    return (0, -math.log(unit) / slot.weight, str(slot.ring_key))


def _weighted_rendezvous_order(slots: list[KeySlot], seed: str) -> list[KeySlot]:
    return sorted(slots, key=lambda slot: _rendezvous_score(seed, slot))


class ProviderKeyRuntime:
    """Process-local key cooldown and round-robin state.

    Mirrors the circuit breaker's lifecycle: no locking (asyncio is cooperative
    and single-threaded), pruned on config reload, fail-open on restart.
    """

    def __init__(
        self,
        clock: Callable[[], float] = time.time,
        rng: random.Random | None = None,
    ) -> None:
        self._clock = clock
        self._rng = rng or random.Random()
        self._cooldowns: dict[tuple[str, KeyIdentity], _Cooldown] = {}
        self._rotations: dict[str, _RotationState] = {}

    def _now(self, now: float | None = None) -> float:
        return self._clock() if now is None else now

    def is_cooling(
        self, provider_name: str, slot: KeySlot | int | None, *, now: float | None = None
    ) -> bool:
        return self.remaining_cooldown(provider_name, slot, now=now) > 0.0

    def remaining_cooldown(
        self, provider_name: str, slot: KeySlot | int | None, *, now: float | None = None
    ) -> float:
        current = self._now(now)
        identity = _key_identity(slot)
        state = self._cooldowns.get((provider_name, identity))
        if state is None:
            return 0.0
        remaining = state.expires_at - current
        if remaining <= 0:
            self._cooldowns.pop((provider_name, identity), None)
            return 0.0
        return remaining

    def record_failure(
        self,
        provider_name: str,
        slot: KeySlot,
        status_code: int | None,
        *,
        retry_after: object = None,
        now: float | None = None,
    ) -> float:
        """Cool *slot* after a key-level failure; returns the applied seconds."""
        current = self._now(now)
        ttl = cooldown_seconds_for(status_code, retry_after, rng=self._rng, now=current)
        if ttl <= 0:
            return 0.0
        self._cooldowns[(provider_name, slot.ring_key)] = _Cooldown(
            expires_at=current + ttl,
            status_code=status_code,
            reason=f"HTTP {status_code}",
        )
        return ttl

    def reset_key(self, provider_name: str, key_id: int | None) -> bool:
        return self._cooldowns.pop((provider_name, _key_identity(key_id)), None) is not None

    def sync_providers(self, provider_configs: dict[str, ProviderConfig]) -> None:
        """Prune removed keys/providers and reset counters when a ring changes."""
        valid_cooldowns: set[tuple[str, KeyIdentity]] = set()
        signatures: dict[str, str] = {}
        for name, provider_config in provider_configs.items():
            slots = key_slots_from_provider(provider_config)
            signatures[name] = ring_signature(slots)
            for slot in slots:
                valid_cooldowns.add((name, slot.ring_key))
        self._cooldowns = {
            key: value for key, value in self._cooldowns.items() if key in valid_cooldowns
        }
        for name, state in list(self._rotations.items()):
            if name not in signatures or state.signature != signatures[name]:
                del self._rotations[name]

    def _rotation_head(
        self,
        provider_name: str,
        all_slots: tuple[KeySlot, ...],
        available: list[KeySlot],
        *,
        advance: bool = True,
    ) -> KeySlot | None:
        positive = [slot for slot in available if slot.weight > 0]
        if not positive:
            if not available:
                return None
            return min(available, key=lambda slot: str(slot.ring_key))
        signature = ring_signature(all_slots)
        state = self._rotations.get(provider_name)
        if state is None or state.signature != signature:
            current: dict[KeyIdentity, float] = {slot.ring_key: 0.0 for slot in all_slots}
        elif advance:
            current = state.current
        else:
            current = dict(state.current)
        total = sum(slot.weight for slot in positive)
        for slot in positive:
            current[slot.ring_key] = current.get(slot.ring_key, 0.0) + slot.weight
        picked = max(positive, key=lambda slot: current[slot.ring_key])
        if advance:
            if state is None or state.signature != signature:
                self._rotations[provider_name] = _RotationState(
                    signature=signature, current=current
                )
            current[picked.ring_key] -= total
        return picked

    def order_keys(
        self,
        provider_name: str,
        slots: tuple[KeySlot, ...],
        conversation_key: str | None = None,
        *,
        now: float | None = None,
        advance: bool = True,
    ) -> list[KeySlot]:
        """Available keys in preference order for one request.

        With a conversation key the order is deterministic weighted rendezvous
        (same key for the conversation, weighted split across conversations).
        Without one, the smooth weighted round-robin head rotates per request and
        the remaining keys keep a deterministic weighted order for fallbacks.
        ``advance=False`` peeks the current head without mutating rotation state.
        """
        available = [slot for slot in slots if not self.is_cooling(provider_name, slot, now=now)]
        if not available:
            return []
        if conversation_key:
            return _weighted_rendezvous_order(available, f"{provider_name}:conv:{conversation_key}")
        head = self._rotation_head(provider_name, slots, available, advance=advance)
        if head is None:
            return available
        rest = [slot for slot in available if slot.ring_key != head.ring_key]
        rest_sorted = _weighted_rendezvous_order(rest, f"{provider_name}:rotation")
        return [head, *rest_sorted]

    def has_available_key(
        self,
        provider_name: str,
        slots: tuple[KeySlot, ...],
        *,
        now: float | None = None,
    ) -> bool:
        """Whether any key of the ring can be tried now (empty ring means no-auth)."""
        if not slots:
            return True
        return any(not self.is_cooling(provider_name, slot, now=now) for slot in slots)

    def _snapshot(self, state: _Cooldown) -> KeyCooldownSnapshot | None:
        remaining = state.expires_at - self._now()
        if remaining <= 0:
            return None
        return KeyCooldownSnapshot(
            cooling=True,
            remaining_seconds=remaining,
            until=datetime.fromtimestamp(state.expires_at, UTC).isoformat(),
            status_code=state.status_code,
            reason=state.reason,
        )

    def get_state(self, provider_name: str, key_id: int | None) -> KeyCooldownSnapshot | None:
        """Snapshot of one key's cooldown for the admin API."""
        identity = _key_identity(key_id)
        state = self._cooldowns.get((provider_name, identity))
        if state is None:
            return None
        snapshot = self._snapshot(state)
        if snapshot is None:
            self._cooldowns.pop((provider_name, identity), None)
        return snapshot

    def states_for_provider(self, provider_name: str) -> dict[KeyIdentity, KeyCooldownSnapshot]:
        """Snapshots of every live cooldown of one provider, keyed by key identity."""
        result: dict[KeyIdentity, KeyCooldownSnapshot] = {}
        for (name, identity), state in list(self._cooldowns.items()):
            if name != provider_name:
                continue
            snapshot = self._snapshot(state)
            if snapshot is None:
                self._cooldowns.pop((name, identity), None)
            else:
                result[identity] = snapshot
        return result


__all__ = [
    "COOLDOWN_JITTER_FRACTION",
    "INVALID_KEY_COOLDOWN_S",
    "KeyCooldownSnapshot",
    "KeyIdentity",
    "KeySlot",
    "MAX_RETRY_AFTER_COOLDOWN_S",
    "ProviderKeyRuntime",
    "QUOTA_COOLDOWN_S",
    "RATE_LIMIT_COOLDOWN_S",
    "cooldown_seconds_for",
    "key_slots_from_provider",
    "provider_key_available",
    "provider_requires_key",
    "ring_signature",
]
