"""PII and secret detection plus private-provider allowlist resolution.

Detectors are pure stdlib regexes and return rule IDs only: matched text is
never returned, logged, or stored on routing decisions. The resolver intersects
the private-compliant models with any API-key allowlist and passes the result
through the existing ``allowed_models`` constraint machinery, so graceful
degradation and cascade escalation cannot relax it.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from typing import Any

from llm_proxy.routing.message_extract import message_text

# Rule IDs surfaced in decision notes and infeasibility messages.
RULE_EMAIL = "email"
RULE_PHONE = "phone"
RULE_CN_ID_CARD = "cn_id_card"
RULE_API_KEY = "api_key"
RULE_PRIVATE_IP = "private_ip"
RULE_CREDIT_CARD = "credit_card"

_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+\-])"
    r"[A-Za-z0-9._%+\-]{1,64}@"
    r"[A-Za-z0-9](?:[A-Za-z0-9\-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9\-]{0,61}[A-Za-z0-9])?)*"
    r"\.[A-Za-z]{2,24}"
    r"(?![A-Za-z0-9\-])"
)
_CN_MOBILE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_INTL_PHONE_RE = re.compile(r"(?<![\w+])\+\d{1,3}(?:[ \-().]{0,2}\d){7,12}(?!\w)")
_CN_ID_RE = re.compile(
    r"(?<!\d)[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])"
    r"\d{3}[\dXx](?!\d)"
)
_API_KEY_RES = (
    re.compile(r"(?<![A-Za-z0-9_\-])sk-[A-Za-z0-9_\-]{20,}"),
    re.compile(r"(?<![A-Za-z0-9_])gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"(?<![A-Z0-9])AKIA[0-9A-Z]{16}(?![A-Z0-9])"),
    re.compile(r"(?<![A-Za-z0-9\-])xox[baprs]-[A-Za-z0-9\-]{10,}"),
)
_PEM_RE = re.compile(r"-----BEGIN [A-Z0-9 ]{0,40}PRIVATE KEY-----")
_BEARER_RE = re.compile(r"(?i)\bBearer[ \t]+([A-Za-z0-9._~+/=\-]{24,})")
_IPV4_RE = re.compile(r"(?<![\d.])(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})(?![\d.])")
_ULA_RE = re.compile(
    r"(?i)(?<![0-9a-f:])f[cd][0-9a-f]{2}:(?:[0-9a-f]{0,4}:){0,7}[0-9a-f]{1,4}(?![0-9a-f:])"
)
_CREDIT_CARD_RE = re.compile(r"(?<![\d\-])(?:\d[ \-]?){12,18}\d(?![\d\-])")


@dataclass(frozen=True, slots=True)
class PrivacyMatch:
    """One matched rule. Deliberately carries no matched substring."""

    rule_id: str
    span_start: int = 0


def _cn_id_valid(candidate: str) -> bool:
    try:
        year = int(candidate[6:10])
        month = int(candidate[10:12])
        day = int(candidate[12:14])
        date(year, month, day)
    except ValueError:
        return False
    return True


def _bearer_strong(token: str) -> bool:
    if len(token) < 24 or len(set(token)) < 8:
        return False
    classes = sum(
        (
            any(ch.islower() for ch in token),
            any(ch.isupper() for ch in token),
            any(ch.isdigit() for ch in token),
            any(not ch.isalnum() for ch in token),
        )
    )
    return classes >= 2


def _luhn_valid(digits: str) -> bool:
    total = 0
    parity = len(digits) % 2
    for index, char in enumerate(digits):
        value = ord(char) - ord("0")
        if index % 2 == parity:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def _private_ipv4_match(text: str) -> int | None:
    for match in _IPV4_RE.finditer(text):
        octets = [int(group) for group in match.groups()]
        if any(octet > 255 for octet in octets):
            continue
        first, second = octets[0], octets[1]
        if first == 10 or (first == 172 and 16 <= second <= 31) or (first == 192 and second == 168):
            return match.start()
    return None


def _ula_ipv6_match(text: str) -> int | None:
    for match in _ULA_RE.finditer(text):
        # Require at least one compressed or expanded separator beyond the prefix.
        if match.group(0).count(":") >= 2:
            return match.start()
    return None


def _credit_card_match(text: str) -> int | None:
    for match in _CREDIT_CARD_RE.finditer(text):
        digits = match.group(0).replace(" ", "").replace("-", "")
        if 13 <= len(digits) <= 19 and digits.isdigit() and _luhn_valid(digits):
            return match.start()
    return None


def _has_email(text: str) -> int | None:
    match = _EMAIL_RE.search(text)
    return match.start() if match is not None else None


def _has_phone(text: str) -> int | None:
    match = _CN_MOBILE_RE.search(text)
    if match is not None:
        return match.start()
    match = _INTL_PHONE_RE.search(text)
    return match.start() if match is not None else None


def _has_cn_id_card(text: str) -> int | None:
    for match in _CN_ID_RE.finditer(text):
        if _cn_id_valid(match.group(0)):
            return match.start()
    return None


def _has_private_ip(text: str) -> int | None:
    ipv4 = _private_ipv4_match(text)
    if ipv4 is not None:
        return ipv4
    return _ula_ipv6_match(text)


def _has_api_key(text: str) -> int | None:
    for pattern in _API_KEY_RES:
        match = pattern.search(text)
        if match is not None:
            return match.start()
    pem = _PEM_RE.search(text)
    if pem is not None:
        return pem.start()
    for match in _BEARER_RE.finditer(text):
        if _bearer_strong(match.group(1)):
            return match.start()
    return None


@lru_cache(maxsize=64)
def _compile_custom(patterns: tuple[str, ...]) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(pattern) for pattern in patterns)


def _custom_matches(text: str, patterns: list[str]) -> list[PrivacyMatch]:
    if not patterns:
        return []
    compiled = _compile_custom(tuple(patterns))
    found: list[PrivacyMatch] = []
    for index, pattern in enumerate(compiled):
        match = pattern.search(text)
        if match is not None:
            found.append(PrivacyMatch(rule_id=f"custom_{index}", span_start=match.start()))
    return found


def _bounded_text(text: str, cfg: Any) -> str:
    raw_limit = getattr(cfg, "max_scan_chars", 20_000)
    limit = raw_limit if isinstance(raw_limit, int) and raw_limit > 0 else 20_000
    return text[:limit]


def find_privacy_matches(text: str, cfg: Any) -> tuple[PrivacyMatch, ...]:
    """Run enabled built-in detectors and custom patterns, first hit per rule."""
    if not text:
        return ()
    bounded = _bounded_text(text, cfg)
    matches: list[PrivacyMatch] = []

    built_in: tuple[tuple[str, str, Any], ...] = (
        (RULE_EMAIL, "detect_email", _has_email),
        (RULE_PHONE, "detect_phone", _has_phone),
        (RULE_CN_ID_CARD, "detect_cn_id_card", _has_cn_id_card),
        (RULE_API_KEY, "detect_api_key", _has_api_key),
        (RULE_PRIVATE_IP, "detect_private_ip", _has_private_ip),
        (RULE_CREDIT_CARD, "detect_credit_card", _credit_card_match),
    )
    for rule_id, toggle_attr, detector in built_in:
        if getattr(cfg, toggle_attr, True) is not True:
            continue
        span = detector(bounded)
        if span is not None:
            matches.append(PrivacyMatch(rule_id=rule_id, span_start=span))

    raw_patterns = getattr(cfg, "custom_patterns", None)
    patterns = (
        [str(item) for item in raw_patterns if isinstance(item, str) and item]
        if isinstance(raw_patterns, list | tuple)
        else []
    )
    matches.extend(_custom_matches(bounded, patterns[:32]))
    return tuple(matches)


def detect_privacy(text: str, cfg: Any) -> tuple[str, ...]:
    """Return sorted, deduplicated rule IDs matched in ``text`` (never text)."""
    rule_ids = {match.rule_id for match in find_privacy_matches(text, cfg)}
    return tuple(sorted(rule_ids))


def privacy_scan_text(messages: list[dict[str, Any]], cfg: Any) -> str:
    """Collect user-role text for scanning, bounded by ``max_scan_chars``."""
    user_turns = [
        message
        for message in messages
        if isinstance(message, dict) and message.get("role") == "user"
    ]
    if getattr(cfg, "scan_all_user_turns", True) is not True:
        user_turns = user_turns[-1:]
    text = "\n".join(part for part in (message_text(m) for m in user_turns) if part)
    return _bounded_text(text, cfg)


def detect_request_privacy(messages: list[dict[str, Any]], cfg: Any) -> tuple[str, ...]:
    """Detect privacy rules on a request's scannable user text."""
    return detect_privacy(privacy_scan_text(messages, cfg), cfg)


def _provider_types_for_model(config: Any, model_name: str) -> set[str]:
    models = getattr(config, "models", None)
    if not isinstance(models, dict):
        return set()
    model_cfg = models.get(model_name)
    if model_cfg is None:
        return set()
    provider_configs = getattr(config, "provider_configs", None)
    if not isinstance(provider_configs, dict):
        provider_configs = {}
    found: set[str] = set()
    for mapping in getattr(model_cfg, "providers", None) or ():
        provider_name = getattr(mapping, "provider", None)
        if not isinstance(provider_name, str) or not provider_name.strip():
            continue
        key = provider_name.strip()
        provider_cfg = provider_configs.get(key)
        provider_type = getattr(provider_cfg, "type", None) if provider_cfg is not None else None
        if isinstance(provider_type, str) and provider_type.strip():
            found.add(provider_type.strip().lower())
        elif provider_cfg is None:
            # Unregistered provider entries carry their configured name only.
            found.add(key.lower())
    return found


def private_compliant_models(
    config: Any,
    available_models: Iterable[str],
    cfg: Any,
) -> tuple[str, ...]:
    """Available models served by a private provider type or explicit allowlist."""
    raw_providers = getattr(cfg, "private_providers", None)
    private_providers = {
        str(item).strip().lower()
        for item in (raw_providers if isinstance(raw_providers, list | tuple) else ())
        if str(item).strip()
    }
    raw_models = getattr(cfg, "private_models", None)
    private_models = {
        str(item).strip()
        for item in (raw_models if isinstance(raw_models, list | tuple) else ())
        if str(item).strip()
    }
    compliant: list[str] = []
    for name in available_models:
        if name in private_models:
            compliant.append(name)
            continue
        if private_providers & _provider_types_for_model(config, name):
            compliant.append(name)
    return tuple(compliant)
