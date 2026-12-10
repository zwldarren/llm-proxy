"""MCP security policy definition and loading."""

import ipaddress
import logging
import socket
from typing import Any

from pydantic import ConfigDict, Field, ValidationError

from llm_proxy.config.types.mcp_security import McpSecurityPolicyConfig

logger = logging.getLogger(__name__)


class McpSecurityPolicy(McpSecurityPolicyConfig):
    """Central policy object for MCP hardening (ADR-0026).

    Subclasses the canonical server-settings model so the UI-managed fields have
    one source of defaults, and adds the runtime-only fields. Secure by default:
    no stdio command or env var is allowed until listed, dangerous ones are
    always blocked, and only http/https URLs are allowed with private and
    reserved ranges blocked. An ``allowed_commands`` entry is either a broad
    command name (``npx``) or an exact invocation (``npx mcp-searxng``), which
    whitelists one package behind a runner able to execute remote code.
    """

    # Runtime-only additions on top of the UI-managed policy fields.
    allowed_url_schemes: list[str] = Field(default_factory=lambda: ["http", "https"])

    model_config = ConfigDict(extra="ignore")

    def is_blocked_command(self, command: str) -> bool:
        """Return True if the command is explicitly blocked regardless of the allowlist."""
        name = command.strip().lower().split("/")[-1]
        return name in {c.strip().lower() for c in self.blocked_commands}

    def is_allowed_command(self, command: str, args: list[str] | None = None) -> bool:
        """Return True if the command is permitted by the policy.

        Broad entries match the base command; exact entries match ``command``
        plus its first positional argument, ignoring leading ``-``/``--`` flags.
        """
        base = command.strip().lower()
        name = base.split("/")[-1]
        if self.is_blocked_command(name):
            return False
        if not self.allowed_commands:
            return False

        allowed_broad = {c.strip().lower() for c in self.allowed_commands if " " not in c.strip()}
        allowed_exact = {c.strip().lower() for c in self.allowed_commands if " " in c.strip()}

        if name in allowed_broad:
            return True

        if not args or not allowed_exact:
            return False

        positional = [a.strip().lower() for a in args if not a.startswith("-")]
        if not positional:
            return False
        invocation = f"{name} {positional[0]}"
        return invocation in allowed_exact

    def is_allowed_env_key(self, key: str) -> bool:
        """Return True if the env key may be set by a server config."""
        upper = key.upper()
        if self.is_blocked_env_key(key):
            return False
        if not self.allowed_env_keys:
            return False
        return upper in {k.upper() for k in self.allowed_env_keys}

    def is_blocked_env_key(self, key: str) -> bool:
        """Return True if the env key is explicitly blocked."""
        return key.upper() in {k.upper() for k in self.blocked_env_keys}

    def _resolve_and_check_blocked(self, host: str) -> bool:
        """Resolve the hostname and check its IPs against the blocked ranges.

        Mitigates DNS rebinding, where a public-looking name maps to an internal
        address.
        """
        try:
            addrinfo = socket.getaddrinfo(host, None)
        except OSError:
            return False

        seen: set[str] = set()
        for _, _, _, _, sockaddr in addrinfo:
            ip = str(sockaddr[0])
            if ip in seen:
                continue
            seen.add(ip)
            try:
                resolved_addr = ipaddress.ip_address(ip)
            except ValueError:
                continue
            for network in self.blocked_url_ips:
                if resolved_addr in ipaddress.ip_network(network, strict=False):
                    return True
        return False

    def is_blocked_url(self, url: str) -> bool:
        """Return True if the URL is blocked by scheme, host, or IP rules."""
        from urllib.parse import urlparse

        parsed = urlparse(url)
        scheme = parsed.scheme.lower()
        if scheme not in {s.lower() for s in self.allowed_url_schemes}:
            return True
        if not parsed.hostname:
            return True
        host = parsed.hostname.lower()
        if host in {h.lower() for h in self.blocked_url_hosts}:
            return True
        try:
            addr = ipaddress.ip_address(host)
            for network in self.blocked_url_ips:
                if addr in ipaddress.ip_network(network, strict=False):
                    return True
        except ValueError:
            pass

        return self._resolve_and_check_blocked(host)

    @classmethod
    def from_defaults(cls) -> McpSecurityPolicy:
        """Build a policy from code defaults.

        Use :meth:`from_config` to layer the UI-managed database record on top.
        """
        return cls()

    @classmethod
    def _apply_db_config(cls, policy: McpSecurityPolicy, db_value: Any) -> McpSecurityPolicy:
        """Override list-based fields on ``policy`` from a DB config record.

        ``db_value`` may be a ``ServerConfigRecord`` or falsy; a malformed stored
        value leaves ``policy`` unchanged.
        """
        if not db_value:
            return policy
        stored_value = db_value if isinstance(db_value, dict) else db_value.value
        if not isinstance(stored_value, dict):
            return policy
        try:
            stored = cls.model_validate(stored_value)
        except ValidationError:
            logger.warning(
                "Failed to validate stored MCP security policy, falling back to defaults"
            )
            return policy
        # Override DB-managed fields from the stored record. The field set is
        # exactly the canonical server-settings model's fields (ADR-0026), so
        # a new UI-managed field is picked up automatically.
        for field_name in McpSecurityPolicyConfig.model_fields:
            setattr(policy, field_name, getattr(stored, field_name))
        return policy

    @classmethod
    async def from_config(cls) -> McpSecurityPolicy:
        """Build a policy from the ``mcp_security_policy`` config record.

        Falls back to code defaults when no record exists or the database is
        unavailable.
        """
        from llm_proxy.database import ConfigRepository, get_async_session_context

        policy = cls.from_defaults()

        try:
            async with get_async_session_context() as session:
                repo = ConfigRepository(session)
                db_value = await repo.get_server_config("mcp_security_policy")
        except Exception:
            logger.warning(
                "Failed to load MCP security policy from database, falling back to defaults",
                exc_info=True,
            )
            db_value = None

        return cls._apply_db_config(policy, db_value)
