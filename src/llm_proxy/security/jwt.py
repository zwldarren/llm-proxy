"""JWT authentication utilities."""

from datetime import UTC, datetime, timedelta
from typing import Any

lazy import jwt

from llm_proxy.config.types.auth import ProxyAuthConfig
from llm_proxy.core.exceptions import ConfigurationError


class JWTManager:
    """Signs and verifies admin JWTs using the configured secret.

    Credential verification happens in the login endpoint against the ``users``
    table, not here.
    """

    _ALGORITHM = "HS256"
    _EXPIRES_IN = timedelta(hours=24)

    def __init__(self, auth_config: ProxyAuthConfig):
        self.auth_config = auth_config
        self.secret = auth_config.jwt_secret

    _ALLOWED_ROLES: frozenset[str] = frozenset({"admin", "viewer"})

    def create_token(
        self,
        username: str,
        role: str = "admin",
        token_version: int = 0,
        session_id: str | None = None,
    ) -> str:
        """Create a JWT for the given username.

        The token embeds the user's current ``token_version`` ("tv" claim), so
        bumping it server-side invalidates every previously issued token.
        """
        if role not in self._ALLOWED_ROLES:
            raise ConfigurationError(
                f"Invalid role '{role}'. Allowed roles: {sorted(self._ALLOWED_ROLES)}"
            )
        if not self.secret:
            raise ConfigurationError("JWT secret not configured")
        now = datetime.now(tz=UTC)
        payload = {
            "sub": username,
            "role": role,
            "exp": now + self._EXPIRES_IN,
            "iat": now,
            "type": role,
            "tv": token_version,
        }
        if session_id is not None:
            # Binds the stateless JWT to the one active console session. Old
            # tokens stop working as soon as a new login rotates the session.
            payload["sid"] = session_id
        return jwt.encode(payload, self.secret, algorithm=self._ALGORITHM)

    def create_scoped_token(
        self,
        purpose: str,
        claims: dict[str, Any],
        *,
        ttl_seconds: int,
    ) -> str:
        """Create a short-lived token for a multi-step flow.

        Used for WebAuthn challenges, OAuth state/PKCE and the 2FA login
        challenge. It is never accepted as an access token: the middleware
        requires a ``type`` claim and an access token carries no ``purpose``.
        """
        now = datetime.now(tz=UTC)
        payload = {
            **claims,
            "purpose": purpose,
            "iat": now,
            "exp": now + timedelta(seconds=ttl_seconds),
        }
        return jwt.encode(payload, self.secret, algorithm=self._ALGORITHM)

    def verify_scoped_token(self, token: str, purpose: str) -> dict[str, Any]:
        payload = self.verify_token(token)
        if payload.get("purpose") != purpose:
            raise ConfigurationError(f"Invalid token purpose: expected {purpose}")
        return payload

    def verify_token(self, token: str) -> dict[str, Any]:
        if not self.secret:
            raise ConfigurationError("JWT secret not configured")
        try:
            return jwt.decode(
                token,
                self.secret,
                algorithms=[self._ALGORITHM],
                options={"verify_exp": True},
            )
        except jwt.InvalidTokenError as e:
            raise ConfigurationError(f"Invalid token: {e}") from e
