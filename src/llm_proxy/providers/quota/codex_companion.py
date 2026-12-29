"""Codex companion OAuth used to read ChatGPT plan quota.

``chatgpt.com/backend-api/wham/usage`` rejects Sign in with ChatGPT
(``chatgpt.tokens.use.direct``) tokens, so an operator may optionally link a Codex
CLI login on the same ChatGPT account. The companion tokens live in the
``server_config`` table under ``provider_codex_companion:{provider_id}``, encrypted
at rest like every other stored secret.
"""

import json
import secrets
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlencode, urlparse

import httpx2
from sqlalchemy.ext.asyncio import AsyncSession

from llm_proxy.core.exceptions import ValidationError
from llm_proxy.database.repositories.config_server import ServerConfigRepository
from llm_proxy.models.provider_quota import ProviderQuotaCompanionStatusRead
from llm_proxy.observability.logger import get_logger
from llm_proxy.providers.openai_chatgpt.oauth import (
    PendingOAuthTransaction,
    generate_pkce_pair,
    get_pending_oauth_store,
)
from llm_proxy.providers.quota.util import LoopLockMap
from llm_proxy.security.base64url import b64url_decode
from llm_proxy.security.encryption import decrypt_api_key, encrypt_api_key

logger = get_logger(__name__)

CODEX_CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"
CODEX_AUTHORIZE_URL = "https://auth.openai.com/oauth/authorize"
CODEX_TOKEN_URL = "https://auth.openai.com/oauth/token"
CODEX_DEFAULT_REDIRECT_URI = "http://localhost:1455/auth/callback"
CODEX_SCOPES = "openid profile email offline_access api.connectors.read api.connectors.invoke"
CODEX_ORIGINATOR = "llm-proxy"
CODEX_USAGE_ORIGINATOR = "codex_cli_rs"
CODEX_USER_AGENT = "codex_cli_rs/0.0.0 (llm-proxy)"
CODEX_AUTH_CLAIM = "https://api.openai.com/auth"
REFRESH_SKEW_SECONDS = 120

_COMPANION_CONFIG_PREFIX = "provider_codex_companion:"
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1"})
#: Codex's OAuth client only pre-registers its default callback port (1455) and
#: fallback port (1457); any other port fails with ``redirect_uri_mismatch``.
_CODEX_CALLBACK_PORTS = frozenset({1455, 1457})
_REFRESH_LOCKS: LoopLockMap[int] = LoopLockMap()


class CompanionAuthError(Exception):
    """The stored companion login is unusable and must be re-linked."""


@dataclass(slots=True)
class CompanionCredentials:
    """Decrypted companion credential fields (never serialized to a client)."""

    access_token: str | None
    refresh_token: str | None
    expires_at: datetime | None
    account_id: str | None
    account_email: str | None


@dataclass(frozen=True, slots=True)
class CodexTokenPayload:
    """Normalized response from the Codex OAuth token endpoint."""

    access_token: str
    refresh_token: str | None
    id_token: str | None
    expires_in: int


def companion_config_key(provider_id: int) -> str:
    """The ``server_config`` key holding one provider's companion login."""
    return f"{_COMPANION_CONFIG_PREFIX}{provider_id}"


def validate_codex_redirect_uri(uri: str | None) -> str:
    """Allow only the Codex CLI loopback callback; reject anything else."""
    cleaned = (uri or "").strip() or CODEX_DEFAULT_REDIRECT_URI
    parsed = urlparse(cleaned)
    if (
        parsed.scheme != "http"
        or (parsed.hostname or "").lower() not in _LOOPBACK_HOSTS
        or parsed.port not in _CODEX_CALLBACK_PORTS
        or parsed.path != "/auth/callback"
        or parsed.query
        or parsed.fragment
    ):
        raise ValidationError(
            message=(
                "Codex companion redirect URI must be "
                "http://localhost:1455/auth/callback (or port 1457) on loopback."
            ),
            code="invalid_redirect_uri",
        )
    return cleaned


def build_codex_authorization_url(*, state: str, code_challenge: str, redirect_uri: str) -> str:
    """Build the Codex authorize URL (same flow as the Codex CLI, no ``resource``)."""
    params = {
        "response_type": "code",
        "client_id": CODEX_CLIENT_ID,
        "redirect_uri": redirect_uri,
        "scope": CODEX_SCOPES,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        "state": state,
        "id_token_add_organizations": "true",
        "codex_cli_simplified_flow": "true",
        "originator": CODEX_ORIGINATOR,
    }
    return f"{CODEX_AUTHORIZE_URL}?{urlencode(params)}"


async def start_codex_companion_flow(
    *,
    provider_name: str,
    redirect_uri: str,
    redis_client: Any = None,
) -> tuple[PendingOAuthTransaction, str]:
    """Create the single-use PKCE transaction and the authorize URL for it."""
    code_verifier, code_challenge = generate_pkce_pair()
    tx = PendingOAuthTransaction(
        state=secrets.token_urlsafe(32),
        provider_name=provider_name,
        client_id=CODEX_CLIENT_ID,
        client_secret=None,
        ext_agent_host_id=None,
        redirect_uri=redirect_uri,
        code_verifier=code_verifier,
        nonce="",
        created_at=time.time(),
    )
    await get_pending_oauth_store().put(tx, redis_client=redis_client)
    authorization_url = build_codex_authorization_url(
        state=tx.state, code_challenge=code_challenge, redirect_uri=redirect_uri
    )
    return tx, authorization_url


async def _post_codex_token(form: dict[str, str], *, http_client: Any) -> CodexTokenPayload:
    if http_client is None:
        raise ValidationError(
            message="Could not reach the OpenAI token endpoint.",
            code="codex_token_unreachable",
        )
    headers = {
        "Content-Type": "application/x-www-form-urlencoded",
        "Accept": "application/json",
    }
    encoded = urlencode(form).encode("utf-8")
    try:
        response = await http_client.post(
            CODEX_TOKEN_URL,
            headers=headers,
            content=encoded,
            timeout=20.0,
            allow_redirects=False,
        )
    except httpx2.HTTPError as exc:
        raise ValidationError(
            message="Could not reach the OpenAI token endpoint.",
            code="codex_token_unreachable",
        ) from exc

    status = int(getattr(response, "status_code", 0) or 0)
    if status < 200 or status >= 300:
        # Never echo the upstream body: a failed token response can carry token
        # fragments and provider internals.
        raise ValidationError(
            message=f"OpenAI token request failed (HTTP {status or 'unknown'}).",
            code="codex_token_exchange_failed",
        )
    try:
        data = response.json()
    except Exception as exc:
        raise ValidationError(
            message="OpenAI token endpoint returned invalid JSON.",
            code="codex_token_invalid_response",
        ) from exc
    if not isinstance(data, dict) or not data.get("access_token"):
        raise ValidationError(
            message="OpenAI token response is missing access_token.",
            code="codex_token_invalid_response",
        )
    raw_expires = data.get("expires_in")
    expires_in = (
        int(raw_expires)
        if isinstance(raw_expires, int | float) and not isinstance(raw_expires, bool)
        else 3600
    )
    return CodexTokenPayload(
        access_token=str(data["access_token"]),
        refresh_token=str(data["refresh_token"]) if data.get("refresh_token") else None,
        id_token=str(data["id_token"]) if data.get("id_token") else None,
        expires_in=expires_in,
    )


async def exchange_codex_authorization_code(
    *,
    code: str,
    code_verifier: str,
    redirect_uri: str,
    http_client: Any = None,
) -> CodexTokenPayload:
    """Exchange an authorization code for Codex tokens (no ``resource`` parameter)."""
    form = {
        "grant_type": "authorization_code",
        "client_id": CODEX_CLIENT_ID,
        "code": code,
        "code_verifier": code_verifier,
        "redirect_uri": redirect_uri,
    }
    return await _post_codex_token(form, http_client=http_client)


async def refresh_codex_token(*, refresh_token: str, http_client: Any = None) -> CodexTokenPayload:
    """Rotate a Codex companion access token (no ``resource`` parameter)."""
    form = {
        "grant_type": "refresh_token",
        "client_id": CODEX_CLIENT_ID,
        "refresh_token": refresh_token,
    }
    return await _post_codex_token(form, http_client=http_client)


def _jwt_payload(token: str | None) -> dict[str, Any]:
    """Decode a JWT payload without signature verification, for claim reads only."""
    if not token:
        return {}
    parts = token.split(".")
    if len(parts) < 2:
        return {}
    try:
        data = json.loads(b64url_decode(parts[1]))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def extract_account_id(access_token: str | None, id_token: str | None = None) -> str | None:
    """Read ``chatgpt_account_id`` from the OpenAI auth claim of either token."""
    for token in (access_token, id_token):
        auth = _jwt_payload(token).get(CODEX_AUTH_CLAIM)
        if isinstance(auth, dict):
            account_id = auth.get("chatgpt_account_id")
            if isinstance(account_id, str) and account_id.strip():
                return account_id.strip()
    return None


def extract_account_email(id_token: str | None) -> str | None:
    """Read the account email from an ID token payload (best effort)."""
    email = _jwt_payload(id_token).get("email")
    return email.strip() if isinstance(email, str) and email.strip() else None


def parse_companion_expiry(value: Any) -> datetime | None:
    """Parse the stored ISO ``expires_at`` into an aware UTC datetime."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


async def load_companion_record(session: AsyncSession, provider_id: int) -> dict[str, Any] | None:
    """The raw stored companion record (tokens still encrypted), or ``None``."""
    row = await ServerConfigRepository(session).get_server_config(
        companion_config_key(provider_id), populate_existing=True
    )
    if row is None or not isinstance(row.value, dict):
        return None
    return row.value


def read_companion_credentials(record: dict[str, Any]) -> CompanionCredentials:
    """Decrypt the token fields of a stored companion record."""
    try:
        access_token = decrypt_api_key(record.get("access_token"))
        refresh_token = decrypt_api_key(record.get("refresh_token"))
    except Exception as exc:
        raise CompanionAuthError(
            "The stored Codex companion login cannot be decrypted. Reconnect it."
        ) from exc
    account_id = record.get("account_id")
    account_email = record.get("account_email")
    return CompanionCredentials(
        access_token=access_token,
        refresh_token=refresh_token,
        expires_at=parse_companion_expiry(record.get("expires_at")),
        account_id=account_id if isinstance(account_id, str) else None,
        account_email=account_email if isinstance(account_email, str) else None,
    )


async def load_companion_credentials(
    session: AsyncSession, provider_id: int
) -> CompanionCredentials | None:
    """The decrypted companion credentials, or ``None`` when none is stored."""
    record = await load_companion_record(session, provider_id)
    if record is None:
        return None
    return read_companion_credentials(record)


async def save_companion_credentials(
    session: AsyncSession,
    provider_id: int,
    credentials: CompanionCredentials,
) -> dict[str, Any]:
    """Persist encrypted companion tokens in ``server_config`` (caller commits)."""
    if not credentials.access_token:
        raise ValidationError(
            message="Companion access token cannot be empty.",
            code="codex_token_invalid_response",
        )
    value: dict[str, Any] = {
        "access_token": encrypt_api_key(credentials.access_token),
        "refresh_token": (
            encrypt_api_key(credentials.refresh_token) if credentials.refresh_token else None
        ),
        "expires_at": (
            credentials.expires_at.astimezone(UTC).isoformat() if credentials.expires_at else None
        ),
        "account_id": credentials.account_id,
        "account_email": credentials.account_email,
        "updated_at": datetime.now(UTC).isoformat(),
    }
    await ServerConfigRepository(session).set_server_config(
        key=companion_config_key(provider_id),
        value=value,
        description="Codex companion OAuth credentials for ChatGPT quota reads",
    )
    return value


async def delete_companion_credentials(session: AsyncSession, provider_id: int) -> bool:
    """Delete the stored companion login; returns whether one existed."""
    return await ServerConfigRepository(session).delete_server_config(
        companion_config_key(provider_id)
    )


async def companion_status(
    session: AsyncSession, provider_id: int
) -> ProviderQuotaCompanionStatusRead:
    """Non-secret status of the stored companion login."""
    record = await load_companion_record(session, provider_id)
    if record is None:
        return ProviderQuotaCompanionStatusRead(connected=False)
    email = record.get("account_email")
    return ProviderQuotaCompanionStatusRead(
        connected=bool(record.get("access_token")),
        account_email=email if isinstance(email, str) else None,
        expires_at=parse_companion_expiry(record.get("expires_at")),
        has_refresh_token=bool(record.get("refresh_token")),
    )


def _is_fresh(expires_at: datetime | None, *, now: datetime | None = None) -> bool:
    if expires_at is None:
        return True
    current = now or datetime.now(UTC)
    expiry = expires_at if expires_at.tzinfo else expires_at.replace(tzinfo=UTC)
    return expiry > current + timedelta(seconds=REFRESH_SKEW_SECONDS)


async def get_companion_access_token(
    session: AsyncSession,
    provider_id: int,
    *,
    http_client: Any = None,
    force_refresh: bool = False,
    failed_token: str | None = None,
) -> tuple[str, str | None]:
    """Return a usable ``(access_token, account_id)`` for the companion login.

    Serializes refresh-token rotation per provider and re-reads the row inside the
    lock, so two concurrent requests cannot both spend the same refresh token.
    Raises :class:`CompanionAuthError` when the login must be re-linked.
    """
    credentials = await load_companion_credentials(session, provider_id)
    if credentials is None or not credentials.access_token:
        raise CompanionAuthError(
            "No Codex companion login is stored for this provider. Connect one to read quota."
        )
    if failed_token is None and not force_refresh and _is_fresh(credentials.expires_at):
        return credentials.access_token, credentials.account_id

    async with _REFRESH_LOCKS.get(provider_id):
        credentials = await load_companion_credentials(session, provider_id)
        if credentials is None or not credentials.access_token:
            raise CompanionAuthError(
                "No Codex companion login is stored for this provider. Connect one to read quota."
            )
        if (
            failed_token is not None
            and credentials.access_token != failed_token
            and _is_fresh(credentials.expires_at)
        ):
            # A queued peer rotated the token while this request waited for the lock.
            return credentials.access_token, credentials.account_id
        if failed_token is None and not force_refresh and _is_fresh(credentials.expires_at):
            return credentials.access_token, credentials.account_id
        if not credentials.refresh_token:
            raise CompanionAuthError(
                "The Codex companion access token expired and no refresh token is stored. "
                "Reconnect the Codex companion login."
            )
        try:
            payload = await refresh_codex_token(
                refresh_token=credentials.refresh_token, http_client=http_client
            )
        except ValidationError as exc:
            raise CompanionAuthError(f"{exc} Reconnect the Codex companion login.") from exc

        expires_at = datetime.fromtimestamp(time.time() + payload.expires_in, tz=UTC)
        account_id = credentials.account_id or extract_account_id(
            payload.access_token, payload.id_token
        )
        account_email = extract_account_email(payload.id_token) or credentials.account_email
        await save_companion_credentials(
            session,
            provider_id,
            CompanionCredentials(
                access_token=payload.access_token,
                refresh_token=payload.refresh_token or credentials.refresh_token,
                expires_at=expires_at,
                account_id=account_id,
                account_email=account_email,
            ),
        )
        await session.commit()
        return payload.access_token, account_id


__all__ = [
    "CODEX_AUTHORIZE_URL",
    "CODEX_CLIENT_ID",
    "CODEX_DEFAULT_REDIRECT_URI",
    "CODEX_ORIGINATOR",
    "CODEX_SCOPES",
    "CODEX_TOKEN_URL",
    "CODEX_USAGE_ORIGINATOR",
    "CODEX_USER_AGENT",
    "REFRESH_SKEW_SECONDS",
    "CodexTokenPayload",
    "CompanionAuthError",
    "CompanionCredentials",
    "build_codex_authorization_url",
    "companion_config_key",
    "companion_status",
    "delete_companion_credentials",
    "exchange_codex_authorization_code",
    "extract_account_email",
    "extract_account_id",
    "get_companion_access_token",
    "load_companion_credentials",
    "load_companion_record",
    "parse_companion_expiry",
    "read_companion_credentials",
    "refresh_codex_token",
    "save_companion_credentials",
    "start_codex_companion_flow",
    "validate_codex_redirect_uri",
]
