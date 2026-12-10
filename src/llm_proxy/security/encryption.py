"""API key encryption utilities for secure storage.

API keys are encrypted at rest with Fernet. The key is derived from the
``ENCRYPTION_KEY`` environment variable, which must be at least 32 characters;
when it is unset or empty encryption is disabled and keys are stored in plaintext
(deliberately, with a startup warning).
"""

import base64
import hashlib

lazy from cryptography.fernet import Fernet, InvalidToken

from llm_proxy.core.exceptions import EncryptionError
from llm_proxy.observability.logger import get_logger

logger = get_logger(__name__)

_MIN_KEY_LENGTH = 32

_fernet_instance: Fernet | None = None
_encryption_enabled: bool | None = None


def _derive_key(encryption_key: str) -> bytes:
    derived_key = hashlib.sha256(encryption_key.encode()).digest()
    return base64.urlsafe_b64encode(derived_key)


def init_encryption(encryption_key: str | None = None) -> None:
    """Initialize encryption at startup; an empty key disables it (plaintext storage)."""
    global _fernet_instance, _encryption_enabled

    _fernet_instance = None
    _encryption_enabled = False

    if not encryption_key:
        logger.warning(
            "SECURITY WARNING: API key encryption is DISABLED. "
            "API keys will be stored in PLAINTEXT in the database. "
            "Set ENCRYPTION_KEY environment variable (at least 32 characters) "
            "to enable encryption. "
            "Generate a secure key with: "
            'python -c "import secrets; print(secrets.token_urlsafe(32))"'
        )
        return

    if len(encryption_key) < _MIN_KEY_LENGTH:
        logger.warning(
            f"ENCRYPTION_KEY is less than {_MIN_KEY_LENGTH} characters. "
            f"API key encryption is disabled for security."
        )
        return

    key_bytes = _derive_key(encryption_key)
    _fernet_instance = Fernet(key_bytes)
    _encryption_enabled = True


def _get_fernet() -> Fernet | None:
    """The live Fernet instance; requires ``init_encryption`` at startup."""
    return _fernet_instance if _encryption_enabled else None


def is_encryption_enabled() -> bool:
    return bool(_encryption_enabled and _fernet_instance is not None)


def encrypt_api_key(api_key: str | None) -> str | None:
    """Encrypt an API key for storage, or return it unchanged when encryption is off.

    Fail-closed: when encryption is enabled and the primitive fails, this raises
    :class:`EncryptionError` and never returns the plaintext key.
    """
    if not api_key:
        return api_key

    # Already encrypted.
    if api_key.startswith("enc:"):
        return api_key

    fernet = _get_fernet()
    if fernet is None:
        logger.debug("Encryption not enabled, storing API key in plaintext")
        return api_key

    try:
        encrypted = fernet.encrypt(api_key.encode())
        return f"enc:{encrypted.decode()}"
    except Exception as e:
        logger.error(f"Failed to encrypt API key: {e}")
        # Fail closed: never fall back to plaintext when encryption fails.
        raise EncryptionError(f"Failed to encrypt API key: {e}") from e


def decrypt_api_key(encrypted_key: str | None) -> str | None:
    """Decrypt an encrypted API key, or return an unencrypted value as-is.

    Raises :class:`EncryptionError` when an ``enc:`` value cannot be decrypted.
    """
    if not encrypted_key:
        return encrypted_key

    # Not encrypted: legacy plaintext rows written while encryption was
    # disabled are read back as-is (intentional read compatibility).
    if not encrypted_key.startswith("enc:"):
        return encrypted_key

    fernet = _get_fernet()
    if fernet is None:
        # Fail closed: an 'enc:'-prefixed value cannot be decrypted without the
        # key, and returning ciphertext would only fail later at the provider.
        raise EncryptionError(
            "Cannot decrypt API key: encryption not enabled. "
            "Set ENCRYPTION_KEY environment variable."
        )

    try:
        encrypted_data = encrypted_key[4:]
        decrypted = fernet.decrypt(encrypted_data.encode())
        return decrypted.decode()
    except InvalidToken as e:
        logger.error(
            "Failed to decrypt API key: invalid token. The ENCRYPTION_KEY may have changed."
        )
        raise EncryptionError("Failed to decrypt API key: invalid token") from e
    except Exception as e:
        logger.error(f"Failed to decrypt API key: {e}")
        raise EncryptionError(f"Failed to decrypt API key: {e}") from e


def decrypt_api_keys(encrypted_keys: list[str | None]) -> list[str | None]:
    if not encrypted_keys:
        return []
    return [decrypt_api_key(key) for key in encrypted_keys]
