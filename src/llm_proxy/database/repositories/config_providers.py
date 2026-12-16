from typing import Any

from sqlalchemy.orm import selectinload
from sqlalchemy.orm.attributes import set_committed_value
from sqlalchemy.sql import select

from llm_proxy.core.exceptions import ValidationError
from llm_proxy.database.repositories.base import BaseRepository
from llm_proxy.database.tables import ProviderApiKeyRecord, ProviderRecord
from llm_proxy.security.encryption import decrypt_api_key, decrypt_api_keys, encrypt_api_key


def _set_decrypted_value(record: object, attribute: str, decrypted: str) -> None:
    """Install a decrypted value without marking the row dirty.

    Real ORM instances get ``set_committed_value``; test doubles without
    SQLAlchemy state fall back to a plain assignment (they never commit).
    """
    if hasattr(record, "_sa_instance_state"):
        set_committed_value(record, attribute, decrypted)
    else:
        setattr(record, attribute, decrypted)


def _set_decrypted_key(provider: ProviderRecord, decrypted: str) -> None:
    _set_decrypted_value(provider, "api_key", decrypted)


def _key_order(record: ProviderApiKeyRecord) -> tuple[int, int]:
    return (0, record.id) if record.id is not None else (1, 0)


def _new_key_record(entry: dict[str, Any], *, encrypted: str) -> ProviderApiKeyRecord:
    weight = entry.get("weight", 1.0)
    return ProviderApiKeyRecord(
        label=entry.get("label"),
        api_key=encrypted,
        weight=float(weight) if weight is not None else 1.0,
        enabled=bool(entry.get("enabled", True)),
    )


def _decrypt_key_records(provider: ProviderRecord) -> None:
    key_records = provider.api_keys
    if not isinstance(key_records, list) or not key_records:
        return
    encrypted: list[str | None] = [record.api_key for record in key_records]
    for record, decrypted in zip(key_records, decrypt_api_keys(encrypted), strict=True):
        if decrypted is not None:
            _set_decrypted_value(record, "api_key", decrypted)


class ProviderRepository(BaseRepository):
    def _prepare_provider_data(self, **kwargs: Any) -> dict[str, Any]:
        """Moves parameter_overrides, endpoint_base_urls, native_web_search and
        app_attribution into provider_metadata."""
        data = kwargs.copy()
        endpoint_base_urls = data.pop("endpoint_base_urls", {})
        native_web_search = data.pop("native_web_search", None)
        app_attribution = data.pop("app_attribution", None)

        data = self._prepare_metadata_data(
            data,
            parameter_overrides_key="parameter_overrides",
            metadata_key="provider_metadata",
            keys_to_remove=[],
        )

        if endpoint_base_urls:
            data["provider_metadata"]["endpoint_base_urls"] = endpoint_base_urls

        if native_web_search is not None:
            data["provider_metadata"]["native_web_search"] = bool(native_web_search)

        if app_attribution is not None:
            data["provider_metadata"]["app_attribution"] = app_attribution

        return data

    def _decrypt_provider_key(self, provider: ProviderRecord) -> None:
        """Decrypt the singular API key and key ring for a provider in place.

        The decrypted values are installed as the ORM instances' *committed*
        values: a plain assignment marks the row dirty, and the session's
        auto-commit would then write plaintext back over the encrypted columns
        at rest.
        """
        decrypted = decrypt_api_key(provider.api_key)
        assert decrypted is not None
        _set_decrypted_key(provider, decrypted)
        _decrypt_key_records(provider)

    def _decrypt_providers(self, providers: list[ProviderRecord]) -> None:
        """Decrypt API keys for multiple providers in place (see above)."""
        encrypted_keys: list[str | None] = [p.api_key for p in providers]
        decrypted_keys = decrypt_api_keys(encrypted_keys)
        for provider, decrypted_key in zip(providers, decrypted_keys, strict=True):
            if decrypted_key is not None:
                _set_decrypted_key(provider, decrypted_key)
            _decrypt_key_records(provider)

    async def create_provider(
        self,
        name: str,
        type: str,
        api_key: str,
        **kwargs: Any,
    ) -> ProviderRecord:
        """Create a provider and its key ring; keys are encrypted before storage.

        ``api_keys`` (the multi-key payload) wins over the singular ``api_key``
        shorthand when present. ``providers.api_key`` mirrors the first key so
        older readers and the legacy reveal path keep working.
        """
        api_keys_payload = kwargs.pop("api_keys", None)
        data = self._prepare_provider_data(**kwargs)
        key_records: list[ProviderApiKeyRecord] = []
        if api_keys_payload is not None:
            for entry in api_keys_payload:
                secret = entry.get("api_key") or ""
                if not secret:
                    raise ValidationError("New provider API keys require api_key.")
                encrypted = encrypt_api_key(secret) or ""
                key_records.append(_new_key_record(entry, encrypted=encrypted))
            mirrored = key_records[0].api_key if key_records else ""
        else:
            encrypted_api_key = encrypt_api_key(api_key) or ""
            mirrored = encrypted_api_key
            if encrypted_api_key:
                key_records.append(ProviderApiKeyRecord(api_key=encrypted_api_key))
        provider = ProviderRecord(
            name=name,
            type=type,
            api_key=mirrored,
            api_keys=key_records,
            **data,
        )
        self.session.add(provider)
        await self.session.flush()
        await self.session.refresh(provider)
        return provider

    async def get_provider(self, name: str, decrypt: bool = True) -> ProviderRecord | None:
        stmt = (
            select(ProviderRecord)
            .options(
                selectinload(ProviderRecord.oauth_credential),
                selectinload(ProviderRecord.api_keys),
            )
            .where(ProviderRecord.name == name)
        )
        result = await self.session.execute(stmt)
        provider = result.scalar_one_or_none()
        if provider and decrypt:
            self._decrypt_provider_key(provider)
        return provider

    async def get_provider_with_models(
        self, name: str, decrypt: bool = True
    ) -> ProviderRecord | None:
        """Provider with its models loaded via provider mappings."""
        stmt = (
            select(ProviderRecord)
            .options(
                selectinload(ProviderRecord.model_provider_mappings),
                selectinload(ProviderRecord.oauth_credential),
                selectinload(ProviderRecord.api_keys),
            )
            .where(ProviderRecord.name == name)
        )
        result = await self.session.execute(stmt)
        provider = result.scalar_one_or_none()
        if provider and decrypt:
            self._decrypt_provider_key(provider)
        return provider

    async def get_all_providers(self, decrypt: bool = True) -> list[ProviderRecord]:
        stmt = (
            select(ProviderRecord)
            .options(
                selectinload(ProviderRecord.oauth_credential),
                selectinload(ProviderRecord.api_keys),
            )
            .order_by(ProviderRecord.name)
        )
        result = await self.session.execute(stmt)
        providers = list(result.scalars().all())
        if decrypt and providers:
            self._decrypt_providers(providers)
        return providers

    async def get_providers_by_names(
        self, names: list[str], decrypt: bool = True
    ) -> dict[str, ProviderRecord]:
        """Multiple providers in one database round-trip; returns a name-keyed dict."""
        if not names:
            return {}

        stmt = (
            select(ProviderRecord)
            .options(
                selectinload(ProviderRecord.oauth_credential),
                selectinload(ProviderRecord.api_keys),
            )
            .where(ProviderRecord.name.in_(names))
        )
        result = await self.session.execute(stmt)
        providers = list(result.scalars().all())

        if decrypt and providers:
            self._decrypt_providers(providers)

        return {p.name: p for p in providers}

    def _apply_key_ring_update(
        self, provider: ProviderRecord, payload: list[dict[str, Any]]
    ) -> None:
        """Apply full-list key ring semantics to *provider*.

        Entries carrying an existing ``id`` keep their stored secret unless a
        non-empty plaintext ``api_key`` is supplied (a rotation). Existing rows
        missing from the payload are deleted; entries without an ``id`` are new
        and require a plaintext secret.
        """
        existing_by_id = {
            record.id: record for record in provider.api_keys if record.id is not None
        }
        submitted_ids: set[int] = set()
        for entry in payload:
            entry_id = entry.get("id")
            label = entry.get("label")
            weight_raw = entry.get("weight", 1.0)
            weight = float(weight_raw) if weight_raw is not None else 1.0
            enabled = bool(entry.get("enabled", True))
            secret = entry.get("api_key") or ""
            if entry_id is not None:
                record = existing_by_id.get(int(entry_id))
                if record is None:
                    raise ValidationError(f"Unknown provider API key id: {entry_id}")
                record.label = label
                record.weight = weight
                record.enabled = enabled
                if secret:
                    record.api_key = encrypt_api_key(secret) or ""
                submitted_ids.add(record.id)
            else:
                if not secret:
                    raise ValidationError("New provider API keys require api_key.")
                provider.api_keys.append(
                    _new_key_record(entry, encrypted=encrypt_api_key(secret) or "")
                )

        for record in list(provider.api_keys):
            if record.id is not None and record.id not in submitted_ids:
                provider.api_keys.remove(record)

        ordered = sorted(provider.api_keys, key=_key_order)
        provider.api_key = ordered[0].api_key if ordered else ""

    def _apply_legacy_key_update(self, provider: ProviderRecord, api_key: str) -> str:
        """Rotate the singular key: update the first ring key and the mirror.

        Returns the encrypted value for the ``providers.api_key`` column.
        """
        encrypted = encrypt_api_key(api_key) or ""
        ordered = sorted(provider.api_keys, key=_key_order)
        if ordered:
            ordered[0].api_key = encrypted
        elif encrypted:
            provider.api_keys.append(ProviderApiKeyRecord(api_key=encrypted))
        return encrypted

    async def update_provider(
        self,
        name: str,
        **kwargs: Any,
    ) -> ProviderRecord | None:
        """Encrypts key changes before storage when provided."""
        provider = await self.get_provider(name, decrypt=False)
        if not provider:
            return None

        metadata_updates = {}
        if "parameter_overrides" in kwargs:
            metadata_updates["parameter_overrides"] = kwargs.pop("parameter_overrides")
        if "endpoint_base_urls" in kwargs:
            metadata_updates["endpoint_base_urls"] = kwargs.pop("endpoint_base_urls")
        if "native_web_search" in kwargs:
            metadata_updates["native_web_search"] = kwargs.pop("native_web_search")
        if "app_attribution" in kwargs:
            metadata_updates["app_attribution"] = kwargs.pop("app_attribution")

        if metadata_updates:
            metadata = provider.provider_metadata.copy() if provider.provider_metadata else {}
            for key, value in metadata_updates.items():
                if value is not None:
                    metadata[key] = value
                else:
                    metadata.pop(key, None)
            provider.provider_metadata = metadata

        api_keys_payload = kwargs.pop("api_keys", None)
        if api_keys_payload is not None:
            self._apply_key_ring_update(provider, api_keys_payload)
        elif "api_key" in kwargs:
            raw_key = kwargs.pop("api_key")
            kwargs["api_key"] = self._apply_legacy_key_update(provider, raw_key or "")

        for key, value in kwargs.items():
            if hasattr(provider, key):
                setattr(provider, key, value)

        await self.session.flush()
        await self.session.refresh(provider)
        # Keys stay encrypted on the returned record: the admin API must never
        # receive plaintext keys from the repository (responses carry masked
        # forms; explicit reveal endpoints decrypt on demand).
        return provider

    async def delete_provider(self, name: str) -> bool:
        provider = await self.get_provider(name)
        if not provider:
            return False

        await self.session.delete(provider)
        return True
