"""User account persistence; password verification itself lives in
``llm_proxy.security.passwords`` (bcrypt).
"""

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError, MultipleResultsFound

from llm_proxy.core.budget import effective_budget_window
from llm_proxy.database.repositories.base import BaseRepository
from llm_proxy.database.tables import ApiKeyRecord, UserRecord, UserSessionRecord

ALLOWED_ROLES = frozenset({"admin", "viewer"})


class UserRepository(BaseRepository):
    async def get_by_username(self, username: str) -> UserRecord | None:
        """Get a user by username (case-insensitive, literal match).

        ``ILIKE`` treats ``%``/``_`` in the submitted name as wildcards, which
        both defeats the per-account lockout (each spelling is a distinct
        bucket) and makes an ambiguous pattern raise ``MultipleResultsFound``
        as an unauthenticated 500. Compare the normalized value instead.
        """
        stmt = select(UserRecord).where(func.lower(UserRecord.username) == username.strip().lower())
        result = await self.session.execute(stmt)
        try:
            return result.scalar_one_or_none()
        except MultipleResultsFound:
            # Legacy rows differing only by case: refuse the ambiguous login
            # rather than choosing an account arbitrarily.
            return None

    async def get_by_login(self, identifier: str) -> UserRecord | None:
        """Resolve a login identifier as username first, then verified email.

        The login form has one field; username-first preserves existing
        identifiers for accounts that later add an email.
        """
        normalized = identifier.strip().lower()
        user = await self.get_by_username(normalized)
        if user is not None:
            return user
        result = await self.session.execute(
            select(UserRecord).where(UserRecord.email == normalized)
        )
        return result.scalar_one_or_none()

    async def get_by_email(self, email: str) -> UserRecord | None:
        normalized = email.strip().lower()
        result = await self.session.execute(
            select(UserRecord).where(UserRecord.email == normalized)
        )
        return result.scalar_one_or_none()

    async def is_email_taken(self, email: str, *, exclude_user_id: int | None = None) -> bool:
        normalized = email.strip().lower()
        stmt = select(UserRecord.id).where(UserRecord.email == normalized)
        if exclude_user_id is not None:
            stmt = stmt.where(UserRecord.id != exclude_user_id)
        result = await self.session.execute(stmt.limit(1))
        return result.first() is not None

    async def set_email(
        self,
        user_id: int,
        email: str | None,
        *,
        verified_by: str | None = None,
    ) -> UserRecord | None:
        """Set or clear the login email, preserving the verification source."""
        user = await self.get_by_id(user_id)
        if user is None:
            return None
        normalized = (email or "").strip().lower()
        if not normalized:
            user.email = None
            user.email_verified_at = None
            user.email_verified_by = None
            await self.session.flush()
            await self.session.refresh(user)
            return user
        if await self.is_email_taken(normalized, exclude_user_id=user_id):
            raise ValueError(f"Email '{normalized}' is already in use")
        user.email = normalized
        user.email_verified_at = datetime.now(UTC) if verified_by else None
        user.email_verified_by = verified_by
        try:
            await self.session.flush()
        except IntegrityError:
            raise ValueError(f"Email '{normalized}' is already in use") from None
        await self.session.refresh(user)
        return user

    async def _username_taken(self, username: str, *, exclude_user_id: int | None = None) -> bool:
        """Whether any account already uses *username* case-insensitively.

        Unlike :meth:`get_by_username`, this distinguishes "ambiguous legacy
        rows" from "absent": it only asks whether at least one row exists, so
        creation and rename cannot add a third case variant to a set that
        already fails to authenticate.
        """
        stmt = select(UserRecord.id).where(func.lower(UserRecord.username) == username)
        if exclude_user_id is not None:
            stmt = stmt.where(UserRecord.id != exclude_user_id)
        stmt = stmt.limit(1)
        result = await self.session.execute(stmt)
        return result.first() is not None

    async def has_admin(self) -> bool:
        """True when at least one active admin exists (drives the first-run setup)."""
        return await self.count_active_admins() > 0

    async def count_active_admins(self, *, for_update: bool = False) -> int:
        """Count active admins; backs the last-active-admin guards on delete /
        demote / deactivate.

        ``for_update`` locks the admin rows for the rest of the transaction:
        the count alone lets two concurrent removals each observe two admins
        and leave zero. Locking serializes them (a no-op on SQLite, which
        serializes writers anyway).
        """
        condition = (UserRecord.role == "admin", UserRecord.is_active.is_(True))
        if for_update:
            # PostgreSQL rejects FOR UPDATE on an aggregate, so lock the rows
            # and count them in Python.
            stmt = select(UserRecord.id).where(*condition).with_for_update()
            result = await self.session.execute(stmt)
            return len(result.scalars().all())
        stmt = select(func.count()).select_from(UserRecord).where(*condition)
        result = await self.session.execute(stmt)
        return result.scalar() or 0

    async def create_initial_admin(self, username: str, password_hash: str) -> UserRecord:
        """Atomically check and create the first admin user.

        ``SELECT ... FOR UPDATE`` so two concurrent setup requests cannot both
        pass ``has_admin()``. Raises ValueError if an admin already exists.
        """
        stmt = (
            select(UserRecord.id)
            .where(UserRecord.role == "admin", UserRecord.is_active.is_(True))
            .with_for_update()
        )
        result = await self.session.execute(stmt)
        if result.first() is not None:
            raise ValueError("Admin user already exists")

        user = UserRecord(
            username=username.strip().lower(),
            password_hash=password_hash,
            role="admin",
            is_active=True,
        )
        self.session.add(user)
        await self.session.flush()
        await self.session.refresh(user)
        return user

    async def list_users(
        self,
        limit: int | None = None,
        offset: int | None = None,
        *,
        search: str | None = None,
        sort_by: str = "username",
        sort_dir: str = "asc",
    ) -> list[UserRecord]:
        """Search, sort and paginate users; ``search`` is a case-insensitive
        username substring. ``sort_by`` accepts ``username``, ``role``,
        ``status`` (active first in asc) or ``created``.
        """
        stmt = select(UserRecord)
        if search:
            stmt = stmt.where(func.lower(UserRecord.username).contains(search.strip().lower()))
        order_column = {
            "username": UserRecord.username,
            "role": UserRecord.role,
            "status": UserRecord.is_active,
            "created": UserRecord.created_at,
        }.get(sort_by, UserRecord.username)
        order = order_column.asc() if sort_dir == "asc" else order_column.desc()
        # id is the tie-breaker: a page boundary must not drop or repeat rows
        # when several users share the sort value.
        stmt = stmt.order_by(order, UserRecord.id.asc())
        if limit is not None:
            stmt = stmt.limit(limit)
        if offset is not None:
            stmt = stmt.offset(offset)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def count_users(self, *, search: str | None = None) -> int:
        """Count users, applying the same search filter as :meth:`list_users`."""
        stmt = select(func.count()).select_from(UserRecord)
        if search:
            stmt = stmt.where(func.lower(UserRecord.username).contains(search.strip().lower()))
        result = await self.session.execute(stmt)
        return result.scalar() or 0

    async def get_by_id(self, user_id: int) -> UserRecord | None:
        stmt = select(UserRecord).where(UserRecord.id == user_id)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_for_update(self, user_id: int) -> UserRecord | None:
        """Read a user row and lock it for the rest of the transaction.

        The anchor for "is this the last usable factor?" guards: the check and
        the delete that follows it must not interleave with a second request,
        or two concurrent removals each observe two factors and both succeed.
        Locking the account row serializes those transactions (a no-op on
        SQLite, which serializes writers anyway).
        """
        stmt = select(UserRecord).where(UserRecord.id == user_id).with_for_update()
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def update_password(self, user_id: int, password_hash: str) -> bool:
        user = await self.get_by_id(user_id)
        if not user:
            return False
        user.password_hash = password_hash
        await self.session.flush()
        return True

    async def update_username(self, user_id: int, new_username: str) -> UserRecord | None:
        """Rename a user, normalizing like on creation; a no-op rename succeeds
        silently.

        An actual rename bumps ``token_version`` so any previously issued JWT
        stops working (a leaked JWT must not become valid again if the username
        is recycled). Raises ValueError when the new name is taken.
        """
        user = await self.get_by_id(user_id)
        if user is None:
            return None

        normalized = new_username.strip().lower()
        if normalized != user.username:
            if await self._username_taken(normalized, exclude_user_id=user_id):
                raise ValueError(f"User '{normalized}' already exists")
            user.username = normalized
            try:
                await self.session.flush()
            except IntegrityError:
                raise ValueError(f"User '{normalized}' already exists") from None
            # Bump token_version only after the rename persisted, so a failed
            # (rolled-back) flush doesn't leave the in-memory version bumped.
            user.token_version = (user.token_version or 0) + 1
            await self.session.flush()
            await self.session.refresh(user)
        return user

    async def increment_token_version(self, user_id: int) -> bool:
        """Bump the user's token version, invalidating all previously issued JWTs."""
        user = await self.get_by_id(user_id)
        if not user:
            return False
        user.token_version = (user.token_version or 0) + 1
        await self.session.flush()
        return True

    async def set_allowed_models(self, user_id: int, allowed_models: list[str] | None) -> bool:
        """Set the user's model allowlist (None = unrestricted)."""
        user = await self.get_by_id(user_id)
        if not user:
            return False
        user.allowed_models = allowed_models
        await self.session.flush()
        return True

    async def set_rate_limit(self, user_id: int, rate_limit_rpm: int | None) -> UserRecord | None:
        """Set the account-level requests-per-minute cap (None = unlimited)."""
        user = await self.get_by_id(user_id)
        if not user:
            return None
        user.rate_limit_rpm = rate_limit_rpm
        await self.session.flush()
        await self.session.refresh(user)
        return user

    async def set_budget(
        self,
        user_id: int,
        *,
        budget_usd: float | None,
        budget_period: str | None,
        budget_reset_day: int | None,
    ) -> UserRecord | None:
        """Set the user's account-level budget (None cap = unlimited, clears the window).

        The cap aggregates spend across all of the user's API keys; key-level
        budgets are self-service and unaffected by this envelope.
        """
        user = await self.get_by_id(user_id)
        if not user:
            return None
        budget_usd, budget_period, budget_reset_day = effective_budget_window(
            budget_usd, budget_period, budget_reset_day
        )
        user.budget_usd = budget_usd
        user.budget_period = budget_period
        user.budget_reset_day = budget_reset_day
        if budget_usd is None:
            # Clearing the cap also drops a stale manual reset stamp: without
            # this, re-setting a budget later would count spend from the period
            # in which the account was unlimited.
            user.budget_reset_at = None
        await self.session.flush()
        await self.session.refresh(user)
        return user

    async def reset_budget(self, user_id: int) -> UserRecord | None:
        """Manually reset the current budget window's accumulated spend.

        Stamps ``budget_reset_at=now``; current-period spend then counts only
        usage at or after this point.
        """
        user = await self.get_by_id(user_id)
        if not user:
            return None
        user.budget_reset_at = datetime.now(UTC)
        await self.session.flush()
        await self.session.refresh(user)
        return user

    async def set_role(self, user_id: int, role: str) -> UserRecord | None:
        """Change a user's role; raises ValueError unless it is in ``ALLOWED_ROLES``."""
        if role not in ALLOWED_ROLES:
            raise ValueError(f"Invalid role: {role}. Must be one of {sorted(ALLOWED_ROLES)}")
        user = await self.get_by_id(user_id)
        if not user:
            return None
        user.role = role
        await self.session.flush()
        await self.session.refresh(user)
        return user

    async def set_must_change_password(self, user_id: int, value: bool) -> bool:
        """Set or clear the forced-password-change flag for a user."""
        user = await self.get_by_id(user_id)
        if not user:
            return False
        user.must_change_password = value
        await self.session.flush()
        return True

    async def deactivate_user(self, user_id: int) -> bool:
        return await self.set_active(user_id, False) is not None

    async def set_active(self, user_id: int, is_active: bool) -> UserRecord | None:
        """Activate or deactivate a user account.

        Deactivation blocks login and (via the API-key cache snapshot of the
        owner's status) stops all of the user's API keys from authenticating.
        """
        user = await self.get_by_id(user_id)
        if not user:
            return None
        user.is_active = is_active
        await self.session.flush()
        await self.session.refresh(user)
        return user

    async def delete_user(self, user_id: int) -> bool:
        """Delete a user after verifying no dependent records exist; raises
        ValueError if the user still has active API keys or sessions.
        """
        user = await self.get_by_id(user_id)
        if not user:
            return False

        # Only active sessions block deletion; deactivated sessions are
        # effectively orphaned and will be cleaned up.
        for table, label, active_filter in [
            (ApiKeyRecord, "API keys", ApiKeyRecord.is_active.is_(True)),
            (UserSessionRecord, "sessions", UserSessionRecord.is_active.is_(True)),
        ]:
            stmt = (
                select(func.count())
                .select_from(table)
                .where(table.user_id == user_id, active_filter)  # type: ignore[union-attr]
            )
            result = await self.session.execute(stmt)
            count = result.scalar()
            if count and count > 0:
                raise ValueError(
                    f"Cannot delete user {user_id}: {count} {label} still reference this user. "
                    f"Delete the {label} first or deactivate the user instead."
                )

        await self.session.delete(user)
        await self.session.flush()
        return True

    async def create_user(
        self,
        username: str,
        password_hash: str,
        role: str = "viewer",
        must_change_password: bool = False,
        *,
        email: str | None = None,
        email_verified_by: str | None = None,
    ) -> UserRecord:
        """Create a user with a pre-hashed password.

        Normalizes the username to lowercase; ``must_change_password`` forces
        the admin-created user to set a new password first (the initial
        password is known to the admin). Raises ValueError for an invalid role
        or a taken username.
        """
        if role not in ALLOWED_ROLES:
            raise ValueError(f"Invalid role: {role}. Must be one of {sorted(ALLOWED_ROLES)}")

        normalized = username.strip().lower()

        if await self._username_taken(normalized):
            raise ValueError(f"User '{normalized}' already exists")

        user = UserRecord(
            username=normalized,
            password_hash=password_hash,
            role=role,
            is_active=True,
            must_change_password=must_change_password,
            email=(email or "").strip().lower() or None,
            email_verified_at=datetime.now(UTC) if email and email_verified_by else None,
            email_verified_by=email_verified_by if email else None,
        )
        self.session.add(user)
        try:
            await self.session.flush()
        except IntegrityError:
            raise ValueError(f"User '{normalized}' already exists") from None
        await self.session.refresh(user)
        return user

    async def get_tracing_config(self, user_id: int) -> dict[str, Any] | None:
        """Return the user's personal tracing configuration, or None if unset.

        When unset, the user's requests fall back to the admin-managed global
        tracing configuration.
        """
        user = await self.get_by_id(user_id)
        if user is None:
            return None
        return user.tracing_config

    async def set_tracing_config(self, user_id: int, config: dict[str, Any] | None) -> bool:
        """Persist the user's personal tracing configuration; ``None`` clears it."""
        user = await self.get_by_id(user_id)
        if user is None:
            return False
        user.tracing_config = config
        await self.session.flush()
        return True
