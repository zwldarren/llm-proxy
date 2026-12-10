from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession


class BaseRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def delete_in_batches(
        self,
        model: Any,
        conditions: list[Any],
        *,
        size: int = 2000,
    ) -> int:
        """Delete rows matching ``conditions`` in bounded, separately committed batches.

        A single unbounded DELETE over a large backlog holds the write lock for
        its whole duration; chunked PK batches keep each transaction short and
        release the lock between them. Every batch is its own transaction, so a
        failure mid-way leaves the already-deleted rows deleted (retention is
        idempotent and re-run daily).
        """
        total = 0
        while True:
            # SKIP LOCKED keeps concurrently running cleanup tasks (one per
            # uvicorn worker) from locking the same candidate rows; each claim
            # sees only rows no other worker is deleting. SQLite ignores the
            # locking clause (single writer), so both backends share this path.
            doomed = (
                select(model.id).where(*conditions).limit(size).with_for_update(skip_locked=True)
            )
            result = await self.session.execute(delete(model).where(model.id.in_(doomed)))
            deleted = int(getattr(result, "rowcount", 0) or 0)
            await self.session.commit()
            total += deleted
            if deleted < size:
                return total

    def _prepare_metadata_data(
        self,
        data: dict[str, Any],
        parameter_overrides_key: str = "parameter_overrides",
        metadata_key: str = "metadata",
        keys_to_remove: list[str] | None = None,
    ) -> dict[str, Any]:
        """Merge ``parameter_overrides`` into ``metadata``, dropping ``keys_to_remove``.

        Shared by the provider and model repositories' data preparation.
        """
        result = data.copy()
        parameter_overrides = result.pop(parameter_overrides_key, {})

        metadata = result.get(metadata_key, {})
        if not isinstance(metadata, dict):
            metadata = {}

        if parameter_overrides:
            metadata[parameter_overrides_key] = parameter_overrides

        if keys_to_remove:
            for key in keys_to_remove:
                metadata.pop(key, None)

        result[metadata_key] = metadata
        return result
