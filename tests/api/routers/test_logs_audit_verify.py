"""Audit chain verification streams in bounded batches across the whole chain."""

from collections.abc import AsyncIterator

import pytest
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from llm_proxy.api.routers import logs as logs_router
from llm_proxy.database.repositories.log_repository import LogRepository
from llm_proxy.database.tables import AuditSequence, RequestLog


@pytest.fixture
async def session(tmp_path) -> AsyncIterator[AsyncSession]:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/audit.db")
    async with engine.begin() as conn:
        await conn.run_sync(RequestLog.__table__.create)
        await conn.run_sync(AuditSequence.__table__.create)
    maker = async_sessionmaker(engine, expire_on_commit=False)
    async with maker() as session:
        yield session
    await engine.dispose()


def _audit_row(seed: str) -> RequestLog:
    return RequestLog(
        timestamp=1_700_000_000.0 + len(seed),
        request_id=f"audit-{seed}",
        endpoint=f"/api/audit/{seed}",
        method="POST",
        log_type="audit",
        status_code=200,
        request_headers={},
        request_body={"action": seed},
        response_headers={},
        response_body={},
    )


async def _seed_chain(session: AsyncSession, count: int) -> None:
    session.add(AuditSequence(id=1, current_sequence=0, last_hash="GENESIS", updated_at=1.0))
    await session.flush()
    repo = LogRepository(session)
    for index in range(count):
        await repo.create_audit_log_with_integrity(_audit_row(f"row-{index}"))
    await session.commit()


async def _verify(
    session: AsyncSession,
    *,
    start_sequence: int | None = None,
    end_sequence: int | None = None,
) -> dict[str, object]:
    return await logs_router.verify_audit_integrity(
        session=session,
        start_sequence=start_sequence,
        end_sequence=end_sequence,
    )


@pytest.mark.asyncio
async def test_verification_spans_batches_with_one_ongoing_chain(session, monkeypatch):
    await _seed_chain(session, 5)
    monkeypatch.setattr(logs_router, "_AUDIT_VERIFY_BATCH_SIZE", 2)

    result = await _verify(session)

    assert result == {"valid": True, "verified_count": 5, "errors": []}


@pytest.mark.asyncio
async def test_tampering_is_detected_across_a_batch_boundary(session, monkeypatch):
    await _seed_chain(session, 5)
    monkeypatch.setattr(logs_router, "_AUDIT_VERIFY_BATCH_SIZE", 2)
    await session.execute(
        update(RequestLog).where(RequestLog.sequence_number == 2).values(content_hash="0" * 64)
    )
    await session.commit()

    result = await _verify(session)

    assert result["valid"] is False
    assert result["verified_count"] == 5
    errors = result["errors"]
    assert any(
        error["sequence"] == 2 and "Content hash mismatch" in error["error"] for error in errors
    )
    # Sequence 3 sits in the next fetched batch; it only sees the broken chain
    # hash if previous_chain_hash is carried across batches.
    assert any(error["sequence"] == 3 and "Chain broken" in error["error"] for error in errors)


@pytest.mark.asyncio
async def test_start_sequence_skips_the_chain_check_at_the_range_start(session, monkeypatch):
    await _seed_chain(session, 4)
    monkeypatch.setattr(logs_router, "_AUDIT_VERIFY_BATCH_SIZE", 2)

    result = await _verify(session, start_sequence=3, end_sequence=4)

    assert result == {"valid": True, "verified_count": 2, "errors": []}
    remaining = (
        (
            await session.execute(
                select(RequestLog.sequence_number).order_by(RequestLog.sequence_number)
            )
        )
        .scalars()
        .all()
    )
    assert remaining == [1, 2, 3, 4]


@pytest.mark.asyncio
async def test_empty_audit_log_verifies_cleanly(session):
    result = await _verify(session)

    assert result == {"valid": True, "verified_count": 0, "errors": []}
