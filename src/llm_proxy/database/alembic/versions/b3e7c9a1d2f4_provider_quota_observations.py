"""provider quota observations for model-weighted estimation

Revision ID: b3e7c9a1d2f4
Revises: e4f1a7c2b9d6
Create Date: 2026-12-30 00:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "b3e7c9a1d2f4"
down_revision: str | None = "e4f1a7c2b9d6"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "provider_quota_observations",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("provider_name", sa.String(length=100), nullable=False),
        sa.Column("window_id", sa.String(length=50), nullable=False),
        sa.Column("observed_at", sa.Float(), nullable=False),
        sa.Column("used_percent", sa.Float(), nullable=False),
        sa.Column("resets_at", sa.Float(), nullable=True),
        sa.Column("window_seconds", sa.Integer(), nullable=True),
        sa.Column("interval_usage", sa.JSON(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "provider_name",
            "window_id",
            "observed_at",
            name="uq_provider_quota_observation",
        ),
    )
    op.create_index(
        "ix_provider_quota_obs_provider_window_time",
        "provider_quota_observations",
        ["provider_name", "window_id", "observed_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_provider_quota_obs_provider_window_time",
        table_name="provider_quota_observations",
    )
    op.drop_table("provider_quota_observations")
