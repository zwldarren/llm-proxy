"""per-bucket model experience and quality reward

Revision ID: c9e4f1a2b3d5
Revises: b7d2e4f6a8c1
Create Date: 2026-12-28 00:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "c9e4f1a2b3d5"
down_revision: str | None = "b7d2e4f6a8c1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("model_experience", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column("quality_reward", sa.Float(), server_default=sa.text("0.5"), nullable=False)
        )

    op.create_table(
        "model_experience_buckets",
        sa.Column("name", sa.String(length=100), nullable=False),
        sa.Column("scope", sa.String(length=32), nullable=False),
        sa.Column("bucket", sa.String(length=32), nullable=False),
        sa.Column("samples", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("reward_mean", sa.Float(), nullable=False, server_default=sa.text("0.5")),
        sa.Column("quality_reward", sa.Float(), nullable=False, server_default=sa.text("0.5")),
        sa.Column("reliability", sa.Float(), nullable=False, server_default=sa.text("1.0")),
        sa.Column("updated_at", sa.Float(), nullable=False, server_default=sa.text("0")),
        sa.ForeignKeyConstraint(["name"], ["models.name"], ondelete="CASCADE", onupdate="CASCADE"),
        sa.PrimaryKeyConstraint("name", "scope", "bucket"),
    )


def downgrade() -> None:
    op.drop_table("model_experience_buckets")
    with op.batch_alter_table("model_experience", schema=None) as batch_op:
        batch_op.drop_column("quality_reward")
