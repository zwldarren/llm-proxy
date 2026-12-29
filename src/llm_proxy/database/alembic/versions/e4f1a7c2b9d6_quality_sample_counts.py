"""separate quality sample counts from request observation counts

Revision ID: e4f1a7c2b9d6
Revises: c9e4f1a2b3d5
Create Date: 2026-12-29 00:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "e4f1a7c2b9d6"
down_revision: str | None = "c9e4f1a2b3d5"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("model_experience", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column("quality_samples", sa.Integer(), server_default=sa.text("0"), nullable=False)
        )
    with op.batch_alter_table("model_experience_buckets", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column("quality_samples", sa.Integer(), server_default=sa.text("0"), nullable=False)
        )


def downgrade() -> None:
    with op.batch_alter_table("model_experience_buckets", schema=None) as batch_op:
        batch_op.drop_column("quality_samples")
    with op.batch_alter_table("model_experience", schema=None) as batch_op:
        batch_op.drop_column("quality_samples")
