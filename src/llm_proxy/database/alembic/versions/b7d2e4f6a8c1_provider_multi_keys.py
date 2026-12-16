"""provider multi-key support

Revision ID: b7d2e4f6a8c1
Revises: a4c9e2f7b1d3
Create Date: 2026-12-15 00:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "b7d2e4f6a8c1"
down_revision: str | None = "a4c9e2f7b1d3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add the per-provider key ring, log key attribution and batch key binding."""
    op.create_table(
        "provider_api_keys",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("provider_id", sa.Integer(), nullable=False),
        sa.Column("label", sa.String(length=100), nullable=True),
        sa.Column("api_key", sa.Text(), nullable=False),
        sa.Column("weight", sa.Float(), server_default=sa.text("1.0"), nullable=False),
        sa.Column("enabled", sa.Boolean(), server_default=sa.true(), nullable=False),
        sa.ForeignKeyConstraint(["provider_id"], ["providers.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_provider_api_keys_provider_id", "provider_api_keys", ["provider_id"], unique=False
    )

    # Seed the ring from the legacy single key column. The stored value is
    # already encrypted (or legacy plaintext), so copy it verbatim.
    op.execute(
        sa.text(
            "INSERT INTO provider_api_keys (provider_id, label, api_key, weight, enabled) "
            "SELECT id, NULL, api_key, 1.0, TRUE FROM providers "
            "WHERE api_key IS NOT NULL AND api_key != ''"
        )
    )

    with op.batch_alter_table("request_logs", schema=None) as batch_op:
        batch_op.add_column(sa.Column("provider_key_id", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("provider_key_label", sa.String(length=100), nullable=True))

    with op.batch_alter_table("usage_records", schema=None) as batch_op:
        batch_op.add_column(sa.Column("provider_key_id", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("provider_key_label", sa.String(length=100), nullable=True))

    with op.batch_alter_table("batch_jobs", schema=None) as batch_op:
        batch_op.add_column(sa.Column("provider_key_id", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("provider_key_label", sa.String(length=100), nullable=True))


def downgrade() -> None:
    """Drop the key ring and key attribution columns."""
    with op.batch_alter_table("batch_jobs", schema=None) as batch_op:
        batch_op.drop_column("provider_key_label")
        batch_op.drop_column("provider_key_id")

    with op.batch_alter_table("usage_records", schema=None) as batch_op:
        batch_op.drop_column("provider_key_label")
        batch_op.drop_column("provider_key_id")

    with op.batch_alter_table("request_logs", schema=None) as batch_op:
        batch_op.drop_column("provider_key_label")
        batch_op.drop_column("provider_key_id")

    op.drop_index("ix_provider_api_keys_provider_id", table_name="provider_api_keys")
    op.drop_table("provider_api_keys")
