"""audio and video input capability flags

Revision ID: a4c9e2f7b1d3
Revises: d9a1b2c3e4f5
Create Date: 2026-12-11 12:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "a4c9e2f7b1d3"
down_revision: str | None = "d9a1b2c3e4f5"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

#: Models gain the two media-input flags next to ``supports_images``; smart routing
#: reads them so an audio or video request is never routed to a text-only model.
_COLUMNS = ("supports_audio_input", "supports_video_input")


def upgrade() -> None:
    """Upgrade database schema."""
    with op.batch_alter_table("models", schema=None) as batch_op:
        for column in _COLUMNS:
            batch_op.add_column(
                sa.Column(column, sa.Boolean(), nullable=False, server_default=sa.false())
            )


def downgrade() -> None:
    """Downgrade database schema."""
    with op.batch_alter_table("models", schema=None) as batch_op:
        for column in _COLUMNS:
            batch_op.drop_column(column)
