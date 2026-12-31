"""add_request_logs_query_indexes

Revision ID: 288aad788697
Revises: b3e7c9a1d2f4
Create Date: 2026-12-30 21:24:58.965440

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "288aad788697"
down_revision: str | None = "b3e7c9a1d2f4"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add covering and partial indexes for dashboard, log and retention queries.

    Direct ``op.create_index`` avoids SQLite batch table recreation on large
    tables.
    """
    op.create_index(
        "ix_request_logs_log_type_ts_status",
        "request_logs",
        ["log_type", "timestamp", "status_code"],
        unique=False,
    )
    op.create_index(
        "ix_request_logs_user_type_ts",
        "request_logs",
        ["user_id", "log_type", "timestamp"],
        unique=False,
    )
    op.create_index(
        "ix_request_logs_fallback_ts",
        "request_logs",
        ["log_type", "timestamp"],
        unique=False,
        sqlite_where=sa.text("fallback_count > 0"),
        postgresql_where=sa.text("fallback_count > 0"),
    )
    op.create_index(
        "ix_request_logs_type_api_key_ts",
        "request_logs",
        ["log_type", "api_key_name", "timestamp"],
        unique=False,
    )
    op.create_index(
        "ix_request_logs_audit_seq",
        "request_logs",
        ["sequence_number"],
        unique=False,
        sqlite_where=sa.text("log_type = 'audit' AND sequence_number IS NOT NULL"),
        postgresql_where=sa.text("log_type = 'audit' AND sequence_number IS NOT NULL"),
    )
    op.create_index(
        "ix_usage_records_api_key_ts",
        "usage_records",
        ["api_key_name", "timestamp"],
        unique=False,
    )
    op.create_index(
        "ix_usage_records_user_ts",
        "usage_records",
        ["user_id", "timestamp"],
        unique=False,
    )
    op.create_index(
        "ix_usage_records_provider_ts",
        "usage_records",
        ["provider", "timestamp"],
        unique=False,
    )
    op.create_index(
        "ix_batch_files_created_at",
        "batch_files",
        ["created_at"],
        unique=False,
    )
    op.create_index(
        "ix_batch_jobs_created_at",
        "batch_jobs",
        ["created_at"],
        unique=False,
    )
    op.create_index(
        "ix_batch_jobs_input_file_id",
        "batch_jobs",
        ["input_file_id"],
        unique=False,
    )
    op.create_index(
        "ix_batch_jobs_output_file_id",
        "batch_jobs",
        ["output_file_id"],
        unique=False,
    )
    op.create_index(
        "ix_batch_jobs_error_file_id",
        "batch_jobs",
        ["error_file_id"],
        unique=False,
    )
    op.create_index(
        "ix_feedback_records_created_at",
        "feedback_records",
        ["created_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_feedback_records_created_at", table_name="feedback_records")
    op.drop_index("ix_batch_jobs_error_file_id", table_name="batch_jobs")
    op.drop_index("ix_batch_jobs_output_file_id", table_name="batch_jobs")
    op.drop_index("ix_batch_jobs_input_file_id", table_name="batch_jobs")
    op.drop_index("ix_batch_jobs_created_at", table_name="batch_jobs")
    op.drop_index("ix_batch_files_created_at", table_name="batch_files")
    op.drop_index("ix_usage_records_provider_ts", table_name="usage_records")
    op.drop_index("ix_usage_records_user_ts", table_name="usage_records")
    op.drop_index("ix_usage_records_api_key_ts", table_name="usage_records")
    op.drop_index("ix_request_logs_audit_seq", table_name="request_logs")
    op.drop_index("ix_request_logs_type_api_key_ts", table_name="request_logs")
    op.drop_index("ix_request_logs_fallback_ts", table_name="request_logs")
    op.drop_index("ix_request_logs_user_type_ts", table_name="request_logs")
    op.drop_index("ix_request_logs_log_type_ts_status", table_name="request_logs")
