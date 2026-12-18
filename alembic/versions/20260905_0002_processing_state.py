"""Persist processing identity, cleanup retries and source checkpoints."""
import sqlalchemy as sa

from alembic import op

revision = "20260905_0002"
down_revision = "20260831_0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("data_sources", sa.Column("changes_page_token", sa.Text(), nullable=True))
    op.add_column("document_versions", sa.Column("processing_fingerprint", sa.String(64), nullable=False, server_default=""))
    op.add_column("document_versions", sa.Column("source_metadata", sa.JSON(), nullable=False, server_default="{}"))
    op.add_column("document_versions", sa.Column("warnings", sa.JSON(), nullable=False, server_default="[]"))
    op.add_column("document_versions", sa.Column("error", sa.Text(), nullable=True))
    with op.batch_alter_table("sync_jobs") as batch:
        batch.add_column(sa.Column("data_source_id", sa.Uuid(), nullable=True))
        batch.create_foreign_key("fk_sync_jobs_data_source_id_data_sources", "data_sources", ["data_source_id"], ["id"])
        batch.create_index("ix_sync_jobs_data_source_id", ["data_source_id"])
    with op.batch_alter_table("users") as batch:
        batch.alter_column("telegram_user_id", existing_type=sa.Integer(), type_=sa.BigInteger())
    op.create_table("vector_cleanup",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("tenant_id", sa.Uuid(), nullable=False),
        sa.Column("document_id", sa.Uuid(), sa.ForeignKey("documents.id"), nullable=False),
        sa.Column("version_id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.UniqueConstraint("tenant_id", "version_id", name="uq_vector_cleanup_tenant_id"))
    op.create_index("ix_vector_cleanup_tenant_id", "vector_cleanup", ["tenant_id"])
    op.create_index("ix_vector_cleanup_document_id", "vector_cleanup", ["document_id"])


def downgrade() -> None:
    op.drop_table("vector_cleanup")
    # Keep BIGINT on downgrade: shrinking can destroy valid Telegram IDs.
    with op.batch_alter_table("sync_jobs") as batch:
        batch.drop_index("ix_sync_jobs_data_source_id")
        batch.drop_constraint("fk_sync_jobs_data_source_id_data_sources", type_="foreignkey")
        batch.drop_column("data_source_id")
    with op.batch_alter_table("document_versions") as batch:
        for name in ("processing_fingerprint", "source_metadata", "warnings", "error"):
            batch.drop_column(name)
    op.drop_column("data_sources", "changes_page_token")
