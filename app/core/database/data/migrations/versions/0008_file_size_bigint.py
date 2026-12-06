"""files.file_size_bytes as BIGINT: a recording over 2 GiB overflowed INTEGER and could not be ingested

Widening only; every stored value fits both types, so the downgrade is safe for files under 2 GiB.

Revision ID: 0008
Revises: 0007
Create Date: 2026-12-05 17:50:00.000000
"""
from alembic import op
import sqlalchemy as sa


revision = '0008'
down_revision = '0007'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.alter_column('files', 'file_size_bytes', existing_type=sa.Integer(), type_=sa.BigInteger(),
                    existing_nullable=False)


def downgrade() -> None:
    op.alter_column('files', 'file_size_bytes', existing_type=sa.BigInteger(), type_=sa.Integer(),
                    existing_nullable=False)
