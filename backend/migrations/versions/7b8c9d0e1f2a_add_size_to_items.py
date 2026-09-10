"""add size to clothing_items

Revision ID: 7b8c9d0e1f2a
Revises: d5e6f7a8b9c0
Create Date: 2026-09-10

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "7b8c9d0e1f2a"
down_revision: str | None = "d5e6f7a8b9c0"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("clothing_items", sa.Column("size", sa.String(50), nullable=True))


def downgrade() -> None:
    op.drop_column("clothing_items", "size")
