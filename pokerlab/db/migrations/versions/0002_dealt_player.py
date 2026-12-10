"""Record which player a history file belongs to.

Revision ID: 0002
Revises: 0001
"""

import sqlalchemy as sa
from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"


def upgrade() -> None:
    """Add the ``dealt`` column: whose hand history it is."""
    with op.batch_alter_table("hand_players") as batch:
        batch.add_column(
            sa.Column("dealt", sa.Boolean(), nullable=False, server_default=sa.false())
        )


def downgrade() -> None:
    """Remove the ``dealt`` column."""
    with op.batch_alter_table("hand_players") as batch:
        batch.drop_column("dealt")
