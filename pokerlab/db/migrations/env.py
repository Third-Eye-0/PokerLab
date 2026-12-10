"""Alembic environment. ``sqlalchemy.url`` comes from the caller or, on the command line,
from :func:`pokerlab.db.session.database_path`."""

from alembic import context

from pokerlab.db.models import Base
from pokerlab.db.session import database_path, make_engine, url_of


def run_migrations() -> None:
    """Run the pending migrations on the configured database."""
    url = context.config.get_main_option("sqlalchemy.url") or url_of(database_path())
    engine = make_engine(url)
    with engine.connect() as connection:
        context.configure(
            connection=connection, target_metadata=Base.metadata, render_as_batch=True
        )
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


run_migrations()
