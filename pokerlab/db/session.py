"""Engines and sessions for the SQLite database.

The database is ``data/pokerlab.db`` unless the environment variable ``POKERLAB_DB`` names
another file. Migrations are applied the first time a process opens a database.
"""

import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Final

from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session

ENVIRONMENT: Final = "POKERLAB_DB"
ROOT: Final = Path(__file__).resolve().parents[2]
MIGRATIONS: Final = Path(__file__).resolve().parent / "migrations"
BUSY_MILLISECONDS: Final = 15_000

_ENGINES: dict[Path, Engine] = {}
_LOCK = threading.Lock()


def database_path() -> Path:
    """The database file: ``POKERLAB_DB`` if set, else ``data/pokerlab.db``."""
    return Path(os.environ.get(ENVIRONMENT) or ROOT / "data" / "pokerlab.db").resolve()


def data_directory() -> Path:
    """Where files that belong to the database (trained models, experiment runs) go."""
    return database_path().parent


def url_of(path: Path) -> str:
    """SQLAlchemy URL of a SQLite file."""
    return f"sqlite:///{path}"


def configuration(url: str) -> Config:
    """Alembic configuration for a database URL."""
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS))
    config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    return config


def make_engine(url: str) -> Engine:
    """An engine with foreign keys enforced, write-ahead logging and a busy timeout, so
    that worker processes and the app can use one file."""
    engine = create_engine(url)

    @event.listens_for(engine, "connect")
    def prepare(connection: Any, _record: object) -> None:
        cursor = connection.cursor()
        cursor.execute(f"PRAGMA busy_timeout={BUSY_MILLISECONDS}")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    return engine


def upgrade(url: str, revision: str = "head") -> None:
    """Migrate a database to ``revision`` (default: the latest)."""
    command.upgrade(configuration(url), revision)


def engine() -> Engine:
    """The engine of the current database, migrated to the latest revision."""
    path = database_path()
    with _LOCK:
        if path not in _ENGINES or not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            upgrade(url_of(path))
            _ENGINES[path] = make_engine(url_of(path))
        return _ENGINES[path]


@contextmanager
def session() -> Iterator[Session]:
    """A transaction: committed on success, rolled back on any error."""
    with Session(engine(), expire_on_commit=False) as current, current.begin():
        yield current
