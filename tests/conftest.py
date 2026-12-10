"""Tests never touch the user's database: it lives in a temporary directory, which worker
processes inherit through the environment."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from pokerlab.db.session import ENVIRONMENT


@pytest.fixture(scope="session", autouse=True)
def _session_database(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    path = tmp_path_factory.mktemp("database") / "pokerlab.db"
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(ENVIRONMENT, str(path))
        yield path


@pytest.fixture
def database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty database of this test's own."""
    path = tmp_path / "pokerlab.db"
    monkeypatch.setenv(ENVIRONMENT, str(path))
    return path
