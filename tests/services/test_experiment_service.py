"""Running experiments through the service."""

import json
from pathlib import Path

import pytest

from pokerlab.services import experiment_service as experiments
from pokerlab.services.progress import CancelledError


def test_list() -> None:
    ids = [e.experiment_id for e in experiments.list_experiments()]
    assert ids[0] == "E1.1"
    assert ids[-1] == "E7.3"
    assert len(ids) == 25


def test_run_stores_a_record_and_files(database: Path) -> None:
    record = experiments.run("E4.3", 7, quick=True)
    assert record.seed == 7
    assert record.parameters["seed"] == 7
    assert record.summary
    assert record.git_commit
    assert experiments.runs() == [record]
    assert experiments.runs("E1.1") == []
    files = experiments.figures(record.run_id)
    assert any(f.endswith(".pdf") for f in files.figures)
    assert any(f.endswith(".svg") for f in files.figures)
    pngs = [f for f in files.figures if f.endswith(".png")]
    assert pngs
    assert Path(pngs[0]).read_bytes().startswith(b"\x89PNG")
    assert files.tables
    saved = json.loads((Path(record.folder) / "results" / "E4.3.json").read_text())
    assert saved["seed"] == 7
    assert Path(record.folder).is_relative_to(database.parent)


def test_refusals(database: Path) -> None:
    with pytest.raises(ValueError, match="unknown experiment"):
        experiments.run("E9.9")
    with pytest.raises(ValueError, match="seed"):
        experiments.run("E4.3", -1)
    with pytest.raises(ValueError, match="no experiment run"):
        experiments.figures(1)
    with pytest.raises(CancelledError):
        experiments.run("E4.3", quick=True, report=lambda _f, _m: False)
    assert experiments.runs() == []
