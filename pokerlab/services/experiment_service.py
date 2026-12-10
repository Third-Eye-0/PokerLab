"""Registered experiments: list, run and read results.

Each run writes its figures and tables to its own folder beside the database and stores its
seed, parameters, summary and git commit in ``experiment_runs``.
"""

import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select

from pokerlab.db.models import ExperimentRun, now
from pokerlab.db.session import data_directory, session
from pokerlab.experiments.export import git_state, save
from pokerlab.experiments.registry import EXPERIMENTS
from pokerlab.services.progress import Report, check

__all__ = ["ExperimentInfo", "RunFiles", "RunRecord", "figures", "list_experiments", "run", "runs"]


@dataclass(frozen=True)
class ExperimentInfo:
    """A registered experiment's id and title."""

    experiment_id: str
    title: str


def list_experiments() -> list[ExperimentInfo]:
    """Every registered experiment."""
    return [ExperimentInfo(e.experiment_id, e.title) for e in EXPERIMENTS.values()]


@dataclass(frozen=True)
class RunRecord:
    """A stored run: id, experiment, seed, parameters, summary, folder and git commit."""

    run_id: int
    experiment_id: str
    seed: int
    parameters: dict[str, Any]
    summary: dict[str, Any]
    folder: str
    git_commit: str
    created_at: datetime


def _record(row: ExperimentRun) -> RunRecord:
    return RunRecord(
        row.id,
        row.experiment_id,
        row.seed,
        row.params,
        row.results,
        row.figures_path,
        row.git_commit,
        row.created_at,
    )


def run(
    experiment_id: str,
    seed: int | None = None,
    *,
    quick: bool = False,
    report: Report | None = None,
) -> RunRecord:
    """Run one experiment; ``seed`` None uses its registered seed. An experiment that has
    started runs to completion: ``report`` is consulted only before it starts."""
    if experiment_id not in EXPERIMENTS:
        raise ValueError(f"unknown experiment {experiment_id!r}")
    if seed is not None and seed < 0:
        raise ValueError("the seed must not be negative")
    check(report, 0.0, f"running {experiment_id}")
    state = git_state()
    start = time.perf_counter()
    output = EXPERIMENTS[experiment_id].run(quick, seed)
    root = data_directory() / "experiments"
    folder = root / f"{experiment_id}-{now():%Y%m%dT%H%M%S%f}"
    save(output, folder, state, time.perf_counter() - start, ("pdf", "svg", "png"))
    stored = json.loads((folder / "results" / f"{experiment_id}.json").read_text())
    row = ExperimentRun(
        experiment_id=experiment_id,
        params={**stored["parameters"], "quick": quick},
        seed=output.seed,
        results=stored["summary"],
        figures_path=str(folder),
        git_commit=state.commit,
    )
    with session() as db:
        db.add(row)
    return _record(row)


def runs(experiment_id: str | None = None) -> list[RunRecord]:
    """Stored runs, newest first."""
    query = select(ExperimentRun).order_by(ExperimentRun.id.desc())
    if experiment_id is not None:
        query = query.where(ExperimentRun.experiment_id == experiment_id)
    with session() as db:
        return [_record(r) for r in db.scalars(query)]


@dataclass(frozen=True)
class RunFiles:
    """Figure and table files of a run."""

    figures: tuple[str, ...]
    """Paths of the PDF, SVG and PNG figures."""
    tables: tuple[str, ...]
    """Paths of the CSV tables."""


def figures(run_id: int) -> RunFiles:
    """The files a stored run wrote."""
    with session() as db:
        row = db.get(ExperimentRun, run_id)
    if row is None:
        raise ValueError(f"no experiment run {run_id}")
    folder = Path(row.figures_path)
    return RunFiles(
        tuple(str(p) for p in sorted((folder / "figures").glob("*"))),
        tuple(str(p) for p in sorted((folder / "results").glob("*.csv"))),
    )
