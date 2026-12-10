"""Saved scenarios and recent activity.

A scenario is the name of a page and the inputs entered on it, seeds included, so that
opening it reproduces the analysis.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import func, select

from pokerlab.db.models import ExperimentRun, Hand, MLModel, Scenario, SolverRun
from pokerlab.db.session import session

__all__ = [
    "Activity",
    "SavedScenario",
    "delete",
    "list_scenarios",
    "load",
    "recent_activity",
    "save",
]


@dataclass(frozen=True)
class SavedScenario:
    """A named set of a page's inputs."""

    name: str
    page: str
    values: dict[str, str]
    created_at: datetime


def _scenario(row: Scenario) -> SavedScenario:
    return SavedScenario(row.name, row.payload["page"], dict(row.payload["values"]), row.created_at)


def save(name: str, page: str, values: Mapping[str, str]) -> SavedScenario:
    """Store ``values`` (strings, as in a URL) under ``name``, replacing a scenario of the
    same name."""
    name = name.strip()
    if not name or len(name) > 100:
        raise ValueError("a scenario name has 1-100 characters")
    payload = {"page": page, "values": json.loads(json.dumps(dict(values)))}
    with session() as db:
        row = db.scalar(select(Scenario).where(Scenario.name == name))
        if row is None:
            row = Scenario(name=name, payload=payload)
            db.add(row)
        else:
            row.payload = payload
    return _scenario(row)


def list_scenarios(page: str | None = None) -> list[SavedScenario]:
    """Saved scenarios, newest first."""
    with session() as db:
        rows = db.scalars(select(Scenario).order_by(Scenario.id.desc()))
        found = [_scenario(r) for r in rows]
    return [s for s in found if page is None or s.page == page]


def load(name: str) -> SavedScenario:
    """The scenario with this name."""
    with session() as db:
        row = db.scalar(select(Scenario).where(Scenario.name == name))
    if row is None:
        raise ValueError(f"no scenario {name!r}")
    return _scenario(row)


def delete(name: str) -> None:
    """Delete the scenario with this name."""
    with session() as db:
        row = db.scalar(select(Scenario).where(Scenario.name == name))
        if row is None:
            raise ValueError(f"no scenario {name!r}")
        db.delete(row)


@dataclass(frozen=True)
class Activity:
    """Counts of what is stored, and the latest runs as (kind, description, time)."""

    counts: dict[str, int]
    latest: tuple[tuple[str, str, datetime], ...]


def recent_activity(limit: int = 10) -> Activity:
    """Counts of stored items and the latest jobs and runs."""
    with session() as db:
        counts = {
            title: db.scalar(select(func.count()).select_from(table)) or 0
            for title, table in (
                ("Hands imported", Hand),
                ("Saved scenarios", Scenario),
                ("Solver runs", SolverRun),
                ("Trained models", MLModel),
                ("Experiment runs", ExperimentRun),
            )
        }
        latest = [
            (
                "solver",
                f"run {s.id}: {s.game}, {s.variant}, {s.iterations:,} iterations",
                s.created_at,
            )
            for s in db.scalars(select(SolverRun).order_by(SolverRun.id.desc()).limit(limit))
        ]
        latest += [
            ("model", f"{m.id}: {m.model_type}, features {m.features}", m.created_at)
            for m in db.scalars(select(MLModel).order_by(MLModel.created_at.desc()).limit(limit))
        ]
        latest += [
            ("experiment", f"run {e.id}: {e.experiment_id}, seed {e.seed}", e.created_at)
            for e in db.scalars(
                select(ExperimentRun).order_by(ExperimentRun.id.desc()).limit(limit)
            )
        ]
    latest.sort(key=lambda item: item[2], reverse=True)
    return Activity(counts, tuple(latest[:limit]))
