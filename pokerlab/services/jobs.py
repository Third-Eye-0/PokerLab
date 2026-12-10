"""Background jobs: a process pool with a jobs table.

The table is the only channel between the caller and a worker. A worker writes its progress
there and reads the cancel flag, so cancellation is cooperative: a running job stops at its
next report. Jobs still waiting are cancelled outright. A job whose process was killed stays
"running" if the process that submitted it has gone too.
"""

import atexit
import os
import re
import threading
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from multiprocessing import get_context
from typing import Any, Final

from sqlalchemy import select

from pokerlab.db.models import Job, now
from pokerlab.db.session import ENVIRONMENT, database_path, session
from pokerlab.services import experiment_service, ml_service, solver_service
from pokerlab.services.progress import CancelledError, Report

WORKERS: Final = 2
ACTIVE: Final = ("queued", "running")

__all__ = ["KINDS", "JobStatus", "cancel", "recent", "shutdown", "solver_point", "status", "submit"]


def _solver(params: dict[str, Any], seed: int, report: Report) -> dict[str, Any]:
    stopped = False

    def progress(point: solver_service.Checkpoint, total: int) -> bool:
        nonlocal stopped
        message = f"iteration {point.iteration}: exploitability {point.exploitability:.6g}"
        stopped = not report(point.iteration / total, message)
        return not stopped

    options = {k: v for k, v in params.items() if k in ("flop", "pot", "stack")}
    if "ranges" in params:
        options["ranges"] = tuple(params["ranges"])
    result = solver_service.run(
        params["game"], params["variant"], params["iterations"], seed, progress, **options
    )
    summary = {
        "run_id": result.run_id,
        "iterations": result.iterations,
        "exploitability": result.curve[-1].exploitability,
    }
    if result.stopped:
        raise _PartialError(summary)
    return summary


def _ml_train(params: dict[str, Any], seed: int, report: Report) -> dict[str, Any]:
    config = dict(params)
    if "models" in config:
        config["models"] = tuple(config["models"])
    result = ml_service.train(ml_service.TrainConfig(**config), seed, report)
    return {"model_id": result.model_id, "best_model": result.best_model}


def _experiment(params: dict[str, Any], seed: int, report: Report) -> dict[str, Any]:
    record = experiment_service.run(
        params["experiment_id"],
        None if params.get("default_seed") else seed,
        quick=bool(params.get("quick", False)),
        report=report,
    )
    return {"run_id": record.run_id, "folder": record.folder}


def _ml_curves(params: dict[str, Any], seed: int, report: Report) -> dict[str, Any]:
    config = dict(params)
    fractions = tuple(config.pop("fractions", (0.25, 0.5, 1.0)))
    if "models" in config:
        config["models"] = tuple(config["models"])
    points = ml_service.learning_curves(ml_service.TrainConfig(**config), seed, fractions, report)
    return {"points": [asdict(p) for p in points]}


_POINT: Final = re.compile(r"^iteration (\d+): exploitability (\S+)$")


def solver_point(message: str) -> tuple[int, float] | None:
    """(iteration, exploitability) from the progress message of a solver job."""
    found = _POINT.match(message)
    return None if found is None else (int(found[1]), float(found[2]))


class _PartialError(CancelledError):
    """A cancelled job that has a partial result."""

    def __init__(self, result: dict[str, Any]) -> None:
        super().__init__("stopped")
        self.result = result


Function = Callable[[dict[str, Any], int, Report], dict[str, Any]]
KINDS: Final[Mapping[str, Function]] = {
    "solver": _solver,
    "ml_train": _ml_train,
    "ml_curves": _ml_curves,
    "experiment": _experiment,
}


def _finish(job_id: int, state: str, result: dict[str, Any] | None, error: str | None) -> None:
    with session() as db:
        job = db.get_one(Job, job_id)
        job.status = state
        job.result = result
        job.error = error
        job.finished_at = now()
        if state == "done":
            job.progress = 1.0


def _execute(job_id: int, database: str) -> None:
    """Run one job. Called in a worker process."""
    os.environ[ENVIRONMENT] = database
    with session() as db:
        job = db.get_one(Job, job_id)
        if job.status != "queued":
            return
        if job.cancel_requested:
            job.status, job.finished_at = "cancelled", now()
            return
        job.status, job.started_at = "running", now()
        kind, params, seed = job.kind, dict(job.params), job.seed

    def report(fraction: float, message: str) -> bool:
        with session() as db:
            current = db.get_one(Job, job_id)
            current.progress = min(max(fraction, 0.0), 1.0)
            current.message = message
            return not current.cancel_requested

    try:
        result = KINDS[kind](params, seed or 0, report)
    except _PartialError as stopped:
        _finish(job_id, "cancelled", stopped.result, None)
    except CancelledError:
        _finish(job_id, "cancelled", None, None)
    except Exception as error:  # a job's failure is recorded, not lost
        _finish(job_id, "failed", None, f"{type(error).__name__}: {error}")
    else:
        _finish(job_id, "done", result, None)


_POOL: ProcessPoolExecutor | None = None
_FUTURES: dict[tuple[str, int], "Future[None]"] = {}
_LOCK = threading.Lock()


def _pool() -> ProcessPoolExecutor:
    global _POOL
    with _LOCK:
        if _POOL is None or getattr(_POOL, "_broken", False):
            _POOL = ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn"))
        return _POOL


def shutdown() -> None:
    """Stop the workers after their current jobs."""
    global _POOL
    with _LOCK:
        if _POOL is not None:
            _POOL.shutdown(wait=True, cancel_futures=True)
            _POOL = None
        _FUTURES.clear()


atexit.register(shutdown)


@dataclass(frozen=True)
class JobStatus:
    """Status, progress, message and parameters of a background job."""

    job_id: int
    kind: str
    status: str
    """queued, running, done, failed or cancelled."""
    progress: float
    message: str
    params: dict[str, Any]
    result: dict[str, Any] | None
    error: str | None
    seed: int | None
    started_at: datetime | None
    finished_at: datetime | None


def _status(job: Job) -> JobStatus:
    return JobStatus(
        job.id,
        job.kind,
        job.status,
        job.progress,
        job.message,
        job.params,
        job.result,
        job.error,
        job.seed,
        job.started_at,
        job.finished_at,
    )


def submit(kind: str, params: Mapping[str, Any], seed: int = solver_service.DEFAULT_SEED) -> int:
    """Queue a job of a registered kind with JSON parameters; returns its id."""
    if kind not in KINDS:
        raise ValueError(f"unknown job kind {kind!r}; known: {', '.join(KINDS)}")
    row = Job(kind=kind, status="queued", params=dict(params), seed=seed, result=None)
    with session() as db:
        db.add(row)
    path = str(database_path())
    _FUTURES[path, row.id] = _pool().submit(_execute, row.id, path)
    return row.id


def status(job_id: int) -> JobStatus:
    """The current status of a job; a job whose process ended without reporting is marked failed."""
    future = _FUTURES.get((str(database_path()), job_id))
    with session() as db:
        job = db.get(Job, job_id)
        if job is None:
            raise ValueError(f"no job {job_id}")
        lost = future is not None and future.done() and not future.cancelled()
        if lost and job.status in ACTIVE:
            db.refresh(job)
            if job.status in ACTIVE:
                assert future is not None
                job.status, job.finished_at = "failed", now()
                job.error = f"the worker stopped: {future.exception()!r}"
        return _status(job)


def cancel(job_id: int) -> JobStatus:
    """Ask a job to stop."""
    with session() as db:
        job = db.get(Job, job_id)
        if job is None:
            raise ValueError(f"no job {job_id}")
        if job.status in ACTIVE:
            job.cancel_requested = True
    future = _FUTURES.get((str(database_path()), job_id))
    if future is not None and future.cancel():
        _finish(job_id, "cancelled", None, None)
    return status(job_id)


def recent(limit: int = 20) -> list[JobStatus]:
    """The latest jobs, newest first."""
    with session() as db:
        return [_status(j) for j in db.scalars(select(Job).order_by(Job.id.desc()).limit(limit))]
