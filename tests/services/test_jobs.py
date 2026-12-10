"""The job runner, with real worker processes."""

import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from pokerlab.services import jobs, solver_service

DEADLINE = 180.0


@pytest.fixture(autouse=True)
def _workers() -> Iterator[None]:
    yield
    jobs.shutdown()


def wait(job_id: int, ready: Callable[[jobs.JobStatus], bool]) -> jobs.JobStatus:
    end = time.monotonic() + DEADLINE
    while True:
        found = jobs.status(job_id)
        if ready(found):
            return found
        assert time.monotonic() < end, f"timed out at {found}"
        time.sleep(0.05)


def finished(status: jobs.JobStatus) -> bool:
    return status.status not in jobs.ACTIVE


def test_a_job_runs_to_completion(database: Path) -> None:
    job = jobs.submit("solver", {"game": "kuhn", "variant": "CFR+", "iterations": 500}, 1)
    done = wait(job, finished)
    assert (done.status, done.progress, done.error) == ("done", 1.0, None)
    assert done.result is not None
    run = solver_service.load_run(done.result["run_id"])
    assert run.iterations == 500
    assert done.started_at is not None
    assert done.finished_at is not None
    assert jobs.recent()[0].job_id == job


def test_a_long_job_reports_progress_and_can_be_cancelled(database: Path) -> None:
    requested = 200_000
    job = jobs.submit(
        "solver", {"game": "leduc", "variant": "vanilla CFR", "iterations": requested}
    )
    running = wait(job, lambda s: s.progress > 0 or finished(s))
    assert running.status == "running", running.error
    assert 0 < running.progress < 1
    assert "exploitability" in running.message
    jobs.cancel(job)
    ended = wait(job, finished)
    assert ended.status == "cancelled"
    assert ended.result is not None
    assert 0 < ended.result["iterations"] < requested
    assert solver_service.load_run(ended.result["run_id"]).stopped


def test_waiting_jobs_are_cancelled_and_failures_recorded(database: Path) -> None:
    long = {"game": "leduc", "variant": "vanilla CFR", "iterations": 200_000}
    first = [jobs.submit("solver", long) for _ in range(jobs.WORKERS)]
    waiting = [jobs.submit("solver", long) for _ in range(3)]
    for job in waiting:
        jobs.cancel(job)
    for job in first:
        jobs.cancel(job)
    for job in (*first, *waiting):
        assert wait(job, finished).status == "cancelled"
    bad = jobs.submit("solver", {"game": "kuhn", "variant": "nothing", "iterations": 1})
    failed = wait(bad, finished)
    assert failed.status == "failed"
    assert failed.error is not None
    assert "not available" in failed.error
    with pytest.raises(ValueError, match="unknown job kind"):
        jobs.submit("anything", {})
    with pytest.raises(ValueError, match="no job"):
        jobs.status(999)
    with pytest.raises(ValueError, match="no job"):
        jobs.cancel(999)


def test_training_job(database: Path) -> None:
    job = jobs.submit("ml_train", {"players": 8, "hands": 1500, "models": ["population model"]})
    done = wait(job, finished)
    assert done.status == "done", done.error
    assert done.result is not None
    assert done.result["best_model"] == "population model"


def test_reading_a_progress_message() -> None:
    assert jobs.solver_point("iteration 120: exploitability 0.00315") == (120, 0.00315)
    assert jobs.solver_point("iteration 3: exploitability 1.2e-05") == (3, 1.2e-05)
    assert jobs.solver_point("simulating") is None
