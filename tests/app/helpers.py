"""Waiting for background jobs: AppTest does not fire timed fragment reruns."""

import time

from streamlit.testing.v1 import AppTest

from pokerlab.services import jobs


def finish(app: AppTest, key: str, seconds: float = 240.0) -> jobs.JobStatus:
    """Wait for the job remembered under ``key``, then rerun the page."""
    job_id = app.session_state[key]
    deadline = time.monotonic() + seconds
    while jobs.status(job_id).status in ("queued", "running"):
        assert time.monotonic() < deadline, jobs.status(job_id)
        time.sleep(0.2)
    app.run()
    return jobs.status(job_id)
