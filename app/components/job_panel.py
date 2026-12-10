"""Long runs: progress with a stop button, and the stored history."""

from collections.abc import Callable

import streamlit as st

from pokerlab.services import jobs

ACTIVE = ("queued", "running")
Live = Callable[[jobs.JobStatus], None]


def _stop(job_id: int) -> None:
    jobs.cancel(job_id)


@st.fragment(run_every=1.0)
def _follow(job_id: int, live: Live | None, can_stop: bool) -> None:
    state = jobs.status(job_id)
    if state.status not in ACTIVE:
        st.rerun()
    st.progress(state.progress, text=f"{state.status}: {state.message}")
    if live is not None:
        live(state)
    if can_stop:
        st.button("Stop", key=f"stop_{job_id}", on_click=_stop, args=(job_id,))
    else:
        st.caption("This kind of run cannot be stopped once it has started.")


def watch(job_id: int, live: Live | None = None, *, can_stop: bool = True) -> jobs.JobStatus:
    """Follow a running job, refreshing once a second; returns its present state."""
    state = jobs.status(job_id)
    if state.status in ACTIVE:
        _follow(job_id, live, can_stop)
    elif state.status == "failed":
        st.error(state.error or "the run failed")
    elif state.status == "cancelled":
        st.warning("The run was stopped." + (" Partial results follow." if state.result else ""))
    return state


def submit(key: str, kind: str, params: dict[str, object], seed: int) -> None:
    """Queue a job and remember it under ``key``."""
    st.session_state[key] = jobs.submit(kind, params, seed)


def _show(key: str) -> None:
    st.session_state[key] = st.session_state[f"{key}_past"]


def _again(key: str) -> None:
    past = jobs.status(st.session_state[f"{key}_past"])
    submit(key, past.kind, past.params, past.seed or 0)


def history(key: str, kind: str) -> None:
    """Earlier runs of a kind: open one, or run it again with the same inputs and seed."""
    found = {j.job_id: j for j in jobs.recent(200) if j.kind == kind}
    if not found:
        return
    with st.expander("Earlier runs"):
        st.selectbox(
            "Run",
            list(found),
            format_func=lambda i: f"job {i}: {found[i].status}, seed {found[i].seed}",
            key=f"{key}_past",
        )
        left, right = st.columns(2)
        left.button("Open", key=f"{key}_show", on_click=_show, args=(key,))
        right.button("Run again", key=f"{key}_again", on_click=_again, args=(key,))
        st.json(found[st.session_state[f"{key}_past"]].params, expanded=False)
