"""Experiments: run any registered experiment and export what it saved."""

from pathlib import Path

import streamlit as st

from app.components import job_panel
from pokerlab.services import experiment_service

JOB = "experiment_job"
MIME = {
    ".png": "image/png",
    ".svg": "image/svg+xml",
    ".pdf": "application/pdf",
    ".csv": "text/csv",
}


def download(path: Path) -> None:
    """A download button for one output file."""
    st.download_button(
        path.name,
        path.read_bytes(),
        file_name=path.name,
        mime=MIME[path.suffix],
        key=f"download_{path.name}",
    )


def show(run_id: int) -> None:
    """Summary, figures and tables of a stored run."""
    record = next(r for r in experiment_service.runs() if r.run_id == run_id)
    files = experiment_service.figures(run_id)
    summary, charts, tables = st.tabs(["Summary", "Charts", "Tables"])
    with summary:
        st.caption(
            f"{record.experiment_id}, seed {record.seed}, commit {record.git_commit[:12]}. "
            f"Folder: {record.folder}"
        )
        st.markdown("**Summary**")
        st.json(record.summary, expanded=1)
        with st.expander("Method and inputs"):
            st.markdown(
                f"**Method.** Experiment {record.experiment_id} as registered in "
                "`pokerlab/experiments/registry.py`, run with these parameters and this seed; "
                "its formulas are those of the module it tests (see the Reference page)."
            )
            st.json(record.parameters, expanded=False)
    with charts:
        pictures = [Path(f) for f in files.figures]
        for picture in pictures:
            if picture.suffix == ".png":
                st.image(str(picture), caption=picture.stem)
                columns = st.columns(3)
                for column, suffix in zip(columns, (".png", ".svg", ".pdf"), strict=True):
                    other = picture.with_suffix(suffix)
                    if other in pictures:
                        with column:
                            download(other)
        if not pictures:
            st.caption("This experiment saves no figure.")
    with tables:
        for name in files.tables:
            download(Path(name))


st.title("Experiments")
available = {e.experiment_id: e.title for e in experiment_service.list_experiments()}
with st.form("experiment"):
    st.selectbox(
        "Experiment", list(available), format_func=lambda i: f"{i} {available[i]}", key="x_id"
    )
    quick = st.checkbox("Quick settings (reduced sizes)", value=True, key="x_quick")
    own = st.checkbox("Use the experiment's registered seed", value=True, key="x_default")
    seed = st.number_input("Seed otherwise", min_value=0, value=1, key="x_seed")
    submitted = st.form_submit_button("Run", type="primary", key="run_experiment")
st.caption(
    "Full-size runs can take many minutes, and an experiment that has started cannot be "
    "stopped. From a terminal: `uv run python -m pokerlab.experiments all`."
)
if submitted:
    job_panel.submit(
        JOB,
        "experiment",
        {"experiment_id": st.session_state["x_id"], "quick": quick, "default_seed": own},
        int(seed),
    )

job_panel.history(JOB, "experiment")
if JOB in st.session_state:
    current = job_panel.watch(st.session_state[JOB], can_stop=False)
    if current.status == "done" and current.result is not None:
        st.success(f"Run {current.result['run_id']} saved.")

st.header("Run history")
past = experiment_service.runs()
if not past:
    st.caption("No stored runs.")
else:
    st.dataframe(
        {
            "Run": [r.run_id for r in past],
            "Experiment": [r.experiment_id for r in past],
            "Seed": [r.seed for r in past],
            "Quick": [bool(r.parameters.get("quick")) for r in past],
            "When (UTC)": [r.created_at.strftime("%Y-%m-%d %H:%M") for r in past],
        },
        hide_index=True,
        width="stretch",
    )
    chosen = st.selectbox("Show run", [r.run_id for r in past], key="x_run")
    show(chosen)
