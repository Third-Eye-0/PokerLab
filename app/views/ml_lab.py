"""ML Lab: train action predictors, compare them and inspect their calibration."""

from dataclasses import asdict

import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from app.components import job_panel, math_panel, state
from pokerlab.services import jobs
from pokerlab.services import ml_service as ml

PAGE = "ml"
TRAIN_JOB = "ml_job"
CURVE_JOB = "ml_curve_job"
DEFAULTS: dict[str, object] = {
    "ml_players": 20,
    "ml_hands": 8_000,
    "ml_seed": ml.DEFAULT_SEED,
    "ml_task": list(ml.TASK_TITLES)[1],
    "ml_features": ml.FEATURE_SET_NAMES[1],
    "ml_method": ml.RECALIBRATIONS[0],
    "ml_models": list(ml.MODEL_NAMES),
}
CHOICES: dict[str, tuple[object, ...]] = {
    "ml_task": tuple(ml.TASK_TITLES),
    "ml_features": ml.FEATURE_SET_NAMES,
    "ml_method": ml.RECALIBRATIONS,
    "ml_models": ml.MODEL_NAMES,
}

SHOWN = {
    "model": "Model",
    "variant": "Variant",
    "log_loss": "Log loss",
    "brier": "Brier",
    "ece": "ECE",
    "reliability": "Reliability",
    "resolution": "Resolution",
    "precision": "Precision",
    "recall": "Recall",
    "roc_auc": "ROC AUC",
    "mean_abs_error": "Error against truth",
}


def reliability(report: ml.TrainReport, model: str) -> go.Figure:
    """Reliability diagram of one model, one panel per outcome."""
    figure = make_subplots(
        rows=1, cols=len(report.classes), subplot_titles=[f"P({c})" for c in report.classes]
    )
    for column, outcome in enumerate(report.classes, start=1):
        figure.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                showlegend=False,
                line={"dash": "dot", "color": "#999999"},
            ),
            row=1,
            col=column,
        )
        for variant in ("raw", report.config.recalibration):
            part = [
                p
                for p in report.reliability
                if (p.model, p.variant, p.outcome) == (model, variant, outcome)
            ]
            figure.add_trace(
                go.Scatter(
                    x=[p.forecast for p in part],
                    y=[p.observed for p in part],
                    mode="lines+markers",
                    name=variant,
                    legendgroup=variant,
                    showlegend=column == 1,
                ),
                row=1,
                col=column,
            )
    figure.update_xaxes(title="forecast", range=[0, 1])
    figure.update_yaxes(range=[0, 1])
    figure.update_yaxes(title="observed frequency", row=1, col=1)
    figure.update_layout(title=f"Reliability: {model}", height=380)
    return figure


def _rounded(value: object) -> object:
    """Numbers to six decimals, so rounding noise such as 2e-16 reads as 0."""
    return round(value, 6) if isinstance(value, float) else value


def show(report: ml.TrainReport) -> None:
    """Scores, charts and formulas of a training run."""
    summary, charts, maths = st.tabs(["Summary", "Charts", "Show the math"])
    with summary:
        counts = ", ".join(f"{k} {v:,}" for k, v in report.rows.items())
        st.caption(f"Run {report.model_id}. Decisions: {counts}. Scores are on the test block.")
        table = {title: [_rounded(r[key]) for r in report.metrics] for key, title in SHOWN.items()}
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption(
            "The true model is the floor: no predictor can expect a lower log loss. "
            "One simulated data set; replicate intervals are in experiment E7.1."
        )
        st.markdown("**Hyperparameters chosen by the search**")
        st.json(report.parameters, expanded=False)
    with charts:
        model = st.selectbox("Model", list(report.config.models), key="ml_shown")
        st.plotly_chart(reliability(report, model), theme=None, key="ml_reliability")
        top = list(report.importance[:10])[::-1]
        bars = go.Figure(
            go.Bar(
                x=[i.mean for i in top],
                y=[i.feature for i in top],
                error_x={"type": "data", "array": [i.sd for i in top]},
                orientation="h",
            )
        )
        bars.update_layout(title=f"Permutation importance: {report.best_model}", height=420)
        bars.update_xaxes(title="rise in test log loss")
        st.plotly_chart(bars, theme=None, key="ml_importance")
    with maths:
        best = next(
            r for r in report.metrics if r["model"] == report.best_model and r["variant"] == "raw"
        )
        math_panel.show(
            f"{ml.TASK_TITLES[report.config.task].capitalize()}, features "
            f"{report.config.features}, seed {report.seed}. Grid search on negative log loss "
            "over chronological folds of the training block; "
            f"{report.config.recalibration} recalibration of the frozen model on the "
            "calibration block; scores on the test block.",
            [
                r"\mathrm{LogLoss}=-\frac1N\sum_{i}\log \hat p_i(a_i)",
                r"\mathrm{Brier}=\frac1N\sum_i\sum_c(\hat p_{ic}-o_{ic})^2",
                r"\mathrm{Brier}_c=\mathrm{REL}-\mathrm{RES}+\mathrm{UNC}+\text{remainder}",
                r"\mathrm{ECE}=\frac1C\sum_c\sum_b w_b\,\left|\bar o_{bc}-\bar p_{bc}\right|",
            ],
            [
                rf"N={report.rows['test']:,}\ \text{{test decisions}},\quad"
                rf"\mathrm{{LogLoss}}_{{\text{{best}}}}={best['log_loss']:.4f}"
            ],
        )


def configuration() -> ml.TrainConfig:
    """The training settings from the page inputs."""
    values = st.session_state
    return ml.TrainConfig(
        int(values["ml_players"]),
        int(values["ml_hands"]),
        values["ml_task"],
        values["ml_features"],
        tuple(values["ml_models"]),
        values["ml_method"],
    )


def parameters(config: ml.TrainConfig) -> dict[str, object]:
    """The settings as a job's parameters."""
    return {**asdict(config), "models": list(config.models)}


def curves(points: list[dict[str, object]]) -> None:
    """Learning curves: table and charts."""
    summary, charts, maths = st.tabs(["Summary", "Charts", "Show the math"])
    with summary:
        st.dataframe(
            {key: [p[key] for p in points] for key in points[0]},
            hide_index=True,
            width="stretch",
        )
    with charts:
        for column, title in (
            ("log_loss", "test log loss"),
            ("mean_abs_error", "mean absolute error against the truth"),
        ):
            figure = go.Figure()
            for model in dict.fromkeys(str(p["model"]) for p in points):
                part = [p for p in points if p["model"] == model]
                figure.add_trace(
                    go.Scatter(
                        x=[p["training_hands"] for p in part],
                        y=[p[column] for p in part],
                        name=model,
                        mode="lines+markers",
                    )
                )
            if column == "log_loss":
                figure.add_hline(
                    y=float(str(points[0]["true_log_loss"])),
                    line={"dash": "dash"},
                    annotation_text="true model",
                )
            figure.update_layout(title=f"Learning curve: {title}", height=380)
            figure.update_xaxes(title="training hands", type="log")
            figure.update_yaxes(title=title)
            st.plotly_chart(figure, theme=None, key=f"curve_{column}")
    with maths:
        math_panel.show(
            "Each model is refitted on a prefix of the training block, with population "
            "statistics refitted on that prefix; the test block does not change. One "
            "simulated data set; experiment E7.2 repeats it over independent ones.",
            [r"\mathrm{LogLoss}(n)=-\frac1{|T|}\sum_{i\in T}\log\hat p_{n,i}(a_i)"],
        )


st.title("ML Lab")
state.init(PAGE, DEFAULTS, CHOICES)
simulated, recorded = st.tabs(["Simulated hands", "Your hand histories"])
with simulated:
    with st.form("ml_form"):
        left, middle, right = st.columns(3)
        left.number_input("Players", 4, 200, key="ml_players")
        middle.number_input("Hands", ml.MIN_HANDS, ml.MAX_HANDS, key="ml_hands")
        right.number_input("Seed", min_value=0, key="ml_seed")
        left.selectbox(
            "Decision",
            list(ml.TASK_TITLES),
            format_func=ml.TASK_TITLES.__getitem__,
            key="ml_task",
        )
        middle.selectbox("Features", ml.FEATURE_SET_NAMES, key="ml_features")
        right.selectbox("Recalibration", ml.RECALIBRATIONS, key="ml_method")
        st.multiselect("Models", ml.MODEL_NAMES, key="ml_models")
        first, second = st.columns(2)
        submitted = first.form_submit_button("Train", type="primary", key="train")
        curve = second.form_submit_button("Learning curves", key="learning")
    if submitted or curve:
        state.share(list(DEFAULTS))
        try:
            config = configuration()
        except ValueError as error:
            st.error(str(error))
        else:
            job_panel.submit(
                CURVE_JOB if curve else TRAIN_JOB,
                "ml_curves" if curve else "ml_train",
                parameters(config),
                int(st.session_state["ml_seed"]),
            )
    job_panel.history(TRAIN_JOB, "ml_train")
    if TRAIN_JOB in st.session_state:
        found: jobs.JobStatus = job_panel.watch(st.session_state[TRAIN_JOB])
        if found.status == "done" and found.result is not None:
            show(ml.metrics(found.result["model_id"]))
    if CURVE_JOB in st.session_state:
        st.subheader("Learning curves")
        traced = job_panel.watch(st.session_state[CURVE_JOB])
        if traced.status == "done" and traced.result is not None:
            curves(traced.result["points"])
with recorded:
    st.markdown(
        "Upload PokerStars-format text files that you own or are allowed to use. They are "
        "read once, screen names are replaced by hashes, and nothing is watched or fetched."
    )
    uploads = st.file_uploader("Hand histories", type=["txt"], accept_multiple_files=True)
    if st.button("Compare models", key="ml_files"):
        if not uploads:
            st.error("Choose at least one file.")
        else:
            try:
                files = [(u.name, u.getvalue().decode("utf-8-sig")) for u in uploads]
                with st.spinner("Reading and training"):
                    result = ml.train_on_histories(files)
                st.caption(f"{result.hands:,} hands read; {len(result.unreadable)} unreadable.")
                st.dataframe(list(result.metrics), hide_index=True, width="stretch")
            except (ValueError, UnicodeDecodeError) as error:
                st.error(str(error))
state.scenarios(PAGE, list(DEFAULTS))
