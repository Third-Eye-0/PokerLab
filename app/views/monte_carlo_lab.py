"""Monte Carlo Lab: compare equity estimators against the exact value."""

import plotly.graph_objects as go
import streamlit as st

from app.components import state
from pokerlab.services import equity_service

PAGE = "mc"
SIZES = (1_024, 4_096, 16_384, 65_536, 262_144, 1_048_576)
STUDY_SIZES = (1_000, 4_000, 16_000, 64_000)
DEFAULTS: dict[str, object] = {
    "mc_hand": "AsKs",
    "mc_opponents": "QQ+, JTs:0.5, 87s",
    "mc_board": "Qs 7s 2d",
    "mc_methods": list(equity_service.METHODS),
    "mc_samples": 16_384,
    "mc_seed": equity_service.DEFAULT_SEED,
    "mc_largest": 16_000,
    "mc_replicates": 40,
}
CHOICES: dict[str, tuple[object, ...]] = {
    "mc_methods": equity_service.METHODS,
    "mc_samples": SIZES,
    "mc_largest": STUDY_SIZES,
}

FORMULAS = {
    "plain": r"\hat p = \frac1N\sum X_i,\quad \mathrm{SE}=\hat\sigma/\sqrt N",
    "conditional": r"\hat p = \frac1N\sum \mathbb E[X\mid Z_i],\quad "
    r"\mathrm{Var}(\mathbb E[X\mid Z])\le\mathrm{Var}(X)",
    "stratified_proportional": r"\hat p=\sum_c P(c)\,\bar X_c,\quad n_c\propto P(c)",
    "stratified_neyman": r"\hat p=\sum_c P(c)\,\bar X_c,\quad n_c\propto P(c)\,s_c",
    "control_variate": r"\hat p_{CV}=\bar X-c^*(\bar Y-\mathbb E[Y]),\quad "
    r"c^*=\frac{\mathrm{Cov}(X,Y)}{\mathrm{Var}(Y)}",
    "importance": r"\hat p_{IS}=\frac1N\sum X_i\frac{\pi(h_i)}{q(h_i)}",
    "importance_self_normalised": r"\hat p_{SN}=\frac{\sum w_iX_i}{\sum w_i},\quad "
    r"\mathrm{ESS}=\frac{(\sum w_i)^2}{\sum w_i^2}",
    "qmc": r"\hat p=\frac1R\sum_{r=1}^R \hat p^{\text{Sobol}}_r,\quad "
    r"\mathrm{SE}=\mathrm{sd}(\hat p_r)/\sqrt R",
}


@st.cache_data(show_spinner=False)
def compare(
    request: equity_service.EquityRequest, methods: tuple[str, ...], samples: int, seed: int
) -> equity_service.Comparison:
    """Every chosen estimator on the spot (cached)."""
    return equity_service.compare_estimators(request, methods, samples, seed)


def show(result: equity_service.Comparison) -> None:
    """Exact value, estimates, standard errors and efficiencies."""
    if result.exact is None:
        st.info("The spot is too large to enumerate, so there is no exact reference.")
    else:
        st.metric("Exact hero equity", f"{100 * result.exact:.4f}%")
    ran = [r for r in result.rows if r.reason is None]
    summary, charts, math_tab = st.tabs(["Summary", "Charts", "Show the math"])
    with summary:
        st.dataframe(
            {
                "Method": [r.method for r in result.rows],
                "Estimate (%)": [
                    None if r.estimate is None else 100 * r.estimate for r in result.rows
                ],
                "Wilson low (%)": [
                    None if r.interval is None else 100 * r.interval.low for r in result.rows
                ],
                "Wilson high (%)": [
                    None if r.interval is None else 100 * r.interval.high for r in result.rows
                ],
                "SE (%)": [None if r.se is None else 100 * r.se for r in result.rows],
                "Error (%)": [None if r.error is None else 100 * r.error for r in result.rows],
                "Samples": [r.samples for r in result.rows],
                "CPU (ms)": [
                    None if r.cpu_seconds is None else 1000 * r.cpu_seconds for r in result.rows
                ],
                "Efficiency": [r.efficiency for r in result.rows],
                "Note": [r.reason or "" for r in result.rows],
            },
            hide_index=True,
            width="stretch",
        )
        st.caption(
            f"N = {result.samples:,}, seed = {result.seed}. Efficiency = 1 / (SE² · CPU "
            "seconds) from this single run, so it is noisy; experiment E1.3 averages it. "
            "Intervals are 95% Wilson intervals: they assume variance p(1-p)/n, so they do "
            "not shrink for estimators that reduce variance."
        )
    with charts:
        figure = go.Figure()
        estimates = [(r.method, r.estimate, r.interval) for r in ran]
        figure.add_trace(
            go.Scatter(
                x=[m for m, e, i in estimates if e is not None and i is not None],
                y=[100 * e for _, e, i in estimates if e is not None and i is not None],
                mode="markers",
                name="estimate with 95% Wilson interval",
                error_y={
                    "type": "data",
                    "symmetric": False,
                    "array": [100 * (i.high - e) for _, e, i in estimates if e is not None and i],
                    "arrayminus": [
                        100 * (e - i.low) for _, e, i in estimates if e is not None and i
                    ],
                },
            )
        )
        if result.exact is not None:
            figure.add_hline(y=100 * result.exact, line_dash="dash", annotation_text="exact")
        figure.update_yaxes(title="hero equity (%)")
        st.plotly_chart(figure, theme=None, key="estimates")
    with math_tab, st.expander("Formulas and method", expanded=True):
        st.markdown("**95% Wilson interval** (n = samples entering the estimate)")
        st.latex(
            r"\frac{\hat p + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat p(1-\hat p)}{n} + "
            r"\frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}},\quad z = 1.96"
        )
        for row in ran:
            st.markdown(f"**{row.method}**")
            st.latex(FORMULAS[row.method])
            if row.estimate is not None and row.se is not None:
                assert row.interval is not None  # every run row carries one
                st.latex(
                    rf"\hat p = {row.estimate:.6f},\quad \mathrm{{SE}} = {row.se:.6f},\quad "
                    rf"\text{{Wilson: }}[{row.interval.low:.6f},\ {row.interval.high:.6f}]"
                )


@st.cache_data(show_spinner=False)
def study(
    request: equity_service.EquityRequest,
    methods: tuple[str, ...],
    sizes: tuple[int, ...],
    replicates: int,
    seed: int,
) -> tuple[list[equity_service.RmseRow], list[equity_service.CoverageRow]]:
    """RMSE and interval-coverage studies over sample sizes (cached)."""
    return (
        equity_service.rmse_study(request, methods, sizes, replicates, seed),
        equity_service.coverage_study(request, sizes, max(replicates, 100), seed),
    )


def show_study(
    rmse: list[equity_service.RmseRow], coverage: list[equity_service.CoverageRow]
) -> None:
    """Charts of RMSE against N and of interval coverage."""
    figure = go.Figure()
    for method in dict.fromkeys(r.method for r in rmse):
        part = [r for r in rmse if r.method == method]
        figure.add_trace(
            go.Scatter(
                x=[r.samples for r in part],
                y=[100 * r.rmse for r in part],
                name=method,
                mode="lines+markers",
            )
        )
    figure.update_layout(title="Root mean square error against the exact equity")
    figure.update_xaxes(title="samples N", type="log")
    figure.update_yaxes(title="RMSE (equity points, %)", type="log")
    st.plotly_chart(figure, theme=None, key="rmse_chart")
    cover = go.Figure()
    for kind in ("Wald", "Wilson"):
        rows = [r for r in coverage if r.kind == kind]
        cover.add_trace(
            go.Scatter(
                x=[r.samples for r in rows],
                y=[100 * r.coverage for r in rows],
                name=kind,
                mode="lines+markers",
                error_y={
                    "type": "data",
                    "symmetric": False,
                    "array": [100 * (r.band.high - r.coverage) for r in rows],
                    "arrayminus": [100 * (r.coverage - r.band.low) for r in rows],
                },
            )
        )
    cover.add_hline(y=95, line={"dash": "dash"}, annotation_text="nominal")
    cover.update_layout(title="Coverage of the 95% intervals of plain Monte Carlo")
    cover.update_xaxes(title="samples N", type="log")
    cover.update_yaxes(title="coverage (%)")
    st.plotly_chart(cover, theme=None, key="coverage_chart")
    with st.expander("Formulas and method"):
        st.latex(
            r"\mathrm{RMSE}(N)=\sqrt{\tfrac1R\sum_{r=1}^R(\hat p_{N,r}-p)^2}\ \propto N^{-1/2}"
        )


def spot_of() -> equity_service.EquityRequest:
    """The spot from the page inputs."""
    return equity_service.EquityRequest(
        hand=st.session_state["mc_hand"],
        ranges=tuple(t for t in st.session_state["mc_opponents"].splitlines() if t.strip()),
        board=st.session_state["mc_board"],
    )


st.title("Monte Carlo Lab")
state.init(PAGE, DEFAULTS, CHOICES)
with st.form("mc"):
    st.text_input("Hero hand", key="mc_hand")
    st.text_area("Opponents (one range per line)", key="mc_opponents")
    st.text_input("Board (0-5 cards)", key="mc_board")
    st.multiselect("Estimators", equity_service.METHODS, key="mc_methods")
    # Powers of two, so that randomised QMC uses every one of the N samples.
    st.select_slider("Samples N", options=SIZES, key="mc_samples")
    st.number_input("Seed", min_value=0, key="mc_seed")
    submitted = st.form_submit_button("Run estimators", type="primary", key="run_mc")

if submitted:
    state.share(list(DEFAULTS))
    try:
        with st.spinner("Running..."):
            outcome = compare(
                spot_of(),
                tuple(st.session_state["mc_methods"]),
                int(st.session_state["mc_samples"]),
                int(st.session_state["mc_seed"]),
            )
    except ValueError as error:
        st.error(str(error))
    else:
        show(outcome)

st.header("Error against sample size, and interval coverage")
with st.form("mc_study"):
    left, right = st.columns(2)
    left.select_slider("Largest N", options=STUDY_SIZES, key="mc_largest")
    right.number_input("Replicates", 10, 1000, key="mc_replicates")
    studied = st.form_submit_button("Run the study", key="run_study")
if studied:
    sizes = tuple(n for n in STUDY_SIZES if n <= st.session_state["mc_largest"])
    try:
        with st.spinner("Repeating every estimator..."):
            rows = study(
                spot_of(),
                tuple(st.session_state["mc_methods"]),
                sizes,
                int(st.session_state["mc_replicates"]),
                int(st.session_state["mc_seed"]),
            )
    except ValueError as error:
        st.error(str(error))
    else:
        show_study(*rows)
state.scenarios(PAGE, list(DEFAULTS))
