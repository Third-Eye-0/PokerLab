"""Strategy Lab: solve games, watch convergence, compare with the linear programme."""

import plotly.graph_objects as go
import streamlit as st

from app.components import job_panel, math_panel, range_grid, state
from pokerlab.services import jobs
from pokerlab.services import solver_service as solver

PAGE = "strategy"
JOB = "solver_job"
ITERATIONS = {"kuhn": 10_000, "leduc": 1000, solver.FLOP: 100}
DEFAULTS: dict[str, object] = {
    "g_game": "kuhn",
    "g_variant": solver.VARIANTS[0],
    "g_iterations": ITERATIONS["kuhn"],
    "g_seed": solver.DEFAULT_SEED,
    "g_flop": solver.DEFAULT_FLOP,
    "g_first": solver.DEFAULT_RANGES[0],
    "g_second": solver.DEFAULT_RANGES[1],
    "g_stack": 10.0,
}
CHOICES: dict[str, tuple[object, ...]] = {"g_game": solver.GAMES}


def curve_figure(curve: list[solver.Checkpoint]) -> go.Figure:
    """Exploitability against iterations, for the average and the current strategy."""
    figure = go.Figure()
    x = [p.iteration for p in curve]
    figure.add_trace(
        go.Scatter(x=x, y=[max(p.exploitability, 1e-9) for p in curve], name="average strategy")
    )
    current = [p for p in curve if p.current_exploitability is not None]
    if current:
        figure.add_trace(
            go.Scatter(
                x=[p.iteration for p in current],
                y=[max(p.current_exploitability or 0.0, 1e-9) for p in current],
                name="current strategy",
            )
        )
    figure.update_layout(title="Exploitability")
    figure.update_xaxes(title="iteration", type="log")
    figure.update_yaxes(title="milli-big-blinds per hand", type="log")
    return figure


def best_response_view(result: solver.RunResult) -> None:
    """Each player's value and what a best response would gain."""
    unit = "chips" if result.game == solver.FLOP else "antes"
    st.dataframe(
        {
            "Player": [r.player + 1 for r in result.best_responses],
            f"Value of the average strategy ({unit})": [r.value for r in result.best_responses],
            f"Value of a best response ({unit})": [
                r.best_response_value for r in result.best_responses
            ],
            "Gain available": [r.gain for r in result.best_responses],
        },
        hide_index=True,
        width="stretch",
    )
    gains = go.Figure(
        go.Bar(
            x=[f"player {r.player + 1}" for r in result.best_responses],
            y=[r.gain for r in result.best_responses],
        )
    )
    gains.update_layout(title="What a best response would gain", height=300)
    gains.update_yaxes(title=unit)
    st.plotly_chart(gains, theme=None, key="best_response_gain")
    weak = sorted(result.strategy, key=lambda r: r.reach, reverse=True)
    rows = [r for r in weak if r.best_response][:40]
    if rows:
        st.markdown("**Best reply at the most reached information sets**")
        st.dataframe(
            {
                "Information set": [r.information_set for r in rows],
                "Player": [r.player + 1 for r in rows],
                "Best response": [r.best_response for r in rows],
                "Reach": [r.reach for r in rows],
            },
            hide_index=True,
        )


def show(result: solver.RunResult) -> None:
    """Summary, convergence, best responses and formulas of a solver run."""
    summary, plots, replies, math_tab = st.tabs(
        ["Summary", "Charts", "Best response", "Show the math"]
    )
    last = result.curve[-1]
    with summary:
        left, middle, right = st.columns(3)
        left.metric("Iterations", f"{result.iterations:,}")
        middle.metric("Exploitability (mbb/hand)", f"{last.exploitability:.4g}")
        right.metric("Value to first player", f"{last.value:.5f}")
        if result.lp is not None:
            st.markdown("**Against the sequence-form linear programme**")
            st.dataframe(
                {
                    "Quantity": [
                        "LP value",
                        "value of the average strategy",
                        "bracket from best responses",
                        "LP value inside the bracket",
                        "reach-weighted strategy distance",
                    ],
                    "Value": [
                        f"{result.lp.lp_value:.6f}",
                        f"{result.lp.run_value:.6f}",
                        f"[{result.lp.lower:.6f}, {result.lp.upper:.6f}]",
                        "yes" if result.lp.consistent else "no",
                        f"{result.lp.distance:.4f}",
                    ],
                },
                hide_index=True,
                width="stretch",
            )
        st.markdown("**Strategy**")

        def mix(actions: tuple[str, ...], values: tuple[float, ...] | None) -> str:
            if values is None:
                return ""
            return ", ".join(f"{a} {p:.3f}" for a, p in zip(actions, values, strict=True))

        st.dataframe(
            {
                "Information set": [r.information_set for r in result.strategy],
                "Player": [r.player + 1 for r in result.strategy],
                "Solver": [mix(r.actions, r.probabilities) for r in result.strategy],
                "Linear programme": [mix(r.actions, r.lp) for r in result.strategy],
                "Reach": [r.reach for r in result.strategy],
                "Best response": [r.best_response for r in result.strategy],
            },
            hide_index=True,
            width="stretch",
        )
    with plots:
        st.plotly_chart(curve_figure(list(result.curve)), theme=None, key="final_curve")
        iterations = [p.iteration for p in result.curve]
        value = go.Figure(go.Scatter(x=iterations, y=[p.value for p in result.curve], name="run"))
        if result.lp is not None:
            value.add_hline(y=result.lp.lp_value, line={"dash": "dash"})
        value.update_xaxes(title="iteration", type="log")
        value.update_layout(title="Value to the first player (dashed: linear programme)")
        st.plotly_chart(value, theme=None, key="value_curve")
        if all(p.average_regret is not None for p in result.curve):
            regret = go.Figure(
                go.Scatter(
                    x=iterations, y=[max(p.average_regret or 0.0, 1e-12) for p in result.curve]
                )
            )
            regret.update_xaxes(title="iteration", type="log")
            regret.update_yaxes(title="chips", type="log")
            regret.update_layout(title="Average regret")
            st.plotly_chart(regret, theme=None, key="regret_curve")
        rows = result.strategy[:60]
        names = sorted({a for r in rows for a in r.actions})
        heat = go.Figure(
            go.Heatmap(
                x=names,
                y=[r.information_set for r in rows],
                z=[
                    [dict(zip(r.actions, r.probabilities, strict=True)).get(a) for a in names]
                    for r in rows
                ],
                zmin=0,
                zmax=1,
                colorscale="Viridis",
            )
        )
        heat.update_yaxes(autorange="reversed", type="category")
        heat.update_layout(title="Action probabilities", height=120 + 16 * len(rows))
        st.plotly_chart(heat, theme=None, key="strategy_map")
    with replies:
        best_response_view(result)
    with math_tab:
        values = [r for r in result.best_responses]
        substituted = []
        if len(values) == 2:
            substituted.append(
                rf"\varepsilon=\tfrac12({values[0].best_response_value:.6f}"
                rf"+({values[1].best_response_value:.6f}))\times1000={last.exploitability:.4g}"
            )
        math_panel.show(
            f"{result.variant} for {result.iterations:,} iterations (seed {result.seed}); "
            "exploitability from exact best responses; Kuhn and Leduc checked against the "
            "sequence-form linear programme.",
            [
                r"R^T(I,a)=\sum_t \pi_{-i}^{\sigma^t}(I)\,\big(v^{\sigma^t}(I,a)-"
                r"v^{\sigma^t}(I)\big)",
                r"\sigma^{T+1}(I,a)=\frac{R^T(I,a)^+}{\sum_b R^T(I,b)^+}",
                r"\varepsilon(\sigma)=\tfrac12\Big(\max_{\sigma_1'}u_1(\sigma_1',\sigma_2)+"
                r"\max_{\sigma_2'}u_2(\sigma_1,\sigma_2')\Big)",
                r"\max_{x,v} f^\top v\ \ \text{s.t.}\ F^\top v\le A^\top x,\ Ex=e,\ x\ge0",
            ],
            substituted,
        )


@st.cache_data(show_spinner=False)
def chart(stack: float) -> solver.PushFoldChart:
    """Push and call charts at an effective stack."""
    return solver.push_fold(stack)


def grid(
    values: tuple[tuple[float, ...], ...], labels: tuple[tuple[str, ...], ...], title: str, key: str
) -> None:
    """A 13 x 13 chart of frequencies."""
    figure = range_grid.figure(values, labels, title, maximum=1.0)
    st.plotly_chart(figure, theme=None, key=key)


def live(status: jobs.JobStatus) -> None:
    """The exploitability reported so far, as seen by this page."""
    seen: dict[int, float] = st.session_state.setdefault(f"curve_{status.job_id}", {})
    point = jobs.solver_point(status.message)
    if point is not None:
        seen[point[0]] = point[1]
    if seen:
        figure = go.Figure(
            go.Scatter(x=list(seen), y=[max(v, 1e-9) for v in seen.values()], mode="lines+markers")
        )
        figure.update_layout(title="Exploitability so far", height=320)
        figure.update_xaxes(title="iteration", type="log")
        figure.update_yaxes(title="milli-big-blinds per hand", type="log")
        st.plotly_chart(figure, theme=None, key=f"live_{status.job_id}")


def push_fold_section() -> None:
    """Heads-up push or fold: stack input and the two charts."""
    st.header("Push or fold")
    with st.form("pushfold"):
        st.slider("Effective stack (big blinds)", 1.0, 30.0, step=0.5, key="g_stack")
        solve_it = st.form_submit_button("Solve push/fold", key="solve_pushfold")
    if solve_it:
        state.share(list(DEFAULTS))
        with st.spinner("Solving (the equity matrix is computed on first use)..."):
            st.session_state["pushfold_result"] = chart(float(st.session_state["g_stack"]))
    if "pushfold_result" not in st.session_state:
        return
    solved: solver.PushFoldChart = st.session_state["pushfold_result"]
    summary, charts, maths = st.tabs(["Summary", "Charts", "Show the math"])
    with summary:
        a, b, c = st.columns(3)
        a.metric("Small blind pushes", f"{100 * solved.push_share:.1f}%")
        b.metric("Big blind calls", f"{100 * solved.call_share:.1f}%")
        c.metric("Value to small blind (bb)", f"{solved.value:.4f}")
        st.caption(f"Stack {solved.stack:g} bb.")
    with charts:
        grid(solved.push, solved.labels, "Push frequency", "push_grid")
        grid(solved.call, solved.labels, "Call frequency", "call_grid")
    with maths:
        math_panel.show(
            "Linear programme over the 169 hand classes with exact all-in equities and card "
            "removal.",
            [
                r"\max_x\min_y\ \sum_{h,k}P(h,k)\,u(x_h,y_k),\qquad "
                r"u_{\text{call}}=S\,(2e_{hk}-1)",
            ],
            [rf"S={solved.stack:g},\qquad \text{{exploitability}}={solved.exploitability:.2g}"],
        )


st.title("Strategy Lab")
state.init(PAGE, DEFAULTS, CHOICES)
game = st.selectbox("Game", solver.GAMES, key="g_game")
variants = solver.FLOP_VARIANTS if game == solver.FLOP else solver.VARIANTS
if st.session_state.get("g_variant") not in variants:
    st.session_state["g_variant"] = variants[0]
if st.session_state.get("g_for") not in (None, game):
    st.session_state["g_iterations"] = ITERATIONS[game]
st.session_state["g_for"] = game
st.session_state["g_iterations"] = min(int(st.session_state["g_iterations"]), solver.LIMITS[game])
with st.form("solve"):
    st.selectbox("Solver", variants, key="g_variant")
    left, right = st.columns(2)
    left.number_input("Iterations", 1, solver.LIMITS[game], key="g_iterations")
    right.number_input("Seed", min_value=0, key="g_seed")
    if game == solver.FLOP:
        st.text_input("Flop", key="g_flop")
        st.text_input("Range out of position", key="g_first")
        st.text_input("Range in position", key="g_second")
    submitted = st.form_submit_button("Run solver", type="primary", key="run_solver")

if submitted:
    state.share(list(DEFAULTS))
    parameters: dict[str, object] = {
        "game": game,
        "variant": st.session_state["g_variant"],
        "iterations": int(st.session_state["g_iterations"]),
    }
    if game == solver.FLOP:
        parameters["flop"] = st.session_state.get("g_flop", solver.DEFAULT_FLOP)
        parameters["ranges"] = [st.session_state["g_first"], st.session_state["g_second"]]
    job_panel.submit(JOB, "solver", parameters, int(st.session_state["g_seed"]))

job_panel.history(JOB, "solver")
if JOB in st.session_state:
    current = job_panel.watch(st.session_state[JOB], live)
    if current.result is not None and "run_id" in current.result:
        show(solver.load_run(int(current.result["run_id"])))

push_fold_section()
state.scenarios(PAGE, list(DEFAULTS))
