"""Tournament (ICM): equities, all-in analysis and prize-money push/fold."""

import plotly.graph_objects as go
import streamlit as st

from app.components import math_panel, range_grid, state
from pokerlab.services import icm_service as icm

PAGE = "icm"
DEFAULTS: dict[str, object] = {
    "t_stacks": "5000, 3000, 1500, 500",
    "t_payouts": "50, 30, 20",
    "t_hero": 2,
    "t_villain": 1,
    "t_seed": icm.DEFAULT_SEED,
    "t_format": icm.FORMATS[0],
    "t_bb": "10, 10, 10, 10",
    "t_seats": "1, 2",
    "t_bbpay": "50, 30, 20",
}
CHOICES: dict[str, tuple[object, ...]] = {"t_format": icm.FORMATS}


def numbers(text: str) -> list[float]:
    """Numbers separated by commas or spaces."""
    try:
        return [float(v) for v in text.replace(",", " ").split()]
    except ValueError:
        raise ValueError(f"not a list of numbers: {text!r}") from None


def grid(
    values: tuple[tuple[float, ...], ...],
    labels: tuple[tuple[str, ...], ...],
    title: str,
    key: str,
) -> None:
    """A 13 x 13 chart of push or call frequencies."""
    figure = range_grid.figure(values, labels, title, maximum=1.0, height=420)
    figure.update_traces(textfont={"size": 8}, showscale=False)
    figure.update_layout(margin={"l": 30, "r": 10})
    st.plotly_chart(figure, theme=None, key=key)


def show_equity(report: icm.EquityReport) -> None:
    """ICM equities, standard errors and chip shares."""
    players = [f"Player {i + 1}" for i in range(len(report.stacks))]
    table: dict[str, object] = {
        "Player": players,
        "Chips": list(report.stacks),
        "ICM equity": list(report.equity),
        "Standard error": list(report.standard_error),
        "Chip-proportional share": list(report.chip_share),
    }
    if report.weitzman is not None:
        table["Malmuth-Weitzman"] = list(report.weitzman)
    st.caption(f"Method: {report.method}")
    st.dataframe(table, hide_index=True, width="stretch")


def show_places(report: icm.EquityReport) -> None:
    """Heat map of finishing-place probabilities."""
    players = [f"Player {i + 1}" for i in range(len(report.stacks))]
    paid = len(report.prizes)
    heat = go.Figure(
        go.Heatmap(
            z=[list(row[:paid]) for row in report.places],
            x=[f"place {k + 1}" for k in range(paid)],
            y=players,
            colorscale="Viridis",
            colorbar={"title": "probability"},
        )
    )
    heat.update_yaxes(autorange="reversed")
    heat.update_layout(title="Finishing-position probabilities", height=120 + 28 * len(players))
    st.plotly_chart(heat, theme=None, key="places")


def analyse() -> None:
    """ICM equities and, for the chosen players, the all-in analysis."""
    values = st.session_state
    try:
        stacks, payouts = numbers(values["t_stacks"]), numbers(values["t_payouts"])
        report = icm.equity(stacks, payouts, seed=int(values["t_seed"]))
    except ValueError as error:
        st.error(str(error))
        return
    spot = None
    problem = ""
    try:
        spot = icm.allin(stacks, payouts, int(values["t_hero"]) - 1, int(values["t_villain"]) - 1)
    except ValueError as error:
        problem = str(error)
    summary, charts, math_tab = st.tabs(["Summary", "Charts", "Show the math"])
    with summary:
        if spot is None:
            st.error(problem)
        else:
            st.markdown("**Risk premium of calling the all-in**")
            a, b, c, d = st.columns(4)
            a.metric("Chip required equity", f"{100 * spot.chip_required:.1f}%")
            b.metric("ICM required equity", f"{100 * spot.required:.1f}%")
            c.metric("Risk premium", f"{100 * spot.risk_premium:.1f} pts")
            d.metric("Bubble factor", f"{spot.bubble_factor:.2f}")
        show_equity(report)
        if spot is not None:
            st.dataframe(
                {
                    "Player": [f"Player {i + 1}" for i in range(len(stacks))],
                    "Now": list(spot.equity_now),
                    "Hero folds": list(spot.equity_fold),
                    "Hero calls and wins": list(spot.equity_win),
                    "Hero calls and loses": list(spot.equity_lose),
                },
                hide_index=True,
                width="stretch",
            )
    with charts:
        show_places(report)
    with math_tab:
        substituted = []
        if spot is not None:
            substituted.append(
                rf"e_{{req}}={spot.required:.4f},\quad BF={spot.bubble_factor:.3f},\quad "
                rf"RP={100 * spot.risk_premium:.2f}\ \text{{points}}"
            )
        math_panel.show(
            report.method + " under the Malmuth-Harville model.",
            [
                r"P(i_1,\dots,i_k)=\prod_{j=1}^{k}\frac{s_{i_j}}{S-\sum_{l<j}s_{i_l}},\qquad"
                r"\mathrm{ICM}_i=\sum_k P(i\ \text{finishes}\ k)\,\mathrm{Prize}_k",
                r"e_{req}=\frac{\$_{fold}-\$_{lose}}{\$_{win}-\$_{lose}},\qquad "
                r"BF=\frac{\$_{fold}-\$_{lose}}{\$_{win}-\$_{fold}}",
            ],
            substituted,
        )


def push_fold() -> None:
    """Push/fold equilibrium with prize-money payoffs."""
    values = st.session_state
    try:
        seats = [int(v) - 1 for v in numbers(values["t_seats"])]
        with st.spinner("Solving (card tables are computed on first use)..."):
            solved = icm.push_fold(
                numbers(values["t_bb"]), numbers(values["t_bbpay"]), values["t_format"], seats
            )
    except ValueError as error:
        st.error(str(error))
        return
    summary, charts, maths = st.tabs(["Summary", "Charts", "Show the math"])
    with summary:
        if solved.converged:
            st.success(
                f"Best-response gain at most {solved.gain:.2g} of prize money after "
                f"{solved.iterations} iterations (tolerance {solved.tolerance:.2g})."
            )
        else:
            st.warning(
                f"Not converged: a player could still gain {solved.gain:.2g} "
                f"(tolerance {solved.tolerance:.2g})."
            )
        st.dataframe(
            {
                "Decision": [d.name for d in solved.decisions],
                "ICM frequency": [d.share for d in solved.decisions],
                "Chip-EV frequency": [d.chip_share for d in solved.decisions],
            },
            hide_index=True,
            width="stretch",
        )
    with charts:
        for number, decision in enumerate(solved.decisions):
            one, two = st.columns(2)
            with one:
                grid(decision.grid, solved.labels, f"ICM: {decision.name}", f"icm_{number}")
            with two:
                grid(decision.chip_grid, solved.labels, f"Chips: {decision.name}", f"cev_{number}")
    with maths:
        math_panel.show(
            "Regret matching+ with linear averaging over the 169 hand classes; payoffs are "
            "ICM equities of the stacks after each outcome. These games are not zero-sum, "
            "so convergence is not guaranteed: the result is certified by each player's "
            "best-response gain.",
            [
                r"\sigma^{t+1}\propto R^{t+},\qquad R^{t+}=\max(R^{(t-1)+}+r^t,0),\qquad "
                r"\bar\sigma^T\propto\sum_{t\le T}t\,\sigma^t",
                r"\text{gain}=\max_i\big[\max_{\sigma_i'}u_i(\sigma_i',\bar\sigma_{-i})"
                r"-u_i(\bar\sigma)\big]",
            ],
            [rf"\text{{gain}}={solved.gain:.2g}\le\text{{tolerance}}={solved.tolerance:.2g}"]
            if solved.converged
            else [],
        )


st.title("Tournament (ICM)")
state.init(PAGE, DEFAULTS, CHOICES)
with st.form("field"):
    st.text_input("Stacks", key="t_stacks")
    st.text_input("Payouts, first place first", key="t_payouts")
    left, middle, right = st.columns(3)
    left.number_input("Hero (player number)", 1, 1000, key="t_hero")
    middle.number_input("Player all in", 1, 1000, key="t_villain")
    right.number_input("Seed", min_value=0, key="t_seed")
    submitted = st.form_submit_button("Analyse", type="primary", key="analyse_icm")

if submitted:
    state.share(list(DEFAULTS))
    analyse()

st.header("Push or fold with prize money")
with st.form("icm_pushfold"):
    st.radio("Format", icm.FORMATS, key="t_format", horizontal=True)
    st.text_input("Stacks in big blinds", key="t_bb")
    st.text_input(
        "Seats: small blind, big blind (heads-up) or button, small blind, big blind",
        key="t_seats",
    )
    st.text_input("Payouts", key="t_bbpay")
    solve_it = st.form_submit_button("Solve push/fold", key="solve_icm")

if solve_it:
    state.share(list(DEFAULTS))
    push_fold()
state.scenarios(PAGE, list(DEFAULTS))
