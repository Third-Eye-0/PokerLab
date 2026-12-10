"""Bankroll and Risk: ruin, Kelly sizing, simulated paths and stake selection."""

import plotly.graph_objects as go
import streamlit as st

from app.components import math_panel, state
from pokerlab.services import bankroll_service as bank
from pokerlab.services import hands_service

PAGE = "bankroll"
DEFAULTS: dict[str, object] = {
    "b_rate": 5.0,
    "b_sd": 100.0,
    "b_bank": 3000.0,
    "b_target": 6000.0,
    "b_observed": 50_000,
    "b_risk": 0.05,
    "b_multiple": 0.5,
    "b_hands": 50_000,
    "b_paths": 1000,
    "b_seed": bank.DEFAULT_SEED,
    "b_results": "",
    "s_bank": 3000.0,
    "s_outside": 1000.0,
    "s_hands": 500,
    "s_periods": 100,
    "s_observed": 100_000,
    "s_draws": 200,
    "s_seed": bank.DEFAULT_SEED,
}


@st.cache_data(show_spinner=False)
def compute(
    source: bank.WinRateInput,
    bankroll: float,
    target: float | None,
    risk: float,
    multiple: float,
    hands: int,
    paths: int,
    seed: int,
) -> tuple[bank.RuinReport, bank.KellyReport, bank.SimulationReport]:
    """Ruin, Kelly and simulation reports for the inputs (cached)."""
    return (
        bank.ruin_report(source, bankroll, target=target, risk=risk, seed=seed),
        bank.kelly_report(source, multiple),
        bank.simulate(source, bankroll, hands=hands, paths=paths, seed=seed),
    )


@st.cache_data(show_spinner=False)
def bands(
    observed: int, bankroll: float, hands: int, periods: int, outside: float, draws: int, seed: int
) -> bank.StakeBands:
    """Posterior bands of the optimal stake given the hands behind each win rate (cached)."""
    return bank.stake_bands(
        observed,
        draws=draws,
        seed=seed,
        bankroll=bankroll,
        hands_per_period=hands,
        periods=periods,
        outside_wealth=outside,
    )


@st.cache_data(show_spinner=False)
def policy(bankroll: float, hands: int, periods: int, outside: float) -> bank.StakeReport:
    """The stake policy for the illustrative ladder (cached)."""
    return bank.stake_policy(
        bankroll=bankroll, hands_per_period=hands, periods=periods, outside_wealth=outside
    )


def percent(value: float) -> str:
    """A probability as a percentage with three significant figures."""
    return f"{100 * value:.3g}%"


def charts(ruin: bank.RuinReport, kelly: bank.KellyReport, paths: bank.SimulationReport) -> None:
    """Ruin curve, simulated paths and Kelly growth charts."""
    curve = go.Figure()
    x = [p.bankroll for p in ruin.curve]
    curve.add_trace(go.Scatter(x=x, y=[p.diffusion for p in ruin.curve], name="diffusion formula"))
    if ruin.exponent is not None:
        curve.add_trace(
            go.Scatter(x=x, y=[p.lundberg_bound for p in ruin.curve], name="Lundberg bound")
        )
    simulated = [p for p in ruin.curve if p.simulated is not None]
    if simulated:
        curve.add_trace(
            go.Scatter(
                x=[p.bankroll for p in simulated],
                y=[p.simulated for p in simulated],
                error_y={
                    "type": "data",
                    "array": [1.96 * (p.simulated_se or 0) for p in simulated],
                },
                mode="markers",
                name="discrete walk (importance sampling)",
            )
        )
    curve.update_layout(title="Probability of ever losing the bankroll")
    curve.update_xaxes(title="bankroll (bb)")
    curve.update_yaxes(title="ruin probability", type="log")
    st.plotly_chart(curve, theme=None, key="ruin_curve")

    fan = go.Figure()
    names = [f"{100 * level:.0f}th percentile" for level in bank.FAN_LEVELS]
    for index, name in enumerate(names):
        fan.add_trace(
            go.Scatter(
                x=list(paths.hands),
                y=list(paths.fan[index]),
                name=name,
                fill="tonexty" if index else None,
                fillcolor="rgba(0,114,178,0.12)",
            )
        )
    fan.update_layout(title="Simulated bankroll paths (ruined paths are not stopped)")
    fan.update_xaxes(title="hands")
    fan.update_yaxes(title="bankroll (bb)")
    st.plotly_chart(fan, theme=None, key="fan")

    growth = go.Figure()
    growth.add_trace(
        go.Scatter(x=[c for c, _ in kelly.curve], y=[g for _, g in kelly.curve], name="g(c f*)")
    )
    if kelly.band_curves:
        for index, label in ((1, "5% posterior win rate"), (2, "95% posterior win rate")):
            growth.add_trace(
                go.Scatter(
                    x=[row[0] for row in kelly.band_curves],
                    y=[row[index] for row in kelly.band_curves],
                    name=label,
                    line={"dash": "dot"},
                )
            )
    growth.add_vline(x=kelly.multiple, line_dash="dash", annotation_text="chosen")
    growth.update_layout(title="Growth against the Kelly multiple")
    growth.update_xaxes(title="multiple of the Kelly fraction")
    growth.update_yaxes(title="log growth per 100 hands")
    st.plotly_chart(growth, theme=None, key="growth")

    fall = go.Figure(go.Histogram(x=list(paths.max_drawdowns), nbinsx=60))
    fall.update_layout(title="Maximum drawdown over the simulated horizon")
    fall.update_xaxes(title="big blinds")
    fall.update_yaxes(title="paths")
    st.plotly_chart(fall, theme=None, key="drawdowns")


def show(ruin: bank.RuinReport, kelly: bank.KellyReport, paths: bank.SimulationReport) -> None:
    """Summary, charts and formulas of a bankroll analysis."""
    summary, plots, math_tab = st.tabs(["Summary", "Charts", "Show the math"])
    with summary:
        first, second, third = st.columns(3)
        first.metric("Ruin, diffusion", percent(ruin.point.diffusion))
        second.metric(
            "Ruin, Lundberg bound",
            "-" if ruin.point.lundberg_bound is None else percent(ruin.point.lundberg_bound),
        )
        third.metric(
            "Ruin, simulated walk",
            "-" if ruin.point.simulated is None else percent(ruin.point.simulated),
        )
        if ruin.note:
            st.info(ruin.note)
        rows: list[tuple[str, str]] = [
            ("Win rate (bb/100)", f"{ruin.win_rate:.3g}"),
            ("Standard deviation per 100 hands (bb)", f"{ruin.standard_deviation:.4g}"),
        ]
        if ruin.required_bankroll is not None:
            rows.append(
                (f"Bankroll for {percent(ruin.risk)} risk (bb)", f"{ruin.required_bankroll:,.0f}")
            )
        if ruin.with_target is not None and ruin.expected_hands is not None:
            rows.append(("Ruin before the target, formula", percent(ruin.with_target)))
            if ruin.with_target_simulated is not None and ruin.with_target_se is not None:
                rows.append(
                    (
                        "Ruin before the target, simulated walk",
                        f"{percent(ruin.with_target_simulated)} "
                        f"(SE {percent(ruin.with_target_se)})",
                    )
                )
            else:
                rows.append(("Ruin before the target, simulated walk", "walks too long"))
            rows.append(("Expected hands to ruin or target", f"{ruin.expected_hands:,.0f}"))
        if ruin.predictive is not None and ruin.probability_winner is not None:
            rows.append(("Ruin with win-rate uncertainty", percent(ruin.predictive)))
            rows.append(("P(win rate > 0)", percent(ruin.probability_winner)))
        if kelly.kelly_bankroll is not None:
            rows.append(
                ("Kelly bankroll (big blinds per blind size)", f"{kelly.kelly_bankroll:,.0f}")
            )
        if kelly.band is not None:
            rows.append(("Kelly fraction, 90% band", f"{kelly.band[0]:.2e} to {kelly.band[1]:.2e}"))
        if kelly.hands_to_confirm is not None:
            rows.append(("Hands to be 95% sure of winning", f"{kelly.hands_to_confirm:,.0f}"))
        rows.append(("Hands for 1 bb/100 standard error", f"{kelly.hands_for_1bb_precision:,.0f}"))
        rows.append(
            (
                f"Ruined within {paths.hands[-1]:,} simulated hands",
                f"{percent(paths.ruined)} (SE {percent(paths.ruined_se)})",
            )
        )
        rows.append(("Mean share of hands under water", percent(paths.share_under_water)))
        st.dataframe(
            {"Quantity": [a for a, _ in rows], "Value": [b for _, b in rows]},
            hide_index=True,
            width="stretch",
        )
        if kelly.drawdowns:
            st.markdown(f"**Drawdown law at {kelly.multiple:g} Kelly**")
            st.dataframe(
                {
                    "Wealth ever falls to": [percent(x) for x, _ in kelly.drawdowns],
                    "Probability": [percent(p) for _, p in kelly.drawdowns],
                },
                hide_index=True,
            )
    with plots:
        charts(ruin, kelly, paths)
    with math_tab:
        mu, sigma = ruin.win_rate / 100, ruin.standard_deviation / 10
        substituted = [
            rf"\mu={mu:.4g}\ \text{{bb/hand}},\quad\sigma={sigma:.4g}\ \text{{bb}}",
            rf"u(b)=e^{{-2\mu b/\sigma^2}}={ruin.point.diffusion:.4g}"
            rf"\quad(b={ruin.point.bankroll:g})",
            rf"f^*=\mu/\sigma^2={kelly.kelly_fraction:.4g}",
        ]
        if ruin.required_bankroll is not None:
            substituted.append(
                rf"b_r=\frac{{\sigma^2\ln(1/{ruin.risk:g})}}{{2\mu}}={ruin.required_bankroll:.1f}"
            )
        if ruin.exponent is not None:
            substituted.append(
                rf"R={ruin.exponent:.4e},\qquad 2\mu/\sigma^2={ruin.diffusion_exponent:.4e}"
            )
        math_panel.show(
            "Closed forms for the diffusion limit; Lundberg exponent by root finding; the "
            "discrete walk simulated per hand, by exponential tilting for ever-ruin.",
            [
                r"dB_t=\mu\,dt+\sigma\,dW_t,\qquad \tfrac12\sigma^2u''+\mu u'=0,\ u(0)=1",
                r"u(b)=e^{-2\mu b/\sigma^2},\qquad b_r=\frac{\sigma^2\ln(1/r)}{2\mu}",
                r"u(b;K)=\frac{e^{-2\mu b/\sigma^2}-e^{-2\mu K/\sigma^2}}"
                r"{1-e^{-2\mu K/\sigma^2}},\qquad \mathbb E[\tau]=\frac{K p_K(b)-b}{\mu}",
                r"\mathbb E[e^{-RX}]=1,\qquad \psi(b)\le e^{-Rb},\qquad "
                r"\hat\psi=\mathbb E^*[e^{RS_\tau}]",
                r"g(f)=f\mu-\tfrac12f^2\sigma^2,\quad f^*=\mu/\sigma^2,\quad "
                r"P(\text{fall to }x)=x^{2/c-1}",
            ],
            substituted,
        )


def show_policy(result: bank.StakeReport) -> None:
    """The policy table and the bankrolls at which to switch stakes."""
    st.dataframe(
        {
            "Policy": [name for name, _ in result.certainty_equivalent],
            "Certainty equivalent": [f"{v:,.0f}" for _, v in result.certainty_equivalent],
            "Ruin within horizon": [percent(v) for _, v in result.ruin],
        },
        hide_index=True,
    )
    for bankroll, below, above in result.switches:
        st.markdown(f"Optimal switch from {below} to {above} at a bankroll of {bankroll:,.0f}.")
    figure = go.Figure(
        go.Scatter(
            x=list(result.bankrolls), y=list(result.optimal), name="optimal", line={"shape": "hv"}
        )
    )
    for name, thresholds in result.rules:
        figure.add_trace(
            go.Scatter(
                x=list(result.bankrolls),
                y=[1 + sum(x >= t for t in thresholds) for x in result.bankrolls],
                name=name,
                line={"shape": "hv", "dash": "dot"},
            )
        )
    figure.update_yaxes(
        title="stake", tickvals=list(range(len(result.labels))), ticktext=list(result.labels)
    )
    figure.update_xaxes(title="bankroll (currency)")
    figure.update_layout(title="Stake against bankroll at the start of the horizon")
    st.plotly_chart(figure, theme=None, key="stakes")


def show_bands(found: bank.StakeBands) -> None:
    """Chart of the optimal stake with its posterior band."""
    figure = go.Figure()
    low, high = 50 * (1 - found.level), 50 * (1 + found.level)
    lines: tuple[tuple[tuple[int, ...], str, str, str | None], ...] = (
        (found.low, f"{low:.0f}% posterior quantile", "dot", None),
        (found.high, f"{high:.0f}% posterior quantile", "dot", "tonexty"),
        (found.central, "optimal at the quoted win rates", "solid", None),
    )
    for values, name, dash, fill in lines:
        figure.add_trace(
            go.Scatter(
                x=list(found.bankrolls),
                y=list(values),
                name=name,
                fill=fill,
                fillcolor="rgba(0,114,178,0.15)",
                line={"shape": "hv", "dash": dash},
            )
        )
    figure.update_yaxes(
        title="optimal stake", tickvals=list(range(len(found.labels))), ticktext=list(found.labels)
    )
    figure.update_xaxes(title="bankroll (currency)")
    figure.update_layout(
        title=f"Optimal stake with its {100 * found.level:.0f}% credible band",
        legend={"orientation": "h", "y": -0.25},
        height=460,
    )
    st.plotly_chart(figure, theme=None, key="stake_bands")
    shares = go.Figure()
    for label, share in zip(found.labels, found.probability, strict=True):
        shares.add_trace(
            go.Scatter(x=list(found.bankrolls), y=list(share), name=label, stackgroup="one")
        )
    shares.update_layout(title="Posterior probability that each stake is optimal", height=360)
    shares.update_xaxes(title="bankroll (currency)")
    shares.update_yaxes(title="probability", range=[0, 1])
    st.plotly_chart(shares, theme=None, key="stake_probability")
    st.dataframe(
        {
            "Stake": [r[0] for r in found.win_rates],
            "Win rate low (bb/100)": [r[1] for r in found.win_rates],
            "Quoted": [r[2] for r in found.win_rates],
            "High": [r[3] for r in found.win_rates],
        },
        hide_index=True,
    )
    st.caption(
        f"{found.hands:,} hands behind each win rate; {found.draws} posterior draws, "
        f"seed {found.seed}. Probabilities carry a sampling error of at most "
        f"{50 / found.draws**0.5:.1f} points (one SE)."
    )


def load_file() -> None:
    """Copy an uploaded results file into the results box."""
    upload = st.session_state.get("b_file")
    if upload is not None:
        try:
            st.session_state["b_results"] = upload.getvalue().decode("utf-8-sig")
        except UnicodeDecodeError:
            st.session_state["b_results"] = "the file is not text"


def load_player() -> None:
    """Copy an imported player's per-hand results into the results box."""
    name = st.session_state.get("b_player")
    if name:
        found = hands_service.results(name)
        st.session_state["b_results"] = " ".join(f"{v:g}" for v in found)


st.title("Bankroll and Risk")
state.init(PAGE, DEFAULTS)
with st.expander("Import per-hand results"):
    st.file_uploader(
        "A text or CSV file of results in big blinds",
        ["txt", "csv"],
        key="b_file",
        on_change=load_file,
    )
    names = [p.name for p in hands_service.players()]
    st.selectbox("Or a player in the imported hands", names, key="b_player")
    st.button("Use this player's results", key="b_use", on_click=load_player, disabled=not names)
with st.form("bankroll"):
    left, right = st.columns(2)
    left.number_input("Win rate (bb/100)", key="b_rate")
    right.number_input("SD per 100 hands (bb)", min_value=1.0, key="b_sd")
    left.number_input("Bankroll (bb)", min_value=1.0, key="b_bank")
    right.number_input("Target (bb, 0 = none)", min_value=0.0, key="b_target")
    left.number_input(
        "Hands behind the win rate (0 = ignore uncertainty)",
        min_value=0,
        step=10_000,
        key="b_observed",
    )
    right.number_input("Target ruin risk", 0.0001, 0.99, format="%.4f", key="b_risk")
    left.slider("Kelly multiple", 0.0, 2.5, step=0.05, key="b_multiple")
    right.number_input("Simulated hands", 100, 200_000, step=10_000, key="b_hands")
    left.number_input("Paths", 100, 5000, step=100, key="b_paths")
    right.number_input("Seed", min_value=0, key="b_seed")
    st.text_area("Optional: per-hand results in bb (replace win rate and SD)", key="b_results")
    submitted = st.form_submit_button("Analyse bankroll", type="primary", key="analyse")


def _results(text: str) -> tuple[float, ...]:
    """Per-hand results typed or pasted as numbers separated by commas or spaces."""
    numbers = []
    for item in text.replace(",", " ").split():
        try:
            numbers.append(float(item))
        except ValueError:
            raise ValueError(f"per-hand results must be numbers; {item!r} is not") from None
    return tuple(numbers)


if submitted:
    values = st.session_state
    try:
        sample = _results(values["b_results"])
        source = bank.WinRateInput(
            float(values["b_rate"]),
            float(values["b_sd"]),
            int(values["b_observed"]) or None,
            sample,
        )
        with st.spinner("Simulating..."):
            outcome = compute(
                source,
                float(values["b_bank"]),
                float(values["b_target"]) or None,
                float(values["b_risk"]),
                float(values["b_multiple"]),
                int(values["b_hands"]),
                int(values["b_paths"]),
                int(values["b_seed"]),
            )
    except ValueError as error:
        st.error(str(error))
    else:
        state.share([k for k in DEFAULTS if k != "b_results"])
        show(*outcome)

st.header("Stake selection")
st.caption(
    "Dynamic programme maximising expected log of outside wealth plus bankroll over an "
    "illustrative ladder (NL50 8 bb/100, NL100 5, NL200 3). Rules of thumb are conventions."
)
with st.form("stakes"):
    left, right = st.columns(2)
    left.number_input("Bankroll (currency)", 100.0, 100_000.0, key="s_bank")
    right.number_input("Outside wealth", 1.0, 1_000_000.0, key="s_outside")
    left.number_input("Hands per period", 10, 100_000, key="s_hands")
    right.number_input("Periods", 1, 500, key="s_periods")
    left.number_input(
        "Hands behind each stake's win rate", 1_000, 100_000_000, step=10_000, key="s_observed"
    )
    right.number_input("Posterior draws", 20, 5000, step=100, key="s_draws")
    left.number_input("Seed of the draws", min_value=0, key="s_seed")
    solve_it = st.form_submit_button("Solve stake policy", key="solve_stakes")

if solve_it:
    values = st.session_state
    arguments = (
        float(values["s_bank"]),
        int(values["s_hands"]),
        int(values["s_periods"]),
        float(values["s_outside"]),
    )
    try:
        solved = policy(*arguments)
        with st.spinner("Solving the programme for every posterior draw..."):
            uncertain = bands(
                int(values["s_observed"]),
                *arguments,
                int(values["s_draws"]),
                int(values["s_seed"]),
            )
    except ValueError as error:
        st.error(str(error))
    else:
        policy_tab, bands_tab, maths = st.tabs(["Summary", "Charts", "Show the math"])
        with policy_tab:
            show_policy(solved)
        with bands_tab:
            show_bands(uncertain)
        with maths:
            math_panel.show(
                "Backward induction over periods on a grid of bankrolls; each period's "
                "result is normal, with absorption at zero by the Brownian bridge. The credible "
                "band re-solves the programme for win rates drawn from their posterior.",
                [
                    r"V_t(x)=\max_{k}\,\mathbb E\,V_{t+1}(x+c_kS_k),\qquad "
                    r"V_T(x)=\ln(w_0+x)",
                    r"\mu_k\mid\text{data}\sim N\big(\hat\mu_k,\ \sigma_k^2/n\big),\qquad "
                    r"P(k\ \text{optimal at}\ x)\approx"
                    r"\tfrac1D\sum_d\mathbf 1\{k^*(x;\mu^{(d)})=k\}",
                ],
                [
                    rf"w_0={values['s_outside']:g},\ T={values['s_periods']},\ "
                    rf"n={values['s_observed']}"
                ],
            )
state.scenarios(PAGE, list(DEFAULTS))
